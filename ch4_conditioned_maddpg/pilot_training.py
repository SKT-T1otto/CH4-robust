"""On-policy interaction and off-policy MADDPG updates for one matched pilot arm."""
from time import perf_counter

import numpy as np
import torch

from ch4_nominal_baseline_v2.nominal_missions import episode_parameters, parameter_record
from ch4_nominal_baseline_v2.paired_outcomes import terminal_label
from chapter3_bser.learning.checkpoint import state_digest
from chapter4_interval_robust.nominal_maddpg.development_metrics import EpisodeMetrics
from chapter4_interval_robust.nominal_maddpg.policy import TrainingPolicy
from chapter4_interval_robust.nominal_maddpg.train_config import SceneOrder, stream_seeds
from chapter4_interval_robust.nominal_maddpg.trainer import rounds_due
from .learner import ConditionedLearner
from .replay import ContextTrainingReplay
from .runtime import mission


def schedule(catalog, seed):
    """One scene order and two independent parameter/measurement streams for all arms."""
    order = SceneOrder(catalog, stream_seeds(seed)["scene_order"])
    episode = 0
    while True:
        scene = order.next_scene()
        parameters = episode_parameters(catalog.config["plant"], random_key=[47301, seed, episode])
        yield scene, parameters, [121213, seed, episode, scene["scenario_seed"]]
        episode += 1


def expected_rounds(steps, learning):
    every = learning["update_frequency"]
    triggers = max(0, steps // every - (learning["warmup_steps"] - 1) // every)
    return triggers * learning["updates_per_train"]


def command(actions, prior, scale, limits):
    """Native clipped acceleration, before lag and unknown plant multipliers."""
    return torch.clamp(prior + scale * (actions * limits), -limits, limits)


class Warmup:
    """Decision states before the FIRST gradient. Never used for policy selection."""
    def __init__(self):
        self.states = []

    def record(self, rt, row):
        core, plant = rt.world.core, rt.world.plant
        prior, limits = core._last_prior_acc.clone(), plant.limits.clone()
        scale = core._residual_scale[:, None].clone()
        actual = command(torch.as_tensor(row["actions"]), prior, scale, limits)
        if not torch.equal(actual, plant.command):
            raise AssertionError("Same-state command reconstruction disagrees with the plant")
        self.states.append((prior, scale, limits))

    def seal(self, replay):
        # No episode/mode label in this identity. Includes observations, rewards,
        # commands, contextual frames, gates and the actual noisy residuals.
        n = len(self.states)
        if len(replay) != n:
            raise ValueError("Probe must end at the last pre-update decision")
        self.observations = torch.stack([v[:n].clone() for v in replay.obs_buffs], dim=1)
        self.gates = replay.enabled[:n].clone()
        self.physical = [torch.stack(v) for v in zip(*self.states)]
        self.key = state_digest([replay.state_dict(), self.physical])

    @torch.no_grad()
    def probe(self, networks):
        actions = networks.actions(self.observations).clamp(-1., 1.) * self.gates[:, :, None]
        applied = command(actions, *self.physical)
        return dict(warmup_sha256=self.key, gates=self.gates.tolist(),
                    residual=actions.tolist(), command_mps2=applied.tolist())


def train(catalog, seed, mode, plan):
    """Fixed number of real team transitions. A budget cutoff never becomes a failure."""
    config, options = catalog.config, plan["learning"]
    seeds = stream_seeds(seed)
    model = ConditionedLearner(config, seeds["initialization"], mode)
    for optimizers, field in ((model.actor_optimizers, "actor_lr"), (model.critic_optimizers, "critic_lr")):
        if any(o.param_groups[0]["lr"] != options[field] for o in optimizers):
            raise ValueError("Effective learning rate disagrees with the registered pilot")
    initial = state_digest(model.networks.actors.state_dict())
    policy = TrainingPolicy(model, seeds["exploration"])
    budget = plan["steps"]
    # No row can be evicted before the last step in a pilot shorter than capacity.
    replay = ContextTrainingReplay(min(budget, options["replay_capacity"]), seeds["replay"], catalog)
    panel, episodes = Warmup(), []
    steps = support = 0
    for ep, (scene, params, sensor) in enumerate(schedule(catalog, seed)):
        started = perf_counter()
        with mission(config, scene, policy, replay, parameters=params, episode_id=ep,
                     mode="train", explore=True, sensor_seed=sensor, **plan["observer"]) as (rt, _):
            metrics = EpisodeMetrics(perf_counter()-started)
            losses = []
            while not rt.terminal and steps < budget:
                start = perf_counter()
                row = rt.advance()
                steps += 1
                post = metrics.observe(rt, row, perf_counter()-start)
                replay.slot_sources[rt.last_record["replay_index"]]["executor_post_handoff"] = post
                support += int(row["context"][:, -1].sum())
                if steps <= options["warmup_steps"]:
                    panel.record(rt, row)
                    if steps == options["warmup_steps"]:
                        panel.seal(replay)
                for _ in range(rounds_due(steps, options)):
                    start = perf_counter()
                    batch = replay.sample(options["batch_size"])
                    update = model.update(batch)
                    if not update["closed_target_actions_zero"] or update["batch_size"] != options["batch_size"]:
                        raise AssertionError("Invalid update size or next action mask")
                    metrics.update(batch, update, perf_counter()-start)
                    losses.extend(q["loss"] for q in update["critics"])
            delivery = rt.world.core.executor_received_target_step
            result = rt.finalize() if rt.terminal else rt.truncate("matched_team_step_budget")
            outcome = terminal_label(result["termination"], rt.step, delivery) if rt.terminal else None
            episodes.append(dict(episode=ep+1, scenario=scene["scenario_id"], sensor_seed=sensor,
                                 parameters=parameter_record(params), steps=rt.step, team_steps=steps,
                                 rounds=model.rounds, actor_steps=model.actor_steps.copy(), delivery_step=delivery,
                                 completed=outcome is not None, outcome=outcome,
                                 team_return=float(result["team_undiscounted_return"]),
                                 critic_mse=float(np.mean(losses)) if losses else None, diagnostics=metrics.report()))
        print(f"{seed} {mode} ep {ep+1} {steps}/{budget} steps, {model.rounds} updates, "
              f"{outcome or 'budget cutoff'}", flush=True)
        if steps == budget:
            break
    rounds = expected_rounds(budget, options)
    if (replay.insertions != steps or policy.noise.steps != steps or policy.noise.draws != steps
            or model.rounds != rounds or model.target_updates != rounds or replay.sample_calls != rounds
            or replay.sampled_rows != rounds*options["batch_size"] or model.critic_steps != [rounds]*4
            or any(a+s != rounds for a, s in zip(model.actor_steps, model.actor_skips))):
        raise AssertionError("Interaction, exploration, batch or optimizer clocks drifted")
    frozen = policy.evaluation_snapshot()
    probe = panel.probe(frozen.networks)
    record = dict(initial_actor_sha256=initial, actor_sha256=state_digest(frozen.networks.actors.state_dict()),
                  weights_sha256=frozen.verify_frozen(), warmup_sha256=panel.key,
                  counts=model.counters(), sampled_rows=replay.sampled_rows, steps=steps,
                  supported_boat_steps=support, critic_input=model.networks.input_dim,
                  context_column_norm=[float(q.fc1.weight[:, 124:].norm()) for q in frozen.networks.critics],
                  episodes=episodes)
    return frozen, record, probe
