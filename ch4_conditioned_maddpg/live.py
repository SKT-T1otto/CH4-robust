"""Bounded v5 controls and paired task-return probes. No training schedule or checkpoint."""
from contextlib import contextmanager

import numpy as np
import torch

from ch4_nominal_baseline_v2.finder_tracking import tracking_feedback
from ch4_nominal_baseline_v2.learning import configure_actor_updates
from ch4_nominal_baseline_v2.nominal_missions import parameter_record
from chapter3_bser.learning.checkpoint import state_digest
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from chapter4_interval_robust.nominal_maddpg.policy import TrainingPolicy, observation_tensor
from chapter4_interval_robust.nominal_maddpg.replay import NominalReplay, TrainingReplay
from chapter4_interval_robust.nominal_maddpg.runtime import NominalRuntime
from experiments.ch4_work1_recoverability.records import stamp

from .learner import ConditionedLearner, MODES
from .rank import LEVELS, REWARD_MARGIN, supported_models, compare
from .replay import ContextTrainingReplay
from .runtime import mission


@contextmanager
def reference(config, scene, policy, replay, parameters, mode):
    with (NominalRuntime(config, scene, policy, replay, mode=mode, explore=False) as rt,
          tracking_feedback(rt.rt) as feedback):
        rt.world.plant.set_parameters(parameters)
        yield rt, feedback


def fingerprint(rt, row):
    # Omit learner IDs, diagnostics and extra input fields. Hash the actual closed loop.
    return stamp([rt.last_record["legacy"], rt.world.rng, row["observations"], row["next_observations"],
                  row["proposed_actions"], row["action_enabled"], row["next_action_enabled"],
                  rt.world.core.target_state, rt.world.core._agent_pos, rt.world.core._agent_vel])


def collect(rt, contextual):
    frames, evidence, decision = [], [], None
    while not rt.terminal and rt.step < 32:
        t = rt.step
        if contextual and decision is None and t in (8, 13, 18):
            d = rt.world.decision()
            for h, boat in enumerate(d["hulls"]):
                if not boat["gate"] or not boat["controllable"]:
                    continue
                heading = np.asarray(boat["tracking_waypoint"][:2])-d["position_m"][h][:2]
                models = supported_models(rt.observer, h)
                if not models or np.linalg.norm(heading) < 1e-6:
                    continue
                decision = dict(t=t, receiver=h, models=models, heading=heading/np.linalg.norm(heading),
                                state=stamp(rt.world.snapshot_data()), context=rt.observer.context.tolist())
                break
        row = rt.advance()
        frames.append(fingerprint(rt, row))
        if contextual:
            if t:
                np.testing.assert_array_equal(row["context"], evidence[-1]["next_context"])
            evidence.append(dict(t=t, context=row["context"].tolist(), next_context=row["next_context"].tolist(),
                                 actual_residual=row["actions"].tolist(), team_reward=row["team_reward"],
                                 gates=row["action_enabled"].tolist(), next_gates=row["next_action_enabled"].tolist(),
                                 done=bool(row["dones"][0]), digest=frames[-1]))
    if rt.terminal:
        rt.finalize()
    else:
        rt.truncate()
    return frames, evidence, decision


class ProbePolicy:
    """Frozen actor. Override one first-step proposal at a single open gate."""
    def __init__(self, networks, decision, level):
        self.networks = networks
        self.h = decision["receiver"]
        self.heading = torch.tensor(decision["heading"], dtype=torch.float32)
        self.change_at = decision["t"]
        self.level, self.clock = level, 0

    @torch.no_grad()
    def step(self, observations, explore=False):
        if explore:
            raise ValueError("No exploration in a paired branch")
        action = self.networks.actions(observation_tensor(observations)[1])[0]
        if self.clock == self.change_at:
            action[self.h, :2] = self.level*self.heading
        self.clock += 1
        return [a[None].clone() for a in action]


def branches(config, scene, networks, parameters, decision, trace):
    if decision is None:
        return dict(status="unsupported", windows=0, episodes=0)
    t, h = decision["t"], decision["receiver"]
    stats, rewards, companion = [], [], None
    for model in decision["models"]:
        values = []
        for level in LEVELS:
            policy = ProbePolicy(networks, decision, level)
            # Replay the same prefix from reset to rebind all navigation and v5 closures.
            with reference(config, scene, policy, NominalReplay(32, 90), parameters, "regression") as (rt, _):
                for i in range(t):
                    row = rt.advance()
                    if fingerprint(rt, row) != trace[i]:
                        raise AssertionError("Branch prefix differs")
                if stamp(rt.world.snapshot_data()) != decision["state"]:
                    raise AssertionError("Different decision state or exogenous stream")
                rt.world.plant.set_parameters(model)
                path = []
                for j in range(12):
                    row = rt.advance()
                    cmd = rt.world.plant.command.tolist()
                    if not j:
                        other = np.delete(row["actions"], h, axis=0)
                        if companion is None:
                            companion = other
                        np.testing.assert_array_equal(other, companion)
                        if not row["action_enabled"][h]:
                            raise AssertionError("Probe chosen behind a closed gate")
                        np.testing.assert_allclose(row["actions"][h, :2], level*decision["heading"], atol=1e-7)
                    path.append(dict(t=t+j, reward=row["team_reward"], actions=row["actions"].tolist(),
                                     command=cmd, velocity=rt.world.core._agent_vel.tolist(),
                                     done=bool(row["dones"][0])))
                    if rt.terminal:
                        break
                utility = sum(config["task"]["gamma"]**j*r["reward"] for j, r in enumerate(path))
                values.append(utility)
                stats.append(dict(model=parameter_record(model), level=level, path=path, utility=utility,
                                  steps=rt.step, terminal=bool(rt.terminal)))
                if rt.terminal:
                    rt.finalize()
                else:
                    rt.truncate()
        rewards.append(values)
    for j in range(3):
        np.testing.assert_array_equal(stats[j]["path"][0]["command"], stats[j+3]["path"][0]["command"])
    unique = len({tuple(s["path"][0]["command"][h]) for s in stats[:3]})
    return dict(status="compared" if unique == 3 else "clipped_duplicate",
                windows=int(unique == 3), episodes=6, step=t, receiver=h, state=decision["state"],
                heading=decision["heading"].tolist(), context=decision["context"], distinct_commands=unique,
                branches=stats, utility=rewards, margin=REWARD_MARGIN,
                result=compare(rewards, REWARD_MARGIN) if unique == 3 else None)


def updates(store, plain, baseline, variants):
    # Explicit optimizer mechanism steps from a shared real minibatch. These do
    # not count as scheduled training, nor do they advance an environment.
    restored = ContextTrainingReplay(store.max_steps, 12, store.catalog)
    restored.load_state_dict(store.state_dict())
    reports = {mode: [] for mode in variants}
    for _ in range(4):
        x, original, resumed = store.sample(32), plain.sample(32), restored.sample(32)
        for y in (original, resumed):
            if not torch.equal(x[6], y[6]) or x.sources != y.sources:
                raise AssertionError("Sampler or slot provenance drift")
        for name in ("context", "next_context"):
            if not torch.equal(getattr(x, name), getattr(resumed, name)):
                raise AssertionError("Restored context does not match")
        native_update = baseline.update(original)
        for mode, model in variants.items():
            r = model.update(x)
            if not r["closed_target_actions_zero"] or not all(q["gradient_norm"] > 0 for q in r["critics"]):
                raise AssertionError("Invalid target gate or missing Q update")
            if mode == "none" and (r != native_update or
                    state_digest(model.networks.state_dict()) != state_digest(baseline.networks.state_dict())):
                raise AssertionError("No-context control differs from native learner")
            reports[mode].append(r)
    out = {}
    for mode, model in variants.items():
        nets = model.networks
        tail = [float(q.fc1.weight[:, 124:].detach().norm()) for q in nets.critics]
        if mode != "none" and min(tail) <= 0.:
            raise AssertionError("No learned context contribution")
        # Change one input family at a time in a read-only probe.
        obs, action = torch.stack(x[0], 1), torch.stack(x[1], 1)
        with torch.no_grad():
            q = nets.values(obs, action, x.context)
            shifted = x.context.clone()
            shifted[:, :, 0] = torch.where(shifted[:, :, 8].bool(), .10, shifted[:, :, 0])
            width = x.context.clone()
            width[:, :, 3] = torch.where(width[:, :, 8].bool(), 0., width[:, :, 3])
            p = float((nets.values(obs, action, shifted)-q).abs().max())
            u = float((nets.values(obs, action, width)-q).abs().max())
        if (mode != "none") != (p > 0) or (mode == "full") != (u > 0):
            raise AssertionError("Ablation feature sensitivity failed")
        out[mode] = dict(identity=model.identity, updates=reports[mode], tail_norms=tail,
                         max_delta_q_nominal_beta=p, max_delta_q_zero_width=u, counts=model.counters())
    return out


def run(catalog, scene, seeds, parameters, modes, route, sharing, sigma):
    config = catalog.config
    initial = seeds["initialization"]
    baseline = SingleCriticLearner(config, initial)
    configure_actor_updates(baseline)
    variants = {mode: ConditionedLearner(config, initial, mode) for mode in modes}
    policy = TrainingPolicy(baseline, seeds["exploration"])
    plain = TrainingReplay(32, seeds["replay"], catalog)
    with reference(config, scene, policy, plain, parameters, "train") as (rt, _):
        trace, _, _ = collect(rt, False)
        limits = rt.world.core._a_xy_max.tolist()
    print(f"Native v5 prefix: {len(trace)} steps", flush=True)
    store = ContextTrainingReplay(32, seeds["replay"], catalog)
    model = variants.get("full", next(iter(variants.values())))
    actor = TrainingPolicy(model, seeds["exploration"])
    with mission(config, scene, actor, store, parameters=parameters, mode="train", explore=False,
                 sensor_seed=[121213, scene["scenario_seed"]], route=route, sharing=sharing, sigma=sigma) as (rt, _):
        traced, rows, decision = collect(rt, True)
    if trace != traced:
        raise AssertionError("Instrumentation changed the task or action")
    print(f"Identical transition digests. Decision step {decision['t'] if decision else None}", flush=True)
    frozen = actor.evaluation_snapshot()
    learning = updates(store, plain, baseline, variants)
    print("Four paired optimizer updates verified for each mode", flush=True)
    probe = branches(config, scene, frozen.networks, parameters, decision, trace)
    frozen.verify_frozen()
    return dict(training_prefixes=2, prefix_steps=len(trace), frames=rows, native=trace,
                horizontal_limits=limits, learning=learning, task_probe=probe)
