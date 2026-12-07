"""Fresh nominal MADDPG training and read-only evaluation with the same public navigation repair."""
from contextlib import contextmanager
import random
from time import perf_counter

import numpy as np
import torch

from chapter3_bser.learning.evaluate import preserved_rng
from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.config import ROOT, task_config, read_json
from chapter4_interval_robust.nominal_maddpg.development_metrics import EpisodeMetrics
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from chapter4_interval_robust.nominal_maddpg.runtime import NominalRuntime
from chapter4_interval_robust.nominal_maddpg.trainer import rounds_due
from experiments.ch4_work1_recoverability import records
from experiments.ch4_work1_recoverability.plant_adapter import WaterParameters
from experiments.ch4_work1_recoverability.run import check_contract, completion_cost
from .mission_feedback import mission_feedback
from .finder_tracking import tracking_feedback


@contextmanager
def _v4_feedback(runtime):
    with mission_feedback(runtime) as arrivals:
        yield arrivals, None


def episode_parameters(plant, *, random_key=None):
    if random_key is None:
        return WaterParameters(beta=plant["beta_m_per_s"], drag=plant["drag_multipliers"],
                               thrust=plant["horizontal_thrust_multipliers"], law=plant["law"])
    bounds = read_json(ROOT/"experiments/ch4_work1_recoverability/protocol.json")["future_physical_design"]
    rng = np.random.default_rng(np.random.SeedSequence(random_key))
    return WaterParameters(beta=float(rng.choice(bounds["beta_m_per_s"])),
                           drag=rng.uniform(*bounds["per_vehicle_drag_range"], size=4),
                           thrust=rng.uniform(*bounds["per_vehicle_horizontal_thrust_range"], size=4),
                           law=bounds["primary_law"])


def parameter_record(parameters):
    return dict(beta=parameters.beta, drag=list(parameters.drag), thrust=list(parameters.thrust), law=parameters.law)


def train_episode(session):
    if session.phase != "boundary":
        raise RuntimeError("Resume interrupted training from the last saved boundary.")
    session.phase = "active"
    scene = session.order.next_scene()
    episode = session.completed_episodes
    random_key = ([47301, session.run_seed, episode] if session.profile == "randomized" else None)
    parameters = episode_parameters(session.config["plant"], random_key=random_key)
    start = perf_counter()
    with (NominalRuntime(session.config, scene, session.policy, session.replay, episode_id=episode,
                         mode="train", explore=True) as runtime,
          tracking_feedback(runtime.rt) as (arrivals, track)):
        runtime.world.plant.set_parameters(parameters)
        metrics = EpisodeMetrics(perf_counter() - start)
        while not runtime.terminal:
            start = perf_counter()
            row = runtime.advance()
            post = metrics.observe(runtime, row, perf_counter() - start)
            session.replay.slot_sources[runtime.last_record["replay_index"]]["executor_post_handoff"] = post
            session.team_steps += 1
            for _ in range(rounds_due(session.team_steps, session.config["learning"])):
                start = perf_counter()
                sample = session.replay.sample(session.config["learning"]["batch_size"])
                update = session.learner.update(sample)
                metrics.update(sample, update, perf_counter() - start)
        result = runtime.finalize()
        result.update(completed=True, terminated=True, truncated=False, eligible_for_task_statistics=True,
                      episode_id=episode, scenario_id=scene["scenario_id"], diagnostics=metrics.report(),
                      search_arrivals=arrivals, finder_tracking=track.summary(), water_parameters=parameter_record(parameters))
    session.completed_episodes += 1
    session.episodes.append(result)
    session.phase = "boundary"
    return result


@preserved_rng()
@torch.no_grad()
def evaluate_one(catalog, group, index, policy, *, replay_v4=False):
    """A frozen mission with explicit group provenance, no training replay and native termination."""
    if group not in ("validation", "nominal_admission", "mismatch_development") or not isinstance(policy, (FrozenEvaluationPolicy, ZeroResidualPolicy)):
        raise ValueError("Expected a registered evaluation scene and a frozen policy.")
    scene = catalog.scene(group, index)
    origin = catalog.origin(scene, index, allowed_groups=(group,))
    protocol = read_json(ROOT/"experiments/ch4_work1_recoverability/protocol.json")
    # Development perturbations are paired across policies, training methods and seeds.
    key = [47302, scene["scenario_seed"]] if group == "mismatch_development" else None
    parameters = episode_parameters(catalog.config["plant"], random_key=key)
    counts = records.phase_counts()
    feedback = _v4_feedback if replay_v4 else tracking_feedback
    with (records.Branch(task_config(catalog.config), scene, index, protocol["task"]["approach_rule"]) as world,
          feedback(world.rt) as (arrivals, track)):
        world.plant.set_parameters(parameters)
        runtime = world.rt
        check_contract(runtime, protocol)
        for _ in range(catalog.config["task"]["max_steps"]):
            before = world.decision()
            for phase, hull in records.count_before(before, counts).items():
                counts[phase]["window"] = (runtime.step, hull)
            world.events = []
            with preserved_rng():
                random.setstate(world.rng[0])
                np.random.set_state(world.rng[1])
                torch.set_rng_state(world.rng[2])
                runtime.advance(policy, explore=False)
            world.rng = records.step_stream(world.seed, runtime.step)
            if runtime.terminal:
                break
        if not runtime.terminal:
            raise RuntimeError("Missing native terminal outcome.")
        outcome = runtime.env.get_episode_result()
        task = runtime.env.get_task_state()
        tracking_record = {} if track is None else dict(finder_tracking=track.summary())
        return dict(**tracking_record, source=origin.as_dict(), water_parameters=parameter_record(parameters),
                    success=bool(outcome["success"]), termination=outcome["termination_reason"],
                    steps=runtime.step, cost=completion_cost(outcome, runtime.step, catalog.config["task"]),
                    team_return=runtime.env.reward_accounting.team_undiscounted_return, search_arrivals=arrivals,
                    handoff=bool(task.executor_knows_target and task.handoff_step is not None),
                    search_window=counts[records.SEARCH]["window"] is not None,
                    executor_window=counts[records.EXECUTOR]["window"] is not None)
