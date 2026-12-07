"""Paired, single-hull interventions on the unchanged v4 nominal evaluator."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from chapter3_bser.learning.checkpoint import digest
from experiments.ch4_work1_recoverability import records
from .frozen_replay import step_separation
from .nominal_missions import evaluate_one
from .replay_metrics import box_distances
from .search_arrival import installed_hooks


@contextmanager
def observe_branch(world, hull, mute_from, rows, maps):
    """Instrument one mission instance. The actor still runs for every boat at every step."""
    rt, core = world.rt, world.core
    gate_actions = rt._actions_for_step
    integrate = core._apply_agent_dynamics
    native_advance = rt.advance
    frame = {}

    def actions_for_step(actions):
        frame["raw_actor"] = actions.tolist()
        if mute_from is not None and frame["step"] >= mute_from:
            actions = actions.clone()
            actions[hull].zero_()
        return gate_actions(actions)

    def physics(actions):
        # Handoff and navigation refresh run inside env.step, before this call.
        delivered = bool(core.executor_target_assigned)
        receipt = core.executor_delivered_target_state
        intercept = core.predicted_intercept_position
        frame.update(delivered=delivered,
                     delivery_step=int(core.executor_received_target_step) if delivered else None,
                     intercept_m=None if intercept is None else np.asarray(intercept).tolist(),
                     physics_waypoint_m=core._nav_targets[hull].tolist(), physics_start_sha256=None)
        if frame["decision_sha256"] is not None:
            frame["physics_start_sha256"] = records.stamp([
                core._agent_pos, core._agent_vel, world.plant.lag, core.target_state, receipt,
                core._nav_targets, intercept, core.map_module.known_occupied_mask, core._capture_hold_counter])
        if hull == core.executor_idx and delivered:
            mapper = core.map_module
            key = records.stamp(mapper.known_occupied_mask)
            if key not in maps:
                maps[key] = [{name: np.asarray(value).tolist() for name, value in box.items()}
                             for box in mapper.known_obstacle_aabbs()]
            frame["known_cells_sha256"] = key
        return integrate(actions)

    def advance(model, *, explore):
        if explore:
            raise ValueError("intervention requires a frozen policy without exploration")
        frame.clear()
        frame["step"] = rt.step + 1
        before_fork = rt.step == 0 if hull == 2 else not core.executor_target_assigned
        frame["decision_sha256"] = world.identity() if before_fork else None
        before = world.decision()
        boat = before["hulls"][hull]
        frame.update(assignment=boat["assignment"], actor_waypoint_m=boat["tracking_waypoint"],
                     final_waypoint_m=boat["final_waypoint"], start_m=before["position_m"][hull],
                     actor_knows_delivery=bool(before["executor_received"]))
        executor_start = np.asarray(before["position_m"][core.executor_idx])
        target_start = core.target_state.copy()
        row = native_advance(model, explore=False)
        if "physics_start_sha256" not in frame or frame["step"] != rt.step:
            raise RuntimeError("no matching native physical step")
        gated = row["action_enabled"]
        raw = np.asarray(frame["raw_actor"], dtype=np.float32)
        expected = np.clip(raw, -1, 1) * gated[:, None]
        if mute_from is not None and rt.step >= mute_from:
            expected[hull] = 0
            if hull == core.executor_idx and not frame["delivered"]:
                raise ValueError("executor intervention preceded the physical handoff")
            if torch.count_nonzero(core._last_residual_acc[hull]).item():
                raise ValueError("muted hull applied a physical residual")
        if not np.array_equal(row["actions"], expected):
            raise ValueError("effective action differs from the frozen actor, single-hull mask or native gates")
        pos = core._agent_pos[hull].numpy().astype(float)
        frame.update(gates=gated.tolist(), applied=row["actions"].tolist(), end_m=pos.tolist(),
                     residual_mps2=core._last_residual_acc[hull].tolist(),
                     prior_mps2=core._last_prior_acc[hull].tolist(), command_mps2=world.plant.command[hull].tolist(),
                     thrust_mps2=world.plant.thrust_acc[hull].tolist(), contacts=list(core.last_collision_records),
                     step_reward=np.asarray(row["rewards"]).tolist())
        frame["nearest_obstacle_start_m"], frame["nearest_obstacle_end_m"] = box_distances(
            [frame["start_m"], pos], core.obstacles)
        if hull == 2:
            # Obstacle zero is the one actually hit in the unmodified scene 028.
            frame["obstacle0_start_m"], frame["obstacle0_end_m"] = box_distances(
                [frame["start_m"], pos], [core.obstacles[0]])
        if hull == core.executor_idx and frame["delivered"]:
            target = core.target_state
            relative_velocity = core._agent_vel[hull].numpy() - target.velocity
            low, high, _, _ = step_separation(core, target_start, executor_start, pos)
            frame.update(target_end_m=target.position.tolist(), target_start_m=target_start.position.tolist(),
                         relative_velocity_mps=relative_velocity.tolist(),
                         relative_speed_mps=float(np.linalg.norm(relative_velocity)),
                         distance_m=float(np.linalg.norm(pos - target.position)), step_min_m=low, step_max_m=high,
                         hold=int(core._capture_hold_counter))
        rows.append(frame.copy())
        return row

    with (installed_hooks(rt, advance=advance, _actions_for_step=actions_for_step),
          installed_hooks(core, _apply_agent_dynamics=physics)):
        yield


def trace(catalog, scene, policy, hull, mute_from=None):
    branch = records.Branch
    rows, maps = [], {}

    @contextmanager
    def observed(*args, **kwargs):
        with branch(*args, **kwargs) as world, observe_branch(world, hull, mute_from, rows, maps):
            yield world

    with patch.object(records, "Branch", observed):
        outcome = evaluate_one(catalog, "validation", scene, policy, replay_v4=True)
    if not rows or len(rows) != outcome["steps"]:
        raise ValueError("incomplete frozen trajectory")
    return dict(outcome=outcome, rows=rows, known_maps=maps)


def verify_pair(original, muted, hull, start):
    """Require equality up to the fork, including pre-physics delivery on the fork step."""
    ref, alt = original["rows"], muted["rows"]
    if not 1 <= start <= min(len(ref), len(alt)):
        raise ValueError("one branch terminated before the intervention")
    for i in range(start - 1):
        if ref[i] != alt[i]:
            raise ValueError(f"branches differ before intervention at step {i+1}")
    a, b = ref[start - 1], alt[start - 1]
    if not a["decision_sha256"] or not a["physics_start_sha256"]:
        raise ValueError("missing intervention boundary fingerprints")
    for key in ("step", "decision_sha256", "physics_start_sha256", "delivery_step", "raw_actor", "gates"):
        if a[key] != b[key]:
            raise ValueError(f"intervention boundary differs in {key}")
    if hull == 3 and (a["delivery_step"] != start or not a["delivered"] or not b["delivered"]):
        raise ValueError("not the actual delivery step")
    effective = [r["step"] for r in alt[start-1:] if r["gates"][hull] and any(r["raw_actor"][hull])]
    return dict(start_step=start, identical_prior_steps=start-1, decision_sha256=a["decision_sha256"],
                physics_start_sha256=a["physics_start_sha256"], first_nonzero_removed=next(iter(effective), None),
                nonzero_removed_steps=len(effective))


def run_pair(catalog, scene, policy, hull, expected):
    original = trace(catalog, scene, policy, hull)
    if digest(original["outcome"]) != digest(expected):
        raise ValueError(f"scene {scene:03d} full native control receipt differs from the training validation")
    start = 1 if hull == 2 else next((r["step"] for r in original["rows"] if r["delivered"]), None)
    if start is None:
        raise ValueError(f"scene {scene:03d} never delivered the target to the executor")
    muted = trace(catalog, scene, policy, hull, start)
    check = verify_pair(original, muted, hull, start)
    return dict(scene=scene, hull=hull, receipt_sha256=digest(expected), comparison=check,
                original=original, muted=muted)
