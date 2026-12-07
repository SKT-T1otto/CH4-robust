"""Replay the sealed v4 nominal validation cases using the original frozen weights."""
import argparse
from contextlib import contextmanager
import csv
import gzip
import json
from pathlib import Path
import tarfile
from tempfile import mkdtemp
from unittest.mock import patch

import numpy as np
import torch

from chapter3_bser.learning.checkpoint import digest
from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json
from core.env.target_motion import swept_relative_min_distance
from experiments.ch4_work1_recoverability import records
from .capture import _reflection_vertices
from .nominal_missions import evaluate_one
from .replay_metrics import (box_distances, collision_approaches, plot_timeouts, reachable_distance,
                             same_input_actions, separation_events, timeout_summary, write_report)
from .retrain import SceneCatalog, V4_SCHEMA, boundary_identity, load_frozen_policy, read_points, study_plan
from .search_arrival import installed_hooks


CHECKPOINTS = ((4751, 80), (4751, 200), (3733, 200))
COLLISION_SCENE = 28


def v4_replay_registration():
    """Identify both the running compatibility code and the archived v4 release.

    Unchanged sources are checked normally against the original study. The
    two revised entry points must match the tested compatibility implementation
    before loading the old checkpoint. Each full original scene receipt is
    independently reproduced before its counterfactual is used.
    """
    plan = study_plan("nominal")
    compatible = {"retrain.py": "fe99187bca0803dde66371f07474a66679f0bb27e8f9d4903e739a5e5404b16e",
                  "nominal_missions.py": "d4f7d55c6fe16cc6523cc7a7f481b105abd60d80e8ceacd5adbea80c0c73bf84"}
    if any(plan["sources"][name] != sha for name, sha in compatible.items()):
        raise ValueError("v4 replay adapter source differs; the original v4 release is f3f60ac.")
    plan["schema"] = V4_SCHEMA
    del plan["finder_tracking"], plan["sources"]["finder_tracking.py"]
    plan["sources"].update({
        "retrain.py": "5a92294b4edcf389385e40c7a70ea329e1df9761eac5e2f508b5f671b1cb5d6f",
        "nominal_missions.py": "7f57a11a926cdbb95b111e8d23fd64fc06dc73244f57649ddbaf1dc89959201c",
    })
    return plan


def read_cohort(folder, study_hash, weight_hash, catalog):
    registration = dict(study_sha256=study_hash, group="validation", episodes=32, weights=weight_hash)
    summary = read_json(folder / "summary.json")
    if summary["key"] != registration or read_json(folder / "registration.json") != registration:
        raise ValueError(f"Validation registration mismatch: {folder}")
    rows = []
    for i in range(32):
        receipt = read_json(folder / f"scene_{i:03d}.json")
        row = receipt["row"]
        origin = catalog.origin(catalog.scene("validation", i), i, allowed_groups=("validation",)).as_dict()
        if receipt["key"] != digest(registration) or receipt["sha256"] != digest(row) or row["source"] != origin:
            raise ValueError(f"Invalid validation receipt: {folder}, scene {i:03d}")
        rows.append(row)
    if summary["rows_sha256"] != digest(rows):
        raise ValueError(f"Validation cohort digest mismatch: {folder}")
    return rows


def step_separation(core, before, boat_start, boat_end):
    """Contact and exit on each straight relative-motion segment, including hidden reflections."""
    after = core.target_state
    turns = []
    if after.reflection_count != before.reflection_count:
        turns = list(_reflection_vertices(before, after, core.dt, core.space_size.numpy(),
                                         core.ground_truth_obstacles, core.target_obstacle_clearance))
    radius = core.target_capture_radius
    last_boat, last_target = boat_start, before.position
    minimum = maximum = float(np.linalg.norm(last_boat - last_target))
    entries = exits = 0
    for fraction, target in [*turns, (1., after.position)]:
        boat = boat_end if fraction == 1. else boat_start + fraction * (boat_end - boat_start)
        closest, _ = swept_relative_min_distance(last_boat, boat, last_target, target)
        end_distance = float(np.linalg.norm(boat - target))
        if closest <= radius:
            entries += int(np.linalg.norm(last_boat - last_target) > radius)
            exits += int(end_distance > radius)
        minimum = min(minimum, closest)
        maximum = max(maximum, end_distance)
        last_boat, last_target = boat, target
    return float(minimum), float(maximum), entries, exits


def trace_mission(catalog, index, policy, *, collision):
    """Attach a read-only observer to this one Branch instance inside the stock validator."""
    trace = []
    native_branch = records.Branch

    @contextmanager
    def observed_branch(*args, **kwargs):
        with native_branch(*args, **kwargs) as world:
            rt, core = world.rt, world.core
            native_advance = rt.advance
            executor = core.executor_idx
            delivery_position = None

            def advance(model, *, explore):
                nonlocal delivery_position
                before = core._agent_pos.numpy().astype(float)
                target_before = core.target_state
                transition = native_advance(model, explore=explore)
                after = core._agent_pos.numpy().astype(float)
                if collision:
                    trace.append(dict(step=rt.step, start_m=before.tolist(), end_m=after.tolist(),
                                      actor=transition["proposed_actions"].tolist(), gate=transition["action_enabled"].tolist(),
                                      applied=transition["actions"].tolist(), observations=np.asarray(transition["observations"]).tolist(),
                                      residual_mps2=core._last_residual_acc.tolist(), prior_mps2=core._last_prior_acc.tolist(),
                                      command_mps2=world.plant.command.tolist(), thrust_mps2=world.plant.thrust_acc.tolist(),
                                      clearance_before_m=box_distances(before, core.obstacles),
                                      clearance_after_m=box_distances(after, core.obstacles),
                                      collision_records=list(core.last_collision_records)))
                elif core.executor_target_assigned:
                    # Delivery occurs BEFORE dynamics on the entering step; found_step may be earlier.
                    delivery = int(core.executor_received_target_step)
                    if delivery_position is None:
                        if rt.step != delivery:
                            raise ValueError("missed the actual delivery boundary")
                        delivery_position = before[executor].copy()
                    lo, hi, entries, exits = step_separation(core, target_before, before[executor], after[executor])
                    hold = int(core._capture_hold_counter)
                    previous = trace[-1]["hold"] if trace else 0
                    if hold != (previous + 1 if hi <= core.target_capture_radius else 0):
                        raise ValueError(f"continuous geometry disagrees with native hold at step {rt.step}")
                    close_bound = reachable_distance(delivery_position, core.target_state.position,
                                                     (rt.step - delivery + 1) * core.dt,
                                                     float(core._v_xy_max[executor]), float(core._v_z_max[executor]))
                    trace.append(dict(scene=index, step=rt.step, found_step=int(core.found_step), delivery_step=delivery,
                                      start_distance_m=float(np.linalg.norm(before[executor] - target_before.position)),
                                      end_distance_m=float(np.linalg.norm(after[executor] - core.target_state.position)),
                                      step_min_m=lo, step_max_m=hi, hold=hold, entries=entries, exits=exits,
                                      reachable_distance_lower_bound_m=close_bound,
                                      radius_m=float(core.target_capture_radius), required_hold=int(core.target_capture_hold_steps)))
                return transition

            with installed_hooks(rt, advance=advance):
                yield world

    with patch.object(records, "Branch", observed_branch):
        outcome = evaluate_one(catalog, "validation", index, policy, replay_v4=True)
    return outcome, trace


def checked_trace(catalog, index, policy, expected, *, collision):
    observed, trace = trace_mission(catalog, index, policy, collision=collision)
    if digest(observed) != digest(expected):
        differences = [k for k in expected if observed.get(k) != expected[k]]
        raise ValueError(f"Scene {index:03d} did not reproduce its original receipt. Differing fields: {differences}; "
                         f"observed {observed['termination']} at {observed['steps']}, "
                         f"expected {expected['termination']} at {expected['steps']}")
    if not trace:
        raise ValueError(f"Empty trace for {index:03d}")
    print(f"  scene {index:03d}: {observed['termination']} at step {observed['steps']} (receipt matched)", flush=True)
    return trace


def run(study, *, execute):
    torch.set_num_threads(1)
    plan = read_json(study / "study.json")
    if plan != v4_replay_registration():
        raise ValueError("Use the v4 nominal training source and the original Linux AUV environment.")
    catalog = SceneCatalog()
    study_hash = digest(plan)
    points = read_points(study, study_hash, 200)
    d2_rows = read_cohort(study / "validation_d2", study_hash, "D2", catalog)
    cohorts = {}
    for key in CHECKPOINTS:
        seed, episode = key
        point = points[key]
        boundary = (study / point["checkpoint"]).resolve()
        if not boundary.is_relative_to(study) or not all((boundary / n).is_file() for n in ("committed.json", "state.pt")):
            raise ValueError(f"Missing original checkpoint for {seed}/{episode} at {boundary}")
        if file_sha(boundary / "committed.json") != point["marker_sha256"]:
            raise ValueError(f"Changed committed marker for {seed}/{episode}")
        cohorts[key] = read_cohort(study / f"seed_{seed}/validation/ep_{episode:04d}",
                                   study_hash, point["weights_sha256"], catalog)
    timeouts = [i for i, row in enumerate(cohorts[3733, 200]) if row["handoff"] and row["termination"] == "timeout"]
    if len(timeouts) != 5:
        raise ValueError(f"Expected the five post-handoff timeouts of this run, found {timeouts}.")
    print(f"Scene 028: D2 and 4751 ep 80/200. Seed 3733 ep 200 timeout scenes: {timeouts}.", flush=True)
    if not execute:
        return

    from . import replay_metrics
    policies = {}
    for seed, episode in CHECKPOINTS:
        print(f"Verifying checkpoint and loading frozen networks: seed {seed}, episode {episode}", flush=True)
        identity = boundary_identity(plan, seed)
        policies[seed, episode] = load_frozen_policy(study, points[seed, episode], seed, catalog, identity)
    print("Collision replay: D2", flush=True)
    collision_traces = {"D2": checked_trace(catalog, COLLISION_SCENE, ZeroResidualPolicy(),
                                            d2_rows[COLLISION_SCENE], collision=True)}
    for e in (80, 200):
        print(f"Collision replay: seed 4751, episode {e}", flush=True)
        collision_traces[f"ep{e}"] = checked_trace(catalog, COLLISION_SCENE, policies[4751, e],
                                                    cohorts[4751, e][COLLISION_SCENE], collision=True)
    comparisons = {f"{a}_vs_{b}": separation_events(collision_traces[a], collision_traces[b])
                   for a, b in (("D2", "ep80"), ("D2", "ep200"), ("ep80", "ep200"))}
    fixed_inputs = {f"observations_ep{e}": same_input_actions(collision_traces[f"ep{e}"],
                                                               policies[4751, e], policies[4751, other])
                    for e, other in ((80, 200), (200, 80))}
    print("Handoff replays: seed 3733, episode 200", flush=True)
    time_traces = {i: checked_trace(catalog, i, policies[3733, 200], cohorts[3733, 200][i], collision=False)
                   for i in timeouts}
    radius = time_traces[timeouts[0]][0]["radius_m"]
    required = time_traces[timeouts[0]][0]["required_hold"]
    timeout_results = {i: timeout_summary(rows, required, radius) for i, rows in time_traces.items()}
    weights = {f"{s}_ep{e}": policy.verify_frozen() for (s, e), policy in policies.items()}
    endings = {name: dict(step=rows[-1]["step"], contacts=rows[-1]["collision_records"])
               for name, rows in collision_traces.items()}
    boxes = catalog.scene("validation", COLLISION_SCENE)["obstacles"]
    approaches = {name: collision_approaches(collision_traces["D2"], collision_traces[name], boxes)
                  for name in ("ep80", "ep200")}
    summary = dict(study=study.name, study_sha256=study_hash, weights_sha256=weights,
                   diagnostic_source_sha256={p.name: file_sha(p) for p in [Path(__file__), Path(replay_metrics.__file__)]},
                   matched_receipts=8, validation_scene=COLLISION_SCENE, collision_endings=endings,
                   first_differences=comparisons, approaches_to_hit_box=approaches, same_observation_actions=fixed_inputs,
                   timeout_diagnoses=timeout_results, radius_m=radius, required_hold=required)
    output_root = ROOT / "work/ch4/frozen_replays"
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"{study.name}_", dir=output_root))
    with gzip.open(output / "collision_028.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(collision_traces, stream, allow_nan=False, separators=(",", ":"))
    with (output / "handoff_timeouts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(time_traces[timeouts[0]][0]))
        writer.writeheader()
        for rows in time_traces.values():
            writer.writerows(rows)
    plot_timeouts(time_traces, output / "handoff_timeouts.png", radius, required)
    write_report(summary, output / "REPORT.md")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    packed = output.with_name(output.name + ".tar.gz")
    with tarfile.open(packed, "x:gz") as archive:
        for path in sorted(output.iterdir()):
            archive.add(path, arcname=path.name)
    print(f"Results: {output}\nFile to transfer: {packed}", flush=True)
    return packed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path, help="original nominal_v4_rcZ3zO study with checkpoints")
    parser.add_argument("--execute", action="store_true", help="run all eight frozen episodes; default checks inputs")
    args = parser.parse_args()
    run(args.study.expanduser().resolve(), execute=args.execute)
