"""Collect paired, zero-residual v5 D2 motion logs from the development catalog."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.finder_tracking import tracking_feedback
from ch4_nominal_baseline_v2.nominal_missions import episode_parameters, parameter_record
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, study_plan, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter3_bser.learning.evaluate import preserved_rng
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json, task_config
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from experiments.ch4_work1_recoverability import records
from experiments.ch4_work1_recoverability.plant_adapter import WaterParameters
from experiments.ch4_work1_recoverability.run import check_contract


GROUP = "mismatch_development"
PROTOCOL = ROOT / "experiments/ch4_work1_recoverability/protocol.json"
DEFAULT_RUN = OUTPUT_ROOT / "identification_d2_v5"
ARMS = ("C0_nominal", "C1_flow", "C2_drag", "C3_thrust", "C4_vehicle", "C5_combined")
FLAGS = ("inactive", "finished", "contact", "boundary", "speed_limit")


def design(plant, bounds, seed, index):
    """Share the v5 disturbance draw across all interventions in one scene."""
    base = episode_parameters(plant)
    draw = episode_parameters(plant, random_key=[47302, seed])
    flows = bounds["beta_m_per_s"]
    beta = (min(flows), max(flows))[index % 2]
    if not min(flows) < base.beta < max(flows) or base.law != draw.law:
        raise ValueError("Expected two non-nominal amplitudes and a common drag law.")
    vehicle = replace(base, drag=draw.drag, thrust=draw.thrust)
    return dict(zip(ARMS, (base, replace(base, beta=beta), replace(base, drag=draw.drag),
                           replace(base, thrust=draw.thrust), vehicle, replace(vehicle, beta=beta))))


def registration(catalog, protocol, smoke):
    plan = study_plan()
    if plan["schema"] != "ch4.repaired_nominal_training.v5":
        raise ValueError("This experiment requires the v5 task and feedback.")
    count = len(catalog.registry["groups"][GROUP])
    if count != 24 or count != catalog.config["scene_groups"][GROUP]["count"]:
        raise ValueError("Expected all 24 registered development scenes.")
    assignments = []
    for i in range(1 if smoke else count):
        scene = catalog.scene(GROUP, i)
        source = catalog.origin(scene, i, allowed_groups=(GROUP,)).as_dict()
        arms = design(catalog.config["plant"], protocol["future_physical_design"], scene["scenario_seed"], i)
        assignments.append(dict(source=source, parameters={k: parameter_record(v) for k, v in arms.items()}))
    return dict(schema="ch4.motion_collection.v1", mode="smoke" if smoke else "development",
                horizon=32 if smoke else protocol["task"]["max_steps"], group=GROUP,
                policy="v5 D2", training_updates=0, v5_identity=digest(plan), base=plan["base"],
                collector_sha256=file_sha(Path(__file__)), protocol_sha256=file_sha(PROTOCOL),
                physical_design=protocol["future_physical_design"], dt=protocol["control"]["dt"],
                rho=catalog.config["plant"]["lag_memory_coefficient"], roles=protocol["control"]["role_order"],
                arms=list(ARMS), assignments=assignments)


def exclusions(core, was_inactive):
    pos = core._agent_pos
    boundary = torch.minimum(pos - core._lower_bound, core.space_size - pos).amin(dim=1) <= 1e-5
    limited = torch.linalg.vector_norm(core._agent_vel[:, :2], dim=1) >= core._v_xy_max - 1e-5
    return dict(inactive=was_inactive, finished=core.agent_finished.tolist(),
                contact=core._collision_flags.tolist(), boundary=boundary.tolist(), speed_limit=limited.tolist())


def validate_dynamics(rows, params, base_drag, dt, rho):
    """Check free horizontal transitions independently of the estimator."""
    command = np.zeros((4, 2))
    drag = np.asarray(base_drag) * params.drag
    worst = 0.
    for t, row in enumerate(rows):
        if row["t"] != t or (t and rows[t-1]["velocity_after_mps"] != row["velocity_before_mps"]):
            raise ValueError("Discontinuous trajectory or time index.")
        expected = ~np.any([row["flags"][key] for key in FLAGS], axis=0)
        if expected.tolist() != row["free_xy"]:
            raise ValueError("Free-motion flags disagree.")
        # The actuator memory advances even when the transition is excluded.
        command = rho * command + (1 - rho) * np.asarray(row["command_mps2"])[:, :2]
        v = np.asarray(row["velocity_before_mps"])[:, :2]
        p = np.asarray(row["position_m"])
        flow = params.beta * np.stack([np.sin(.25 * p[:, 1]), np.cos(.22 * p[:, 0])], axis=1)
        pushed = v + dt * np.asarray(params.thrust)[:, None] * command
        predicted = pushed - dt * drag[:, None] * (pushed - flow)
        error = np.linalg.norm(predicted - np.asarray(row["velocity_after_mps"])[:, :2], axis=1)
        worst = max(worst, float(error[expected].max(initial=0.)))
    if not np.isfinite(worst) or worst > 2e-6:
        raise ValueError(f"Free-motion cross-check failed, maximum error {worst} m/s.")
    return worst


@preserved_rng()
@torch.no_grad()
def collect_episode(config, scene, index, params, protocol, horizon):
    with (records.Branch(config, scene, index, protocol["task"]["approach_rule"]) as world,
          tracking_feedback(world.rt)):
        rt, core = world.rt, world.core
        check_contract(rt, protocol)
        world.plant.set_parameters(params)
        base_drag = [float(s["drag_xy"]) for s in core.agent_specs]
        initial = records.stamp([world.fingerprint, world.seed, core._agent_pos, core._agent_vel,
                                 core.target_state.position, core.target_state.velocity, np.asarray(rt.observations)])
        rows = []
        for _ in range(horizon):
            before = world.decision()
            inactive = core.agent_finished.tolist()
            holding = bool(core._capture_hold_counter)
            event = world.advance(before)
            flags = exclusions(core, inactive)
            free = ~np.any(list(flags.values()), axis=0)
            if np.any(event["residual"]):
                raise ValueError("Unexpected learned residual in D2.")
            assignments = [boat["assignment"] for boat in before["hulls"]]
            if not before["found"]:
                stage = "search"
            elif not before["executor_received"]:
                stage = "handoff"
            else:
                stage = "capture" if holding else "approach"
            rows.append(dict(t=before["t"], phase=stage, assignments=assignments,
                             position_m=before["position_m"], velocity_before_mps=before["velocity_mps"],
                             command_mps2=event["command_mps2"], position_after_m=event["position_after_m"],
                             velocity_after_mps=event["velocity_after_mps"], flags=flags, free_xy=free.tolist()))
            if rt.terminal:
                break
        if not rt.terminal and horizon == core.max_steps:
            raise ValueError("Expected the native terminal event.")
        outcome = rt.env.get_episode_result()
        max_error = validate_dynamics(rows, params, base_drag, core.dt,
                                      protocol["nominal_references"]["relative_water"]["propulsion_lag"])
        return dict(start_sha256=initial, base_drag=base_drag, records=rows, steps=len(rows),
                    termination=outcome["termination_reason"] if rt.terminal else "prefix",
                    found_step=int(core.found_step) if core.task_found else None,
                    delivery_step=core.executor_received_target_step, max_error_mps=max_error)


def save_scene(path, key, data):
    """One compressed, atomic receipt per paired scene. Parent holds the study lock."""
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump(dict(key=key, sha256=digest(data), data=data), stream, allow_nan=False, separators=(",", ":"))
        if path.exists():
            raise FileExistsError(path)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_scene(path, key, assignment):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        receipt = json.load(stream)
    data = receipt["data"]
    runs = data["runs"]
    if (receipt["key"] != key or receipt["sha256"] != digest(data)
            or data["assignment"] != assignment or set(runs) != set(ARMS)
            or len({r["start_sha256"] for r in runs.values()}) != 1):
        raise ValueError(f"Invalid or mismatched paired trajectory: {path}")
    return data


def collect_scene(job):
    torch.set_num_threads(1)
    path, key, assignment, config, scene, index, protocol, horizon = job
    if not path.exists():
        runs = {}
        for arm, values in assignment["parameters"].items():
            runs[arm] = collect_episode(config, scene, index, WaterParameters(**values), protocol, horizon)
        if len({r["start_sha256"] for r in runs.values()}) != 1:
            raise ValueError("Paired initial conditions differ.")
        save_scene(path, key, dict(assignment=assignment, runs=runs))
    data = read_scene(path, key, assignment)
    summary = {}
    for arm, run in data["runs"].items():
        rows = run["records"]
        if run["steps"] != len(rows) or not 1 <= len(rows) <= horizon:
            raise ValueError("Invalid trajectory length.")
        counts = {f: int(np.sum([r["flags"][f] for r in rows])) for f in FLAGS}
        summary[arm] = dict(steps=len(rows), termination=run["termination"], flags=counts,
                            valid=int(np.sum([r["free_xy"] for r in rows])), max_error_mps=run["max_error_mps"])
    return dict(index=index, sha256=file_sha(path), runs=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="One scene × six 32-step prefixes")
    parser.add_argument("--execute", action="store_true", help="Otherwise verify and preview only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    catalog, protocol = SceneCatalog(), read_json(PROTOCOL)
    plan = registration(catalog, protocol, args.smoke)
    key = digest(plan)
    default = DEFAULT_RUN.with_name(DEFAULT_RUN.name + "_smoke") if args.smoke else DEFAULT_RUN
    folder = (args.output or default).expanduser().resolve()
    if folder == OUTPUT_ROOT.resolve() or not folder.is_relative_to(OUTPUT_ROOT.resolve()):
        parser.error("Choose a dedicated directory below work/ch4.")
    if not 1 <= args.workers <= 24:
        parser.error("--workers must be between 1 and 24.")
    count = len(plan["assignments"])
    print(f"Verified v5 D2: {count} scenes × 6 conditions, horizon {plan['horizon']}, {folder}", flush=True)
    if not args.execute:
        return
    config = task_config(catalog.config)
    with writer_lock(folder):
        marker = folder / "registration.json"
        if not marker.exists() and any(p.name != "study.lock" for p in folder.iterdir()):
            raise ValueError("Choose a fresh collection directory.")
        publish(marker, plan)
        jobs = [(folder / f"scene_{i:03d}.json.gz", key, assignment, config, catalog.scene(GROUP, i),
                 i, protocol, plan["horizon"]) for i, assignment in enumerate(plan["assignments"])]
        with ProcessPoolExecutor(max_workers=min(args.workers, count)) as pool:
            result = []
            for entry in pool.map(collect_scene, jobs):
                result.append(entry)
                print(f"Verified {len(result)}/{count} paired scenes", flush=True)
        publish(folder / "collection.json", dict(registration=key, scenes=result))


if __name__ == "__main__":
    main()
