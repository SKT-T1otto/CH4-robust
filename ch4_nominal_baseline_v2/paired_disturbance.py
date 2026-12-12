"""Frozen v5 MADDPG evaluation on a paired vehicle-parameter by current-amplitude design."""
import argparse
from dataclasses import replace
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from chapter3_bser.learning.checkpoint import digest
from chapter3_bser.learning.evaluate import preserved_rng
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json, task_config
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from experiments.ch4_work1_recoverability import records
from experiments.ch4_work1_recoverability.plant_adapter import WaterParameters
from experiments.ch4_work1_recoverability.run import check_contract, completion_cost
from .amplitude import publish
from .finder_tracking import tracking_feedback
from .nominal_missions import episode_parameters, parameter_record
from .nominal_selection import SEEDS
from .paired_outcomes import CONDITIONS, case_csv, markdown, summary, terminal_label
from .paired_weights import export_bundle, load_weights
from .retrain import OUTPUT_ROOT, writer_lock


GROUP = "mismatch_development"
PROTOCOL = ROOT / "experiments/ch4_work1_recoverability/protocol.json"


def conditions(plant, scene_seed, index, bounds):
    nominal = episode_parameters(plant)
    # Use the stock stress draw for the vehicle multipliers. Deliberately exclude
    # nominal flow from the flow treatment and balance lower/higher amplitudes.
    sampled = episode_parameters(plant, random_key=[47302, scene_seed])
    low, high = min(bounds["beta_m_per_s"]), max(bounds["beta_m_per_s"])
    if not low < nominal.beta < high or nominal.law != sampled.law:
        raise ValueError("Expected lower and higher amplitudes and one common drag law.")
    beta = (low, high)[index % 2]
    vehicle = replace(nominal, drag=sampled.drag, thrust=sampled.thrust)
    return dict(nominal=nominal, vehicle_only=vehicle, current_only=replace(nominal, beta=beta),
                combined=replace(vehicle, beta=beta))


def make_design(catalog, protocol):
    count = len(catalog.registry["groups"][GROUP])
    if count != catalog.config["scene_groups"][GROUP]["count"]:
        raise ValueError("Incomplete development scene registry.")
    design = []
    for i in range(count):
        scene = catalog.scene(GROUP, i)
        arms = conditions(catalog.config["plant"], scene["scenario_seed"], i, protocol["future_physical_design"])
        design.append(dict(source=catalog.origin(scene, i, allowed_groups=(GROUP,)).as_dict(),
                           parameters={k: parameter_record(p) for k, p in arms.items()}))
    return design


@preserved_rng()
@torch.no_grad()
def replay(config, scene, index, policy, parameters, protocol):
    with (records.Branch(config, scene, index, protocol["task"]["approach_rule"]) as world,
          tracking_feedback(world.rt)):
        rt, core = world.rt, world.core
        check_contract(rt, protocol)
        world.plant.set_parameters(parameters)
        target = core.target_state
        start = records.stamp([world.fingerprint, world.seed, core._agent_pos, core._agent_vel,
                               target.position, target.velocity, np.asarray(rt.observations)])
        for _ in range(protocol["task"]["max_steps"]):
            world.events = []
            py_rng, np_rng, torch_rng = records.step_stream(world.seed, rt.step)
            with preserved_rng():
                random.setstate(py_rng)
                np.random.set_state(np_rng)
                torch.set_rng_state(torch_rng)
                rt.advance(policy, explore=False)
            if rt.terminal:
                break
        outcome = rt.env.get_episode_result()
        cost = completion_cost(outcome, rt.step, protocol["task"])
        reason = outcome["termination_reason"]
        delivery = core.executor_received_target_step
        if (delivery is not None) != bool(core.executor_target_assigned):
            raise ValueError("First delivery timestamp and native execution flag disagree.")
        return dict(outcome=terminal_label(reason, rt.step, delivery), reason=reason, steps=rt.step,
                    found_step=int(core.found_step) if core.task_found else None, delivery_step=delivery,
                    collision_boats=outcome["first_collision_agent_ids"], start_sha256=start, cost=cost,
                    team_return=float(rt.env.reward_accounting.team_undiscounted_return))


def validate_pair(pair, source, params, seed, point):
    if (pair["source"] != source or pair["seed"] != seed or pair["episode"] != point["episode"] or
            pair["weights_sha256"] != point["weights_sha256"] or pair["parameters"] != params or
            set(pair["runs"]) != set(CONDITIONS)):
        raise ValueError("A saved scene does not match the registered four-way comparison.")
    if len({run["start_sha256"] for run in pair["runs"].values()}) != 1:
        raise ValueError("The four branches started from different reset states.")
    for run in pair["runs"].values():
        if (run["outcome"] != terminal_label(run["reason"], run["steps"], run["delivery_step"]) or
                (run["reason"] == "obstacle_collision") != bool(run["collision_boats"])):
            raise ValueError("Inconsistent native terminal evidence.")


def write_text(path, value):
    if path.exists():
        if path.read_bytes() != value.encode("utf-8"):
            raise ValueError(f"Existing export differs: {path}")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(value.encode("utf-8"))
        temp.replace(path)  # The enclosing study lock serializes writers.
    finally:
        temp.unlink(missing_ok=True)


def run(catalog, plan, environment, points, policies, output):
    protocol = read_json(PROTOCOL)
    design = make_design(catalog, protocol)
    n = len(design)
    registration = dict(schema="ch4.v5.paired_disturbance.v1", training_study_sha256=digest(plan),
                        catalog_sha256=catalog.sha256, physical_protocol_sha256=file_sha(PROTOCOL),
                        evaluation_sources={name: file_sha(Path(__file__).with_name(name)) for name in
                                            ("paired_disturbance.py", "paired_outcomes.py", "paired_weights.py")},
                        training_environment=plan["base"]["environment"], evaluation_environment=environment,
                        group=GROUP, scenes=n, conditions=list(CONDITIONS), design_sha256=digest(design),
                        water_rule="even index lower amplitude, odd index upper amplitude; shared in both flow arms",
                        vehicle_draw_key="[47302, scenario_seed]", checkpoints={str(s): p for s, p in points.items()})
    config = task_config(catalog.config)
    with writer_lock(output):
        marker = output / "registration.json"
        if not marker.exists() and any(p.name != "study.lock" for p in output.iterdir()):
            raise ValueError("Choose a fresh output directory for this replay.")
        publish(marker, registration)
        key = digest(registration)
        pairs = []
        for seed, point in points.items():
            policy = policies[seed]
            folder = output / f"seed_{seed}"
            folder.mkdir(exist_ok=True)
            for i, assignment in enumerate(design):
                source, params = assignment["source"], assignment["parameters"]
                path = folder / f"scene_{i:03d}.json"
                cached = path.is_file()
                if cached:
                    receipt = read_json(path)
                    pair = receipt["pair"]
                    if receipt["registration"] != key or receipt["sha256"] != digest(pair):
                        raise ValueError(f"Invalid scene receipt: {path}")
                else:
                    scene = catalog.scene(GROUP, i)
                    runs = {name: replay(config, scene, i, policy, WaterParameters(**p), protocol)
                            for name, p in params.items()}
                    pair = dict(seed=seed, episode=point["episode"], weights_sha256=point["weights_sha256"],
                                source=source, parameters=params, runs=runs)
                validate_pair(pair, source, params, seed, point)
                if not cached:
                    publish(path, dict(registration=key, sha256=digest(pair), pair=pair))
                pairs.append(pair)
                print(f"seed {seed}, ep {point['episode']}, paired scenes {i+1}/{n}", flush=True)
            if policy.verify_frozen() != point["weights_sha256"]:
                raise ValueError("Frozen weights changed during evaluation.")
        result = summary(pairs)
        publish(output / "summary.json", dict(registration=key, **result))
        write_text(output / "cases.csv", case_csv(pairs))
        write_text(output / "REPORT.md", markdown(result, pairs))
    print(output / "REPORT.md", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT_ROOT / "nominal_retrained_v5",
                        help="v5 nominal run directory or portable replay weights")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, help="default: all seeds with sealed weights")
    parser.add_argument("--episode", type=int, help="default: latest shared sealed episode at or before 200")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path, help="separate destination below work/ch4")
    dest.add_argument("--export-weights", type=Path, help="write a small inference bundle instead of replaying")
    parser.add_argument("--execute", action="store_true", help="otherwise verify inputs and preview")
    args = parser.parse_args(argv)
    if args.episode is not None and (args.episode < 20 or args.episode > 500 or args.episode % 20):
        parser.error("--episode must name a sealed validation at a multiple of 20 from 20 to 500.")
    torch.set_num_threads(1)
    source = args.source.expanduser().resolve()
    if not source.exists():
        parser.exit(2, f"Missing v5 training directory or portable weights: {source}\n")
    catalog = SceneCatalog()
    try:
        plan, environment, points, policies = load_weights(source, catalog, args.seeds, args.episode)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"{exc}\n")
    episode = next(iter(points.values()))["episode"]
    selected = "_".join(map(str, points))
    print(f"Verified v5 nominal MADDPG seeds {selected}, episode {episode}; {len(points)} x "
          f"{len(catalog.registry['groups'][GROUP])} paired scenes x 4 conditions.", flush=True)
    if args.export_weights is not None:
        if args.execute:
            path = args.export_weights.expanduser().resolve()
            export_bundle(path, plan, points, policies)
            print(path, flush=True)
        return
    output = (args.output or OUTPUT_ROOT / f"paired_v5_ep{episode:04d}_{selected}").expanduser().resolve()
    if (not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve() or
            output.is_relative_to(source) or source.is_relative_to(output)):
        parser.error("Choose a separate results directory below project work/ch4, outside the weight source.")
    if args.execute:
        run(catalog, plan, environment, points, policies, output)


if __name__ == "__main__":
    main()
