"""Independent Step 4.4 v5 D2 panel. No admissions, policy updates or threshold fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import gzip
import json
from pathlib import Path

import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.nominal_missions import episode_parameters, parameter_record
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, study_plan, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter3_bser.learning.config import scenario_fingerprint
from chapter3_bser.learning.scenarios import validate_manifest
from chapter4_interval_robust.nominal_maddpg import scenarios
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json, task_config
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from experiments.ch4_work1_recoverability.plant_adapter import WaterParameters

from . import collect, feedback_study as previous

OUTPUT = collect.DEFAULT_RUN.with_name(collect.DEFAULT_RUN.name+"_generalization")
PARENT = ROOT/"verification/ch4_motion_identification_step43_20261212/FILES.json"
PIN = "4242f6fbe7e1ddbf8a0435b748817c38b4b73b5185226ade0a89a6ef20e3c707"
GROUP = "identification44"
FIRST, COUNT = 44612000, 24
INTERIOR = ("b075", "b090", "b110", "b125")
ENDS = ("b050", "b150")
LEVELS = {"b050": .05, "b075": .075, "b090": .09, "b100": .10, "b110": .11, "b125": .125, "b150": .15}
ARMS = ("nominal", *LEVELS)
SIGMAS = (0., .001, .005, .01)
PRIMARY = .005
REPEATS = 3


def frozen_inputs():
    if file_sha(PARENT) != PIN:
        raise ValueError("Unrecognized Step 4.3 receipt.")
    for path, row in read_json(PARENT)["files"].items():
        if file_sha(ROOT/path) != row["sha256"]:
            raise ValueError(f"Changed Step 4.3 source or evidence {path}.")
    old, config = previous.protocol()
    if config != read_json(previous.OUTPUT/"protocol.json") or digest(study_plan()) != old["v5_identity"]:
        raise ValueError("Expected the frozen Step 4.3 study and v5 source.")
    return old, config


def parameters(plant, seed):
    base = episode_parameters(plant)
    draw = episode_parameters(plant, random_key=[47302, seed])
    return dict(nominal=parameter_record(base),
                **{k: parameter_record(replace(draw, beta=beta)) for k, beta in LEVELS.items()})


def independent(entries, catalog, old):
    history = catalog.registry["history_exclusion"]
    fingerprints = set(history["fingerprints"])
    seeds = set(history["seeds"])
    for group in catalog.registry["groups"].values():
        fingerprints.update(z["physical_fingerprint"] for z in group)
        seeds.update(z["seed"] for z in group)
    for a in old["assignments"]:
        fingerprints.add(a["source"]["physical_fingerprint"])
    before = len(fingerprints)
    for i, e in enumerate(entries):
        scene = e["scene"]
        fp = scenario_fingerprint(scene)
        if (e["index"] != i or e["seed"] != FIRST+i or scene["scenario_seed"] != e["seed"]
                or scene["ch4_nominal_group"] != GROUP or fp != e["physical_fingerprint"]
                or fp in fingerprints or e["seed"] in seeds or scene["flow_phase_x"] or scene["flow_phase_y"]):
            raise ValueError("Scene identity mismatch or overlap with a prior scene.")
        fingerprints.add(fp)
        seeds.add(e["seed"])
    validate_manifest(dict(scenarios=[e["scene"] for e in entries]), catalog.config["task"], evaluation=True)
    return before


def registration():
    old, config = frozen_inputs()
    catalog = SceneCatalog()
    horizon = old["horizon"]
    entries = [scenarios.generate_scene((GROUP, FIRST, i, horizon)) for i in range(COUNT)]
    excluded = independent(entries, catalog, old)
    assignments = [dict(**e, parameters=parameters(catalog.config["plant"], e["seed"])) for e in entries]
    if (config["primary_noise"] != PRIMARY or config["sigmas"] != list(SIGMAS)
            or config["repeats"] != REPEATS or horizon != 400 or config["stride"] != 5):
        raise ValueError("Unexpected prior benchmark settings.")
    plan = dict(schema="ch4.identification44.collection.v1", group=GROUP, count=COUNT, first=FIRST,
                v5_identity=old["v5_identity"], policy=old["policy"], training_updates=0, horizon=horizon,
                step43=digest(config), parent=PIN, existing_catalog=catalog.sha256, excluded=excluded,
                code={p.name: file_sha(p) for p in map(Path, [__file__, scenarios.__file__, collect.__file__])},
                physical_design=old["physical_design"], dt=old["dt"], rho=old["rho"], arms=list(ARMS),
                sigmas=list(SIGMAS), repeats=REPEATS, primary_noise=PRIMARY, interiors=list(INTERIOR),
                endpoints=list(ENDS), noise_key="scenario_seed", routes=config["routes"],
                primary="scene mean over four interior levels, cooperative minus solo, v5_mps",
                secondary=["flow_mae", "drag_mae", "thrust_mae", "v1_mps", "nmae"],
                comparisons=["step42", "CLS_all", "local", "solo", "cooperative"],
                diagnostic=["all_fresh", "same_gate_midpoint", "known_flow_gate", "known_flow_all",
                            "profile_pool", "mirrored"], assignments=assignments)
    return plan, task_config(catalog.config), read_json(collect.PROTOCOL)


def read_panel(path, key, assignment, horizon):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        receipt = json.load(f)
    d = receipt["data"]
    if (receipt["key"] != key or receipt["sha256"] != digest(d) or d["assignment"] != assignment
            or set(d["runs"]) != set(ARMS) or len({r["start_sha256"] for r in d["runs"].values()}) != 1):
        raise ValueError(f"Unpaired trajectories at {path}.")
    for arm, r in d["runs"].items():
        if (r["termination"] == "prefix" or r["steps"] != len(r["records"]) or not 8 < r["steps"] <= horizon
                or not 0 <= r["max_error_mps"] <= 2e-6):
            raise ValueError(f"Unexpected trajectory length or error for {path} {arm}.")
    return d["runs"]


def collect_one(folder, key, a, config, physical, horizon):
    torch.set_num_threads(1)
    i = a["index"]
    path = folder/f"scene_{i:03d}.json.gz"
    if not path.exists():
        runs = {arm: collect.collect_episode(config, a["scene"], i, WaterParameters(**a["parameters"][arm]),
                                             physical, horizon) for arm in ARMS}
        if len({r["start_sha256"] for r in runs.values()}) != 1:
            raise ValueError("Different initial conditions.")
        collect.save_scene(path, key, dict(assignment=a, runs=runs))
    runs = read_panel(path, key, a, horizon)
    summary = {arm: {k: r[k] for k in ("steps", "termination", "max_error_mps")} for arm, r in runs.items()}
    return dict(index=i, sha256=file_sha(path), runs=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = args.output.resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or (folder.exists() and not (folder/"registration.json").is_file()
                                                   and any(folder.iterdir())):
        parser.error("Use a dedicated Step 4.4 directory in work/ch4.")
    torch.set_num_threads(1)
    plan, config, physical = registration()
    key = digest(plan)
    print(f"Fresh geometries: {COUNT}, excluded {plan['excluded']}, {len(ARMS)*COUNT} v5 D2 runs. Key {key}.")
    if not args.execute:
        return
    with writer_lock(folder):
        publish(folder/"registration.json", plan)
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(collect_one, folder, key, a, config, physical, plan["horizon"])
                    for a in plan["assignments"]]
            for job in as_completed(jobs):
                result = job.result()
                results.append(result)
                print(f"Verified {len(results)}/{COUNT} (scene {result['index']:03d})", flush=True)
        publish(folder/"collection.json", dict(registration=key, scenes=sorted(results, key=lambda x: x["index"])))


if __name__ == "__main__":
    main()
