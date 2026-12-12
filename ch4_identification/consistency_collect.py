"""Step 4.5. Reserve new v5 D2 episodes and register the contrasts before replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import gzip
import json
from pathlib import Path

import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.nominal_missions import episode_parameters, parameter_record
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter3_bser.learning.config import scenario_fingerprint
from chapter3_bser.learning.scenarios import validate_manifest
from chapter4_interval_robust.nominal_maddpg import scenarios
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json, task_config
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from experiments.ch4_work1_recoverability.plant_adapter import WaterParameters

from . import collect, generalization_collect as prior

OUTPUT = collect.DEFAULT_RUN.with_name(collect.DEFAULT_RUN.name+"_consistency")
PARENT = ROOT/"verification/ch4_motion_identification_step44_20261212/FILES.json"
PIN = "31b3b140436a88a28ac6120f2e8e282273579f2fb7c3bf91a476eb936574a182"
GROUP = "identification45"
FIRST, COUNT = 45612000, 24
ARMS = ("nominal", "interior", "endpoint")
LEVELS = (.070, .085, .115, .130)
CONDITIONS = ("clean", "one_reflected", "all_reflected", "common_bias", "burst", "missing")
BURST = (28, 68)
BIAS = .020
ROUTES = ("profile_shared", "B")
PRIMARY = .005
SIGMAS = (0., .001, PRIMARY, .010)
REPEATS = 3


def parameters(plant, index):
    nominal = episode_parameters(plant)
    hull = episode_parameters(plant, random_key=[47302, FIRST+index])
    return dict(nominal=parameter_record(nominal),
                interior=parameter_record(replace(hull, beta=LEVELS[index % 4])),
                endpoint=parameter_record(replace(hull, beta=(.05, .15)[index//4 % 2])))


def sources():
    if file_sha(PARENT) != PIN:
        raise ValueError("Unrecognized Step 4.4 receipt.")
    for name, r in read_json(PARENT)["files"].items():
        if file_sha(ROOT/name) != r["sha256"]:
            raise ValueError(f"Step 4.4 file changed: {name}")
    old, frozen = prior.frozen_inputs()
    previous = read_json(prior.OUTPUT/"registration.json")
    if previous["v5_identity"] != old["v5_identity"] or previous["step43"] != digest(frozen):
        raise ValueError("Mismatched v5 inputs.")
    return previous, frozen, SceneCatalog()


def independent(entries, catalog, previous):
    history = catalog.registry["history_exclusion"]
    fp, seeds = set(history["fingerprints"]), set(history["seeds"])
    for group in (*catalog.registry["groups"].values(), previous["assignments"]):
        fp.update(e["physical_fingerprint"] for e in group)
        seeds.update(e["seed"] for e in group)
    excluded = len(fp)
    if len(entries) != COUNT:
        raise ValueError("Incomplete new geometry panel.")
    for i, e in enumerate(entries):
        scene = e["scene"]
        key = scenario_fingerprint(scene)
        if (e["index"] != i or e["seed"] != FIRST+i or scene["scenario_seed"] != FIRST+i
                or scene["ch4_nominal_group"] != GROUP or key != e["physical_fingerprint"]
                or key in fp or e["seed"] in seeds or scene["flow_phase_x"] or scene["flow_phase_y"]
                or e["parameters"] != parameters(catalog.config["plant"], i)):
            raise ValueError("Duplicate scenario or changed physical assignment.")
        fp.add(key)
        seeds.add(e["seed"])
    validate_manifest(dict(scenarios=[e["scene"] for e in entries]), catalog.config["task"], evaluation=True)
    return excluded


def registration(previous, frozen, catalog, entries=None):
    if entries is None:
        entries = [dict(**scenarios.generate_scene((GROUP, FIRST, i, previous["horizon"])),
                        parameters=parameters(catalog.config["plant"], i)) for i in range(COUNT)]
    excluded = independent(entries, catalog, previous)
    if (frozen["primary_noise"] != PRIMARY or frozen["sigmas"] != list(SIGMAS)
            or frozen["repeats"] != REPEATS or previous["horizon"] != 400):
        raise ValueError("Prior benchmark differs.")
    plan = {k: previous[k] for k in ("v5_identity", "policy", "training_updates", "horizon", "physical_design",
                                     "dt", "rho", "noise_key", "sigmas", "primary_noise", "repeats")}
    return dict(**plan, schema="ch4.identification45.collection.v1", parent=PIN, group=GROUP,
                first=FIRST, count=COUNT, arms=list(ARMS), excluded=excluded, catalog=catalog.sha256,
                routes=list(ROUTES), assignments=entries, conditions=list(CONDITIONS), burst=list(BURST),
                common_bias=BIAS, single_source="index//2 % 4", primary_route="profile_shared",
                primary_arm="interior", metrics=["flow_mae", "drag_mae", "thrust_mae", "v5_mps", "nmae"],
                comparisons=["profile_solo", "interval", "profile_pool", "robust"],
                controls=["interval_solo", "suppression_only"],
                primary="paired scene v5: robust vs pool, clean and persistent all_reflected",
                code={p.name: file_sha(p) for p in map(Path, [__file__, scenarios.__file__, collect.__file__])})


def read_panel(path, key, assignment, horizon):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        receipt = json.load(stream)
    d = receipt["data"]
    if (receipt["key"] != key or receipt["sha256"] != digest(d) or d["assignment"] != assignment
            or set(d["runs"]) != set(ARMS) or len({r["start_sha256"] for r in d["runs"].values()}) != 1):
        raise ValueError(f"Unpaired trajectories at {path}.")
    for r in d["runs"].values():
        if (r["termination"] == "prefix" or r["steps"] != len(r["records"]) or not 8 < r["steps"] <= horizon
                or not 0 <= r["max_error_mps"] <= 2e-6):
            raise ValueError(f"Unexpected trajectory at {path}.")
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
        parser.error("Use a dedicated Step 4.5 directory in work/ch4.")
    torch.set_num_threads(1)
    previous, frozen, catalog = sources()
    plan = registration(previous, frozen, catalog)
    config, physical = task_config(catalog.config), read_json(collect.PROTOCOL)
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
