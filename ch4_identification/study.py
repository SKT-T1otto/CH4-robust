"""Offline single-hull benchmark over a complete Step 1 development collection."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json
from tools import check_ch4_motion_identification

from . import benchmark, estimators
from .benchmark import (Evaluation, SIGMAS, WINDOWS, FORGETTING, PERIODS, MINIMUMS, calibrate,
                        compare, truth_for, window_name)
from .collect import ARMS, DEFAULT_RUN, read_scene
from .estimators import Domain


CALIBRATION = range(8)
TUNING = range(8, 16)
HOLDOUT = range(16, 24)
PRIMARY = "C5_combined"


def load_collection(folder):
    plan = read_json(folder / "registration.json")
    manifest = read_json(folder / "collection.json")
    if (plan["schema"] != "ch4.motion_collection.v1" or plan["mode"] != "development"
            or plan["policy"] != "v5 D2" or plan["training_updates"] != 0 or plan["horizon"] != 400
            or plan["arms"] != list(ARMS) or plan["group"] != "mismatch_development"
            or digest(plan) != manifest["registration"] or len(plan["assignments"]) != 24
            or [s["index"] for s in manifest["scenes"]] != list(range(24))):
        raise ValueError("Expected a complete, registered 24 × 6 D2 development collection.")
    fingerprints = set()
    for i, item in enumerate(plan["assignments"]):
        source = item["source"]
        if source["group"] != plan["group"] or source["episode_id"] != i:
            raise ValueError("Scene assignment differs from the registered development group.")
        fingerprints.add(source["physical_fingerprint"])
        path = folder / f"scene_{i:03d}.json.gz"
        if file_sha(path) != manifest["scenes"][i]["sha256"]:
            raise ValueError(f"Invalid trajectory hash at {path}.")
    if len(fingerprints) != 24:
        raise ValueError("Physical scenes overlap across evaluation folds.")
    return plan, manifest


def observations(folder, plan, indices, repeats):
    key = digest(plan)
    for i in indices:
        assignment = plan["assignments"][i]
        data = read_scene(folder / f"scene_{i:03d}.json.gz", key, assignment)
        for arm in ARMS:
            run = data["runs"][arm]
            if run["termination"] == "prefix" or run["steps"] != len(run["records"]):
                raise ValueError("Truncated trajectory in development study.")
            for sigma in SIGMAS:
                for repeat in range(1 if sigma == 0 else repeats):
                    inputs = Evaluation.from_run(run, plan, i, sigma, repeat)
                    if not len(inputs.times):
                        continue
                    truth = truth_for(assignment["parameters"][arm], inputs.hulls)
                    yield i, arm, sigma, inputs, truth


def average(entries):
    """Summaries for one scene average repeated measurements before pooling scenes."""
    out = {}
    keys = sorted({k for row in entries for k in row})
    for k in keys:
        values = [row[k] for row in entries if row.get(k) is not None]
        if not values:
            out[k] = None
        elif isinstance(values[0], dict):
            out[k] = average(values)
        elif k in ("n", "n5"):
            out[k] = int(sum(values))
        else:
            out[k] = float(np.mean(values))
    return out


def collapse_repeats(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[row["arm"], row["sigma"]].append(row["methods"])
    return [dict(arm=a, sigma=s, methods=average(entries)) for (a, s), entries in cells.items()]


def mean_by_cell(scenes):
    groups = defaultdict(list)
    for scene in scenes:
        for cell in scene:
            groups[cell["arm"], cell["sigma"]].append(cell["methods"])
    return {arm: {str(sigma): dict(scenes=len(rows), methods=average(rows))
                  for (a, sigma), rows in groups.items() if a == arm} for arm in ARMS}


def select_methods(tuning):
    cells = tuning[PRIMARY]
    if len(cells) != len(SIGMAS):
        raise ValueError("Incomplete tuning cases.")
    choices = {}
    for method in ("OLS", "CLS", "RLS", "SET"):
        if method == "RLS":
            labels = [f"RLS_{rate:g}" for rate in FORGETTING]
        else:
            labels = [f"{method}_{window_name(w)}" for w in WINDOWS]
        scores = {}
        for label in labels:
            values = [cells[str(s)]["methods"][label] for s in SIGMAS]
            scores[label] = dict(nmae=float(np.mean([m["nmae"] for m in values])))
            if method == "SET":
                scores[label].update(coverage=min(m["joint_valid"] or 0. for m in values),
                                     width=float(np.mean([m["width"] for m in values])),
                                     availability=min(m["available"] for m in values))
        if method == "SET":
            # Protect against apparent contraction caused by dropping difficult windows.
            viable = [k for k, v in scores.items() if v["coverage"] >= benchmark.TARGET and v["availability"] >= .9]
            if viable:
                best = min(viable, key=lambda k: scores[k]["width"])
            else:
                best = max(labels, key=lambda k: scores[k]["coverage"]*scores[k]["availability"])
            choices[method] = dict(label=best, target_met=bool(viable), scores=scores)
        else:
            choices[method] = dict(label=min(labels, key=lambda k: scores[k]["nmae"]), scores=scores)
    return choices


def run(source, output, repeats, execute):
    plan, manifest = load_collection(source)
    domain = Domain.from_plan(plan)
    experiment = dict(schema="ch4.motion_identification.v1", collection_sha256=digest(manifest),
                      calibration=list(CALIBRATION), tuning=list(TUNING), holdout=list(HOLDOUT),
                      primary=PRIMARY, seed=benchmark.SEED, stride=benchmark.STRIDE, repeats=repeats,
                      windows=list(WINDOWS), sigmas=list(SIGMAS), forgetting=list(FORGETTING),
                      periods=list(PERIODS), minimums=list(MINIMUMS), joint_target=benchmark.TARGET,
                      code={p.name: file_sha(p) for p in map(Path, [__file__, estimators.__file__,
                            benchmark.__file__, check_ch4_motion_identification.__file__])})
    print(f"Verified 144 paired D2 runs, {repeats} noisy replicates per level, {output}", flush=True)
    if not execute:
        return
    with writer_lock(output):
        marker = output / "protocol.json"
        if not marker.exists() and any(p.name != "study.lock" for p in output.iterdir()):
            raise ValueError("Choose an empty analysis directory.")
        publish(marker, experiment)
        key = digest(experiment)
        factors = calibrate(observations(source, plan, CALIBRATION, repeats), domain)
        publish(output / "calibration.json",
                {str(s): {window_name(w): factors[s, w] for w in WINDOWS} for s in SIGMAS})
        stages = {}
        for stage, indices in (("tuning", TUNING), ("holdout", HOLDOUT)):
            scenes = []
            for i in indices:
                path = output / f"scene_{i:03d}.json"
                if not path.exists():
                    rows, seconds = compare(observations(source, plan, [i], repeats), domain, factors)
                    cells = collapse_repeats(rows)
                    publish(path, dict(key=key, index=i, cells=cells, sha256=digest(cells), seconds=seconds))
                receipt = read_json(path)
                if receipt["key"] != key or receipt["index"] != i or digest(receipt["cells"]) != receipt["sha256"]:
                    raise ValueError(f"Invalid scene estimate receipt: {path}")
                scenes.append(receipt["cells"])
                print(f"{stage} {len(scenes)}/{len(indices)}: {receipt['seconds']:.1f} s", flush=True)
            stages[stage] = mean_by_cell(scenes)
            if stage == "tuning":
                choices = select_methods(stages[stage])
                publish(output / "selection.json", choices)
        publish(output / "summary.json", dict(key=key, choices=choices, **stages))
        print(output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = (args.output or source.with_name(source.name + "_single")).expanduser().resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("Use a dedicated sibling of the collection below work/ch4.")
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    run(source, output, args.repeats, args.execute)


if __name__ == "__main__":
    main()
