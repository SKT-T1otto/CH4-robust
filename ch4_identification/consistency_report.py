"""Rebuild scene-paired Step 4.5 comparisons and exposure summaries."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import read_json, file_sha

from .adaptive_report import SEED, DRAWS
from .consistency_collect import ARMS, COUNT, CONDITIONS, OUTPUT, ROUTES, SIGMAS
from .consistency_replay import METHODS
from .consistency_study import METRICS, SLICES, OUT, check_receipt, protocol


PAIRS = (("interval", "interval_solo"), ("profile_pool", "profile_solo"), ("robust", "profile_solo"),
         ("robust", "profile_pool"), ("robust", "interval"), ("robust", "suppression_only"),
         ("suppression_only", "profile_pool"))


def check_cell(cell):
    cells = cell["methods"]
    counts = cell["diagnostics"]
    for mode in CONDITIONS:
        a = counts[mode]["all"]
        for k, value in a.items():
            if abs(sum(counts[mode][label][k] for label in SLICES[1:])-value) > 1e-8:
                raise ValueError("Mismatch across time intervals.")
        for prefix in ("clean", "fault"):
            if not 0 <= a[prefix+"_blocked"] <= a[prefix+"_reduced"] <= a[prefix+"_eligible"]:
                raise ValueError("Invalid sender counts.")
        if not 0 <= a["fallback"] <= a["any_block"] <= a["reduced"] <= a["peer"] <= a["n"]:
            raise ValueError("Invalid fallback counts.")
        if mode == "missing" and a["peer"] != 0:
            raise ValueError("Absent sources contributed.")
        for r in ROUTES:
            m = cells[mode][r]
            if m["profile_solo"] != cells["clean"][r]["profile_solo"] or m["interval_solo"] != cells["clean"][r]["interval_solo"]:
                raise ValueError("Peer content affected a local estimator.")
            for tag in ("profile_pool", "profile_solo", "robust", "suppression_only"):
                if (a["n"] != m[tag]["n"] or a["n5"] != m[tag]["n5"]
                        or abs(a[r+"_"+tag]/a["n5"]-m[tag]["v5_mps"]) > 1e-12):
                    raise ValueError("Scored rows and diagnostics disagree.")
            if mode == "missing" and (m["interval"] != m["interval_solo"] or m["profile_solo"] != m["robust"]
                                      or m["profile_pool"] != m["profile_solo"]):
                raise ValueError("Missing-message result does not reduce to local fitting.")


def review(source, out):
    plan, config = protocol(source)
    key = digest(config)
    manifest = read_json(source/"collection.json")
    done = read_json(out/"complete.json")
    if (config != read_json(out/"protocol.json") or done["key"] != key or done["scenes"] != COUNT
            or done["collection_sha"] != file_sha(source/"collection.json")
            or manifest["registration"] != digest(plan) or len(manifest["scenes"]) != COUNT):
        raise ValueError("Changed study, collection or code.")
    panel, counts = {}, {}
    for i, item in enumerate(manifest["scenes"]):
        sha = file_sha(source/f"scene_{i:03d}.json.gz")
        if item["index"] != i or item["sha256"] != sha:
            raise ValueError("Different episodes.")
        receipt = check_receipt(out/f"scene_{i:03d}.json", i, key, sha)
        for cell in receipt["cells"]:
            check_cell(cell)
            for mode in CONDITIONS:
                ix = i, cell["arm"], cell["sigma"], mode
                panel[ix] = cell["methods"][mode]
                counts[ix] = cell["diagnostics"][mode]
    return key, panel, counts


def paired(x, y, weights):
    """Use the Step 4.5 metric order. The resampling unit is a scene."""
    if x.shape != y.shape or x.shape != (COUNT, len(METRICS)) or not np.isfinite([x, y]).all():
        raise ValueError("Expected finite metrics and complete pairs.")
    d = x-y
    ci = np.quantile(weights @ d, [.025, .975], axis=0)
    omitted = (d.sum(axis=0)-d)/(COUNT-1)
    return {name: dict(mean=float(d[:, j].mean()), ci95=ci[:, j].tolist(),
                       leave_one_out=[float(omitted[:, j].min()), float(omitted[:, j].max())],
                       median=float(np.median(d[:, j])),
                       relative=float(d[:, j].mean()/y[:, j].mean()) if y[:, j].mean() > 1e-12 else None,
                       lower=int((d[:, j] < -1e-12).sum()), higher=int((d[:, j] > 1e-12).sum()),
                       equal=int((np.abs(d[:, j]) <= 1e-12).sum()))
            for j, name in enumerate(METRICS)}


def decompose(rows, route, tag):
    """Exploratory accounting. Use the full scene denominator even for a short slice."""
    name = route+"_"+tag
    result = {}
    for part in SLICES:
        contributions = np.array([row[part][name]/row["all"]["n5"] for row in rows])
        result[part] = float(contributions.mean())
    if abs(sum(result[k] for k in SLICES[1:])-result["all"]) > 1e-12:
        raise ValueError("The contributions must recover the scene-weighted mean.")
    return result


def aggregate(panel, counts):
    samples = np.random.default_rng(SEED).integers(COUNT, size=(DRAWS, COUNT))
    weights = np.stack([(samples == i).sum(1) for i in range(COUNT)], axis=1)/COUNT

    def matrix(arm, sigma, mode, route, tag):
        return np.array([[panel[i, arm, sigma, mode][route][tag][k] for k in METRICS] for i in range(COUNT)])

    result = {}
    for arm in ARMS:
        for sigma in SIGMAS:
            block = result.setdefault(arm, {}).setdefault(str(sigma), {})
            for mode in CONDITIONS:
                rows = [counts[i, arm, sigma, mode] for i in range(COUNT)]
                c = block[mode] = dict(counts={
                    g: {k: sum(row[g][k] for row in rows) for k in rows[0][g]} for g in SLICES})
                for route in ROUTES:
                    scores = {k: matrix(arm, sigma, mode, route, k) for k in METHODS}
                    means = {k: dict(zip(METRICS, v.mean(0).tolist())) for k, v in scores.items()}
                    effects = {x+"-vs-"+y: paired(scores[x], scores[y], weights) for x, y in PAIRS}
                    stress, excess = {}, {}
                    for tag in ("profile_pool", "robust", "interval"):
                        baseline = matrix(arm, sigma, "clean", route, tag)
                        stress[tag] = paired(scores[tag], baseline, weights)
                        excess[tag] = scores[tag]-baseline
                        delta = excess[tag][:, METRICS.index("v5_mps")]
                        stress[tag]["v5_mps"]["worst_three_mean"] = float(np.sort(delta)[-3:].mean())
                    # Subtract each method's own clean error within the same scene.
                    # A ratio here describes only the induced excess, never total error.
                    change = paired(excess["robust"], excess["profile_pool"], weights)
                    parts = {k: decompose(rows, route, k) for k in
                             ("profile_pool", "profile_solo", "suppression_only", "robust")}
                    if any(abs(parts[k]["all"]-means[k]["v5_mps"]) > 1e-12 for k in parts):
                        raise ValueError("Unequal scene denominator in velocity accounting.")
                    c[route] = dict(means=means, pairs=effects, vs_clean=stress,
                                    excess_vs_pool=change, v5_contributions=parts)
                c["primary_minus_B"] = paired(*(matrix(arm, sigma, mode, r, "robust") for r in ROUTES), weights)
    return result


def tables(panel, counts, stats):
    def csv_bytes(labels, rows):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(labels)
        writer.writerows(rows)
        return stream.getvalue().encode("utf-8-sig")

    fields = ("scene", "arm", "sigma_mps", "mode")
    tags = ("route", "method")
    keys = list(next(iter(counts.values()))["all"])
    return {"scenes.csv": csv_bytes((*fields, *tags, "n", "n5", *METRICS),
                                    ((*ix, route, tag, v["n"], v["n5"], *(v[k] for k in METRICS))
                                     for ix, cell in panel.items() for route, m in cell.items() for tag, v in m.items())),
            "means.csv": csv_bytes((*fields[1:], *tags, *METRICS),
                                   ((arm, sigma, mode, route, tag, *(v[k] for k in METRICS))
                                    for arm, s in stats.items() for sigma, data in s.items()
                                    for mode, c in data.items() for route in ROUTES
                                    for tag, v in c[route]["means"].items())),
            "diagnostics.csv": csv_bytes((*fields, "slice", *keys),
                                         ((*ix, group, *(v[k] for k in keys)) for ix, data in counts.items()
                                          for group, v in data.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.input.resolve()
    target = (out/"report").resolve()
    if source.parent != OUTPUT_ROOT.resolve() or out.parent != source.parent or target.parent != out:
        parser.error("Use a Step 4.5 directory in work/ch4.")
    key, panel, counts = review(source, out)
    print(f"Verified {len(panel)} paired cells across {COUNT} scenes.")
    if args.execute:
        stats = aggregate(panel, counts)
        target.mkdir(exist_ok=True)
        publish(target/"results.json", dict(key=key, script=file_sha(Path(__file__)), seed=SEED, draws=DRAWS,
                                            unit="physical scene", contrasts="first minus second", panels=stats))
        for name, data in tables(panel, counts, stats).items():
            path = target/name
            if not path.exists() or path.read_bytes() != data:
                with path.open("xb") as stream:
                    stream.write(data)
        print(target)


if __name__ == "__main__":
    main()
