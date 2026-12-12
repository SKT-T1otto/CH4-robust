"""Scene-paired estimates, exposure counts and uncertainty for Step 4.4."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import generalization_collect as design
from .adaptive_report import SEED, DRAWS
from .generalization_study import METRICS, SLICES, ROUTES, OUT, check_receipt, protocol

SETS = {"interior": design.INTERIOR, "endpoints": design.ENDS, "near": ("b090", "b110"),
        "middle": ("b075", "b125"), **{name: (name,) for name in design.ARMS}}
PAIRS = (("cooperative", "solo"), ("cooperative", "step42"), ("cooperative", "CLS_all"),
         ("point", "step42"), ("step42", "local"), ("all_fresh", "solo"),
         ("same_gate_midpoint", "solo"), ("known_flow_gate", "solo"), ("known_flow_all", "solo"),
         ("mirrored", "solo"), ("profile_pool", "profile_solo"), ("profile_pool", "cooperative"),
         ("profile_solo", "solo"), ("profile_gate", "profile_solo"), ("profile_mirrored", "profile_solo"),
         ("cooperative_clean_start", "solo_clean_start"))
KEYS = ("n", "n5", *METRICS)


def review(source, folder):
    plan, audit = protocol(source)
    done = read_json(folder/"complete.json")
    key = digest(audit)
    if (audit != read_json(folder/"protocol.json") or done["key"] != key
            or done["collection_sha"] != file_sha(source/"collection.json") or done["scenes"] != design.COUNT):
        raise ValueError("Incomplete or changed Step 4.4 panel.")
    manifest = read_json(source/"collection.json")
    if manifest["registration"] != digest(plan):
        raise ValueError("Registration mismatch.")
    panel, mechanisms = {}, {}
    for i, row in enumerate(manifest["scenes"]):
        if row["index"] != i or row["sha256"] != file_sha(source/f"scene_{i:03d}.json.gz"):
            raise ValueError("Mismatched trajectory.")
        receipt = check_receipt(folder/f"scene_{i:03d}.json", i, key, row["sha256"])
        for c in receipt["cells"]:
            arm, sigma, m = c["arm"], c["sigma"], c["methods"]
            if len({(v["n"], v["n5"]) for v in m.values()}) != 1:
                raise ValueError("Scoring support mismatch.")
            for r in ROUTES:
                methods = {k[len(r)+1:]: v for k, v in m.items() if k.startswith(r+"_")}
                panel[i, arm, sigma, r] = methods
                if sigma:
                    groups = receipt["counts"][arm][str(sigma)][r]
                    check_counts(groups, methods)
                    mechanisms[i, arm, sigma, r] = groups
    if len(panel) != design.COUNT*len(design.ARMS)*len(design.SIGMAS)*len(ROUTES):
        raise ValueError("Invalid number of scenarios.")
    return key, panel, mechanisms


def check_counts(groups, methods):
    a = groups["all"]
    if (not 0 <= a["moved"] <= a["accepted"] <= a["offered"] <= a["wide"] <= a["n"]
            or a["moved5"] > a["n5"] or a["n"] != methods["solo"]["n"]
            or a["n5"] != methods["solo"]["n5"] or a["offered"] > a["peer"]):
        raise ValueError("Invalid opportunity counts.")
    if not np.isclose(a["moved5_gain"], a["solo_v5"]-a["cooperative_v5"], rtol=1e-9, atol=1e-10):
        raise ValueError("Unexplained forecast changes.")
    for key in ("solo", "cooperative", "profile_pool", "profile_solo", "known_flow_all", "truth"):
        if not np.isclose(a[key+"_v5"]/a["n5"], methods[key]["v5_mps"], atol=1e-12, rtol=1e-10):
            raise ValueError("Repeated predictions have different masks.")
    for names in (SLICES[1:4], SLICES[4:6], SLICES[6:]):
        for k in a:
            if abs(sum(groups[name][k] for name in names)-a[k]) > 1e-8:
                raise ValueError(f"Group partition mismatch in {k}.")


def paired(x, y, draws):
    delta = x-y
    ratio = np.divide(delta.mean(0), y.mean(0), out=np.zeros(x.shape[1]), where=y.mean(0) > 1e-12)
    ci = np.quantile(draws @ delta, [.025, .975], axis=0)
    return {k: dict(mean=float(delta[:, j].mean()), ci95=ci[:, j].tolist(),
                    relative=float(ratio[j]) if y[:, j].mean() > 1e-12 else None,
                    lower=int((delta[:, j] < -1e-12).sum()), higher=int((delta[:, j] > 1e-12).sum()),
                    equal=int((np.abs(delta[:, j]) <= 1e-12).sum()))
            for j, k in enumerate(METRICS)}


def means(panel, levels, sigma, r):
    labels = panel[0, levels[0], sigma, r]
    block = np.array([[[[panel[i, a, sigma, r][k][f] for f in METRICS] for k in labels]
                       for a in levels] for i in range(design.COUNT)])
    if not np.isfinite(block).all():
        raise ValueError("Missing pooled value.")
    # First average amplitudes *within* scene, then resample scenes with replacement.
    return dict(zip(labels, block.mean(axis=1).swapaxes(0, 1)))


def summary(panel, mechanisms):
    indices = np.random.default_rng(SEED).integers(design.COUNT, size=(DRAWS, design.COUNT))
    weights = np.stack([(indices == i).sum(1) for i in range(design.COUNT)], axis=1)/design.COUNT
    result = {}
    for label, levels in SETS.items():
        rows = result[label] = {}
        for sigma in design.SIGMAS:
            cell = rows[str(sigma)] = {}
            by_route = {}
            for r in ROUTES:
                scores = by_route[r] = means(panel, levels, sigma, r)
                pooled = {name: dict(zip(METRICS, x.mean(0).tolist())) for name, x in scores.items()}
                pairs = {x+"-vs-"+y: paired(scores[x], scores[y], weights) for x, y in PAIRS if x in scores}
                item = cell[r] = dict(methods=pooled, pairs=pairs)
                if sigma:
                    groups = [mechanisms[i, a, sigma, r] for i in range(design.COUNT) for a in levels]
                    item["counts"] = {g: {k: sum(v[g][k] for v in groups) for k in groups[0][g]} for g in SLICES}
            cell["B_minus_profile_shared"] = {k: paired(by_route["B"][k], by_route["profile_shared"][k], weights)
                                                for k in ("cooperative", "profile_pool")}
    return result


def csv_tables(panel, mechanisms, stats):
    def table(header, rows):
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(header)
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8-sig")

    names = ("scene", "arm", "sigma_mps", "route")
    keys = list(next(iter(mechanisms.values()))["all"])
    return {"scenes.csv": table((*names, "method", *KEYS),
                                ((*ix, name, *(m[k] for k in KEYS)) for ix, methods in panel.items()
                                 for name, m in methods.items())),
            "mechanisms.csv": table((*names, "slice", *keys),
                                   ((*ix, label, *(counts[k] for k in keys)) for ix, groups in mechanisms.items()
                                    for label, counts in groups.items())),
            "means.csv": table(("panel", "sigma_mps", "route", "method", *METRICS),
                               ((arm, s, r, name, *(m[k] for k in METRICS))
                                for arm, rows in stats.items() for s, block in rows.items()
                                for r in ROUTES for name, m in block[r]["methods"].items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=design.OUTPUT)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder, source = args.input.resolve(), args.source.resolve()
    report = (folder/"report").resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or source.parent != folder.parent or report.parent != folder:
        parser.error("Use a Step 4.4 analysis directory inside work/ch4.")
    key, panel, mechanisms = review(source, folder)
    print(f"Checked {len(panel)} paired cells from {design.COUNT} independent scenes.")
    if args.execute:
        stats = summary(panel, mechanisms)
        report.mkdir(exist_ok=True)
        publish(report/"results.json", dict(key=key, draws=DRAWS, seed=SEED, unit="scene",
                                            script=file_sha(Path(__file__)), panels=stats))
        for name, data in csv_tables(panel, mechanisms, stats).items():
            path = report/name
            if not path.exists() or path.read_bytes() != data:
                with path.open("xb") as stream:
                    stream.write(data)
        print(report)


if __name__ == "__main__":
    main()
