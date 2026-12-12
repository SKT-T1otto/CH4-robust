"""Reproduce the frozen Step 4.3 pair on fresh geometry. Audit where the gain is lost."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import sleep

import numpy as np
import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import read_json, file_sha

from . import feedback_control, generalization_collect as design, joint_flow
from .benchmark import Evaluation, score, summarize, truth_for
from .estimators import Domain
from .feedback_study import ROUTES
from .flow_evidence import extract
from .flow_fusion import TOL
from .study import collapse_repeats

OUT = design.OUTPUT.with_name(design.OUTPUT.name+"_scores")
METRICS = ("drag_mae", "thrust_mae", "flow_mae", "v1_mps", "v5_mps", "nmae")
SLICES = ("all", "early", "middle", "late", "weak", "regular", "standby", "search", "after")


def protocol(folder):
    old, frozen = design.frozen_inputs()
    plan = read_json(folder/"registration.json")
    if (plan["schema"] != "ch4.identification44.collection.v1" or plan["step43"] != digest(frozen)
            or plan["v5_identity"] != old["v5_identity"] or plan["parent"] != design.PIN
            or plan["arms"] != list(design.ARMS) or plan["first"] != design.FIRST
            or plan["count"] != design.COUNT or len(plan["assignments"]) != design.COUNT
            or plan["sigmas"] != list(design.SIGMAS) or plan["repeats"] != design.REPEATS
            or plan["horizon"] != 400 or plan["training_updates"] != 0 or plan["policy"] != "v5 D2"):
        raise ValueError("Registration or reference changed.")
    catalog = design.SceneCatalog()
    if (catalog.sha256 != plan["existing_catalog"]
            or design.independent(plan["assignments"], catalog, old) != plan["excluded"]):
        raise ValueError("Scene separation failed.")
    for a in plan["assignments"]:
        if a["parameters"] != design.parameters(catalog.config["plant"], a["seed"]):
            raise ValueError("Mismatched physical intervention.")
    for f in (design.__file__, design.scenarios.__file__, design.collect.__file__):
        if file_sha(Path(f)) != plan["code"][Path(f).name]:
            raise ValueError("Collection source changed.")
    audit = dict(collection=digest(plan), schema="ch4.identification44.study.v1",
                 factor=frozen["factor"], window=frozen["window"], threshold=frozen["threshold"],
                 wide=frozen["wide"], gap=frozen["gap"], primary=plan["primary"],
                 routes=list(ROUTES), slices=list(SLICES), scores=list(METRICS), labels="audit only",
                 code={p.name: file_sha(p) for p in map(Path, [__file__, joint_flow.__file__])})
    return plan, audit


def posthoc(pred, beta):
    """Labels are allowed only here, after every estimator has produced its output."""
    r = pred.receiver
    known = r.at(np.full(len(r.fit.d0), beta))
    return dict(known_flow_all=known, known_flow_gate=np.where(pred.flags["accepted"][:, None],
                                                             known, pred.values["solo"]))


def diagnostics(t, h, data, pred, ix, scores, beta):
    """Counts and sums within a single measurement. No model sees these labels."""
    rx = pred.receiver
    a = {k: v[ix] for k, v in pred.flags.items()}
    moved = a["moved"]
    gains = scores["solo"]["flow_mae"]-scores["cooperative"]["flow_mae"]
    a.update(better=moved & (gains > TOL), worse=moved & (gains < -TOL),
             lost=a["accepted"] & (rx.region.lower[ix, 0] <= beta+TOL) &
                  (rx.region.upper[ix, 0] >= beta-TOL) &
                  ((pred.lower[ix] > beta+TOL) | (pred.upper[ix] < beta-TOL)))
    v = scores["solo"]["v5_mps"]
    valid = np.isfinite(v)
    diff = v-scores["cooperative"]["v5_mps"]
    if not np.allclose(diff[valid & ~moved], 0., rtol=0., atol=1e-10):
        raise ValueError("A stationary beta affected forecasts.")
    a.update(n5=valid, moved5=moved & valid, better5=moved & (diff > TOL), worse5=moved & (diff < -TOL))
    groups = (np.ones(len(t), bool), t < 24, (t >= 24) & (t < 48), t >= 48, data.weak,
              ~data.weak, (data.phases == "search") & (h == 3), (data.phases == "search") & (h < 3),
              data.phases != "search")
    result = {}
    for label, mask in zip(SLICES, groups):
        row = dict(n=int(mask.sum()), **{k: int(np.count_nonzero(x & mask)) for k, x in a.items()})
        for tag in ("solo", "cooperative", "profile_solo", "profile_pool", "known_flow_all", "truth"):
            row[tag+"_v5"] = float(np.nansum(scores[tag]["v5_mps"][mask]))
            row[tag+"_flow"] = float(np.sum(scores[tag]["flow_mae"][mask]))
        row["moved5_solo"] = float(np.nansum(v[mask & moved]))
        row["moved5_gain"] = float(np.nansum(diff[mask & moved]))
        result[label] = row
    return result


def evaluate(data, truth, domain, sigma, factor, *, verify=False):
    t, h, results = joint_flow.infer(data.history, data.measured, data.positions, data.filtered,
                                     data.free, domain, sigma, factor)
    ix = ((data.times-8)//5)*4+data.hulls
    if not np.array_equal(t[ix], data.times) or not np.array_equal(h[ix], data.hulls):
        raise ValueError("Different support.")
    methods, diagnostic = {}, {}
    valid = np.ones(len(ix), dtype=bool)
    if not np.all(truth[:, 0] == truth[0, 0]):
        raise ValueError("Expected one common flow per episode.")
    for name, pred in results.items():
        ok = pred.receiver.fit.supported[ix]
        candidates = dict(pred.values, **posthoc(pred, truth[0, 0]))
        metrics = {k: score(data, truth, domain, x[ix], ok) for k, x in candidates.items()}
        metrics["truth"] = score(data, truth, domain, truth, valid)
        metrics["nominal"] = score(data, truth, domain, np.broadcast_to(joint_flow.PRIOR, truth.shape), valid)
        if sigma == design.PRIMARY:
            # Remove only the initial measurement error in a conditional diagnostic.
            exact = replace(data, measured=data.velocities)
            for tag in ("solo", "cooperative", "profile_pool", "known_flow_all"):
                metrics[tag+"_clean_start"] = score(exact, truth, domain, candidates[tag][ix], ok)
        if sigma != 0.:
            diagnostic[name] = diagnostics(t[ix], h[ix], data, pred, ix, metrics, truth[0, 0])
        for tag, m in metrics.items():
            methods[name+"_"+tag] = summarize(m)
    if verify:
        batch = extract(data.history, t[::4], domain, sigma, factor, "frozen")
        ref = feedback_control.evaluate(data, truth, batch, domain, sigma, factor)
        for route in ROUTES:
            for tag in ("solo", "cooperative", "point", "mirrored"):
                k = route+"_"+tag
                for f in (*METRICS, "n", "n5"):
                    if not np.isclose(methods[k][f], ref[k][f], atol=1e-12, rtol=1e-10):
                        raise ValueError(f"Step 4.3 disagreement at {k}, {f}.")
    return methods, diagnostic


def add_counts(counts, arm, sigma, diagnostic):
    for r, groups in diagnostic.items():
        table = counts.setdefault(arm, {}).setdefault(str(sigma), {}).setdefault(r, {})
        for label, fields in groups.items():
            row = table.setdefault(label, {})
            for k, v in fields.items():
                row[k] = row.get(k, 0)+v


def study_scene(runs, plan, a, audit):
    domain = Domain.from_plan(plan)
    results, counts = [], {}
    for arm in design.ARMS:
        for s in design.SIGMAS:
            for repeat in range(1 if s == 0. else design.REPEATS):
                data = Evaluation.from_run(runs[arm], plan, a["seed"], s, repeat)
                truth = truth_for(a["parameters"][arm], data.hulls)
                if not len(truth):
                    raise ValueError("Empty scored arm.")
                methods, diagnostic = evaluate(data, truth, domain, s, audit["factor"][str(s)],
                                               verify=(s == design.PRIMARY and repeat == 0))
                if len({(v["n"], v["n5"]) for v in methods.values()}) != 1 or not methods["B_solo"]["n5"]:
                    raise ValueError("Unpaired or empty forecast mask.")
                results.append(dict(arm=arm, sigma=s, methods=methods))
                add_counts(counts, arm, s, diagnostic)
    return dict(cells=collapse_repeats(results), counts=counts, measurements=len(results))


def check_receipt(path, i, key, sha):
    receipt = read_json(path)
    check = receipt.pop("sha256")
    if (digest(receipt) != check or receipt["index"] != i or receipt["key"] != key or receipt["source"] != sha
            or receipt["measurements"] != len(design.ARMS)*(1+3*design.REPEATS)
            or len(receipt["cells"]) != len(design.ARMS)*len(design.SIGMAS)
            or {(r["arm"], r["sigma"]) for r in receipt["cells"]} !=
            {(a, s) for a in design.ARMS for s in design.SIGMAS}):
        raise ValueError(f"Receipt mismatch at {path}.")
    return receipt


def run(folder, out, follow):
    plan, audit = protocol(folder)
    key = digest(audit)
    if out.parent != OUTPUT_ROOT.resolve() or out == folder or folder.parent != OUTPUT_ROOT.resolve():
        raise ValueError("Separate source and analysis directories required.")
    with writer_lock(out):
        marker = out/"protocol.json"
        if not marker.exists() and any(p.name != "study.lock" for p in out.iterdir()):
            raise ValueError("Use an empty study directory.")
        publish(marker, audit)
        done = {}
        while len(done) < design.COUNT:
            before = len(done)
            for a in plan["assignments"]:
                i = a["index"]
                path = folder/f"scene_{i:03d}.json.gz"
                if i in done or not path.exists():
                    continue
                sha = file_sha(path)
                receipt = out/f"scene_{i:03d}.json"
                if not receipt.exists():
                    runs = design.read_panel(path, audit["collection"], a, plan["horizon"])
                    body = dict(key=key, source=sha, index=i, **study_scene(runs, plan, a, audit))
                    publish(receipt, dict(**body, sha256=digest(body)))
                check_receipt(receipt, i, key, sha)
                done[i] = sha
                print(f"Scored {len(done)}/{design.COUNT} paired scenes ({i:03d})", flush=True)
            if len(done) == before:
                if not follow:
                    raise ValueError("Missing paired trajectories. Use --follow during collection.")
                sleep(8)
        manifest = folder/"collection.json"
        while follow and not manifest.exists():
            sleep(4)
        observed = read_json(manifest)
        if (observed["registration"] != audit["collection"] or len(observed["scenes"]) != design.COUNT
                or {s["index"]: s["sha256"] for s in observed["scenes"]} != done):
            raise ValueError("Collection receipt differs from scored inputs.")
        publish(out/"complete.json", dict(key=key, collection_sha=file_sha(manifest), scenes=len(done)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=design.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--follow", action="store_true", help="Process completed scenes as each file appears")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.execute:
        run(args.source.resolve(), args.output.resolve(), args.follow)
    else:
        plan, audit = protocol(args.source.resolve())
        print(f"Checked {plan['count']} independent geometries, protocol {digest(audit)}.")


if __name__ == "__main__":
    main()
