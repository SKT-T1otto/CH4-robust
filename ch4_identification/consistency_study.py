"""Matched, frozen Step 4.5 replay. Run independent geometry separately."""
import argparse
from pathlib import Path
from time import sleep

import numpy as np
import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import consistency_collect as design, consistent_flow, consistency_replay as replay, joint_flow
from .benchmark import Evaluation, score, summarize, truth_for
from .consistency_collect import ROUTES, CONDITIONS, ARMS, BURST
from .estimators import Domain
from .study import average

OUT = design.OUTPUT.with_name(design.OUTPUT.name+"_scores")
METRICS = ("flow_mae", "drag_mae", "thrust_mae", "v1_mps", "v5_mps", "nmae")
SLICES = ("all", "before", "during", "after")


def protocol(source):
    plan = read_json(source/"registration.json")
    previous, frozen, catalog = design.sources()
    if plan != design.registration(previous, frozen, catalog, plan["assignments"]):
        raise ValueError("Input registration differs from the Step 4.5 design.")
    config = dict(schema="ch4.identification45.study.v1", registration=digest(plan),
                  code={p.name: file_sha(p) for p in map(Path, [__file__, consistent_flow.__file__,
                                                               replay.__file__])},
                  methods=list(replay.METHODS), conditions=list(CONDITIONS), slices=list(SLICES),
                  metrics=list(METRICS), reference=consistent_flow.REFERENCE,
                  persistence="two consecutive same-sign conflicts with new receiver support",
                  variance="minimal donor variance inflation to reach reference residual",
                  primary=plan["primary"], training_updates=0)
    for k in ("factor", "window", "threshold", "wide", "gap"):
        config[k] = frozen[k]
    return plan, config


def counts(result, bad, ix, times, scored):
    """Labels used only after all methods have committed their points."""
    f = result.decisions
    affected = bad[ix]
    checked = f.usable[ix]
    blocked = f.blocked[ix]
    lowered = checked & (f.weight[ix] < 1.-1e-12)
    masks = (np.ones(len(ix), bool), times < BURST[0],
             (times >= BURST[0]) & (times < BURST[1]), times >= BURST[1])
    out = {}
    for label, keep in zip(SLICES, masks):
        row = dict(n=int(keep.sum()), peer=int(checked[keep].any(axis=1).sum()),
                   fallback=int(f.fallback[ix][keep].sum()), any_block=int(blocked[keep].any(axis=1).sum()),
                   reduced=int(lowered[keep].any(axis=1).sum()),
                   information_fraction=float(f.peer_fraction[ix][keep].sum()))
        for key, mask in (("fault", affected), ("clean", ~affected)):
            for action, x in (("eligible", checked), ("reduced", lowered), ("blocked", blocked)):
                row[key+"_"+action] = int(np.count_nonzero((x & mask)[keep]))
        for route, models in scored.items():
            for name in ("profile_pool", "profile_solo", "robust", "suppression_only"):
                values = models[name]["v5_mps"][keep]
                row[route+"_"+name] = float(np.nansum(values))
                row["n5"] = int(np.isfinite(values).sum())
        out[label] = row
    return out


def reference(data, domain, sigma, factor, outputs):
    """Match the original 4.4 formulas point by point, before using labels."""
    _, _, old = joint_flow.infer(data.history, data.measured, data.positions, data.filtered,
                                  data.free, domain, sigma, factor)
    for route in ROUTES:
        for mode, pairs in (("clean", [("profile_solo", "profile_solo"), ("profile_pool", "profile_pool"),
                                      ("interval_solo", "solo"), ("interval", "cooperative")]),
                            ("all_reflected", [("profile_pool", "profile_mirrored"), ("interval", "mirrored")])):
            for tag, before in pairs:
                np.testing.assert_allclose(outputs[mode].points[route][tag], old[route].values[before],
                                           atol=1e-10, rtol=1e-10)


def evaluate(data, truth, domain, sigma, factor, index, *, verify=False):
    local = replay.prepare(data.history, data.measured, data.positions, data.filtered, data.free,
                           domain, sigma, factor)
    ix = ((data.times-8)//5)*4+data.hulls
    if not (len(ix) and np.array_equal(local.t[ix], data.times) and np.array_equal(local.h[ix], data.hulls)):
        raise ValueError("Unmatched schedule.")
    outputs, masks = {}, {}
    for condition in CONDITIONS:
        inbox, peers, bad = replay.transmissions(local, condition, index)
        outputs[condition] = replay.estimate(local, inbox, peers, sigma)
        masks[condition] = bad
    if verify:
        reference(data, domain, sigma, factor, outputs)
    # Missing messages give exactly the appropriate local control.
    for r in ROUTES:
        m = outputs["missing"].points[r]
        for method in ("profile_pool", "robust", "suppression_only"):
            np.testing.assert_array_equal(m[method], m["profile_solo"])
        np.testing.assert_array_equal(m["interval"], m["interval_solo"])
        for method in replay.METHODS:
            # Before the burst, all inputs and causal estimates coincide.
            pre = local.t < BURST[0]
            np.testing.assert_array_equal(outputs["clean"].points[r][method][pre],
                                          outputs["burst"].points[r][method][pre])
    methods, diagnostics = {}, {}
    for mode, result in outputs.items():
        scored = {}
        for route, p in result.points.items():
            valid = local.receivers[route].fit.supported[ix]
            vals = {k: score(data, truth, domain, v[ix], valid) for k, v in p.items()}
            scored[route] = vals
            methods.setdefault(mode, {})[route] = {k: summarize(x) for k, x in vals.items()}
        diagnostics[mode] = counts(result, masks[mode], ix, data.times, scored)
    return methods, diagnostics


def scene(runs, a, plan, config):
    cells, measurements = [], 0
    domain = Domain.from_plan(plan)
    for arm in ARMS:
        for s in design.SIGMAS:
            repeats, sums = [], {}
            for repeat in range(1 if s == 0. else design.REPEATS):
                data = Evaluation.from_run(runs[arm], plan, a["seed"], s, repeat)
                truth = truth_for(a["parameters"][arm], data.hulls)
                methods, diag = evaluate(data, truth, domain, s, config["factor"][str(s)], a["index"],
                                         verify=(s == design.PRIMARY and repeat == 0))
                repeats.append(methods)
                measurements += 1
                for mode, groups in diag.items():
                    for label, fields in groups.items():
                        row = sums.setdefault(mode, {}).setdefault(label, {})
                        for k, v in fields.items():
                            row[k] = row.get(k, 0)+v
            cells.append(dict(arm=arm, sigma=s, methods=average(repeats), diagnostics=sums))
    return dict(cells=cells, measurements=measurements)


def check_receipt(path, i, key, sha):
    receipt = read_json(path)
    check = receipt.pop("sha256")
    if (digest(receipt) != check or receipt["index"] != i or receipt["key"] != key or receipt["source"] != sha
            or receipt["measurements"] != len(ARMS)*(1+(len(design.SIGMAS)-1)*design.REPEATS)
            or len(receipt["cells"]) != len(ARMS)*len(design.SIGMAS)
            or {(r["arm"], r["sigma"]) for r in receipt["cells"]} !=
            {(a, s) for a in ARMS for s in design.SIGMAS}):
        raise ValueError(f"Receipt mismatch at {path}.")
    for cell in receipt["cells"]:
        methods = cell["methods"]
        if (set(methods) != set(CONDITIONS)
                or any(set(routes) != set(ROUTES) for routes in methods.values())
                or any(set(m) != set(replay.METHODS) for v in methods.values() for m in v.values())):
            raise ValueError("Incomplete methods.")
        sizes = {(x["n"], x["n5"]) for v in methods.values() for m in v.values() for x in m.values()}
        if len(sizes) != 1 or not next(iter(sizes))[1]:
            raise ValueError("Unequal or empty method masks.")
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
                    runs = design.read_panel(path, audit["registration"], a, plan["horizon"])
                    body = dict(key=key, source=sha, index=i, **scene(runs, a, plan, audit))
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
        if (observed["registration"] != audit["registration"] or len(observed["scenes"]) != design.COUNT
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
