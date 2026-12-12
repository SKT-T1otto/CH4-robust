"""Independent scalar reconstruction and optional causal context export, Step 4.5."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np
import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import consistency_collect as design, consistency_replay as replay, consistency_context, feedback_audit
from .benchmark import Evaluation, PRIOR
from .consistency_study import OUT, ROUTES, CONDITIONS, check_receipt, protocol
from .estimators import Domain


def reconstruct(local, free, scenario, mode):
    """No use of vectorized packets, inbox construction, or fusion functions."""
    rx = local.receivers["profile_shared"]
    white = rx.white
    ok = white.supported & rx.region.valid
    info, deviation = np.zeros(len(ok)), np.zeros(len(ok))
    b0 = np.array([0., -.1, 1.])
    d = np.clip(white.coef[:, 1], white.d0*.85, white.d0*1.2)
    for j in np.flatnonzero(ok):
        info[j] = d[j]**2/(b0 @ np.linalg.solve(white.gram[j], b0))
        deviation[j] = (white.coef[j] @ b0)/d[j]
    center = .10+deviation
    blocked = np.zeros((len(ok), 4), bool)
    influence = np.zeros_like(blocked, float)
    prior_sign, prior_block, count = {}, {}, {}
    for j, (end, hull) in enumerate(zip(local.t, local.h)):
        total, weighted = info[j], deviation[j]*info[j]
        for peer in range(4):
            pos = j-hull+peer
            pair = (hull, peer)
            if (hull == peer or not ok[pos] or not ok[j] or not free[end-1, peer] or mode == "missing"):
                prior_sign[pair], prior_block[pair] = 0, False
                continue
            x = deviation[pos]
            if (mode == "all_reflected" or (mode == "one_reflected" and peer == scenario//2 % 4)
                    or (mode == "burst" and 28 <= end < 68)):
                x = -x
            if mode == "common_bias":
                x += .020 if (scenario+scenario//4) % 2 else -.020
            c = np.array([0., -(.10+x), 1.])
            scale2 = (.005 + 2e-7*np.sqrt(2*end))**2
            variance = scale2*(c @ np.linalg.solve(white.gram[j], c))/d[j]**2
            other = scale2/info[pos]
            residual = (c @ white.coef[j])/d[j]
            cutoff = 1.959963984540054
            conflict = abs(residual) > cutoff*np.sqrt(variance+other)
            sign = np.sign(residual) if conflict else 0
            latch = conflict and sign == prior_sign.get(pair, 0) and (
                count.get(pair, 0) < white.count[j] or prior_block.get(pair, False))
            prior_sign[pair], prior_block[pair], count[pair] = sign, latch, white.count[j]
            blocked[j, peer] = latch
            if latch:
                continue
            alpha = min(1., other/max(other, residual**2/cutoff**2-variance))
            influence[j, peer] = alpha
            total += info[pos]*alpha
            weighted += info[pos]*alpha*x
        if total > 0.:
            center[j] = .1+weighted/total
    return center, influence, blocked


def recalculate(rx, center):
    active = rx.region.valid & rx.white.supported
    base = rx.estimate.points.copy()
    amp = .1+rx.estimate.weights[:, 0]*(center-.1)
    base[active, 0] = np.clip(amp, rx.region.lower[:, 0], rx.region.upper[:, 0])[active]
    check = feedback_audit.profile_loss(rx.white, rx.region, rx.estimate.weights, active, base, base[:, 0], rx.domain)
    check[~rx.fit.supported] = PRIOR
    return check


def audit(source, folder):
    plan, config = protocol(source)
    dom = Domain.from_plan(plan)
    key = digest(config)
    if (read_json(folder/"complete.json")["key"] != key or config != read_json(folder/"protocol.json")
            or design.PRIMARY != feedback_audit.NOISE):
        raise ValueError("Inconsistent study.")
    q = config["factor"][str(design.PRIMARY)]
    worst_weight = worst_point = worst_mean = 0.
    n = n5 = blocked = 0
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("scene", "mode", "t", "hull", *consistency_context.FIELDS))
    for i, a in enumerate(plan["assignments"]):
        path = source/f"scene_{i:03d}.json.gz"
        runs = design.read_panel(path, config["registration"], a, 400)
        run = runs["interior"]
        summary = check_receipt(folder/f"scene_{i:03d}.json", i, key, file_sha(path))
        ref, = [c for c in summary["cells"] if c["arm"] == "interior" and c["sigma"] == .005]
        scores = []
        for rep in range(design.REPEATS):
            data = Evaluation.from_run(run, plan, a["seed"], .005, rep)
            local = replay.prepare(data.history, data.measured, data.positions, data.filtered,
                                   data.free, dom, .005, q)
            candidates = []
            for mode in CONDITIONS:
                center, influence, expected = reconstruct(local, data.free, i, mode)
                inbox, peers, _ = replay.transmissions(local, mode, i)
                result = replay.estimate(local, inbox, peers, .005)
                np.testing.assert_array_equal(result.decisions.blocked, expected)
                worst_weight = max(worst_weight, float(np.max(np.abs(result.decisions.weight-influence))))
                blocked += int(expected.sum())
                for r in ROUTES:
                    rx = local.receivers[r]
                    check = recalculate(rx, center)
                    actual = result.points[r]["robust"].copy()
                    actual[~rx.fit.supported] = PRIOR
                    worst_point = max(worst_point, float(np.max(np.abs(check-actual))))
                    candidates.append(check)
                if rep == 0:
                    context = consistency_context.context(local, result, ROUTES[0])
                    for t in context.ends:
                        for h, values in enumerate(context.at(t)):
                            writer.writerow((i, mode, int(t), h, *values))
            mask, times, errors = feedback_audit.scores(run["records"], run["base_drag"],
                                                        a["parameters"]["interior"], a["seed"], rep,
                                                        np.stack(candidates, axis=1))
            np.testing.assert_array_equal(times, data.times)
            np.testing.assert_array_equal(local.h[mask], data.hulls)
            scores.append(errors)
        totals = np.concatenate(scores)
        n += len(totals)
        n5 += int(np.isfinite(totals[:, 0, -1]).sum())
        for j, group in enumerate(np.nanmean(totals, axis=0)):
            ref_m = ref["methods"][CONDITIONS[j//2]][ROUTES[j%2]]["robust"]
            worst_mean = max(worst_mean, *(abs(ref_m[k]-v) for k, v in zip(feedback_audit.FIELDS, group)))
        if (i+1) % 4 == 0:
            print(f"Checked {i+1} scenes, all message modes and both routes.", flush=True)
    if worst_mean > 1e-7 or worst_point > 1e-7 or worst_weight > 1e-8:
        raise ArithmeticError(f"Scalar disagreement: {worst_weight}, {worst_point}, {worst_mean}.")
    target = folder/"report"
    target.mkdir(exist_ok=True)
    csv_path = target/"context.csv"
    content = buffer.getvalue().encode("utf-8-sig")
    if not csv_path.exists() or csv_path.read_bytes() != content:
        with csv_path.open("xb") as stream:
            stream.write(content)
    result = dict(key=key, code={p.name: file_sha(p) for p in map(Path, [__file__, consistency_context.__file__])},
                  context=file_sha(csv_path), scores=n, forecasts=n5, blocked_slots=blocked, weight=worst_weight,
                  max_parameter=worst_point, max_metric=float(worst_mean))
    publish(target/"audit.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=design.OUTPUT)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    src, out = args.source.resolve(), args.input.resolve()
    if (src.parent != OUTPUT_ROOT.resolve() or out.parent != src.parent or (out/"report").resolve().parent != out):
        parser.error("Use the Step 4.5 study in work/ch4.")
    if args.execute:
        torch.set_num_threads(1)
        audit(src, out)
