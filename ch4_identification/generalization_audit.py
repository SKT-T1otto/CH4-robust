"""Independent label and propagation audit on the Step 4.4 interior test cases."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import read_json, file_sha

from . import feedback_audit, generalization_collect as design, joint_flow
from .benchmark import Evaluation, PRIOR
from .estimators import Domain
from .generalization_study import OUT, ROUTES, protocol, check_receipt


TAGS = ("solo", "cooperative", "all_fresh", "profile_solo", "profile_pool")


def check_projection(r, t, h, free):
    """Scalar reconstruction, receiver by receiver. No inbox or combine() calls."""
    rx = r.receiver
    low = rx.region.lower[:, 0]
    high = rx.region.upper[:, 0]
    widths = (high-low)/(.15-.05)
    expected = rx.estimate.points[:, 0].copy()
    encoded = rx.domain.encode(rx.estimate.points, rx.fit.d0)
    below = rx.region.coef_lower
    above = rx.region.coef_upper
    for i, end in enumerate(t):
        hull = h[i]
        indices = [i-hull+j for j in range(4) if j != hull]
        peers = [j for j in indices if free[end-1, h[j]] and rx.region.valid[j] and widths[i] >= .5
                 and widths[j] <= widths[i]-.2]
        if (not peers or not rx.region.valid[i] or np.any(encoded[i] < below[i]-1e-12)
                or np.any(encoded[i] > above[i]+1e-12)):
            continue
        d = encoded[i, 1]
        left = max([below[i, 2]/d]+[low[j] for j in [i]+peers])
        right = min([above[i, 2]/d]+[high[j] for j in [i]+peers])
        if left <= right+1e-12:
            expected[i] = max(left, min(right, expected[i]))
    np.testing.assert_allclose(expected, r.values["cooperative"][:, 0], rtol=0., atol=1e-12)


def run(source, out):
    plan, config = protocol(source)
    index = read_json(source/"collection.json")
    key = digest(config)
    report = out/"report"
    if read_json(out/"complete.json")["key"] != key or (report.resolve().parent != out):
        raise ValueError("Wrong test panel.")
    dom = Domain.from_plan(plan)
    checked = n = n5 = 0
    worst = 0.
    sigma = design.PRIMARY
    q = config["factor"][str(sigma)]
    for a in plan["assignments"]:
        i = a["index"]
        raw = source/f"scene_{i:03d}.json.gz"
        sha = file_sha(raw)
        if index["scenes"][i]["sha256"] != sha:
            raise ValueError("Stale source panel.")
        cases = design.read_panel(raw, config["collection"], a, plan["horizon"])
        receipt = check_receipt(out/f"scene_{i:03d}.json", i, key, sha)
        ref = {row["arm"]: row["methods"] for row in receipt["cells"] if row["sigma"] == sigma}
        for arm in design.INTERIOR:
            run = cases[arm]
            by_route = {r: [] for r in ROUTES}
            for rep in range(design.REPEATS):
                data = Evaluation.from_run(run, plan, a["seed"], sigma, rep)
                t, h, estimates = joint_flow.infer(data.history, data.measured, data.positions, data.filtered,
                                                    data.free, dom, sigma, q)
                for route, r in estimates.items():
                    check_projection(r, t, h, data.free)
                    candidates = np.stack([r.values[k] for k in TAGS], axis=1)
                    candidates[~r.receiver.fit.supported] = PRIOR
                    keep, scored, errors = feedback_audit.scores(run["records"], run["base_drag"], a["parameters"][arm],
                                                                  a["seed"], rep, candidates)
                    if not np.array_equal(scored, data.times) or not np.array_equal(h[keep], data.hulls):
                        raise ValueError("Different command support.")
                    by_route[route].append(errors)
            for route, groups in by_route.items():
                x = np.concatenate(groups)
                for tag, numbers in zip(TAGS, np.nanmean(x, axis=0)):
                    original = ref[arm][route+"_"+tag]
                    if (original["n"] != len(x) or original["n5"] != np.isfinite(x[:, 0, -1]).sum()):
                        raise ValueError("Forecast support differs.")
                    worst = max(worst, *(abs(float(v)-original[k]) for k, v in zip(feedback_audit.FIELDS, numbers)))
            checked += 1
            n += len(x)
            n5 += int(np.isfinite(x[:, 0, -1]).sum())
        if (i+1) % 4 == 0:
            print(f"Matched {checked} held-out interior episodes.", flush=True)
    if worst > 1e-12 or checked != design.COUNT*len(design.INTERIOR):
        raise ValueError(f"Independent reconstruction differed by {worst}.")
    result = dict(study_key=key, script=file_sha(Path(__file__)), sigma=sigma, methods=list(TAGS), episodes=checked,
                  routes=list(ROUTES), scores=n, forecasts=n5, max_abs=worst)
    report.mkdir(exist_ok=True)
    publish(report/"audit.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=design.OUTPUT)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.source.resolve().parent != OUTPUT_ROOT.resolve() or args.input.resolve().parent != OUTPUT_ROOT.resolve():
        parser.error("Use work/ch4 run directories.")
    if args.execute:
        torch.set_num_threads(1)
        run(args.source.resolve(), args.input.resolve())
