"""Exploratory paired control: refit every valid local slice with or without peer data."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import adaptive, differentiated
from .adaptive_report import contrast, DRAWS, SEED
from .benchmark import STRIDE, score, summarize
from .estimators import conditional_set, Domain
from .feedback_study import (DEFAULT_RUN, ENDPOINTS, FIELDS, OUTPUT, REPEATS, ROUTES, TAU,
                             load_scene, originals, protocol)
from .flow_fusion import combine, replay_inbox, Result
from .hull_feedback import refit
from .study import collapse_repeats, HOLDOUT, mean_by_cell, observations


def local_only(history, measured, positions, filtered, free, domain, sigma, factor):
    """No messages, delivery indicators, scenario ID, labels or future scoring mask."""
    ends = np.arange(8, len(history.gram), STRIDE)
    t, h = np.repeat(ends, 4), np.tile(np.arange(4), len(ends))
    fit = history.solve(t, h)
    scales = history.coefficient_scales(fit, t, h, None, domain, sigma)
    region = conditional_set(fit, domain, scales, factor)
    evidence = adaptive.build_evidence(history, domain, sigma, factor)
    white = differentiated.innovations(measured, positions, filtered, free, domain, history.d0)
    local = differentiated.estimate(evidence, white, t, h, domain, sigma, factor, TAU, region)
    whitened = white.solve(t, h)
    solo = {}
    for name in ROUTES:
        e = local[name]
        own = Result(e.points, region.lower[:, 0], region.upper[:, 0])
        solo[name] = refit(fit, whitened, region, e.weights, own, region.valid, domain, ("point",))
    return t, h, fit, whitened, region, local, solo


def evaluate(data, truth, batch, domain, sigma, factor):
    t, h, fit, white, region, local, solo = local_only(
        data.history, data.measured, data.positions, data.filtered, data.free, domain, sigma, factor)
    if not np.array_equal(t[::4], batch.ends):
        raise ValueError("Different decision schedule.")
    inbox = replay_inbox(batch, t, h, domain)
    ix = batch.indices(data.times, data.hulls)[0]*4+data.hulls
    methods = {}
    for name in ROUTES:
        e = local[name]
        points = {"solo": solo[name].points["point"]}
        for reflect, all_name, gated in ((False, "cooperative", "point"), (True, "mirrored", "mirrored_point")):
            decision, fusion = combine(e.points, fit.d0, region, inbox, domain, reflect=reflect, controls=False)
            fused = fusion["intersection"]
            # Both members of the pair refit on exactly the same local support.
            full = refit(fit, white, region, e.weights, fused, region.valid, domain, ("point",))
            if not np.array_equal(full.active, solo[name].active):
                raise ValueError("Unpaired refit schedule.")
            paired = full.points["point"]
            unchanged = np.abs(fused.points[:, 0]-e.points[:, 0]) <= 1e-12
            if not np.allclose(paired[unchanged], points["solo"][unchanged], atol=1e-9, rtol=0.):
                raise ValueError("Message changed an identical point loss.")
            points[all_name] = paired
            points[gated] = np.where(decision.accepted[:, None], paired, e.points)
        for tag, values in points.items():
            metrics = score(data, truth, domain, values[ix], fit.supported[ix])
            methods[name+"_"+tag] = summarize(metrics)
    return methods


def study(folder):
    plan, config = protocol()
    domain = Domain.from_plan(plan)
    if read_json(folder / "protocol.json") != config:
        raise ValueError("Mismatched feedback protocol.")
    scenes, grid = [], {}
    for i in HOLDOUT:
        reference, batches = originals(i, config)
        primary = load_scene(folder, i, digest(config), reference)
        check = {(c["arm"], c["sigma"]): c["methods"] for c in primary}
        count, rows = Counter(), []
        for _, arm, sigma, data, truth in observations(DEFAULT_RUN, plan, [i], REPEATS):
            batch = batches[arm, sigma, count[arm, sigma]]
            count[arm, sigma] += 1
            m = evaluate(data, truth, batch, domain, sigma, config["factor"][str(sigma)])
            rows.append(dict(arm=arm, sigma=sigma, methods=m))
        cells = collapse_repeats(rows)
        for cell in cells:
            case = cell["arm"], cell["sigma"]
            for name in ROUTES:
                tag = name+"_point"
                for k in FIELDS:
                    if not np.isclose(cell["methods"][tag][k], check[case][tag][k], atol=1e-12, rtol=1e-10):
                        raise ValueError("Failed to reproduce the gated point refit.")
            grid.setdefault(case, []).append(cell["methods"])
        scenes.append(dict(index=i, cells=cells))
        print(f"Verified local controls and original point scores in scene {i:03d}.", flush=True)
    draws = np.random.default_rng(SEED).integers(len(HOLDOUT), size=(DRAWS, len(HOLDOUT)))
    pairs = {}
    for (arm, sigma), rows in grid.items():
        cell = pairs.setdefault(arm, {}).setdefault(str(sigma), {})
        for r in ROUTES:
            a, b = r+"_cooperative", r+"_solo"
            cell[r] = {k: contrast(np.array([m[a][k]-m[b][k] for m in rows]), draws)
                       for k in (*ENDPOINTS, "flow_mae", "nmae")}
    return dict(key=digest(config), script=file_sha(Path(__file__)), exploratory=True, scenes=scenes,
                holdout=mean_by_cell([s["cells"] for s in scenes]), cooperative_minus_solo=pairs,
                seed=SEED, draws=DRAWS, unit="scene")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=OUTPUT, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = args.input.expanduser().resolve()
    report = (folder / "report").resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or report.parent != folder or not report.is_dir():
        parser.error("Generate the feedback report inside work/ch4 first.")
    if args.execute:
        publish(report / "local_control.json", study(folder))


if __name__ == "__main__":
    main()
