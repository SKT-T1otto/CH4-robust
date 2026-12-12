"""Secondary Step 4.3 audit on fixed holdout episodes at the primary noise level.

Check the point solver by profiling out u and searching over d independently.
Vary only beta inside the point loss. The gate, output beta, final feasibility
region and shrinkage are identical in both cases. Recompute the scoring masks,
filtered commands and velocity propagation from the raw trajectory.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import adaptive, differentiated
from .benchmark import Evaluation, PRIOR
from .estimators import conditional_set, Domain
from .feedback_study import (ARMS, DEFAULT_RUN, NOISE, OUTPUT, REPEATS, ROUTES, TAU,
                             TOL, infer, originals, protocol)
from .study import HOLDOUT, PRIMARY

FIELDS = ("drag_mae", "thrust_mae", "v1_mps", "v5_mps")
TAGS = ("step42", "wide", "feedback", "point", "local_loss")


def profile_loss(fit, region, weights, active, fixed, amplitude, domain):
    """Independent scalar search. Only the loss sees 'amplitude'."""
    output = fixed.copy()
    if not active.any():
        return output
    g = fit.gram[active]
    c = fit.coef[active]
    d0 = fit.d0[active]
    beta = amplitude[active]
    beta42 = fixed[active, 0]
    lo, hi = region.coef_lower[active], region.coef_upper[active]
    lower = np.maximum(d0*region.lower[active, 1], lo[:, 2]/beta42)
    upper = np.minimum(d0*region.upper[active, 1], hi[:, 2]/beta42)
    if np.any(lower > upper+1e-10):
        raise ValueError("Invalid reference slice.")
    dt = domain.dt

    def feasible(u, d):
        scale = 1.-dt*d
        return np.clip(u, np.maximum(lo[:, 0], domain.thrust[0]*scale),
                       np.minimum(hi[:, 0], domain.thrust[1]*scale))

    def objective(d):
        u = c[:, 0]-(g[:, 0, 1]*(d-c[:, 1])+g[:, 0, 2]*(beta*d-c[:, 2]))/g[:, 0, 0]
        u = feasible(u, d)
        diff = np.column_stack((u, d, beta*d))-c
        return np.einsum("ni,nij,nj->n", diff, g, diff), u

    left, right = lower, upper
    for _ in range(64):
        a, b = (2.*left+right)/3., (left+2.*right)/3.
        take_left = objective(a)[0] <= objective(b)[0]
        left, right = np.where(take_left, left, a), np.where(take_left, b, right)
    d = .5*(left+right)
    s = objective(d)[1]/(1.-dt*d)
    wk, ws = weights[active, 1:].T
    d = np.clip(d0 + wk*(d-d0), lower, upper)
    output[active, 1] = d/d0
    output[active, 2] = feasible((1.+ws*(s-1.))*(1.-dt*d), d)/(1.-dt*d)
    return output


def scores(records, d0, true, scene, repeat, params):
    """Rebuild noisy initial state, masks and predictions without benchmark.score."""
    n = len(records)
    free = ~np.array([[any(x[h] for x in r["flags"].values()) for h in range(4)] for r in records])
    t = np.repeat(np.arange(8, n, 5), 4)
    h = np.tile(np.arange(4), len(t)//4)
    keep = free[t, h]
    t, h = t[keep], h[keep]
    rng = np.random.default_rng(np.random.SeedSequence([20261212, scene, repeat]))
    eps = NOISE*rng.standard_normal((n+1, 4, 2))
    commands = np.zeros((n, 4, 2))
    for j, r in enumerate(records):
        commands[j] = .15*commands[j-1]+.85*np.array(r["command_mps2"])[:, :2]
    p = np.array([r["position_m"] for r in records])[t, h, :2][:, None, :]
    v = (np.array([r["velocity_before_mps"] for r in records])[t, h, :2]+eps[t, h])[:, None, :]
    target = np.array([r["velocity_after_mps"] for r in records])[:, :, :2]
    beta, k, s = np.moveaxis(params[keep], -1, 0)
    d = (np.asarray(d0)[h, None]*k)[..., None]
    values = [np.abs(k-np.array(true["drag"])[h, None]), np.abs(s-np.array(true["thrust"])[h, None])]
    valid = np.ones(len(h), bool)
    for j in range(5):
        ix = np.minimum(t+j, n-1)
        valid &= (t+j < n) & free[ix, h]
        field = np.stack((np.sin(.25*p[..., 1]), np.cos(.22*p[..., 0])), axis=-1)
        v = (1.-.2*d)*(v+.2*s[..., None]*commands[ix, h, None, :])+.2*d*beta[..., None]*field
        p = p+.2*v
        if j in (0, 4):
            values.append(np.where(valid[:, None], np.linalg.norm(v-target[ix, h, None, :], axis=-1), np.nan))
    return keep, t, np.stack(values, axis=2)


def audit_case(data, batch, plan, config, run, scene, arm, repeat):
    domain = Domain.from_plan(plan)
    q = config["factor"][str(NOISE)]
    hist = data.history
    supported, _, results = infer(hist, data.measured, data.positions, data.filtered, data.free,
                                   batch, domain, NOISE, q)
    t, h = np.repeat(batch.ends, 4), np.tile(np.arange(4), len(batch.ends))
    raw = hist.solve(t, h)
    region = conditional_set(raw, domain, hist.coefficient_scales(raw, t, h, None, domain, NOISE), q)
    white = differentiated.innovations(data.measured, data.positions, data.filtered, data.free, domain, hist.d0)
    fit = white.solve(t, h)
    evidence = adaptive.build_evidence(hist, domain, NOISE, q)
    estimates = differentiated.estimate(evidence, white, t, h, domain, NOISE, q, TAU, region)
    for route, out in results.items():
        p = out.points
        frozen = p["step42"]
        w = estimates[route].weights
        check = profile_loss(fit, region, w, out.active, frozen, frozen[:, 0], domain)
        delta = float(np.abs(p["point"]-check).max())
        if delta > 1e-7:
            raise ArithmeticError(f"Point solve mismatch {delta}.")
        changed = np.abs(frozen[:, 0]-p["local"][:, 0]) > TOL
        # Reuse the identical solution where the amplitude input did not move.
        local = profile_loss(fit, region, w, out.active & changed, frozen, p["local"][:, 0], domain)
        local[~changed] = p["point"][~changed]
        candidates = np.stack([p[tag] for tag in TAGS[:-1]]+[local], axis=1)
        candidates[~supported] = PRIOR
        keep, times, errors = scores(run["records"], run["base_drag"],
                                    plan["assignments"][scene]["parameters"][arm], scene, repeat, candidates)
        if not np.array_equal(t[keep], data.times) or not np.array_equal(h[keep], data.hulls):
            raise ValueError("Scoring support mismatch.")
        same = (out.active & ~changed)[keep]
        changed_hull = np.any(np.abs(p["feedback"]-p["wide"]) > 1e-10, axis=1)[keep]
        yield route, delta, errors, times, same, changed_hull, out.active[keep]


def means(errors):
    return {tag: dict(zip(FIELDS, np.nanmean(errors[:, j], axis=0).tolist())) for j, tag in enumerate(TAGS)}


def audit(folder):
    plan, config = protocol()
    if read_json(folder / "protocol.json") != config:
        raise ValueError("Mismatched feedback protocol.")
    source = folder / "report/scenes.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = {(int(r["scene"]), r["condition"], r["method"]): r for r in csv.DictReader(stream)
                    if r["age"] == "all" and float(r["sigma_mps"]) == NOISE}
    rows = []
    grouped = {r: [] for r in ROUTES}
    peak = discrepancy = 0.
    n = n5 = 0
    for scene in HOLDOUT:
        _, batches = originals(scene, config)
        with gzip.open(DEFAULT_RUN / f"scene_{scene:03d}.json.gz") as stream:
            episodes = json.load(stream)["data"]["runs"]
        for arm in ARMS:
            run = episodes[arm]
            cases = {r: [] for r in ROUTES}
            for repeat in range(REPEATS):
                data = Evaluation.from_run(run, plan, scene, NOISE, repeat)
                for r, delta, errors, times, same, narrowed, active in audit_case(
                        data, batches[arm, NOISE, repeat], plan, config, run, scene, arm, repeat):
                    peak = max(peak, delta)
                    cases[r].append(errors)
                    if arm == PRIMARY:
                        grouped[r].append((errors, times, same, narrowed, active))
            for r, repetitions in cases.items():
                scores_all = np.concatenate(repetitions)
                stats = means(scores_all)
                count = len(scores_all)
                count5 = int(np.isfinite(scores_all[:, 0, -1]).sum())
                if r == ROUTES[0]:
                    n += count
                    n5 += count5
                for tag in TAGS[:-1]:
                    expected = csv_rows[scene, arm, r+"_"+tag]
                    if (int(expected["n"]), int(expected["n5"])) != (count, count5):
                        raise ValueError("Number of valid predictions differs.")
                    discrepancy = max(discrepancy, *(abs(float(expected[k])-v) for k, v in stats[tag].items()))
                rows.append(dict(scene=scene, condition=arm, route=r, methods=stats))
        print(f"Checked all primary-noise episodes in scene {scene:03d}.", flush=True)
    if discrepancy > 1e-12:
        raise ArithmeticError(f"Recomputed values differ from CSV by {discrepancy}.")
    counts = {}
    for route, groups in grouped.items():
        errors, times, same, narrowed, active = map(np.concatenate, zip(*groups))
        counts[route] = {}
        for age, mask in (("all", times >= 8), ("8_23", times < 24)):
            subset = mask & same
            counts[route][age] = dict(total=int(mask.sum()), active=int((mask & active).sum()),
                                       same=int(subset.sum()), interval_effect_same=int((subset & narrowed).sum()),
                                       same_n5=int(np.isfinite(errors[subset, 0, -1]).sum()),
                                       pooled_same_beta=means(errors[subset]))
    return dict(key=digest(config), script=file_sha(Path(__file__)), scenes_csv=file_sha(source),
                sigma=NOISE, episodes=len(HOLDOUT)*len(ARMS), n=n, n5=n5, solver_max_abs=peak,
                metric_max_abs=discrepancy, C5_counts=counts, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=OUTPUT, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = args.input.expanduser().resolve()
    report = (folder / "report").resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or report.parent != folder or not (report / "scenes.csv").is_file():
        parser.error("Generate a feedback report inside work/ch4 first.")
    if args.execute:
        results = audit(folder)
        publish(report / "attribution.json", results)
        print({k: v for k, v in results.items() if k not in ("C5_counts", "rows")})


if __name__ == "__main__":
    main()
