"""Causal replay, calibration on separate scenes and single-vehicle error metrics."""
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from tools.check_ch4_motion_identification import motion_samples
from .estimators import Domain, History, conditional_set, constrained


WINDOWS = (8, 16, 24, 32, 48, None)
FORGETTING = (.95, .98, .995, 1.)
SIGMAS = (0., .001, .005, .01)
MINIMUMS = (4, 8, 12, 16)
PERIODS = (1, 2, 4)
IDENTIFIERS = ("flow", "drag", "thrust")
PRIOR = np.array([.1, 1., 1.])
SEED = 20261212
STRIDE = 5
TARGET = .95


def window_name(w):
    return str(w) if w is not None else "all"


@dataclass
class Evaluation:
    history: History
    times: np.ndarray
    hulls: np.ndarray
    velocities: np.ndarray
    positions: np.ndarray
    measured: np.ndarray
    filtered: np.ndarray
    free: np.ndarray
    phases: np.ndarray
    weak: np.ndarray

    @classmethod
    def from_run(cls, run, plan, scene, sigma, repeat):
        rows, dt = run["records"], plan["dt"]
        x, y, free = motion_samples(rows, dt, plan["rho"])
        if not np.allclose(run["base_drag"], [.10, .12, .14, .16]):
            raise ValueError("Unexpected role order or nominal drag.")
        position = np.array([r["position_m"] for r in rows])[:, :, :2]
        true = np.array([rows[0]["velocity_before_mps"]] + [r["velocity_after_mps"] for r in rows])[:, :, :2]
        # One reading per (scene, replicate, time, hull, axis), shared across
        # arms, methods and noise amplitudes. Keep the real D2 trajectory fixed.
        rng = np.random.default_rng(np.random.SeedSequence([SEED, scene, repeat]))
        noise = sigma*rng.standard_normal(true.shape)
        x[..., 1] -= noise[:-1]
        y += np.diff(noise, axis=0)/dt
        history = History(x, y, free, run["base_drag"])
        # Coprime stride rotates through all offsets of update periods 2 and 4.
        sampled = np.arange(8, len(rows), STRIDE)
        index, hulls = np.nonzero(free[sampled])
        times = sampled[index]
        phases = np.array([r["phase"] for r in rows])[times]
        recent = history.solve(times, hulls, window=24)
        weak = ~recent.supported | (recent.condition >= 30.)
        return cls(history, times, hulls, true, position, true+noise, x[..., 0], free, phases, weak)

    def prediction_errors(self, domain, values):
        """Propagate measured initial velocity, then predicted position and velocity.

        Subsequent commands are the held-out recorded input sequence. Future
        states are used only for scoring. Stop scoring across contact or clipping.
        """
        t, a = self.times, self.hulls
        v = self.measured[t, a].copy()
        p = self.positions[t, a].copy()
        beta, k, s = values.T
        d = self.history.d0[a]*k
        keep = np.ones(len(t), dtype=bool)
        results = {}
        with np.errstate(over="ignore", invalid="ignore"):
            for step in range(5):
                keep &= t + step < len(self.free)
                i = np.minimum(t + step, len(self.free)-1)
                keep &= self.free[i, a]
                water = beta[:, None]*np.stack([np.sin(.25*p[:, 1]), np.cos(.22*p[:, 0])], axis=1)
                v += domain.dt*s[:, None]*self.filtered[i, a]
                v -= domain.dt*d[:, None]*(v-water)
                p += domain.dt*v
                if step in (0, 4):
                    norm = np.linalg.norm(v-self.velocities[i+1, a], axis=1)
                    if not np.all(np.isfinite(norm[keep])):
                        raise FloatingPointError("Non-finite held-out velocity prediction.")
                    results[f"v{step+1}_mps"] = np.where(keep, norm, np.nan)
        return results


def truth_for(params, hulls):
    return np.column_stack((np.full(len(hulls), params["beta"]),
                            np.asarray(params["drag"])[hulls], np.asarray(params["thrust"])[hulls]))


def calibrate(observations, domain):
    """Use only calibration labels, never the tuning or holdout trajectories."""
    scores = defaultdict(list)
    for _, _, sigma, data, truth in observations:
        t, a = data.times, data.hulls
        actual = domain.encode(truth, data.history.d0[a])
        for window in WINDOWS:
            fit = data.history.solve(t, a, window=window)
            scales = data.history.coefficient_scales(fit, t, a, window, domain, sigma)
            z = np.max(np.abs(fit.coef-actual) / scales, axis=1)
            scores[sigma, window].extend(z[fit.supported])
    factors = {}
    for key, values in scores.items():
        if not values:
            raise ValueError(f"No supported calibration estimates for {key}.")
        # The quantile is a development target, not an out-of-sample guarantee.
        factors[key] = max(1., float(np.quantile(values, TARGET, method="higher")))
    return factors


def score(data, truth, domain, values, supported, intervals=None):
    lo, hi = domain.bounds.T
    supported = supported & np.isfinite(values).all(axis=1)
    values = np.where(supported[:, None], values, PRIOR)
    errors = np.abs(truth-values)
    bad = ~np.all((values >= lo-1e-6) & (values <= hi+1e-6), axis=1)
    out = dict(available=supported, bad_or_unavailable=bad | ~supported,
               nmae=(errors/(hi-lo)).mean(axis=1), **data.prediction_errors(domain, values))
    for j, name in enumerate(IDENTIFIERS):
        out[name+"_mae"] = errors[:, j]
    if intervals is not None:
        encoded = domain.encode(truth, data.history.d0[data.hulls])
        joint = ((encoded >= intervals.coef_lower) & (encoded <= intervals.coef_upper)).all(axis=1)
        inside = (truth >= intervals.lower-1e-12) & (truth <= intervals.upper+1e-12)
        width = (intervals.upper-intervals.lower)/(hi-lo)
        out.update(empty=intervals.empty, joint_with_prior=joint, joint_valid=np.where(supported, joint, np.nan),
                   width=width.mean(axis=1))
        for j, name in enumerate(IDENTIFIERS):
            out[name+"_coverage"] = np.where(supported, inside[:, j], np.nan)
            out[name+"_width"] = width[:, j]
    return out


def summarize(metrics, mask=None):
    selected = metrics if mask is None else {k: v[mask] for k, v in metrics.items()}
    if not len(selected["available"]):
        return None
    out = dict(n=len(selected["available"]), n5=int(np.isfinite(selected["v5_mps"]).sum()))
    for key, values in selected.items():
        valid = np.isfinite(values)
        out[key] = float(values[valid].mean()) if valid.any() else None
    return out


def slices(data, metrics):
    """Diagnostic subgroups are fixed before evaluating parameter errors."""
    t, h = data.times, data.hulls
    groups = {"weak_24": data.weak, "regular_24": ~data.weak,
              "early_8_23": t < 24, "middle_24_47": (t >= 24) & (t < 48), "late_48_plus": t >= 48,
              "search_before": (h < 3) & (data.phases == "search"),
              "standby": (h == 3) & (data.phases == "search"),
              "executor_after": (h == 3) & np.isin(data.phases, ["approach", "capture"]),
              "finder_after": (h < 3) & np.isin(data.phases, ["approach", "capture"])}
    for i in range(4):
        groups[f"hull_{i}"] = h == i
    return {k: summarize(metrics, m) for k, m in groups.items() if m.any()}


def peer_opportunity(data, domain, sigma, window, factor):
    """Offline diagnostic only. No peer information enters any point estimate.

    At the receiver's decision, count peers with a much narrower marginal
    current range. Peer eligibility ends at t-1, before the next transition.
    """
    t, h = data.times, data.hulls
    times, lookup = np.unique(t, return_inverse=True)
    ends = np.repeat(times, 4)
    hulls = np.tile(np.arange(4), len(times))
    fit = data.history.solve(ends, hulls, window=window)
    scales = data.history.coefficient_scales(fit, ends, hulls, window, domain, sigma)
    region = conditional_set(fit, domain, scales, factor)
    widths = (region.upper[:, 0]-region.lower[:, 0]) / (domain.flow[1]-domain.flow[0])
    available = region.valid & data.free[ends-1, hulls]
    peers = np.where(available, widths, np.inf).reshape(-1, 4)[lookup]
    peers[np.arange(len(t)), h] = np.inf
    local = widths.reshape(-1, 4)[lookup, h]
    wide = local >= .5
    narrower = peers.min(axis=1) <= local-.2
    return dict(wide_flow=float(wide.mean()), peer_opportunity=float(np.mean(wide & narrower)))


def evaluate(data, truth, domain, sigma, factors):
    """Fixed grid of method comparisons and a one-factor sensitivity study."""
    t, a = data.times, data.hulls
    results = {}

    def add(name, values, support, interval=None, *, detailed=False):
        metrics = score(data, truth, domain, values, support, interval)
        entry = summarize(metrics)
        if detailed:
            entry["groups"] = slices(data, metrics)
        results[name] = entry

    add("nominal", np.broadcast_to(PRIOR, truth.shape), np.ones(len(t), dtype=bool), detailed=True)
    for window in WINDOWS:
        label = window_name(window)
        fit = data.history.solve(t, a, window=window)
        raw = domain.decode(fit.coef, fit.d0)
        add("OLS_"+label, raw, fit.supported, detailed=window == 24)
        bounded = constrained(fit, domain)
        add("CLS_"+label, bounded, fit.supported, detailed=window in (24, None))
        scales = data.history.coefficient_scales(fit, t, a, window, domain, sigma)
        interval = conditional_set(fit, domain, scales, factors[sigma, window])
        add("SET_"+label, interval.point, interval.valid, interval, detailed=window in (24, None))
        if window in (24, None):
            results["SET_"+label].update(peer_opportunity(data, domain, sigma, window, factors[sigma, window]))
        if window == 24:
            for n in MINIMUMS[1:]:
                add(f"CLS_24_min{n}", bounded, fit.supported & (fit.count >= n))
        if window is None:
            # Unit-forgetting information RLS is exactly cumulative OLS.
            results["RLS_1"] = results["OLS_all"]
    for rate in FORGETTING[:-1]:
        fit = data.history.solve(t, a, forgetting=rate)
        add(f"RLS_{rate:g}", domain.decode(fit.coef, fit.d0), fit.supported, detailed=rate == .995)
    for period in PERIODS[1:]:
        fit = data.history.solve(t - t % period, a, window=24)
        add(f"CLS_24_every{period}", constrained(fit, domain), fit.supported)
    return results


def compare(observations, domain, factors):
    start = perf_counter()
    rows = []
    for scene, arm, sigma, data, truth in observations:
        if len(data.times):
            results = evaluate(data, truth, domain, sigma, factors)
            rows.append(dict(scene=scene, arm=arm, sigma=sigma, methods=results))
    return rows, perf_counter()-start
