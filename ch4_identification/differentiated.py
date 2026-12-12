"""Step 3.1. Resolve physical parameter departures with frozen Step 3 shrinkage.

All point proposals use the original cumulative CLS. A second, noise-aware
regression is used solely to detect departures along physical directions.
"""
from dataclasses import dataclass

import numpy as np

from .adaptive import ROUNDING_MPS, MIN_COUNT
from .benchmark import PRIOR
from .estimators import History


def innovations(measured, position, filtered, free, domain, d0):
    """Causal Cholesky transform of each hull's free velocity increments.

    At nominal drag the measurement contribution is e[j+1] - a*e[j].
    A missing row breaks the tridiagonal chain. Each new block starts
    with the original diagonal. Same transform on X and y, no future rows.
    """
    dt = domain.dt
    field = np.stack((np.sin(.25*position[..., 1]), np.cos(.22*position[..., 0])), axis=-1)
    x = dt*np.stack((filtered, -measured[:-1], field), axis=-1)
    rows = np.concatenate((x, np.diff(measured, axis=0)[..., None]), axis=-1)
    a = 1.-dt*np.asarray(d0)
    previous = np.zeros_like(a)
    for j in range(len(rows)):
        link = previous * free[j]
        diagonal = np.sqrt(1 + a*a - link*link)
        if j:
            rows[j] += link[:, None, None]*rows[j-1]
        rows[j] /= diagonal[:, None, None]
        rows[j, ~free[j]] = 0.
        previous = free[j]*a/diagonal
    return History(rows[..., :3], rows[..., 3], free, d0)


def departures(white, t, h, domain, sigma, factor):
    """Profile all other coefficients out of each nominal equality.

    With coefficients (u, d, w), nominal flow means w-beta0*d=0,
    nominal drag d=d0, nominal thrust u+dt*s0*d=s0. For a row c, the
    increase in profiled quadratic loss is (c b - target)^2/(c G^-1 c').
    """
    if not (np.isfinite(sigma) and sigma >= 0 and np.isfinite(factor) and factor > 0):
        raise ValueError("Invalid noise scale or frozen calibration.")
    fit = white.solve(t, h, minimum=MIN_COUNT)
    beta, k, s = PRIOR
    c = np.array([[0., -beta, 1.], [0., 1., 0.], [1., domain.dt*s, 0.]])
    target = np.broadcast_to([0., 0., s], fit.coef.shape).copy()
    target[:, 1] = k*fit.d0
    variance = np.einsum("ij,njk,ik->ni", c, fit.inverse, c)
    z = np.zeros_like(fit.coef)
    ok = fit.supported
    scale = sigma + ROUNDING_MPS*np.sqrt(2*fit.count[ok])
    z[ok] = np.abs(fit.coef[ok] @ c.T - target[ok]) / (
        factor*scale[:, None]*np.sqrt(variance[ok]))
    if not np.isfinite(z).all():
        raise ArithmeticError("Non-finite conditional departure.")
    return z, ok


def feasible_slice(proposed, region, d0, domain):
    """Keep requested drag if feasible, then condition both other parameters on it.

    Independent clipping to three marginal intervals could leave the joint
    coefficient box. Empty/unsupported boxes impose only physical bounds.
    """
    low, high = domain.bounds.T
    point = np.clip(proposed, low, high)
    point[:, 1] = np.clip(point[:, 1], region.lower[:, 1], region.upper[:, 1])
    d = point[:, 1]*d0
    for col, coef, divisor in ((0, 2, d), (2, 0, 1.-domain.dt*d)):
        if np.any(divisor <= 0):
            raise ValueError("Invalid drag in a physical slice.")
        lo = np.maximum(low[col], region.coef_lower[:, coef]/divisor)
        hi = np.minimum(high[col], region.coef_upper[:, coef]/divisor)
        if np.any(lo > hi+1e-10):
            raise ArithmeticError("Empty slice of a valid conditional set.")
        point[:, col] = np.clip(point[:, col], lo, hi)
    b = domain.encode(point, d0)
    if not (np.isfinite(point).all() and np.all(b >= region.coef_lower-1e-10)
            and np.all(b <= region.coef_upper+1e-10)):
        raise ArithmeticError("Proposal outside the physical coefficient set.")
    return point


@dataclass
class Estimate:
    points: np.ndarray
    weights: np.ndarray
    corrected: np.ndarray


def estimate(evidence, white, t, h, domain, sigma, factor, threshold, region):
    """Evaluate one fixed structural comparison. No selection or label input.

    A is unmodified. A_slice and profile_shared isolate the effects of the
    slice and of the departure statistic. B and C differ only in grouping.
    """
    ix = t-1, h
    ordinary, alpha = evidence.estimate(threshold)
    weights = np.repeat(alpha[ix][:, None], 3, axis=1)
    variants = {"A": Estimate(ordinary[ix], weights, np.zeros(len(t), bool))}
    z, supported = departures(white, t, h, domain, sigma, factor)
    multiplier = np.exp2(evidence.information[ix]*evidence.advantage[ix])
    shared = np.broadcast_to(z.max(axis=1, keepdims=True), z.shape)
    pair = z.copy()
    pair[:, 1:] = z[:, 1:].max(axis=1, keepdims=True)

    def add(name, w):
        proposal = PRIOR + w*(evidence.cls[ix]-PRIOR)
        point = feasible_slice(proposal, region, white.d0[h], domain)
        adjusted = np.max(np.abs(point-proposal), axis=1) > 1e-10
        variants[name] = Estimate(point, w, adjusted)

    add("A_slice", weights)
    for name, departure in (("profile_shared", shared), ("B", pair), ("C", z)):
        w = np.clip(2*departure*multiplier[:, None]/threshold - 1., 0., 1.)
        ok = supported & evidence.supported[ix]
        add(name, np.where(ok[:, None], w, weights))
    return variants
