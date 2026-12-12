"""Step 4.3. Private hull refitting with the public amplitude held at its Step 4.2 point.

The only new information supplied to the loss is a pair of amplitude bounds.
There is no peer propulsion estimate, target motion or future command here.
"""
from dataclasses import dataclass

import numpy as np

from .benchmark import PRIOR


EPS = 1e-10  # numerical feasibility tolerance in regression coordinates
MODES = ("point", "wide", "feedback", "raw_wide", "raw_feedback")


def worst_loss(x, gram, coef, lower, upper):
    """Worst residual relative to the unrestricted fit, for candidates [row, candidate, (u,d)]."""
    u, d = x[..., 0], x[..., 1]
    losses = []
    for beta in (lower, upper):
        diff = np.stack((u, d, d*beta[:, None]), axis=-1) - coef[:, None, :]
        losses.append(np.einsum("nki,nij,nkj->nk", diff, gram, diff))
    return np.maximum(*losses)


def minimax(gram, coef, lower, upper, dmin, dmax, umin, umax, domain):
    """Exact two-variable convex minimax solver over the feasible hull polygon.

    For x=(u,d), b=(u,d,beta*d), endpoint losses are convex quadratics.
    Their difference factors as 2*(upper-lower)*d times an affine function.
    Since d>0 its zero line divides the polygon into at most two cells.
    Each cell minimum is stationary in its interior, on a line, or at
    a vertex. Enumerate those candidates for both losses and score the max.
    """
    if (np.any(lower > upper+EPS) or np.any(dmin <= 0.) or np.any(dmin > dmax+EPS)
            or np.any(umin > umax+EPS) or np.any(domain.dt*dmax >= 1.)):
        raise ValueError("Invalid positive-drag hull polygon or flow interval.")
    n = len(gram)
    if n == 0:
        return np.empty((0, 2))
    dt = domain.dt
    s0, s1 = domain.thrust
    # First six rows are inequalities normal @ x <= offset. Last is the equal-loss line.
    normals = np.empty((n, 7, 2))
    normals[:, :6] = [(0., -1.), (0., 1.), (-1., 0.), (1., 0.),
                      (-1., -dt*s0), (1., dt*s1)]
    rhs = np.einsum("nij,nj->ni", gram, coef)
    normals[:, 6, 0] = gram[:, 2, 0]
    normals[:, 6, 1] = gram[:, 2, 1] + .5*(lower+upper)*gram[:, 2, 2]
    offset = np.column_stack((-dmin, dmax, -umin, umax, np.full(n, -s0), np.full(n, s1), rhs[:, 2]))
    norm = np.linalg.norm(normals, axis=2)
    norm = np.where(norm > 0., norm, 1.)
    normals /= norm[..., None]
    offset /= norm
    candidates = []
    for beta in (lower, upper):
        # Restricted normal equations at a single flow endpoint.
        g00 = gram[:, 0, 0]
        g01 = gram[:, 0, 1]+beta*gram[:, 0, 2]
        g11 = gram[:, 1, 1]+2*beta*gram[:, 1, 2]+beta**2*gram[:, 2, 2]
        det = g00*g11-g01*g01
        if np.any(det <= 0.):
            raise ArithmeticError("Singular supported endpoint loss.")
        inv = np.stack((g11, -g01, -g01, g00), axis=1).reshape(n, 2, 2)/det[:, None, None]
        f = np.column_stack((rhs[:, 0], rhs[:, 1]+beta*rhs[:, 2]))
        center = np.einsum("nij,nj->ni", inv, f)
        candidates.append(center[:, None, :])
        direction = normals @ inv
        distance = np.einsum("nki,ni->nk", normals, center)-offset
        denom = np.sum(normals*direction, axis=2)
        scale = np.divide(distance, denom, out=np.zeros_like(distance), where=denom > 0.)
        candidates.append(center[:, None, :]-scale[..., None]*direction)

    i, j = np.triu_indices(7, k=1)
    a, b = normals[:, i, 0], normals[:, i, 1]
    c, d = normals[:, j, 0], normals[:, j, 1]
    det = a*d-b*c
    numer = np.stack((d*offset[:, i]-b*offset[:, j], a*offset[:, j]-c*offset[:, i]), axis=-1)
    vertices = np.divide(numer, det[..., None], out=np.zeros_like(numer),
                         where=np.abs(det[..., None]) > np.finfo(float).eps)
    candidates.append(vertices)
    x = np.concatenate(candidates, axis=1)
    feasible = (x @ normals[:, :6].swapaxes(1, 2) <= offset[:, None, :6]+EPS).all(axis=2)
    # Exclude unbounded intersections before evaluating squared residuals.
    value = worst_loss(np.where(feasible[..., None], x, 0.), gram, coef, lower, upper)
    value = np.where(feasible, value, np.inf)
    if not np.isfinite(value.min(axis=1)).all():
        raise ArithmeticError("No feasible endpoint minimizer.")
    return x[np.arange(n), np.argmin(value, axis=1)]


@dataclass
class Refit:
    points: dict
    active: np.ndarray
    corrected: dict


def refit(fit, white_fit, region, weights, fused, accepted, domain, modes=MODES):
    """Feed back a *single* fused interval without modifying either history.

    The same acceptance mask, final beta, hull weights and feasibility rules
    apply across modes. The wide comparator retains the local loss interval.
    All proposals fall back to Step 4.2 if either regression lacks support.
    """
    if not modes or not set(modes).issubset(MODES):
        raise ValueError("Unknown feedback comparator.")
    point = fused.points
    if (point.shape != weights.shape or point.shape != (len(accepted), 3)
            or not np.isfinite(weights).all() or np.any((weights < 0.) | (weights > 1.))
            or not np.array_equal(fit.d0, white_fit.d0)):
        raise ValueError("Misaligned hull data or invalid frozen weights.")
    active = accepted & region.valid & fit.supported & white_fit.supported
    out = {mode: point.copy() for mode in modes}
    corrections = {mode: np.zeros(len(point), dtype=bool) for mode in modes}
    if not active.any():
        return Refit(out, active, corrections)
    idx = np.flatnonzero(active)
    beta = point[idx, 0]
    d0 = fit.d0[idx]
    local_lo, local_hi = region.lower[idx, 0], region.upper[idx, 0]
    lo, hi = fused.lower[idx], fused.upper[idx]
    if (not np.isfinite([lo, hi, beta]).all() or np.any(beta <= 0.) or np.any(lo < local_lo-EPS)
            or np.any(hi > local_hi+EPS) or np.any(beta < lo-EPS) or np.any(beta > hi+EPS)):
        raise ValueError("Public feedback must nest in the local amplitude interval and contain its point.")
    # Feasibility of the final reported point at exactly the same beta as Step 4.2.
    cmin, cmax = region.coef_lower[idx], region.coef_upper[idx]
    dmin = np.maximum(region.lower[idx, 1]*d0, cmin[:, 2]/beta)
    dmax = np.minimum(region.upper[idx, 1]*d0, cmax[:, 2]/beta)
    if np.any(dmin > dmax+EPS):
        raise ArithmeticError("Accepted Step 4.2 point has no feasible drag.")
    dmax = np.maximum(dmin, dmax)
    intervals = dict(point=(beta, beta), wide=(local_lo, local_hi), feedback=(lo, hi))
    # Solve the matched interval and point comparisons together.
    which = [fit if mode.startswith("raw_") else white_fit for mode in modes]
    boxes = [intervals[mode.removeprefix("raw_")] for mode in modes]
    x = minimax(np.concatenate([f.gram[idx] for f in which]),
                np.concatenate([f.coef[idx] for f in which]),
                np.concatenate([box[0] for box in boxes]), np.concatenate([box[1] for box in boxes]),
                *(np.tile(v, len(modes)) for v in (dmin, dmax, cmin[:, 0], cmax[:, 0])), domain)
    for mode, optimum in zip(modes, np.split(x, len(modes))):
        u, d = optimum.T
        hull = np.column_stack((d/d0, u/(1.-domain.dt*d)))
        # Preserve the route's frozen pre-slice shrinkage, then restore the
        # coefficient constraints at the fixed Step 4.2 amplitude.
        request = PRIOR[1:] + weights[idx, 1:]*(hull-PRIOR[1:])
        drag = np.clip(request[:, 0]*d0, dmin, dmax)
        k = drag/d0
        multiplier = 1.-domain.dt*drag
        smin = np.maximum(domain.thrust[0], cmin[:, 0]/multiplier)
        smax = np.minimum(domain.thrust[1], cmax[:, 0]/multiplier)
        s = np.clip(request[:, 1], smin, smax)
        out[mode][idx, 1] = k
        out[mode][idx, 2] = s
        corrections[mode][idx] = np.max(np.abs(out[mode][idx, 1:]-request), axis=1) > EPS
        actual = domain.encode(out[mode][idx], d0)
        if (not np.isfinite(actual).all() or np.any(actual < cmin-EPS) or np.any(actual > cmax+EPS)
                or np.any(out[mode][idx] < domain.bounds[:, 0]-EPS)
                or np.any(out[mode][idx] > domain.bounds[:, 1]+EPS)):
            raise ArithmeticError("Invalid private parameters after feedback.")
    return Refit(out, active, corrections)
