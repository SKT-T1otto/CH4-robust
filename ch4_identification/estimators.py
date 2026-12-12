"""Horizontal single-hull identification from causal command and velocity histories.

No optimizer receives episode parameters. For effective drag d = d0*k, the
three regression coefficients are ((1-dt*d)*s, d, d*beta). Physical bounds
are linear inequalities in these coordinates.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Domain:
    dt: float
    flow: tuple
    drag: tuple
    thrust: tuple

    @classmethod
    def from_plan(cls, plan):
        bounds = plan["physical_design"]
        flow = bounds["beta_m_per_s"]
        if bounds["primary_law"] != "linear" or not min(flow) > 0:
            raise ValueError("The solver needs the linear relative-water law and a positive flow range.")
        return cls(plan["dt"], (min(flow), max(flow)), tuple(bounds["per_vehicle_drag_range"]),
                   tuple(bounds["per_vehicle_horizontal_thrust_range"]))

    @property
    def bounds(self):
        return np.array([self.flow, self.drag, self.thrust])

    def encode(self, values, d0):
        beta, k, s = values.T
        d = k * d0
        return np.column_stack(((1 - self.dt*d)*s, d, d*beta))

    def decode(self, b, d0):
        push, d, current = b.T
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.column_stack((current/d, d/d0, push/(1 - self.dt*d)))


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def matvec(a, b):
    return np.einsum("...ij,...j->...i", a, b)


@dataclass
class Fit:
    gram: np.ndarray
    inverse: np.ndarray
    coef: np.ndarray
    count: np.ndarray
    supported: np.ndarray
    condition: np.ndarray
    d0: np.ndarray


class History:
    """Each design row has two horizontal components. Never pool hulls."""

    def __init__(self, features, response, free, d0):
        self.d0 = np.asarray(d0)
        x = np.where(free[..., None, None], features, 0.)
        y = np.where(free[..., None], response, 0.)
        self.gram = x.swapaxes(-1, -2) @ x
        self.rhs = np.einsum("tahi,tah->tai", x, y)
        self.count = self.prefix(free.astype(int))
        # Consecutive velocity differences share a reading at the middle time.
        cross = x[1:].swapaxes(-1, -2) @ x[:-1]
        self.links = self.prefix(cross + cross.swapaxes(-1, -2))
        self.total = self.prefix(self.gram)
        self.force = self.prefix(self.rhs)

    @staticmethod
    def prefix(values):
        zero = np.zeros_like(values[:1])
        return np.concatenate([zero, np.cumsum(values, axis=0)])

    def solve(self, ends, hulls, *, window=None, forgetting=1., minimum=4):
        """The last available transition at decision t is t-1. RLS uses information form."""
        if not 0 < forgetting <= 1 or (window is not None and (window < 1 or forgetting != 1.)):
            raise ValueError("Choose either a positive trailing window or recursive forgetting.")
        if np.any(ends < 1) or np.any(ends > len(self.gram)):
            raise ValueError("Invalid history boundary.")
        starts = np.zeros_like(ends) if window is None else np.maximum(0, ends-window)
        count = self.count[ends, hulls] - self.count[starts, hulls]
        if forgetting == 1.:
            gram = self.total[ends, hulls] - self.total[starts, hulls]
            rhs = self.force[ends, hulls] - self.force[starts, hulls]
        else:
            # G_t = lambda*G_(t-1) + X_t^T X_t, with zero initial information.
            # Stepping the clock across invalid rows still discounts old evidence.
            g = np.zeros_like(self.gram[0])
            f = np.zeros_like(self.rhs[0])
            gs = np.empty_like(self.gram)
            fs = np.empty_like(self.rhs)
            for t in range(len(self.gram)):
                g = forgetting*g + self.gram[t]
                f = forgetting*f + self.rhs[t]
                gs[t], fs[t] = g, f
            gram, rhs = gs[ends-1, hulls], fs[ends-1, hulls]
        eig = np.linalg.eigvalsh(gram)
        # Avoid solving numerically singular normal equations. Retain the
        # unsupported rows in the denominator of all availability metrics.
        ok = (count >= minimum) & (eig[:, 0] > np.maximum(1e-12, eig[:, -1]*1e-10))
        condition = np.sqrt(np.maximum(0., eig[:, -1]) / np.maximum(1e-20, eig[:, 0]))
        inverse = np.linalg.inv(np.where(ok[:, None, None], gram, np.eye(3)))
        return Fit(gram, inverse, matvec(inverse, rhs), count, ok, condition, self.d0[hulls])

    def coefficient_scales(self, fit, ends, hulls, window, domain, sigma):
        """Propagate shared velocity errors to coefficient scale, then calibrate empirically."""
        starts = np.zeros_like(ends) if window is None else np.maximum(0, ends-window)
        links = self.links[ends-1, hulls] - self.links[starts, hulls]
        diagonal = np.diagonal(fit.inverse, axis1=1, axis2=2)
        lagged = np.einsum("nij,nji->ni", fit.inverse @ links, fit.inverse)
        variances = []
        for k in domain.drag:
            decay = (1 - domain.dt*fit.d0*k)[:, None]
            variances.append((1 + decay**2)*diagonal - decay*lagged)
        variance = np.maximum(0., np.maximum(*variances))
        # A floor for single-precision simulator rounding, also present at N0.
        rounding = 2e-7*np.sqrt(2*fit.count[:, None]*diagonal)
        return (sigma*np.sqrt(variance) + rounding) / domain.dt


def constrained(fit, domain):
    """Exact physical least squares by active faces of the 3-D polytope.

    Fix either, both or neither of the two multiplier faces, then optimize
    drag along that subspace, including its two endpoints. This differs from
    clipping three independent unconstrained parameter estimates.
    """
    values = domain.decode(fit.coef, fit.d0)
    lo, hi = domain.bounds.T
    needs = fit.supported & ~np.all((values >= lo) & (values <= hi), axis=1)
    if not needs.any():
        return values
    initial, gram = fit.coef[needs], fit.gram[needs]
    d0 = fit.d0[needs]
    best = np.full(len(d0), np.inf)
    solution = np.empty_like(initial)
    for s, beta in product((None, *domain.thrust), (None, *domain.flow)):
        candidate = initial.copy()
        metric = fit.inverse[needs]
        faces = []
        if s is not None:
            faces.append((np.array([1., domain.dt*s, 0.]), s))
        if beta is not None:
            faces.append((np.array([0., -beta, 1.]), 0.))
        for normal, offset in faces:
            direction = matvec(metric, normal)
            slope = direction / dot(direction, normal)[:, None]
            candidate += slope * (offset - dot(candidate, normal))[:, None]
            metric = metric - slope[:, :, None]*direction[:, None, :]
        d = candidate[:, 1]
        bounded = np.clip(d, d0*domain.drag[0], d0*domain.drag[1])
        candidate += metric[:, :, 1] * ((bounded-d)/metric[:, 1, 1])[:, None]
        parameters = domain.decode(candidate, d0)
        feasible = np.all((parameters >= lo-1e-7) & (parameters <= hi+1e-7), axis=1)
        diff = candidate - initial
        cost = dot(diff, matvec(gram, diff))
        take = feasible & (cost < best)
        solution[take] = parameters[take]
        best[take] = cost[take]
    if not np.all(np.isfinite(best)):
        raise ArithmeticError("No feasible constrained estimate.")
    values[needs] = np.clip(solution, lo, hi)
    return values


@dataclass
class ConditionalSet:
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    coef_lower: np.ndarray
    coef_upper: np.ndarray
    valid: np.ndarray
    empty: np.ndarray


def conditional_set(fit, domain, scales, quantile):
    """Intersect a calibrated coefficient box with all physical inequalities.

    Marginal limits are projections. They must not be sampled independently.
    An empty intersection or insufficient information returns the full prior.
    """
    radius = scales * quantile
    lower, upper = fit.coef - radius, fit.coef + radius
    u_lo, d_lo, w_lo = lower.T
    u_hi, d_hi, w_hi = upper.T
    b0, b1 = domain.flow
    s0, s1 = domain.thrust
    dt = domain.dt
    left = np.maximum.reduce([d_lo, fit.d0*domain.drag[0], w_lo/b1, (1-u_hi/s0)/dt])
    right = np.minimum.reduce([d_hi, fit.d0*domain.drag[1], w_hi/b0, (1-u_lo/s1)/dt])
    empty = fit.supported & (left > right)
    valid = fit.supported & ~empty
    left = np.where(valid, left, fit.d0*domain.drag[0])
    right = np.where(valid, right, fit.d0*domain.drag[1])
    low = np.column_stack([np.maximum(b0, w_lo/right), left/fit.d0, np.maximum(s0, u_lo/(1-dt*left))])
    high = np.column_stack([np.minimum(b1, w_hi/left), right/fit.d0, np.minimum(s1, u_hi/(1-dt*right))])
    # Choose a jointly feasible center on the middle drag slice.
    d = (left + right)/2
    beta = (np.maximum(b0, w_lo/d) + np.minimum(b1, w_hi/d))/2
    thrust = (np.maximum(s0, u_lo/(1-dt*d)) + np.minimum(s1, u_hi/(1-dt*d)))/2
    point = np.column_stack([beta, d/fit.d0, thrust])
    low[~valid], high[~valid] = domain.bounds.T
    point[~valid] = (b0+b1)/2, 1., 1.
    lower[~valid], upper[~valid] = -np.inf, np.inf
    return ConditionalSet(point, low, high, lower, upper, valid, empty)
