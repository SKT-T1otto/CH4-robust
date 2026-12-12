"""Step 4.2. Synchronous, one-hop fusion of public flow-amplitude intervals.

Inputs contain the receiver's private estimate and coefficient bounds plus
only public intervals from other hulls. A decision never updates local
history, propulsion, drag, a sender packet or the next decision.
"""
from dataclasses import dataclass

import numpy as np

from .adaptive import MIN_COUNT
from .flow_evidence import WIDTH_GAP, WIDE, peers_at


TOL = 1e-12
METHODS = ("local", "mean", "weighted", "intersection")


@dataclass(frozen=True)
class Inbox:
    """Row-aligned evidence. Column zero is always the receiver."""
    lower: np.ndarray
    upper: np.ndarray
    valid: np.ndarray
    usable: np.ndarray  # peers only, with provenance and freshness checked

    def select(self, domain, *, all_fresh=False, reflect=False):
        span = domain.flow[1]-domain.flow[0]
        width = (self.upper-self.lower)/span
        active = self.usable.copy()
        if not all_fresh:
            active &= (width[:, :1] >= WIDE) & (width <= width[:, :1]-WIDTH_GAP)
        active[:, 0] = False
        if reflect:  # negative control: corrupt peer content, preserving eligibility and widths
            c = sum(domain.flow)
            return np.where(active, c-self.upper, self.lower), np.where(active, c-self.lower, self.upper), active
        return self.lower, self.upper, active


def _checked(lower, upper, valid, usable, domain):
    a, b = domain.flow
    if (not np.isfinite([lower, upper]).all() or np.any(lower > upper + TOL)
            or np.any(lower < a-TOL) or np.any(upper > b+TOL) or np.any(usable[:, 0])):
        raise ValueError("Invalid public flow evidence.")
    return Inbox(lower, upper, valid, usable)


def received(local, packets, domain):
    """A single explicit inbox. Duplicates cannot change a vote or weight."""
    kept = sorted(peers_at(local, packets), key=lambda p: p.source)
    group = [local, *kept]
    for p in group:
        if (p.source not in range(4) or not p.run or p.count < 0 or p.count > p.end
                or (p.valid and (p.empty or p.count < MIN_COUNT))):
            raise ValueError("Inconsistent flow packet metadata.")
    return _checked(np.array([[p.lower for p in group]]), np.array([[p.upper for p in group]]),
                    np.array([local.valid]), np.array([[False]+[True]*len(kept)]), domain)


def replay_inbox(batch, ends, hulls, domain, *, delivered=None):
    """Vectorized equivalent of received() from one run's fixed source columns.

    The offline full-delivery assumption can be restricted by a per-row mask.
    No future validity, clean velocity, role label or true parameter enters.
    """
    idx, h = batch.indices(ends, hulls)
    rows = np.arange(len(idx))
    allowed = (batch.valid & batch.fresh)[idx]
    if delivered is not None:
        if delivered.shape != allowed.shape or delivered.dtype != bool:
            raise ValueError("Expected one delivery bit per row and source.")
        allowed &= delivered
    if (allowed.shape[1] != 4 or np.any(batch.valid[idx] & batch.empty[idx])
            or np.any(batch.valid[idx] & (batch.count[idx] < MIN_COUNT))):
        raise ValueError("Invalid source columns.")
    allowed[rows, h] = False

    def columns(field):
        return np.column_stack([field[idx, h], field[idx]])

    return _checked(columns(batch.lower), columns(batch.upper), batch.valid[idx, h],
                    np.column_stack([np.zeros(len(idx), bool), allowed]), domain)


@dataclass
class Decision:
    sources: np.ndarray
    unavailable: np.ndarray
    outside: np.ndarray
    conflict: np.ndarray
    incompatible: np.ndarray
    accepted: np.ndarray


@dataclass
class Result:
    points: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def _barycenter(invoked, lower, upper, point, weighted):
    """Linear combinations of receiver point and peer midpoints.

    Averaging interval endpoints yields the corresponding interval hull.
    Inverse squared widths are a precision heuristic, not probabilities.
    A zero-width packet takes precedence, with ties averaged.
    """
    use = invoked.copy()
    use[:, 0] = True
    weights = use.astype(float)
    if weighted:
        widths = np.maximum(upper-lower, 0.)
        narrowest = np.min(np.where(use, widths, np.inf), axis=1, keepdims=True)
        ratio = np.divide(narrowest, widths, out=np.ones_like(widths), where=use & (widths > 0))
        weights *= ratio**2
    weights /= weights.sum(axis=1, keepdims=True)
    centers = (lower+upper)/2
    centers[:, 0] = point
    return tuple(np.sum(x*weights, axis=1) for x in (centers, lower, upper))


def combine(points, d0, region, inbox, domain, *, all_fresh=False, reflect=False, controls=True):
    """Compare on the same gate and same accepted receiver decisions.

    Keep local drag and thrust exactly fixed. The interval reports the
    marginal public constraint. The point additionally obeys the receiver's
    coefficient slice at its current drag. If that slice cannot support the
    peers, every sharing method falls back to the untouched local pair.
    """
    lo, hi, active = inbox.select(domain, all_fresh=all_fresh, reflect=reflect)
    if (points.shape != (len(lo), 3) or not np.array_equal(region.valid, inbox.valid)
            or not np.allclose(lo[:, 0], region.lower[:, 0], atol=TOL, rtol=0.)
            or not np.allclose(hi[:, 0], region.upper[:, 0], atol=TOL, rtol=0.)):
        raise ValueError("Receiver interval and joint region disagree.")
    if (not np.isfinite(points).all() or np.any(points < domain.bounds[:, 0]-TOL)
            or np.any(points > domain.bounds[:, 1]+TOL)):
        raise ValueError("Invalid local physical point.")
    count = active.sum(axis=1)
    offered = count > 0
    available = offered & region.valid
    b = domain.encode(points, d0)
    inside = ((b >= region.coef_lower-TOL) & (b <= region.coef_upper+TOL)).all(axis=1)
    ready = available & inside
    low = np.maximum(lo[:, 0], np.max(np.where(active, lo, -np.inf), axis=1))
    high = np.minimum(hi[:, 0], np.min(np.where(active, hi, np.inf), axis=1))
    conflict = ready & (low > high+TOL)
    d = b[:, 1]
    left = np.maximum(low, region.coef_lower[:, 2]/d)
    right = np.minimum(high, region.coef_upper[:, 2]/d)
    incompatible = ready & ~conflict & (left > right+TOL)
    accepted = ready & ~conflict & ~incompatible
    decision = Decision(count, offered & ~region.valid, available & ~inside,
                        conflict, incompatible, accepted)
    result = {"local": Result(points.copy(), lo[:, 0].copy(), hi[:, 0].copy())}

    def update(name, estimate, start, stop):
        value = points.copy()
        value[accepted, 0] = estimate[accepted]
        result[name] = Result(value, np.where(accepted, start, lo[:, 0]),
                              np.where(accepted, np.maximum(start, stop), hi[:, 0]))

    if controls:
        for name in ("mean", "weighted"):
            update(name, *_barycenter(active, lo, hi, points[:, 0], name == "weighted"))
    # Minimum displacement from the local point in the compatible slice.
    update("intersection", np.clip(points[:, 0], left, np.maximum(left, right)), low, high)
    new = domain.encode(result["intersection"].points, d0)
    if np.any(accepted & ((new < region.coef_lower-TOL) | (new > region.coef_upper+TOL)).any(axis=1)):
        raise ArithmeticError("A fused point left its receiver's feasible set.")
    return decision, result
