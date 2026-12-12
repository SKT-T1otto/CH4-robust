"""Step 4.1. Public evidence on a shared flow amplitude, without fusion."""
from dataclasses import dataclass

import numpy as np

from .estimators import conditional_set


WIDE = .5
WIDTH_GAP = .2


@dataclass(frozen=True)
class FlowPacket:
    """An interval uses the sender's own transitions 0 through end-1.

    run is an opaque replay identifier. Source is the zero-based hull index.
    No position, local water velocity, vehicle parameter or ground truth.
    """
    run: str
    source: int
    end: int
    count: int
    valid: bool
    empty: bool
    fresh: bool
    lower: float
    upper: float

    @property
    def eligible(self):
        return self.valid and self.fresh

    @property
    def identity(self):
        return self.run, self.source, self.end


@dataclass(frozen=True)
class FlowBatch:
    """One run, one column per source, one row per completed prefix."""
    run: str
    ends: np.ndarray
    count: np.ndarray
    valid: np.ndarray
    empty: np.ndarray
    fresh: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def indices(self, t, h):
        i = np.searchsorted(self.ends, t)
        if (np.any(i >= len(self.ends)) or np.any(self.ends[i] != t)
                or np.any(h < 0) or np.any(h >= self.lower.shape[1])):
            raise ValueError("Unknown prefix or hull.")
        return i, h

    def packet(self, end, source):
        ix = self.indices(end, source)
        return FlowPacket(self.run, int(source), int(end), int(self.count[ix]),
                          bool(self.valid[ix]), bool(self.empty[ix]), bool(self.fresh[ix]),
                          float(self.lower[ix]), float(self.upper[ix]))

    def columns(self):
        """Column order mirrors FlowPacket, with run stored once in the index."""
        return dict(ends=self.ends, count=self.count, valid=self.valid, empty=self.empty,
                    fresh=self.fresh, lower=self.lower, upper=self.upper)


def extract(history, ends, domain, sigma, factor, run):
    """Eliminate local thrust and drag by projecting the *joint* feasible set.

    The batch is made on a fixed prefix schedule, independent of whether the
    next step can be scored. Never substitute a full-prior fallback for valid
    outgoing evidence. Freshness uses only the last completed transition.
    """
    ends = np.asarray(ends)
    if (not run or ends.ndim != 1 or not len(ends) or ends.dtype.kind not in "iu"
            or np.any(ends < 1) or np.any(ends > len(history.gram))
            or np.any(ends[1:] <= ends[:-1])):
        raise ValueError("Expected an identified run and increasing completed prefixes.")
    if not (np.isfinite(sigma) and sigma >= 0 and np.isfinite(factor) and factor > 0):
        raise ValueError("Invalid observation scale or calibration.")
    shape = (len(ends), len(history.d0))
    t = np.repeat(ends, shape[1])
    h = np.tile(np.arange(shape[1]), len(ends))
    fit = history.solve(t, h)
    if len(history.gram) < 2:
        scales = np.ones_like(fit.coef)  # insufficient history, always the prior
    else:
        scales = history.coefficient_scales(fit, t, h, None, domain, sigma)
    region = conditional_set(fit, domain, scales, factor)
    fresh = history.count[t, h] > history.count[t-1, h]
    lower, upper = region.lower[:, 0], region.upper[:, 0]
    if (not np.all(np.isfinite([lower, upper])) or np.any(lower > upper+1e-10)
            or np.any(lower < domain.flow[0]-1e-10) or np.any(upper > domain.flow[1]+1e-10)):
        raise ArithmeticError("Bad public interval.")
    items = (fit.count, region.valid, region.empty, fresh, lower, upper)
    return FlowBatch(run, ends.copy(), *(v.reshape(shape).copy() for v in items))


def peers_at(local, received):
    """Filter explicit packet lists within a synchronous diagnostic snapshot.

    This checks provenance only. It does not simulate a communication channel
    or guarantee delivery. Identical retransmissions count once.
    """
    unique = {}
    for p in received:
        if (not p.eligible or p.source == local.source or p.run != local.run
                or p.end != local.end):
            continue
        if p.identity in unique and unique[p.identity] != p:
            raise ValueError("Conflicting copies of a single source and prefix.")
        unique[p.identity] = p
    return tuple(unique.values())


@dataclass
class Opportunity:
    local_valid: np.ndarray
    local_width: np.ndarray
    local_lower: np.ndarray
    local_upper: np.ndarray
    count: np.ndarray
    source: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    gap: np.ndarray
    conflict: np.ndarray

    @property
    def present(self):
        return self.source >= 0


def opportunities(batch, t, h, domain):
    """Step 2 width diagnostic on aligned source columns, with no true labels.

    Return the narrowest such source solely for retrospective scoring.
    No point estimate or receiving interval is changed.
    """
    i, h = batch.indices(t, h)
    r = np.arange(len(i))
    width = (batch.upper-batch.lower)/(domain.flow[1]-domain.flow[0])
    local = width[i, h]
    eligible = (batch.valid & batch.fresh)[i]
    eligible[r, h] = False
    candidates = eligible & (local[:, None] >= WIDE) & (width[i] <= local[:, None]-WIDTH_GAP)
    source = np.argmin(np.where(candidates, width[i], np.inf), axis=1)
    present = candidates.any(axis=1)
    lo, hi = batch.lower[i, h], batch.upper[i, h]
    other_low = np.where(present, batch.lower[i, source], np.nan)
    other_high = np.where(present, batch.upper[i, source], np.nan)
    conflict = present & ((other_low > hi+1e-12) | (other_high < lo-1e-12))
    return Opportunity(batch.valid[i, h], local, lo, hi, candidates.sum(axis=1),
                       np.where(present, source, -1), other_low, other_high,
                       np.where(present, local-width[i, source], np.nan), conflict)
