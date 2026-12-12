"""Offline CTDE diagnostic context. No changes to observations, actor, replay or rewards."""
from dataclasses import dataclass

import numpy as np

from .benchmark import PRIOR, STRIDE

FIELDS = ("beta_mps", "drag_multiplier", "thrust_multiplier", "local_beta_span_mps",
          "peer_precision_fraction", "eligible_sources", "blocked_sources", "fallback", "supported")


@dataclass(frozen=True)
class Context:
    ends: np.ndarray
    values: np.ndarray
    default: np.ndarray

    def at(self, step):
        """Return [4, 9] at decision step using only estimates already completed."""
        if not isinstance(step, (int, np.integer)) or step < 0:
            raise ValueError("Nonnegative integer step required.")
        j = np.searchsorted(self.ends, step, side="right")-1
        if j < 0 or step-self.ends[j] >= STRIDE:
            return self.default.copy()
        return self.values[j].copy()


def context(local, result, route):
    """Return causal diagnostic features for each hull. Never read the scoring mask."""
    rx = local.receivers[route]
    f = result.decisions
    support = rx.region.valid & rx.white.supported
    width = rx.region.upper[:, 0]-rx.region.lower[:, 0]
    fallback = f.fallback.astype(float)
    rows = np.column_stack((result.points[route]["robust"], width, f.peer_fraction, f.usable.sum(1),
                            f.blocked.sum(1), fallback, support.astype(float)))
    default = np.array([*PRIOR, rx.domain.flow[1]-rx.domain.flow[0], 0., 0., 0., 0., 0.])
    rows[~support] = default
    times = local.t[::4].copy()
    if (not np.array_equal(local.t, np.repeat(times, 4)) or not np.isfinite(rows).all()
            or not np.array_equal(local.h, np.tile(np.arange(4), len(times)))):
        raise ValueError("Bad causal context alignment.")
    return Context(times, rows.reshape(len(times), 4, len(FIELDS)), np.tile(default, (4, 1)))
