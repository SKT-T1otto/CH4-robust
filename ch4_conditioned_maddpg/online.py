"""Causal Step 4.5 at v5 physical decision boundaries, without scenario or plant labels."""
from dataclasses import fields

import numpy as np

from ch4_identification import adaptive, differentiated
from ch4_identification.benchmark import PRIOR, STRIDE
from ch4_identification.consistency_context import FIELDS
from ch4_identification.consistent_flow import fuse
from ch4_identification.estimators import Domain, Fit, History, conditional_set
from ch4_identification.joint_flow import Receiver, messages
from experiments.ch4_work1_recoverability.plant_adapter import RHO


# Frozen Step 4.5 calibration (verified against its receipt in the mechanism run).
FACTORS = {0.: 1., .001: 2.4742464641770936, .005: 3.3519974561658157, .01: 5.34672976021313}
THRESHOLD = .7
DOMAIN = Domain(.2, (.05, .15), (.85, 1.20), (.85, 1.10))
DEFAULT = np.array([*PRIOR, .1, 0., 0., 0., 0., 0.])
START = 8


def matrix(value, shape, *, binary=False):
    a = np.asarray(value)
    if a.shape != shape or (binary and a.dtype != np.bool_):
        raise ValueError(f"Expected shape {shape} and matching type")
    if not binary and (a.dtype.kind not in "fiu" or not np.isfinite(a).all()):
        raise ValueError("Expected finite physical measurements")
    return a.astype(bool if binary else np.float64, copy=True)


class OnlineIdentifier:
    """One mission. reset(v0) then observe(t, p_t, issued_t, v_{t+1}, ...).

    The velocity sensor is read exactly once per boundary. The observer only
    accepts completed rows. Re-solve bounded prefixes every fifth step and
    retain previous donor masks for the frozen persistence rule.
    """
    def __init__(self, base_drag, sigma=.005, route="profile_shared", sharing="robust"):
        self.d0 = matrix(base_drag, (4,))
        if (np.any(self.d0 <= 0.) or np.any(self.d0*DOMAIN.drag[1]*DOMAIN.dt >= 1.)
                or sigma not in FACTORS or route not in ("profile_shared", "B")
                or sharing not in ("solo", "robust")):
            raise ValueError("Invalid dynamics calibration, route or sharing mode")
        self.sigma, self.route, self.sharing = sigma, route, sharing
        self.t = None

    def reset(self, measured_velocity):
        self.velocities = [matrix(measured_velocity, (4, 2))]
        self.positions, self.filtered, self.valid = [], [], []
        self._fits, self._packets, self._delivery = [], [], []
        self.t, self.last_fit = 0, None
        self._context = np.tile(DEFAULT, (4, 1))
        self.current_region = None
        self.active = np.ones(4, bool)
        self.terminal = False
        return self.context

    @property
    def context(self):
        if self.t is None:
            raise RuntimeError("Reset the observer before use")
        return self._context.copy()

    def observe(self, t, position, command, measured_next, free, active, *, terminal=False, delivered=None):
        """Use post-step validity and completion flags, never the next action's mask.

        delivered is [receiver, sender] at a fit tick. Default is the Step 4.5
        same-time centralized training assumption. No actor gets peer inputs.
        """
        if self.t is None or self.terminal or type(t) is not int or t != self.t or t >= 400:
            raise ValueError("Expected next completed physical step in a live v5 mission")
        if type(terminal) is not bool:
            raise TypeError("Terminal flag must be boolean")
        pos = matrix(position, (4, 2))
        cmd = matrix(command, (4, 2))
        vel = matrix(measured_next, (4, 2))
        free, active = (matrix(a, (4,), binary=True) for a in (free, active))
        if np.any(free & ~(active & self.active)):
            raise ValueError("Inactive hulls cannot supply free motion")
        tick = t+1 >= START and (t+1-START) % STRIDE == 0
        if delivered is not None and not tick:
            raise ValueError("Delivery is defined at fit boundaries only")
        allowed = np.ones((4, 4), bool) if delivered is None else matrix(delivered, (4, 4), binary=True)
        previous = self.filtered[-1] if self.filtered else np.zeros_like(cmd)
        self.filtered.append(RHO*previous+(1.-RHO)*cmd)
        self.positions.append(pos)
        self.velocities.append(vel)
        self.valid.append(free)
        self.t, self.active, self.terminal = t+1, active, terminal
        if tick and not terminal:
            self._estimate(allowed)
        self._context[~active] = DEFAULT
        if terminal:
            self._context[:] = DEFAULT
        return self.context

    def _estimate(self, allowed):
        v, p, u, free = map(np.asarray, (self.velocities, self.positions, self.filtered, self.valid))
        field = np.stack([np.sin(.25*p[..., 1]), np.cos(.22*p[..., 0])], axis=-1)
        x = np.stack([u, -v[:-1], field], axis=-1)
        data = History(x, np.diff(v, axis=0)/DOMAIN.dt, free, self.d0)
        t, h = np.full(4, self.t), np.arange(4)
        fit = data.solve(t, h)
        q = FACTORS[self.sigma]
        region = conditional_set(fit, DOMAIN, data.coefficient_scales(fit, t, h, None, DOMAIN, self.sigma), q)
        evidence = adaptive.build_evidence(data, DOMAIN, self.sigma, q)
        white = differentiated.innovations(v, p, u, free, DOMAIN, self.d0)
        local = differentiated.estimate(evidence, white, t, h, DOMAIN, self.sigma, q, THRESHOLD, region)[self.route]
        whitened = white.solve(t, h)
        self._fits.append(whitened)
        self._packets.append(messages(whitened, region.valid, DOMAIN))
        ok = region.valid & free[-1] & self.active
        self._delivery.append(allowed & ok[None, :] & ~np.eye(4, dtype=bool) & (self.sharing == "robust"))
        # Only sufficient statistics of previous fit ticks enter conflict persistence.
        history = Fit(**{f.name: np.concatenate([getattr(r, f.name) for r in self._fits]) for f in fields(Fit)})
        packets = np.stack(self._packets)
        ends = np.arange(START, self.t+1, STRIDE)
        decision = fuse(packets.reshape(-1, 2), packets.repeat(4, axis=0), np.concatenate(self._delivery),
                        history, DOMAIN, ends.repeat(4), np.tile(h, len(ends)), self.sigma)
        beta = PRIOR[0]+local.weights[:, 0]*(decision.protected[-4:]-PRIOR[0])
        points = Receiver(fit, whitened, region, local, DOMAIN).at(beta)
        supported = region.valid & whitened.supported
        self._context = np.column_stack((points, region.upper[:, 0]-region.lower[:, 0],
                                         decision.peer_fraction[-4:], decision.usable[-4:].sum(1),
                                         decision.blocked[-4:].sum(1), decision.fallback[-4:], supported))
        self._context[~supported] = DEFAULT
        if self._context.shape != (4, len(FIELDS)) or not np.isfinite(self._context).all():
            raise ArithmeticError("Invalid causal context")
        self.last_fit, self.current_region = self.t, region
