"""Causal estimators for Step 4.4. No truth arrays or future scoring masks here."""
from dataclasses import dataclass

import numpy as np

from .benchmark import PRIOR, STRIDE
from .estimators import constrained
from .feedback_control import local_only
from .feedback_study import ROUTES
from .flow_evidence import extract, WIDE
from .flow_fusion import replay_inbox, combine, Result, TOL
from .hull_feedback import refit


@dataclass
class Receiver:
    fit: object
    white: object
    region: object
    estimate: object
    domain: object

    def at(self, target, use=None):
        """Refit on the original local schedule. Clip beta to its feasible marginal."""
        reg = self.region
        point = self.estimate.points.copy()
        active = reg.valid & self.white.supported
        if use is not None:
            active = active & use
        clipped = np.clip(target, reg.lower[:, 0], reg.upper[:, 0])
        point[active, 0] = clipped[active]
        result = Result(point, reg.lower[:, 0], reg.upper[:, 0])
        return refit(self.fit, self.white, reg, self.estimate.weights, result, reg.valid, self.domain,
                     ("point",)).points["point"]


@dataclass
class Predictions:
    receiver: Receiver
    values: dict
    flags: dict
    lower: np.ndarray
    upper: np.ndarray


def messages(white, valid, domain):
    """Two scalar coefficients of a local approximate profile loss in beta.

    At beta0, departure r=w_hat-beta0*d_hat has loss r^2/(c'G^-1 c).
    Keep that denominator fixed and use the physically clipped drag as
    the slope for the first-order residual. Noise scales are common.
    """
    c = np.array([0., -PRIOR[0], 1.])
    var = np.einsum("i,nij,j->n", c, white.inverse, c)
    d = np.clip(white.coef[:, 1], white.d0*domain.drag[0], white.d0*domain.drag[1])
    ok = white.supported & valid & (var > 0.)
    slope = np.divide(d, var, out=np.zeros_like(d), where=ok)
    return np.column_stack((slope*(white.coef @ c), slope*d))


def pool(packet, inbox, h, *, reverse=False):
    """Each eligible source contributes once. The receiver includes itself once."""
    if packet.shape != (len(h), 2) or not np.array_equal(h, np.tile(np.arange(4), len(h)//4)):
        raise ValueError("Expected four ordered transmitter columns per prefix.")
    available = inbox.usable[:, 1:].copy()
    if np.any(available[np.arange(len(h)), h]):
        raise ValueError("Duplicate self packet.")
    group = packet.reshape(-1, 4, 2)[np.arange(len(h))//4]
    if reverse:
        group[:, :, 0] *= -1.   # reflect peers about beta0, leave self alone
    total = packet + np.einsum("ni,nij->nj", available, group)
    def center(x):
        return PRIOR[0] + np.divide(x[:, 0], x[:, 1], out=np.zeros(len(x)), where=x[:, 1] > 0.)
    return center(packet), center(total)


def infer(history, measured, positions, filtered, free, domain, sigma, factor, delivery=None):
    t, h, fit, white, region, local, solo = local_only(history, measured, positions, filtered, free,
                                                       domain, sigma, factor)
    batch = extract(history, np.arange(8, len(free), STRIDE), domain, sigma, factor, "current_episode")
    if not np.array_equal(batch.fresh.ravel(), free[t-1, h]):
        raise ValueError("Invalid decision schedule.")
    inbox = replay_inbox(batch, t, h, domain, delivered=delivery)
    packet = messages(white, region.valid, domain)
    own, team = pool(packet, inbox, h)
    _, bad_team = pool(packet, inbox, h, reverse=True)
    span = domain.flow[1]-domain.flow[0]
    lo, hi = region.lower[:, 0], region.upper[:, 0]
    cls = constrained(fit, domain)
    result = {}
    for route in ROUTES:
        e = local[route]
        rx = Receiver(fit, white, region, e, domain)
        d, primary = combine(e.points, fit.d0, region, inbox, domain, controls=False)
        full, raw = combine(e.points, fit.d0, region, inbox, domain, all_fresh=True, controls=False)
        wrong, mirror = combine(e.points, fit.d0, region, inbox, domain, reflect=True, controls=False)
        selected = primary["intersection"]
        coop = refit(fit, white, region, e.weights, selected, region.valid, domain, ("point",)).points["point"]
        base = solo[route].points["point"]
        moved = np.abs(coop[:, 0]-base[:, 0]) > TOL
        if (np.any(moved & ~d.accepted) or not np.allclose(base[~moved], coop[~moved], rtol=0., atol=1e-9)):
            raise AssertionError("Unexpected update without a change of flow.")
        # Use exactly the Step 4.2 admissible slice for the midpoint ablation.
        drag = fit.d0*e.points[:, 1]
        left = np.maximum(selected.lower, region.coef_lower[:, 2]/drag)
        right = np.minimum(selected.upper, region.coef_upper[:, 2]/drag)
        midpoint = (left+right)/2.
        # No change to the Step 3.1 weights in the two profile controls.
        shrink = e.weights[:, 0]
        local_profile = PRIOR[0]+shrink*(own-PRIOR[0])
        team_profile = PRIOR[0]+shrink*(team-PRIOR[0])
        values = dict(local=e.points, step42=selected.points, CLS_all=cls, solo=base, cooperative=coop,
                      all_fresh=rx.at(raw["intersection"].points[:, 0], full.accepted),
                      same_gate_midpoint=rx.at(midpoint, d.accepted),
                      mirrored=rx.at(mirror["intersection"].points[:, 0], wrong.accepted),
                      profile_solo=rx.at(local_profile), profile_pool=rx.at(team_profile),
                      profile_mirrored=rx.at(PRIOR[0]+shrink*(bad_team-PRIOR[0])))
        values["profile_gate"] = np.where(d.accepted[:, None], values["profile_pool"], values["profile_solo"])
        values["point"] = np.where(d.accepted[:, None], coop, e.points)
        flags = dict(valid=region.valid, peer=inbox.usable.any(axis=1), wide=(hi-lo)/span >= WIDE,
                     offered=d.sources > 0, accepted=d.accepted, moved=moved,
                     narrowed=d.accepted & (selected.upper-selected.lower < hi-lo-TOL),
                     all_accepted=full.accepted,
                     all_moved=np.abs(values["all_fresh"][:, 0]-base[:, 0]) > TOL,
                     nominal_weight=e.weights[:, 0] == 0.,
                     profile_moved=np.abs(values["profile_pool"][:, 0]-values["profile_solo"][:, 0]) > TOL)
        result[route] = Predictions(rx, values, flags, selected.lower, selected.upper)
    return t, h, result
