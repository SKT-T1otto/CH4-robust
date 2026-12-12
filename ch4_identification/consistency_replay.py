"""Matched replay and fault construction for Step 4.5. No changes to the simulator."""
from dataclasses import dataclass, replace

import numpy as np

from .benchmark import PRIOR, STRIDE
from .consistency_collect import CONDITIONS, BURST, BIAS, ROUTES
from .consistent_flow import Fusion, fuse
from .feedback_control import local_only
from .flow_evidence import extract
from .flow_fusion import combine, replay_inbox
from .hull_feedback import refit
from .joint_flow import Receiver, messages


METHODS = ("profile_solo", "interval", "profile_pool", "robust", "suppression_only", "interval_solo")


@dataclass
class Local:
    t: np.ndarray
    h: np.ndarray
    inbox: object
    packets: np.ndarray
    receivers: dict
    single: dict


def prepare(history, measured, positions, filtered, free, domain, sigma, factor):
    t, h, fit, white, region, estimates, solo = local_only(history, measured, positions, filtered, free,
                                                         domain, sigma, factor)
    batch = extract(history, np.arange(8, len(free), STRIDE), domain, sigma, factor, "single_episode")
    inbox = replay_inbox(batch, t, h, domain)
    receivers = {r: Receiver(fit, white, region, estimates[r], domain) for r in ROUTES}
    return Local(t, h, inbox, messages(white, region.valid, domain), receivers,
                 {r: solo[r].points["point"] for r in ROUTES})


def transmissions(local, condition, index):
    """Offline interventions affect received copies only. Never alter own evidence."""
    if condition not in CONDITIONS:
        raise ValueError("Unknown stress condition.")
    inbox = local.inbox
    t = local.t
    domain = local.receivers[ROUTES[0]].domain
    peers = local.packets.reshape(-1, 4, 2)[np.arange(len(t))//4]
    mask = inbox.usable[:, 1:].copy()
    lo, hi, present = inbox.lower.copy(), inbox.upper.copy(), inbox.usable.copy()
    if condition == "clean":
        mask[:] = False
    elif condition == "missing":
        present[:] = False
        mask[:] = False
    elif condition == "one_reflected":
        mask &= np.arange(4) == index//2 % 4
    elif condition == "burst":
        mask &= ((t >= BURST[0]) & (t < BURST[1]))[:, None]
    if condition == "common_bias":
        # Balance signs within each interior level and across endpoints.
        shift = BIAS * (1. if (index+index//4) % 2 else -1.)
        peers[:, :, 0] += mask*shift*peers[:, :, 1]
        lo[:, 1:] = np.clip(lo[:, 1:] + mask*shift, *domain.flow)
        hi[:, 1:] = np.clip(hi[:, 1:] + mask*shift, *domain.flow)
    else:
        peers[:, :, 0] *= np.where(mask, -1., 1.)
        lo[:, 1:] = np.where(mask, 2*PRIOR[0]-inbox.upper[:, 1:], lo[:, 1:])
        hi[:, 1:] = np.where(mask, 2*PRIOR[0]-inbox.lower[:, 1:], hi[:, 1:])
    return replace(inbox, lower=lo, upper=hi, usable=present), peers, mask


@dataclass
class Outputs:
    decisions: Fusion
    points: dict


def estimate(local, inbox, peers, sigma):
    """The estimator does not receive an intervention indicator or a truth array."""
    first = local.receivers[ROUTES[0]]
    result = fuse(local.packets, peers, inbox.usable[:, 1:], first.white, first.domain,
                  local.t, local.h, sigma)
    points = {}
    for route, rx in local.receivers.items():
        own = rx.estimate.points
        weight = rx.estimate.weights[:, 0]

        def project(value):
            return rx.at(PRIOR[0]+weight*(value-PRIOR[0]))

        _, values = combine(own, rx.fit.d0, rx.region, inbox, rx.domain, controls=False)
        interval = refit(rx.fit, rx.white, rx.region, rx.estimate.weights, values["intersection"],
                         rx.region.valid, rx.domain, ("point",)).points["point"]
        p = dict(profile_solo=project(result.own), interval=interval, profile_pool=project(result.pooled),
                 robust=project(result.protected), suppression_only=project(result.suppressed),
                 interval_solo=local.single[route])
        if not np.array_equal(p["robust"][result.fallback], p["profile_solo"][result.fallback]):
            raise AssertionError("Fallback changed the single-hull solution.")
        for x in p.values():
            if (not np.isfinite(x).all() or np.any(x < rx.domain.bounds[:, 0]-1e-9)
                    or np.any(x > rx.domain.bounds[:, 1]+1e-9)):
                raise ArithmeticError("Outside the physical parameter bounds.")
        points[route] = p
    return Outputs(result, points)
