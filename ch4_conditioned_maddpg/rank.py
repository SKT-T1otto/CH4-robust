"""Support-aware action comparisons. No labels or branch transitions enter training."""
from itertools import combinations

import numpy as np

from experiments.ch4_work1_recoverability.plant_adapter import WaterParameters, RHO
from .online import DOMAIN


LEVELS = (-.5, 0., .5)
REWARD_MARGIN = .025  # same 12-step diagnostic margin as the previous D2 survey
VELOCITY_MARGIN = .005  # one sensor standard deviation, only for the velocity proxy


def supported_models(observer, receiver):
    """Two deterministic stress samples from coupled Step 4.5 coefficient boxes.

    Use the common beta intersection, then conditional d and s slices. A missing
    private fit is explicitly nominal for that hull, never asserted to be identified.
    """
    if observer.t != observer.last_fit or observer.current_region is None or observer.terminal:
        raise ValueError("A live current fit is required")
    region, d0 = observer.current_region, observer.d0
    ok = observer.context[:, -1].astype(bool)
    if not ok[receiver] or ok.sum() < 2:
        return ()
    left = float(region.lower[ok, 0].max())
    right = float(region.upper[ok, 0].min())
    if left > right:
        return ()
    models = []
    lo, hi = region.coef_lower, region.coef_upper
    for fraction in (.1, .9):
        beta = left+fraction*(right-left)
        dmin = np.maximum(d0*region.lower[:, 1], lo[:, 2]/beta)
        dmax = np.minimum(d0*region.upper[:, 1], hi[:, 2]/beta)
        if np.any(dmin[ok] > dmax[ok]+1e-10):
            raise ArithmeticError("Infeasible conditional drag")
        # Opposing propulsion and damping cases for this receiver. Other hulls
        # use the midpoint of their own conditional sections.
        q = np.full(4, .5)
        q[receiver] = fraction
        drag = np.where(ok, dmax-q*(dmax-dmin), d0)
        scale = 1.-DOMAIN.dt*drag
        a = np.maximum(DOMAIN.thrust[0], lo[:, 0]/scale)
        b = np.minimum(DOMAIN.thrust[1], hi[:, 0]/scale)
        if np.any(a[ok] > b[ok]+1e-10):
            raise ArithmeticError("Infeasible conditional thrust")
        thrust = np.where(ok, a+q*(b-a), 1.)
        model = WaterParameters(beta=beta, drag=np.clip(drag/d0, *DOMAIN.drag),
                                thrust=np.clip(thrust, *DOMAIN.thrust))
        actual = DOMAIN.encode(np.column_stack((np.full(4, beta), model.drag, model.thrust)), d0)
        if np.any(actual[ok] < lo[ok]-1e-9) or np.any(actual[ok] > hi[ok]+1e-9):
            raise ArithmeticError("Candidate is outside a supported coefficient box")
        models.append(model)
    return tuple(models) if models[0] != models[1] else ()


def compare(utility, margin):
    """Higher utility is better. Distinguish a flip from avoidable worst regret."""
    u = np.asarray(utility, float)
    if u.shape != (2, 3) or not np.isfinite(u).all() or not np.isfinite(margin) or margin <= 0:
        raise ValueError("Expect finite utilities for two models and three actions")
    best = u.argmax(axis=1)
    gaps = [u[:, i]-u[:, j] for i, j in combinations(range(3), 2)]
    gap = float(max((min(abs(x), abs(y)) for x, y in gaps if x*y < 0.), default=0.))
    worst = (u.max(axis=1, keepdims=True)-u).max(axis=0)
    mean = int(u.mean(axis=0).argmax())
    robust = int(worst.argmin())
    # Do not declare an improvement if an equally good mean choice already attains it.
    tied = u.mean(axis=0) >= u.mean(axis=0).max()-1e-12
    headroom = float(worst[tied].min()-worst.min())
    return dict(best=best.tolist(), mean_index=mean, minimax_index=robust, worst_regrets=worst.tolist(),
                rank_margin=gap, best_changed=bool(best[0] != best[1] and gap > 1e-9),
                material_pair=gap > margin, headroom=headroom, actionable=gap > margin and headroom > margin)


def velocity_probe(observer, position, command, hull, limit):
    """Counterfactual *free-motion* response, not the simulator reward.

    Reference is the velocity requested by D2 under nominal dynamics from the
    same measured state and existing filter memory. No future samples are used.
    """
    models = supported_models(observer, hull)
    if not models:
        return None
    v = observer.velocities[-1][hull]
    speed = np.linalg.norm(v)
    if speed < 1e-6:
        return None
    direction = v/speed
    commands = np.clip(command+np.array(LEVELS)[:, None]*.20*limit*direction, -limit, limit)
    if len(np.unique(commands, axis=0)) < 3:
        return None
    u = RHO*observer.filtered[-1][hull]+(1.-RHO)*commands
    field = np.array([np.sin(.25*position[1]), np.cos(.22*position[0])])

    def predict(params):
        dt = DOMAIN.dt
        pushed = v+dt*params.thrust[hull]*u
        return pushed-dt*observer.d0[hull]*params.drag[hull]*(pushed-params.beta*field)

    target = predict(WaterParameters())[1]
    utility = -np.array([np.linalg.norm(predict(m)-target, axis=1) for m in models])
    return dict(utility_mps=utility.tolist(), **compare(utility, VELOCITY_MARGIN))
