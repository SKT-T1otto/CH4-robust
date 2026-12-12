"""Receiver-side residual validation of two-scalar water-amplitude evidence.

Inputs belong to a single episode, time-major, one row per receiver and
completed prefix. No trajectory labels, scenario identity or fault flags.
"""
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .adaptive import ROUNDING_MPS
from .benchmark import PRIOR, STRIDE

# A reference scale for one residual, not a calibrated confidence guarantee.
REFERENCE = NormalDist().inv_cdf(.975)


def center(summary):
    score, information = np.moveaxis(summary, -1, 0)
    return PRIOR[0] + np.divide(score, information, out=np.zeros_like(score), where=information > 0.)


@dataclass
class Fusion:
    own: np.ndarray
    pooled: np.ndarray
    suppressed: np.ndarray
    protected: np.ndarray
    z: np.ndarray
    usable: np.ndarray
    weight: np.ndarray
    blocked: np.ndarray
    fallback: np.ndarray
    peer_fraction: np.ndarray


def residuals(white, beta, peer_information, domain, t, sigma):
    """Excess local GLS residual after imposing a sender's amplitude.

    For c=(0,-beta,1), the exact excess sum of squares after eliminating
    private coefficients is (c'b_hat)^2/(c'G^-1 c). We add the sender's
    propagated amplitude uncertainty before checking compatibility.
    """
    if not np.isfinite(sigma) or sigma < 0.:
        raise ValueError("Nonnegative measurement noise required.")
    d = np.clip(white.coef[:, 1], domain.drag[0]*white.d0, domain.drag[1]*white.d0)
    inv = white.inverse
    v = (inv[:, 2, 2, None] - 2.*beta*inv[:, 1, 2, None] + beta**2*inv[:, 1, 1, None])
    local_scale = np.maximum(v, 0.)/d[:, None]**2
    sender_scale = np.divide(1., peer_information, out=np.ones_like(peer_information),
                             where=peer_information > 0.)
    # Same scale for all hulls, including the single-precision rounding term.
    scale = sigma + ROUNDING_MPS*np.sqrt(2.*t[:, None])
    error = (white.coef[:, 2, None]-beta*white.coef[:, 1, None])/d[:, None]
    z = error/(scale*np.sqrt(local_scale+sender_scale))
    # Smallest increase in sender variance that restores compatibility.
    inflated = np.maximum(sender_scale, (error/(scale*REFERENCE))**2-local_scale)
    return z, sender_scale/inflated


def persistent(z, usable, counts):
    """Quarantine a sender after two same-direction checks with new data.

    A repeated receiver prefix never advances a conflict streak. Each sender
    is fresh by construction. Missing evidence or agreement resets the streak.
    """
    if z.shape != usable.shape or z.shape != (len(counts), 4) or len(counts) % 4:
        raise ValueError("Expected one column per sender and four receivers per time.")
    if np.any(np.diff(counts.reshape(-1, 4), axis=0) < 0):
        raise ValueError("Non-monotone per-receiver support.")
    signs = np.where(usable & (np.abs(z) > REFERENCE), np.sign(z), 0.).reshape(-1, 4, 4)
    blocked = np.zeros_like(signs, dtype=bool)
    n = counts.reshape(-1, 4)
    for j in range(1, len(signs)):
        same = (signs[j] != 0.) & (signs[j] == signs[j-1])
        added = (n[j] > n[j-1])[:, None]
        blocked[j] = same & (added | blocked[j-1])
    return blocked.reshape(-1, 4)


def fuse(own, peers, usable, white, domain, t, h, sigma):
    """Fuse simultaneous public messages exactly once, retaining own evidence."""
    n = len(t)
    if (not n or n % 4 or own.shape != (n, 2) or peers.shape != (n, 4, 2)
            or usable.shape != (n, 4) or usable.dtype != bool or len(white.count) != n
            or not np.array_equal(h, np.tile(np.arange(4), n//4))
            or not np.array_equal(t, np.repeat(8+STRIDE*np.arange(n//4), 4))
            or usable[np.arange(n), h].any()):
        raise ValueError("Invalid schedule or a duplicated self-message.")
    if (not np.isfinite(own).all() or np.any(own[:, 1] < 0.)
            or np.any((own[:, 1] == 0.) & (own[:, 0] != 0.))):
        raise ValueError("Invalid receiver statistics.")
    active = usable & np.isfinite(peers).all(axis=2) & (peers[:, :, 1] > 0.)
    clean = np.where(active[:, :, None], peers, 0.)
    checkable = active & (own[:, 1, None] > 0.) & white.supported[:, None]
    z, raw_weight = residuals(white, center(clean), clean[:, :, 1], domain, t, sigma)
    z = np.where(checkable, z, 0.)
    soft = np.where(checkable, raw_weight, 0.)
    blocked = persistent(z, checkable, white.count)
    weight = np.where(blocked, 0., soft)
    if np.any((weight < 0.) | (weight > 1.)) or not np.isfinite(weight).all():
        raise ArithmeticError("Bad residual influence.")
    pooled = own + clean.sum(axis=1)
    adjusted = own + np.einsum("nh,nhk->nk", soft, clean)
    protected = own + np.einsum("nh,nhk->nk", weight, clean)
    fallback = blocked.any(axis=1) & ~(weight > 0.).any(axis=1)
    if not np.array_equal(protected[fallback], own[fallback]):
        raise AssertionError("Persistent conflict must restore local statistics.")
    fraction = np.divide(protected[:, 1]-own[:, 1], protected[:, 1], out=np.zeros(n),
                         where=protected[:, 1] > 0.)
    return Fusion(center(own), center(pooled), center(adjusted), center(protected), z,
                  checkable, weight, blocked, fallback, fraction)
