"""Causal shrinkage of cumulative constrained estimates toward nominal dynamics."""
from dataclasses import dataclass

import numpy as np

from .benchmark import PRIOR
from .estimators import constrained, dot, matvec


RECENT = 24
MIN_COUNT = 4
ROUNDING_MPS = 2e-7


def preceding_sum(values):
    """Sum the most recent completed physical transitions at each prefix end."""
    total = np.cumsum(values, axis=0)
    total[RECENT:] -= total[:-RECENT].copy()
    return total


def prediction_advantage(history, domain, sigma, coefficients, nominal):
    """Compare frozen one-step predictions against the next noisy reading.

    Entry j in coefficients already incorporates transition j. The forecast
    scored on j must use entry j-1. Invalid rows have zero Gram and RHS.
    """
    steps, boats = history.gram.shape[:2]
    old_delta = np.zeros((steps, boats, 3))
    old_delta[1:] = (coefficients - nominal).reshape(steps, boats, 3)[:-1]
    normal = nominal.reshape(steps, boats, 3)
    residual = history.rhs - matvec(history.gram, normal)
    energy = dot(old_delta, matvec(history.gram, old_delta))
    # Squared nominal error minus squared CLS error. The shared y'y cancels.
    difference = domain.dt**2 * (2*dot(old_delta, residual) - energy)
    separation = domain.dt*np.sqrt(np.maximum(0., preceding_sum(energy)))
    scale = max(float(sigma), ROUNDING_MPS)
    # Bound the effect of the latest window. This is a score, not a z-test.
    return np.tanh(preceding_sum(difference) / (2*scale*(separation + scale)))


@dataclass
class AdaptiveEvidence:
    cls: np.ndarray
    supported: np.ndarray
    departure: np.ndarray
    advantage: np.ndarray
    information: np.ndarray

    def estimate(self, threshold, *, use_predictions=True):
        """Return single-hull estimates and CLS weights for all completed prefixes."""
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("A finite positive threshold is required.")
        strength = self.departure
        if use_predictions:
            strength = strength * np.exp2(self.information * self.advantage)
        alpha = np.clip(2*strength/threshold - 1, 0., 1.)
        alpha = np.where(self.supported, alpha, 0.)
        values = PRIOR + alpha[..., None]*(self.cls - PRIOR)
        return values, alpha


def build_evidence(history, domain, sigma, factor):
    """Index [t-1, i] uses only hull i's data available at decision t.

    The input consists solely of sufficient statistics of measured motion.
    Neither the true velocity trajectory nor the condition label is needed.
    """
    if not np.isfinite(sigma) or sigma < 0 or not np.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid measurement scale or calibration factor.")
    steps, boats = history.gram.shape[:2]
    shape = (steps, boats)
    if steps < MIN_COUNT:
        return AdaptiveEvidence(np.broadcast_to(PRIOR, (*shape, 3)).copy(), np.zeros(shape, bool),
                                np.zeros(shape), np.zeros(shape), np.zeros(shape))
    ends = np.repeat(np.arange(1, steps+1), boats)
    hulls = np.tile(np.arange(boats), steps)
    fit = history.solve(ends, hulls, minimum=MIN_COUNT)
    values = constrained(fit, domain)
    values[~fit.supported] = PRIOR
    coefficients = domain.encode(values, fit.d0)
    nominal = domain.encode(np.broadcast_to(PRIOR, values.shape), fit.d0)
    # Scale deviations by the calibrated half-width in regression coordinates.
    scales = history.coefficient_scales(fit, ends, hulls, None, domain, sigma)
    departure = np.zeros(len(ends))
    ok = fit.supported
    departure[ok] = np.max(np.abs(coefficients[ok] - nominal[ok]) / (factor*scales[ok]), axis=1)
    advantage = prediction_advantage(history, domain, sigma, coefficients, nominal)

    # When recent motion is collinear, trust accumulated evidence rather than
    # treating an uninformative recent forecast as evidence for either model.
    recent = history.solve(ends, hulls, window=RECENT, minimum=MIN_COUNT)
    norm = np.sqrt(np.maximum(np.diagonal(recent.gram, axis1=1, axis2=2), 1e-14))
    normalized = recent.gram / norm[:, :, None] / norm[:, None, :]
    smallest = np.clip(np.linalg.eigvalsh(normalized)[:, 0], 0., 1.)
    information = np.where(recent.supported, np.sqrt(smallest * recent.count/RECENT), 0.)
    return AdaptiveEvidence(values.reshape(*shape, 3), fit.supported.reshape(shape),
                            departure.reshape(shape), advantage, information.reshape(shape))
