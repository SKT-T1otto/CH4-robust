"""Offline causal, numerical and selection checks for the Step 3 replay."""
import unittest

import numpy as np

from .adaptive import RECENT, build_evidence
from .adaptive_study import ARMS, GRID, PRIMARY, NOISE, calibrate, label, select
from .benchmark import Evaluation, PRIOR, SIGMAS
from .estimators import History
from .test_identification import BASE, D, TRUE, sample_run


def measured(run, sigma=.005):
    return Evaluation.from_run(run, dict(dt=.2, rho=.15), 0, sigma, 0).history


class AdaptiveTests(unittest.TestCase):
    def test_unsupported_and_short_history(self):
        with np.errstate(all="raise"):
            for steps in (1, 3, 4, 20):
                h = History(np.ones((steps, 4, 2, 3)), np.ones((steps, 4, 2)),
                            np.zeros((steps, 4), bool), BASE)
                evidence = build_evidence(h, D, 0., 1.)
                values, alpha = evidence.estimate(.5)
                self.assertFalse(alpha.any())
                np.testing.assert_array_equal(values, np.broadcast_to(PRIOR, values.shape))
                self.assertFalse(evidence.supported.any())

    def test_recovers_exact_dynamics_and_nominal(self):
        evidence = build_evidence(measured(sample_run(), 0.), D, 0., 1.)
        points, alpha = evidence.estimate(.5)
        self.assertTrue((alpha[7:] == 1.).all())
        np.testing.assert_allclose(points[7:], np.broadcast_to(TRUE, points[7:].shape), atol=1e-10)
        rng = np.random.default_rng(19)
        x = rng.standard_normal((30, 4, 2, 3))
        params = D.encode(np.broadcast_to(PRIOR, (4, 3)), BASE)
        y = np.einsum("tahk,ak->tah", x, params)
        nominal = build_evidence(History(x, y, np.ones((30, 4), bool), BASE), D, .005, 3.)
        self.assertFalse(nominal.estimate(.5)[1].any())

    def test_prefix_equivalence_and_hull_isolation(self):
        run = sample_run()
        full = build_evidence(measured(run), D, .005, 3.)
        for end in (1, 6, 18, 45):
            prefix = build_evidence(measured(dict(run, records=run["records"][:end])), D, .005, 3.)
            for name, v in vars(full).items():
                np.testing.assert_allclose(v[:end], getattr(prefix, name), atol=1e-11)
        run["records"][18]["command_mps2"][0] = [10., -10.]
        run["records"][2]["velocity_after_mps"][2] = [13., -17.]
        other = build_evidence(measured(run), D, .005, 3.)
        for name, v in vars(full).items():
            np.testing.assert_allclose(v[:18, 0], getattr(other, name)[:18, 0], atol=1e-11)
            np.testing.assert_allclose(v[:, 1], getattr(other, name)[:, 1], atol=1e-11)
        self.assertFalse(np.allclose(full.cls[18, 0], other.cls[18, 0]))

    def test_prequential_score_from_raw_forecasts(self):
        # Independent calculation from X and y, without normal equations.
        rng = np.random.default_rng(129)
        x = rng.normal(size=(47, 4, 2, 3))*.1
        prior = D.encode(np.broadcast_to(PRIOR, (4, 3)), BASE)
        y = np.einsum("tahk,ak->tah", x, prior) + rng.normal(size=(47, 4, 2))*.035
        valid = rng.random((47, 4)) > .25
        e = build_evidence(History(x, y, valid, BASE), D, .005, 3.)
        for h in range(4):
            differences, separation = [], []
            for j in range(len(x)):
                old = PRIOR if j == 0 else e.cls[j-1, h]
                coef = D.encode(old[None, :], BASE[h:h+1])[0]
                a = D.dt*(x[j, h] @ prior[h] - y[j, h])
                b = D.dt*(x[j, h] @ coef - y[j, h])
                differences.append(a @ a - b @ b if valid[j, h] else 0.)
                separation.append((a-b) @ (a-b) if valid[j, h] else 0.)
                ratio = sum(differences[-RECENT:])/(.01*(np.sqrt(sum(separation[-RECENT:]))+.005))
                self.assertAlmostEqual(e.advantage[j, h], np.tanh(ratio), places=10)

    def test_recent_pause_preserves_cumulative_information(self):
        rng = np.random.default_rng(37)
        x = rng.normal(size=(60, 4, 2, 3))
        y = np.einsum("tahk,ak->tah", x, D.encode(TRUE, BASE))
        free = np.ones((60, 4), bool)
        free[23:] = False
        e = build_evidence(History(x, y, free, BASE), D, .001, 2.5)
        self.assertFalse(e.information[-1].any())
        self.assertTrue(e.supported[-1].all())
        np.testing.assert_allclose(e.cls[-1], e.cls[22])
        np.testing.assert_allclose(e.estimate(.5)[0][-1], TRUE)

    def test_physical_bounds_and_invalid_input(self):
        history = measured(sample_run())
        e = build_evidence(history, D, .005, 3.)
        for tau in GRID:
            v, a = e.estimate(tau)
            self.assertTrue(((a >= 0) & (a <= 1)).all())
            self.assertTrue(((v >= D.bounds[:, 0]-1e-12) & (v <= D.bounds[:, 1]+1e-12)).all())
        for tau in (0, -1, np.nan, np.inf):
            self.assertRaises(ValueError, e.estimate, tau)
        self.assertRaises(ValueError, build_evidence, history, D, -.1, 1.)
        self.assertRaises(ValueError, build_evidence, history, D, 0., 0.)
        self.assertRaises(ValueError, calibrate, [(8, ARMS[0], .005, None, None)], D)

    def test_joint_guard_and_rejection(self):
        grid = {PRIMARY: {}, ARMS[0]: {}}
        for sigma in SIGMAS:
            c5 = dict(nominal=dict(nmae=.4, v5_mps=.04), CLS_all=dict(nmae=.1, v5_mps=.01))
            c0 = dict(nominal=dict(v5_mps=.005), CLS_all=dict(v5_mps=.01))
            for tau in GRID:
                c0[label(tau)] = dict(v5_mps=.01-.002*tau)
                c5[label(tau)] = dict(nmae=.106 if tau > .3 and sigma == NOISE else .1,
                                      v5_mps=.012 if tau == .3 and sigma == .01 else .01)
            grid[PRIMARY][str(sigma)] = dict(methods=c5)
            grid[ARMS[0]][str(sigma)] = dict(methods=c0)
        self.assertEqual(select(grid)["threshold"], .2)
        grid[PRIMARY][str(NOISE)]["methods"][label(.2)]["nmae"] = .12
        self.assertRaises(ValueError, select, grid)


if __name__ == "__main__":
    unittest.main()
