"""Independent convex search and boundary checks for the Step 4.3 experiment."""
from dataclasses import replace
import unittest

import numpy as np

from .benchmark import Evaluation, PRIOR
from .estimators import ConditionalSet, Fit
from .feedback_audit import profile_loss
from .feedback_control import local_only
from .feedback_study import infer, ROUTES, evaluate
from .flow_evidence import extract
from .flow_fusion import Result
from .hull_feedback import minimax, refit, MODES
from .test_identification import D, sample_run, TRUE
from .test_split_flow import data_for


def numerical_solution(x, y, lower, upper, dl, dh, ul, uh):
    """Direct residuals on raw design rows. Nested ternary search, no normal equations."""
    def search(lo, hi, objective):
        for _ in range(66):
            a, b = (2*lo+hi)/3, (lo+2*hi)/3
            left = objective(a) <= objective(b)
            lo, hi = np.where(left, lo, a), np.where(left, b, hi)
        return (lo+hi)/2

    def profile(d):
        left = np.maximum(ul, D.thrust[0]*(1.-D.dt*d))
        right = np.minimum(uh, D.thrust[1]*(1.-D.dt*d))
        base = x[:, :, 1]*d[:, None]-y
        current = x[:, :, 2]*d[:, None]

        def loss(u):
            residual = base + x[:, :, 0]*u[:, None]
            return np.maximum(*[np.sum((residual+current*v[:, None])**2, axis=1)
                                for v in (lower, upper)])

        u = search(left, right, loss)
        return u, loss(u)

    d = search(dl, dh, lambda value: profile(value)[1])
    return np.column_stack((profile(d)[0], d))


def example():
    gram = np.diag([1., 1., 100.])[None, :, :]
    coef = np.array([[.98, .10, .011]])
    fit = Fit(gram, np.linalg.inv(gram), coef, np.array([12]), np.array([True]),
              np.array([10.]), np.array([.1]))
    points = PRIOR[None, :].copy()
    region = ConditionalSet(points.copy(), D.bounds[:, 0][None, :], D.bounds[:, 1][None, :],
                            np.array([[.75, .085, .004]]), np.array([[1.2, .12, .018]]),
                            np.array([True]), np.array([False]))
    fused = Result(points, np.array([.09]), np.array([.12]))
    return fit, region, fused


class FeedbackTests(unittest.TestCase):
    def test_local_refit_does_not_use_other_hulls(self):
        def solve(data):
            return local_only(data.history, data.measured, data.positions, data.filtered,
                              data.free, D, .005, 3.)[-1]

        run = sample_run()
        for rec in run["records"]:
            rec["command_mps2"][1] = [.01, -.04]
        a = solve(data_for())
        b = solve(Evaluation.from_run(run, dict(dt=.2, rho=.15), 0, .005, 0))
        for route in ROUTES:
            self.assertTrue(a[route].active[::4].any())
            x, y = a[route].points["point"], b[route].points["point"]
            self.assertGreater(np.max(np.abs(x[1::4]-y[1::4])), 1e-5)
            np.testing.assert_array_equal(x[::4], y[::4])

    def test_counterfactual_changes_loss_only(self):
        fit, region, fused = example()
        w = np.ones((1, 3))
        beta = fused.points[:, 0]
        x = profile_loss(fit, region, w, region.valid, fused.points, beta, D)
        y = profile_loss(fit, region, w, region.valid, fused.points, beta+.02, D)
        ref = refit(fit, fit, region, w, fused, region.valid, D, ("point",))
        np.testing.assert_allclose(x, ref.points["point"], atol=1e-8)
        np.testing.assert_array_equal(x[:, 0], y[:, 0])
        self.assertGreater(abs(x[0, 1]-y[0, 1]), .01)

    def test_minimax_matches_independent_nested_search(self):
        rng = np.random.default_rng(4312)
        n = 48
        x = rng.normal(size=(n, 7, 3))
        x[:, :, 2] *= 12
        noise = rng.normal(size=(n, 7))
        target = rng.uniform([.78, .065, .002], [1.16, .16, .024], (n, 3))
        y = (x @ target[:, :, None]).squeeze(2)+.003*noise
        gram = x.swapaxes(1, 2) @ x
        coef = np.linalg.solve(gram, x.swapaxes(1, 2) @ y[..., None]).squeeze(2)
        low, high = rng.uniform(.05, .10, n), rng.uniform(.10, .15, n)
        high[::5] = low[::5]
        dl, dh = rng.uniform(.085, .095, n), rng.uniform(.105, .12, n)
        dh[::8] = dl[::8]
        ul, uh = rng.uniform(.76, .95, n), rng.uniform(.995, 1.13, n)
        expected = numerical_solution(x, y, low, high, dl, dh, ul, uh)
        actual = minimax(gram, coef, low, high, dl, dh, ul, uh, D)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-7)

    def test_equal_loss_seam_and_point_limit(self):
        fit, reg, _ = example()
        lower, upper = reg.lower[:, 0], reg.upper[:, 0]
        dl, dh = reg.coef_lower[:, 1], reg.coef_upper[:, 1]
        ul, uh = reg.coef_lower[:, 0], reg.coef_upper[:, 0]
        u, d = minimax(fit.gram, fit.coef, lower, upper, dl, dh, ul, uh, D)[0]
        self.assertAlmostEqual(u, .98)
        self.assertAlmostEqual(d, .011/.10)
        beta = np.array([.10])
        _, d = minimax(fit.gram, fit.coef, beta, beta, dl, dh, ul, uh, D)[0]
        self.assertAlmostEqual(d, (.10+100*.10*.011)/(1+100*.10**2))

    def test_narrowing_can_matter_without_beta_motion(self):
        fit, region, interval = example()
        result = refit(fit, fit, region, np.ones((1, 3)), interval, region.valid, D)
        self.assertFalse(np.allclose(result.points["wide"], result.points["feedback"]))
        for p in result.points.values():
            np.testing.assert_array_equal(p[:, 0], interval.points[:, 0])
        point = replace(interval, lower=interval.points[:, 0], upper=interval.points[:, 0])
        fixed = refit(fit, fit, region, np.ones((1, 3)), point, region.valid, D)
        np.testing.assert_array_equal(fixed.points["point"], fixed.points["feedback"])
        local = replace(interval, lower=region.lower[:, 0], upper=region.upper[:, 0])
        same = refit(fit, fit, region, np.ones((1, 3)), local, region.valid, D)
        np.testing.assert_array_equal(same.points["wide"], same.points["feedback"])

    def test_missing_information_no_gate_and_nominal_shrinkage(self):
        fit, region, fused = example()
        no = np.array([False])
        weights = np.ones((1, 3))
        for obj in (refit(fit, fit, region, weights, fused, no, D),
                    refit(fit, replace(fit, supported=no), region, weights, fused, region.valid, D),
                    refit(fit, fit, replace(region, valid=no), weights, fused, region.valid, D),
                    refit(fit, fit, region, np.zeros_like(weights), fused, region.valid, D)):
            for p in obj.points.values():
                np.testing.assert_array_equal(p, fused.points)
        self.assertRaises(ValueError, refit, fit, fit, region, weights,
                          replace(fused, upper=np.array([.09])), region.valid, D)

    def test_repaired_parameters_respect_fixed_flow_and_coefficients(self):
        fit, region, fused = example()
        region.coef_lower[0] = [.968, .085, .0108]
        region.coef_upper[0] = [.974, .12, .011]
        result = refit(fit, fit, region, np.full((1, 3), .1), fused, region.valid, D)
        for tag, p in result.points.items():
            self.assertTrue(result.corrected[tag][0])
            b = D.encode(p, fit.d0)
            self.assertTrue((b >= region.coef_lower-1e-11).all() and (b <= region.coef_upper+1e-11).all())

    def test_prefix_equivalence_and_label_isolation(self):
        full = data_for()
        run = sample_run()
        cut = Evaluation.from_run(dict(run, records=run["records"][:29]), dict(dt=.2, rho=.15), 0, .005, 0)

        def replay(d):
            batch = extract(d.history, np.arange(8, len(d.free), 5), D, .005, 3., "x")
            out = infer(d.history, d.measured, d.positions, d.filtered, d.free, batch, D, .005, 3.)
            return batch, out[-1]

        b, x = replay(full)
        _, y = replay(cut)
        for route in ROUTES:
            for tag in MODES:
                p = y[route].points[tag]
                np.testing.assert_allclose(x[route].points[tag][:len(p)], p, atol=1e-11)
        before = evaluate(full, TRUE[full.hulls], b, D, .005, 3.)
        after = evaluate(replace(full, velocities=full.velocities+.5),
                         np.tile(PRIOR, (len(full.times), 1)), b, D, .005, 3.)
        for route in ROUTES:
            k = route+"_feedback"
            self.assertNotEqual(before[k]["v5_mps"], after[k]["v5_mps"])
            for field in ("accepted", "active", "moved", "same_beta", "interval_effect"):
                self.assertEqual(before[k][field], after[k][field])


if __name__ == "__main__":
    unittest.main()
