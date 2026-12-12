"""Analytic regression and data-boundary checks, without simulator rollouts."""
import itertools
import unittest

import numpy as np

from .benchmark import Evaluation, PRIOR, score
from .estimators import Domain, History, conditional_set, constrained


D = Domain(.2, (.05, .15), (.85, 1.20), (.85, 1.10))
BASE = np.array([.10, .12, .14, .16])
TRUE = np.array([[.15, .85, .85], [.15, .93, 1.06], [.15, 1.14, .98], [.15, 1.20, 1.10]])


def sample_run():
    rng = np.random.default_rng(283)
    p = rng.uniform(1, 8, size=(4, 2))
    v = np.zeros_like(p)
    filtered = np.zeros_like(p)
    rows = []
    for t in range(60):
        command = rng.uniform(-.8, .8, size=(4, 2))
        filtered = .15*filtered + .85*command
        water = .15*np.column_stack([np.sin(p[:, 1]*.25), np.cos(p[:, 0]*.22)])
        pushed = v + .2*filtered*TRUE[:, 2, None]
        after = pushed - .2*BASE[:, None]*TRUE[:, 1, None]*(pushed-water)
        free = np.ones(4, dtype=bool)
        if t == 14:
            free[2] = False
            after[2] = 0.
        rows.append(dict(t=t, position_m=p.tolist(), velocity_before_mps=v.tolist(),
                         command_mps2=command.tolist(), velocity_after_mps=after.tolist(),
                         phase="search", free_xy=free.tolist()))
        p = p + .2*after
        v = after
    return dict(records=rows, base_drag=BASE.tolist())


class IdentificationTests(unittest.TestCase):
    def setUp(self):
        self.data = Evaluation.from_run(sample_run(), dict(dt=.2, rho=.15), 0, 0., 0)

    def test_noiseless_inverse_and_multistep_propagation(self):
        data = self.data
        expected = TRUE[data.hulls]
        for width in (8, 24, None):
            fit = data.history.solve(data.times, data.hulls, window=width)
            self.assertTrue(fit.supported.all())
            np.testing.assert_allclose(D.decode(fit.coef, fit.d0), expected, atol=1e-10)
            np.testing.assert_allclose(constrained(fit, D), expected, atol=1e-10)
        errors = data.prediction_errors(D, expected)
        self.assertLess(np.nanmax(errors["v5_mps"]), 1e-12)
        self.assertLess(np.nanmax(errors["v1_mps"]), 1e-12)
        self.assertTrue(np.isnan(errors["v5_mps"][(data.times == 13) & (data.hulls == 2)]).all())

    def test_no_future_or_other_hull_leakage(self):
        run = sample_run()
        run["records"][18]["command_mps2"][0] = [8., 4.]
        run["records"][2]["velocity_after_mps"][2] = [77., 77.]
        alt = Evaluation.from_run(run, dict(dt=.2, rho=.15), 0, 0., 0)
        t, i = np.array([18]), np.array([0])
        np.testing.assert_array_equal(self.data.history.solve(t, i).coef, alt.history.solve(t, i).coef)
        self.assertFalse(np.array_equal(self.data.history.solve(t+1, i).coef, alt.history.solve(t+1, i).coef))

    def test_constrained_global_minimum_on_vertices(self):
        # For a convex quadratic over a polytope, the first-order inequality
        # at every vertex certifies optimality, independently of face selection.
        rng = np.random.default_rng(78)
        x = rng.normal(size=(120, 4, 2, 3))
        y = rng.normal(size=(120, 4, 2))
        history = History(x, y, np.ones((120, 4), bool), BASE)
        fit = history.solve(np.arange(8, 120), np.arange(112) % 4, window=8)
        values = constrained(fit, D)
        self.assertTrue(((values >= D.bounds[:, 0]) & (values <= D.bounds[:, 1])).all())
        b = D.encode(values, fit.d0)
        grad = np.einsum("nij,nj->ni", fit.gram, b-fit.coef)
        for vertex in itertools.product(*D.bounds):
            diff = D.encode(np.broadcast_to(vertex, b.shape), fit.d0) - b
            self.assertGreaterEqual(np.min(np.sum(diff*grad, axis=1)), -1e-9)

    def test_recursive_least_squares_matches_explicit_discount(self):
        rng = np.random.default_rng(97)
        x, y = rng.normal(size=(48, 4, 2, 3)), rng.normal(size=(48, 4, 2))
        free = rng.random((48, 4)) > .25
        history = History(x, y, free, BASE)
        for rate in (.95, .98, .995, 1.):
            fit = history.solve(np.array([30]), np.array([1]), forgetting=rate)
            weights = np.sqrt(rate**np.arange(29, -1, -1))*free[:30, 1]
            design = (x[:30, 1]*weights[:, None, None]).reshape(-1, 3)
            target = (y[:30, 1]*weights[:, None]).ravel()
            expected = np.linalg.lstsq(design, target, rcond=None)[0]
            np.testing.assert_allclose(fit.coef[0], expected, atol=1e-12)

    def test_interval_support_and_empty_fallback(self):
        h = self.data.history
        t = np.full(4, 30)
        fit = h.solve(t, np.arange(4))
        scales = h.coefficient_scales(fit, t, np.arange(4), None, D, .001)
        region = conditional_set(fit, D, scales, 2.5)
        self.assertTrue(region.valid.all())
        self.assertTrue((region.lower <= TRUE+1e-12).all() and (region.upper >= TRUE-1e-12).all())
        middle = D.encode(region.point, BASE)
        self.assertTrue((middle >= region.coef_lower-1e-12).all() and (middle <= region.coef_upper+1e-12).all())
        fit.coef[2, 0] = 3.
        region = conditional_set(fit, D, scales, 2.5)
        self.assertTrue(region.empty[2])
        np.testing.assert_allclose(region.point[2], PRIOR)
        np.testing.assert_allclose(np.column_stack((region.lower[2], region.upper[2])), D.bounds)

    def test_insufficient_or_collinear_history_retains_prior(self):
        history = History(np.ones((10, 4, 2, 3)), np.ones((10, 4, 2)), np.ones((10, 4), bool), BASE)
        fit = history.solve(np.array([2, 8]), np.array([0, 1]))
        self.assertFalse(fit.supported.any())
        interval = conditional_set(fit, D, np.ones((2, 3)), 1.)
        self.assertFalse(interval.empty.any())
        self.assertFalse(interval.valid.any())
        np.testing.assert_allclose(interval.point, np.tile(PRIOR, (2, 1)))
        n = len(self.data.times)
        metrics = score(self.data, TRUE[self.data.hulls], D, np.zeros((n, 3)), np.zeros(n, bool))
        self.assertTrue((metrics["bad_or_unavailable"]).all())
        np.testing.assert_allclose(metrics["flow_mae"], .05)

    def test_marginal_ranges_cannot_replace_joint_constraints(self):
        fit = self.data.history.solve(np.array([30]), np.array([0]))
        fit.coef[0] = D.encode(PRIOR[None, :], BASE[:1])[0]
        region = conditional_set(fit, D, np.array([[.2, .05, .0001]]), 1.)
        # Independently valid upper extremes of current and drag do not
        # necessarily obey their common product bound on the third coefficient.
        self.assertTrue(region.valid[0])
        incompatible = D.encode(region.upper, BASE[:1])
        self.assertGreater(incompatible[0, 2], region.coef_upper[0, 2])

    def test_free_motion_validation_rejects_bad_masks_and_stale_readings(self):
        from .collect import FLAGS, WaterParameters, validate_dynamics
        rows = sample_run()["records"]
        for row in rows:
            row["flags"] = {k: [False]*4 for k in FLAGS}
        rows[14]["flags"]["contact"][2] = True
        params = WaterParameters(beta=.15, drag=TRUE[:, 1], thrust=TRUE[:, 2])
        self.assertLess(validate_dynamics(rows, params, BASE, .2, .15), 1e-12)
        rows[14]["flags"]["contact"][2] = False
        with self.assertRaisesRegex(ValueError, "flags"):
            validate_dynamics(rows, params, BASE, .2, .15)
        rows[14]["flags"]["contact"][2] = True
        rows[1]["velocity_before_mps"][0][0] += .1
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            validate_dynamics(rows, params, BASE, .2, .15)

    def test_velocity_noise_reuses_shared_measurement(self):
        a = Evaluation.from_run(sample_run(), dict(dt=.2, rho=.15), 1, .001, 0)
        b = Evaluation.from_run(sample_run(), dict(dt=.2, rho=.15), 1, .005, 0)
        np.testing.assert_allclose((a.measured-a.velocities)*5, b.measured-b.velocities, atol=1e-14)
        self.assertTrue(np.array_equal(a.free, b.free))
        self.assertTrue(np.array_equal(a.filtered, b.filtered))

    def test_condition_arms_match_nominal_protocol(self):
        from .collect import ARMS, PROTOCOL, design, read_json
        from chapter4_interval_robust.nominal_maddpg.config import DEFAULT_CONFIG
        bounds = read_json(PROTOCOL)["future_physical_design"]
        plant = read_json(DEFAULT_CONFIG)["plant"]
        for index in (0, 1):
            arms = design(plant, bounds, 3141, index)
            self.assertEqual(tuple(arms), ARMS)
            n, f, d, s, v, both = arms.values()
            self.assertEqual(f.beta, (.05, .15)[index])
            self.assertEqual(n.drag, f.drag)
            self.assertEqual(n.thrust, d.thrust)
            self.assertEqual(n.drag, s.drag)
            self.assertEqual(n.beta, v.beta)
            self.assertEqual(v.drag, d.drag)
            self.assertEqual(v.thrust, s.thrust)
            self.assertEqual((both.beta, both.drag, both.thrust), (f.beta, v.drag, v.thrust))


if __name__ == "__main__":
    unittest.main()
