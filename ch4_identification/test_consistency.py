"""Regression and causality tests for Step 4.5. No policy training or environment rollouts."""
from dataclasses import replace
import unittest

import numpy as np

from . import consistency_collect as design, consistency_replay as replay
from .benchmark import Evaluation, PRIOR
from .consistent_flow import REFERENCE, fuse, persistent, residuals
from .consistency_study import evaluate
from .estimators import Fit
from .test_identification import D, TRUE, sample_run
from .test_split_flow import data_for


def fixture():
    t = np.repeat(np.arange(8, 38, 5), 4)
    h = np.tile(np.arange(4), len(t)//4)
    n = len(t)
    x = np.tile([.98, .1, .0125], (n, 1))
    gram = np.broadcast_to(np.diag([1., 10., 800.]), (n, 3, 3)).copy()
    white = Fit(gram, np.linalg.inv(gram), x, t.copy(), np.ones(n, bool), np.ones(n), np.full(n, .1))
    own = np.tile([.2, 8.], (n, 1))
    peers = np.tile(own[:, None, :], (1, 4, 1))
    valid = h[:, None] != np.arange(4)
    return own, peers, valid, white, D, t, h, .005


def prepare(x):
    return replay.prepare(x.history, x.measured, x.positions, x.filtered, x.free, D, .005, 3.)


class ConsistencyTests(unittest.TestCase):
    def test_independent_senders_and_held_context(self):
        from .consistency_context import context
        from .consistency_audit import reconstruct, recalculate
        d = data_for()
        local = prepare(d)
        for mode in design.CONDITIONS:
            inbox, peers, _ = replay.transmissions(local, mode, 5)
            x = replay.estimate(local, inbox, peers, .005)
            center, weight, blocked = reconstruct(local, d.free, 5, mode)
            np.testing.assert_allclose(weight, x.decisions.weight, atol=1e-11)
            np.testing.assert_array_equal(blocked, x.decisions.blocked)
            for r in design.ROUTES:
                independent = recalculate(local.receivers[r], center)
                np.testing.assert_allclose(independent, x.points[r]["robust"], atol=1e-7)
                ctx = context(local, x, r)
                np.testing.assert_array_equal(ctx.at(7)[:, :3], np.tile(PRIOR, (4, 1)))
                np.testing.assert_array_equal(ctx.at(12), ctx.at(8))
                np.testing.assert_array_equal(ctx.at(13), ctx.values[1])
                np.testing.assert_array_equal(ctx.at(ctx.ends[-1]+5), ctx.default)
                self.assertRaises(ValueError, ctx.at, -1)
                value = ctx.at(9)
                value[:] = -999.
                self.assertTrue((ctx.at(9)[:, 0] > 0.).all())

    def test_pair_order_and_repeated_counts(self):
        from .consistency_report import paired, check_cell, METRICS
        d = data_for()
        methods, counts = evaluate(d, TRUE[d.hulls], D, .005, 3., 1)
        check_cell(dict(methods=methods, diagnostics=counts))
        n = design.COUNT
        a = np.ones((n, len(METRICS)))
        b = np.tile(np.arange(1., 1.+len(METRICS)), (n, 1))
        result = paired(b, a, np.eye(n))
        self.assertEqual(result["flow_mae"]["mean"], 0.)
        self.assertEqual(result["drag_mae"]["mean"], 1.)
        self.assertEqual(result["thrust_mae"]["mean"], 2.)
        self.assertEqual(result["v5_mps"]["ci95"], [4., 4.])
        b[0, METRICS.index("v5_mps")] += n-1
        limited = paired(b, a, np.eye(n))["v5_mps"]
        self.assertEqual(limited["leave_one_out"], [4., 5.])
        self.assertEqual(limited["median"], 4.)
        counts["burst"]["all"]["n5"] += 1
        self.assertRaises(ValueError, check_cell, dict(methods=methods, diagnostics=counts))

    def test_excess_error_uses_each_clean_control(self):
        from .consistency_report import paired, METRICS
        n = design.COUNT
        base = np.arange(n)[:, None]+np.ones((n, len(METRICS)))
        clean_pool, clean_robust = base, base+2.
        stress_pool, stress_robust = base+4., base+3.
        gap = paired(stress_robust-clean_robust, stress_pool-clean_pool, np.eye(n))
        self.assertEqual(gap["v5_mps"]["ci95"], [-3., -3.])
        self.assertEqual(gap["v5_mps"]["relative"], -.75)
        self.assertIsNone(paired(base-base, base-base, np.eye(n))["v5_mps"]["relative"])

    def test_short_and_long_scene_contributions(self):
        from .consistency_report import decompose
        def row(n, before, during, after):
            return {"all": {"n5": n, "B_robust": before+during+after},
                    "before": {"B_robust": before}, "during": {"B_robust": during},
                    "after": {"B_robust": after}}
        pieces = decompose([row(1, 10., 0., 0.), row(10, 0., 20., 30.)], "B", "robust")
        self.assertEqual(pieces, {"all": 7.5, "before": 5., "during": 1., "after": 1.5})

    def test_matched_draws_and_balanced_interventions(self):
        plant = dict(beta_m_per_s=.1, horizontal_thrust_multipliers=[1.]*4,
                     drag_multipliers=[1.]*4, law="linear")
        records = [design.parameters(plant, i) for i in range(design.COUNT)]
        for a in records:
            for k in ("drag", "thrust"):
                self.assertEqual(a["interior"][k], a["endpoint"][k])
                self.assertNotEqual(a["nominal"][k], a["interior"][k])
        for level in design.LEVELS:
            for end in (.05, .15):
                self.assertEqual(sum(a["interior"]["beta"] == level and a["endpoint"]["beta"] == end
                                     for a in records), 3)

    def test_profile_increase_equals_direct_regression(self):
        rng = np.random.default_rng(451)
        own, peers, allowed, fit, _, t, h, sigma = fixture()
        x = rng.normal(size=(36, 3))
        y = x @ fit.coef[0]+rng.normal(0., .0001, len(x))
        b = np.linalg.lstsq(x, y, rcond=None)[0]
        inv = np.linalg.inv(x.T @ x)
        fit.coef[:] = b
        fit.inverse[:] = inv
        beta = np.full_like(peers[:, :, 0], .072)
        z, w = residuals(fit, beta, peers[:, :, 1], D, t, sigma)
        a = np.column_stack((x[:, 0], x[:, 1]+.072*x[:, 2]))
        conditional = np.linalg.lstsq(a, y, rcond=None)[0]
        excess = np.sum((y-a@conditional)**2)-np.sum((y-x@b)**2)
        c = np.array([0., -.072, 1.])
        scale = sigma+2.e-7*np.sqrt(2*t[0])
        expected = excess*(c@inv@c)/(scale**2*(c@inv@c + b[1]**2/8.))
        self.assertAlmostEqual(z[0, 0]**2, expected, places=9)
        self.assertTrue(np.all((w > 0.) & (w <= 1.)))

    def test_reflection_protects_self_and_recovers(self):
        args = fixture()
        peers = args[1]
        peers[4:16, :, 0] *= -1.
        x = fuse(*args)
        self.assertFalse(x.fallback[:8].any())
        self.assertTrue(x.fallback[8:16].all())
        self.assertTrue(x.fallback[16:].sum() == 0)
        self.assertTrue(np.all(x.protected[4:8] > x.pooled[4:8]))
        self.assertTrue(np.all(x.protected[4:8] < x.own[4:8]))
        np.testing.assert_array_equal(x.protected[8:16], x.own[8:16])
        np.testing.assert_allclose(x.protected[16:], .125)
        np.testing.assert_allclose(x.peer_fraction[16:], .75)

    def test_isolates_only_one_wrong_source(self):
        args = fixture()
        args[1][:, 3, 0] *= -1.
        x = fuse(*args)
        self.assertFalse(x.fallback.any())
        self.assertFalse(x.blocked[:, :3].any())
        self.assertTrue(x.blocked[4:, 3].sum() == 15)
        np.testing.assert_allclose(x.protected[4:], .125)
        np.testing.assert_allclose(x.peer_fraction[4::4], 2./3.)
        self.assertTrue(np.all(x.weight[3::4, 3] == 0.))

    def test_no_double_count_repeated_support_and_reset(self):
        z = np.full((24, 4), REFERENCE+1.)
        counts = np.repeat([5, 5, 6, 6, 7, 8], 4)
        ok = np.ones_like(z, dtype=bool)
        ok[12:16, 0] = False
        z[16:, 1] *= -1.
        blocked = persistent(z, ok, counts)
        self.assertFalse(blocked[:8].any())
        self.assertTrue(blocked[8:12].all())
        self.assertTrue(blocked[12:16, 2:].all())
        self.assertFalse(blocked[16:20, :2].any())
        self.assertTrue(blocked[20:].all())

    def test_bad_messages_and_freshness(self):
        args = fixture()
        args[1][:, 1] = np.nan
        args[1][:, 0, 1] = -1.
        result = fuse(*args)
        self.assertFalse(result.usable[:, :2].any())
        self.assertTrue(np.isfinite(result.protected).all())
        args[2][0, 0] = True
        self.assertRaises(ValueError, fuse, *args)

    def test_prefix_equivalence_with_missing_and_corrupted_peers(self):
        d = data_for()
        run = sample_run()
        cut = Evaluation.from_run(dict(run, records=run["records"][:36]), dict(dt=.2, rho=.15), 0, .005, 0)
        a, b = prepare(d), prepare(cut)
        for condition in design.CONDITIONS:
            def infer(local):
                inbox, peers, _ = replay.transmissions(local, condition, 3)
                return replay.estimate(local, inbox, peers, .005)
            full, short = infer(a), infer(b)
            n = len(b.t)
            np.testing.assert_array_equal(short.decisions.blocked, full.decisions.blocked[:n])
            for route in design.ROUTES:
                for method in replay.METHODS:
                    np.testing.assert_allclose(short.points[route][method], full.points[route][method][:n],
                                               rtol=0., atol=1e-10)

    def test_no_labels_in_decision_or_single_estimate(self):
        d = data_for()
        methods, diag = evaluate(d, TRUE[d.hulls], D, .005, 3., 1, verify=True)
        altered = replace(d, velocities=d.velocities+.25)
        post, other = evaluate(altered, np.tile(PRIOR, (len(d.hulls), 1)), D, .005, 3., 1)
        for mode in design.CONDITIONS:
            for k in ("fault_eligible", "clean_eligible", "any_block", "fallback", "reduced"):
                self.assertEqual(diag[mode]["all"][k], other[mode]["all"][k])
            for r in design.ROUTES:
                self.assertNotEqual(methods[mode][r]["robust"]["v5_mps"], post[mode][r]["robust"]["v5_mps"])
                self.assertEqual(methods[mode][r]["profile_solo"], methods["clean"][r]["profile_solo"])


if __name__ == "__main__":
    unittest.main()
