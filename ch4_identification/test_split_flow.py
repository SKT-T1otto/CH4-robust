"""Tests with measured arrays and analytic motion only. No environment rollouts."""
from dataclasses import fields, replace
import io
import unittest

import numpy as np

from .adaptive import build_evidence
from .benchmark import Evaluation, PRIOR, peer_opportunity
from .differentiated import departures, estimate, feasible_slice, innovations
from .estimators import conditional_set, History
from .flow_evidence import extract, FlowPacket, opportunities, peers_at
from .split_flow_study import evaluate, pack, unpack
from .test_identification import BASE, D, sample_run, TRUE


def data_for(sigma=.005):
    return Evaluation.from_run(sample_run(), dict(dt=.2, rho=.15), 0, sigma, 0)


def build(data, sigma=.005, q=3.3519974561658157):
    t, h = data.times, data.hulls
    local = build_evidence(data.history, D, sigma, q)
    white = innovations(data.measured, data.positions, data.filtered, data.free, D, BASE)
    fit = data.history.solve(t, h)
    scales = data.history.coefficient_scales(fit, t, h, None, D, sigma)
    region = conditional_set(fit, D, scales, q)
    estimates = estimate(local, white, t, h, D, sigma, q, .7, region)
    return estimates, region, local, white


class DifferentiatedTests(unittest.TestCase):
    def test_innovations_match_dense_covariance_with_gaps(self):
        data = data_for()
        free = data.free.copy()
        free[[1, 8, 20, 21, 26], :] = False
        white = innovations(data.measured, data.positions, data.filtered, free, D, BASE)
        for end in (7, 20, 45):
            for h, d0 in enumerate(BASE):
                ix = np.flatnonzero(free[:end, h])
                lag = 1-D.dt*d0
                difference = np.eye(end, end+1, k=1) - lag*np.eye(end, end+1)
                cov = (difference @ difference.T)[np.ix_(ix, ix)]
                L = np.linalg.cholesky(cov)
                p = data.positions[ix, h]
                field = np.stack([np.sin(.25*p[:, 1]), np.cos(.22*p[:, 0])], axis=1)
                X = .2*np.stack([data.filtered[ix, h], -data.measured[ix, h], field], axis=-1)
                y = np.diff(data.measured[:, h], axis=0)[ix]
                design = np.linalg.solve(L, X.reshape(len(ix), -1)).reshape(-1, 3)
                response = np.linalg.solve(L, y).ravel()
                np.testing.assert_allclose(white.total[end, h], design.T @ design, atol=1e-11)
                np.testing.assert_allclose(white.force[end, h], design.T @ response, atol=1e-11)

    def test_nominal_equalities_separate_pure_changes(self):
        rng = np.random.default_rng(324)
        x = rng.normal(size=(40, 4, 2, 3))
        params = np.tile(PRIOR, (4, 1))
        params[:3] += np.diag([.05, .12, -.12])
        y = np.einsum("tahk,ak->tah", x, D.encode(params, BASE))
        white = History(x, y, np.ones((40, 4), bool), BASE)
        z, ok = departures(white, np.full(4, 40), np.arange(4), D, .005, 3.)
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(z > 1e-8, np.eye(4, 3, dtype=bool))

    def test_unchanged_A_and_joint_physical_constraints(self):
        data = data_for()
        methods, region, old, _ = build(data)
        idx = data.times-1, data.hulls
        np.testing.assert_array_equal(methods["A"].points, old.estimate(.7)[0][idx])
        np.testing.assert_array_equal(methods["B"].weights[:, 1], methods["B"].weights[:, 2])
        self.assertTrue(np.any(methods["C"].weights[:, 1] != methods["C"].weights[:, 2]))
        for name, item in methods.items():
            if name != "A":
                b = D.encode(item.points, BASE[data.hulls])
                self.assertTrue(np.all(b >= region.coef_lower-1e-10))
                self.assertTrue(np.all(b <= region.coef_upper+1e-10))
        target = np.column_stack((region.lower[:, 0], region.lower[:, 1], region.upper[:, 2]))
        repaired = feasible_slice(target, region, BASE[data.hulls], D)
        self.assertGreater(np.max(np.abs(repaired-target)), 1e-5)

    def test_prefix_and_other_boat_cannot_change_local_estimates(self):
        data = data_for()
        run = sample_run()
        run["records"][18]["command_mps2"][0] = [-8., 3.]
        run["records"][5]["velocity_after_mps"][3] = [12., 15.]
        altered = Evaluation.from_run(run, dict(dt=.2, rho=.15), 0, .005, 0)
        m, _, _, _ = build(data)
        new, _, _, _ = build(altered)
        safe = ((data.times <= 18) & (data.hulls == 0)) | (data.hulls == 1)
        for name in m:
            for attr in ("points", "weights"):
                np.testing.assert_allclose(getattr(m[name], attr)[safe], getattr(new[name], attr)[safe])
        old = extract(data.history, np.arange(1, 19), D, .005, 3., "x")
        other = extract(altered.history, np.arange(1, 19), D, .005, 3., "x")
        for t in range(1, 19):
            self.assertEqual(old.packet(t, 0), other.packet(t, 0))

    def test_noiseless_recovery(self):
        data = data_for(0.)
        methods = build(data, 0., 1.)[0]
        for m in methods.values():
            np.testing.assert_allclose(m.points, TRUE[data.hulls], atol=1e-9)


class PacketTests(unittest.TestCase):
    def test_archive_and_label_isolation_before_scoring_mask(self):
        run = sample_run()
        run["records"][13]["free_xy"][0] = False
        d = Evaluation.from_run(run, dict(dt=.2, rho=.15), 0, .005, 0)
        methods, b = evaluate(d, TRUE[d.hulls], D, .005, 3., "same")
        altered = replace(d, velocities=d.velocities + .5)
        other, b2 = evaluate(altered, np.tile(PRIOR, (len(d.times), 1)), D, .005, 3., "same")
        self.assertFalse(np.any((d.times == 13) & (d.hulls == 0)))
        self.assertTrue(b.packet(13, 0).fresh)
        self.assertNotEqual(methods["B"]["v5_mps"], other["B"]["v5_mps"])
        for name in ("A", "B", "C"):
            for field in ("flow_weight", "drag_weight", "thrust_weight", "slice_corrected"):
                self.assertEqual(methods[name][field], other[name][field])
        for k, v in b.columns().items():
            np.testing.assert_array_equal(v, b2.columns()[k])
        archived = unpack(io.BytesIO(pack([b, replace(b2, run="second")])))
        self.assertEqual(archived["same"].packet(13, 0), b.packet(13, 0))
        self.assertRaises(ValueError, unpack, io.BytesIO(pack([b, b2])))

    def test_empty_set_does_not_count_as_a_peer(self):
        x = np.random.default_rng(125).normal(size=(25, 4, 2, 3))
        y = np.einsum("tahk,ak->tah", x, D.encode(TRUE, BASE))
        y[:, 1] = 0.
        hist = History(x, y, np.ones((25, 4), bool), BASE)
        b = extract(hist, [25], D, 0., 1., "fault")
        p = b.packet(25, 1)
        self.assertTrue(p.empty)
        self.assertFalse(p.eligible)
        self.assertEqual((p.lower, p.upper), D.flow)
        self.assertEqual(peers_at(b.packet(25, 0), [p]), ())

    def test_metadata_and_missing_steps(self):
        batch = extract(data_for().history, np.arange(1, 61), D, .005, 3., "run")
        self.assertEqual({f.name for f in fields(FlowPacket)},
                         {"run", "source", "end", "count", "valid", "empty", "fresh", "lower", "upper"})
        first = batch.packet(1, 0)
        self.assertFalse(first.eligible)
        self.assertEqual((first.lower, first.upper), D.flow)
        p, q = batch.packet(14, 2), batch.packet(15, 2)
        self.assertEqual(q.count, p.count)
        self.assertFalse(q.fresh)
        self.assertFalse(q.eligible)
        self.assertEqual((p.lower, p.upper), (q.lower, q.upper))
        self.assertRaises(ValueError, batch.packet, 62, 0)
        self.assertRaises(ValueError, extract, data_for().history, [3, 3], D, .005, 3., "run")

    def test_duplicate_self_stale_future_and_mixed_episode(self):
        base = FlowPacket("abc", 0, 33, 31, True, False, True, .05, .15)
        peer = replace(base, source=1, lower=.09, upper=.12)
        received = [peer, peer, base, replace(peer, run="another"), replace(peer, end=32),
                    replace(peer, end=34), replace(peer, source=2, fresh=False),
                    replace(peer, source=3, valid=False, empty=True)]
        self.assertEqual(peers_at(base, received), (peer,))
        self.assertRaises(ValueError, peers_at, base, received+[replace(peer, lower=.10)])

    def test_endpoints_have_joint_drag_and_thrust_witnesses(self):
        data = data_for()
        t, h = data.times, data.hulls
        batch = extract(data.history, np.unique(t), D, .005, 3., "run")
        ix = batch.indices(t, h)
        fit = data.history.solve(t, h)
        scale = data.history.coefficient_scales(fit, t, h, None, D, .005)
        lo, hi = fit.coef-3.*scale, fit.coef+3.*scale
        for beta in (batch.lower[ix], batch.upper[ix]):
            # Independently derive the intersection of admissible drag ranges.
            left = np.maximum.reduce([D.drag[0]*fit.d0, lo[:, 1], lo[:, 2]/beta,
                                      (1-hi[:, 0]/D.thrust[0])/D.dt])
            right = np.minimum.reduce([D.drag[1]*fit.d0, hi[:, 1], hi[:, 2]/beta,
                                       (1-lo[:, 0]/D.thrust[1])/D.dt])
            self.assertTrue(np.all((left <= right+1e-10)[batch.valid[ix]]))

    def test_opportunity_reproduces_original_and_does_not_mutate(self):
        data = data_for()
        batch = extract(data.history, np.unique(data.times), D, .005, 3., "x")
        old = peer_opportunity(data, D, .005, None, 3.)
        before = {k: v.copy() for k, v in batch.columns().items()}
        opp = opportunities(batch, data.times, data.hulls, D)
        self.assertEqual(opp.present.mean(), old["peer_opportunity"])
        self.assertFalse(np.any(opp.source == data.hulls))
        for k, v in batch.columns().items():
            np.testing.assert_array_equal(before[k], v)


if __name__ == "__main__":
    unittest.main()
