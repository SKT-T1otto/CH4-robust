"""Analytic checks for matched, causal, one-hop Step 4.2 fusion."""
from dataclasses import replace
import unittest

import numpy as np

from .benchmark import Evaluation, PRIOR
from .estimators import ConditionalSet
from .flow_evidence import extract, FlowPacket
from .flow_fusion import combine, received, replay_inbox
from .fusion_study import infer, evaluate
from .test_identification import D, TRUE, sample_run
from .test_split_flow import data_for


LOCAL = FlowPacket("r", 0, 18, 15, True, False, True, .05, .15)
PEER = replace(LOCAL, source=1, lower=.13)
POINT = np.array([[.1, 1., 1.]])


def example(packets, *, local=LOCAL, w=(.004, .018), point=POINT, **kwargs):
    region = ConditionalSet(point, np.array([[local.lower, .85, .85]]),
                            np.array([[local.upper, 1.2, 1.1]]), np.array([[.75, .085, w[0]]]),
                            np.array([[1.2, .12, w[1]]]), np.array([local.valid]), np.array([local.empty]))
    return combine(point, np.array([.1]), region, received(local, packets, D), D, **kwargs)


class FusionTests(unittest.TestCase):
    def test_four_methods_and_private_parameters(self):
        d, result = example([PEER])
        self.assertTrue(d.accepted[0])
        for name, expected in (("local", .1), ("mean", .12), ("weighted", (.1+25*.14)/26),
                               ("intersection", .13)):
            self.assertAlmostEqual(result[name].points[0, 0], expected)
            np.testing.assert_array_equal(result[name].points[:, 1:], POINT[:, 1:])
        self.assertAlmostEqual(result["intersection"].lower[0], .13)
        self.assertAlmostEqual(result["intersection"].upper[0], .15)

    def test_intersection_order_and_duplicate_invariance(self):
        other = replace(PEER, source=2, lower=.12, upper=.14)
        d, r1 = example([PEER, other, other])
        _, r2 = example([other, PEER])
        self.assertEqual(d.sources[0], 2)
        self.assertAlmostEqual(r1["intersection"].lower[0], .13)
        self.assertAlmostEqual(r1["intersection"].upper[0], .14)
        for k in r1:
            np.testing.assert_array_equal(r1[k].points, r2[k].points)
        self.assertRaises(ValueError, example, [PEER, replace(PEER, lower=.14)])

    def test_stale_future_self_other_episode_and_absent(self):
        d, outputs = example([LOCAL, replace(PEER, end=17), replace(PEER, end=19),
                              replace(PEER, run="other"), replace(PEER, valid=False),
                              replace(PEER, fresh=False)])
        self.assertEqual(d.sources[0], 0)
        for m in outputs.values():
            np.testing.assert_array_equal(m.points, POINT)
            self.assertEqual((m.lower[0], m.upper[0]), D.flow)

    def test_empty_conflict_outside_and_fixed_drag_fallback(self):
        opposite = replace(PEER, source=2, lower=.05, upper=.08)
        cases = [("conflict", example([PEER, opposite])),
                 ("unavailable", example([PEER], local=replace(LOCAL, valid=False, empty=True))),
                 ("outside", example([PEER], local=replace(LOCAL, lower=.085), w=(.0102, .018))),
                 ("incompatible", example([replace(PEER, lower=.14)], w=(.004, .01275)))]
        for reason, (decision, outputs) in cases:
            self.assertTrue(getattr(decision, reason)[0], reason)
            self.assertFalse(decision.accepted[0])
            for result in outputs.values():
                np.testing.assert_array_equal(result.points, POINT)
                np.testing.assert_array_equal(result.lower, outputs["local"].lower)
                np.testing.assert_array_equal(result.upper, outputs["local"].upper)

    def test_shrink_without_moving_point_and_zero_width(self):
        _, m = example([replace(PEER, lower=.09, upper=.11)])
        np.testing.assert_array_equal(m["intersection"].points, POINT)
        self.assertAlmostEqual(m["intersection"].upper[0]-m["intersection"].lower[0], .02)
        with np.errstate(all="raise"):
            _, m = example([replace(PEER, upper=.13)])
        self.assertAlmostEqual(m["weighted"].points[0, 0], .13)
        self.assertAlmostEqual(m["intersection"].points[0, 0], .13)

    def test_gate_ablation_and_mirrored_payload(self):
        broad = replace(PEER, lower=.06)
        self.assertFalse(example([broad])[0].accepted[0])
        self.assertTrue(example([broad], all_fresh=True)[0].accepted[0])
        d, out = example([PEER], reflect=True)
        self.assertEqual(d.sources[0], 1)
        self.assertAlmostEqual(out["intersection"].points[0, 0], .07)
        self.assertRaises(ValueError, example, [replace(PEER, upper=np.nan)])

    def test_packet_delivery_vectorization_matches_individual_inboxes(self):
        data = data_for()
        b = extract(data.history, np.arange(8, 60, 5), D, .005, 3., "x")
        t, h = np.repeat(b.ends, 4), np.tile(np.arange(4), len(b.ends))
        mask = np.random.default_rng(83).random((len(t), 4)) > .3
        inbox = replay_inbox(b, t, h, D, delivered=mask)
        for gate in (False, True):
            lo, hi, usable = inbox.select(D, all_fresh=gate)
            for j, (end, source) in enumerate(zip(t, h)):
                frames = [b.packet(end, k) for k in range(4) if mask[j, k]]
                one = received(b.packet(end, source), frames*2, D)
                left, right, selected = one.select(D, all_fresh=gate)
                np.testing.assert_array_equal(lo[j, usable[j]], left[selected])
                np.testing.assert_array_equal(hi[j, usable[j]], right[selected])

    def test_future_actions_and_offline_labels_cannot_enter_decisions(self):
        d = data_for()
        run = sample_run()
        run["records"][18]["command_mps2"][1] = [7., -4.]
        alt = Evaluation.from_run(run, dict(dt=.2, rho=.15), 0, .005, 0)

        def replay(x):
            batch = extract(x.history, np.arange(8, 60, 5), D, .005, 3., "x")
            result = infer(x.history, x.measured, x.positions, x.filtered, x.free, batch, D, .005, 3.)
            return batch, result[-1]

        b, original = replay(d)
        _, other = replay(alt)
        for name, result in original.items():
            for k in ("points", "lower", "upper"):
                np.testing.assert_allclose(getattr(result, k)[:12], getattr(other[name], k)[:12])
        before = evaluate(d, TRUE[d.hulls], b, D, .005, 3.)
        after = evaluate(replace(d, velocities=d.velocities+.3), np.broadcast_to(PRIOR, TRUE[d.hulls].shape),
                         b, D, .005, 3.)
        self.assertNotEqual(before["B_intersection"]["v5_mps"], after["B_intersection"]["v5_mps"])
        for key in ("offered", "accepted", "changed", "width", "conflict", "incompatible"):
            self.assertEqual(before["B_intersection"][key], after["B_intersection"][key])

    def test_archive_support_must_match_completed_measurements(self):
        d = data_for()
        b = extract(d.history, np.arange(8, 60, 5), D, .005, 3., "x")
        for bad in (replace(b, count=b.count+1), replace(b, fresh=~b.fresh), replace(b, ends=b.ends+1)):
            self.assertRaises(ValueError, infer, d.history, d.measured, d.positions, d.filtered,
                              d.free, bad, D, .005, 3.)


if __name__ == "__main__":
    unittest.main()
