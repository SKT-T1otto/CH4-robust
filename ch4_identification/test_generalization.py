"""Independent geometry, message provenance and frozen-pair checks. No training."""
from dataclasses import replace
import unittest

import numpy as np

from .benchmark import Evaluation, PRIOR
from .flow_evidence import extract
from .flow_fusion import replay_inbox
from .generalization_collect import ARMS, FIRST, INTERIOR, LEVELS, parameters
from .generalization_study import evaluate, ROUTES, METRICS
from .joint_flow import infer, messages, pool
from .test_identification import D, TRUE, sample_run
from .test_split_flow import data_for


def replay(data, **kw):
    return infer(data.history, data.measured, data.positions, data.filtered, data.free, D, .005, 3., **kw)


class IndependentTests(unittest.TestCase):
    def test_scene_average_not_repetition_or_amplitude_weight(self):
        from .generalization_report import means, paired, check_counts
        from .generalization_collect import COUNT
        data = data_for()
        methods, groups = evaluate(data, TRUE[data.hulls], D, .005, 3.)
        for r in ROUTES:
            check_counts(groups[r], {k[len(r)+1:]: v for k, v in methods.items() if k.startswith(r+"_")})
        panel = {(i, a, .005, "B"): {"solo": {k: float(i+j) for k in METRICS}}
                 for i in range(COUNT) for j, a in enumerate(INTERIOR)}
        x = means(panel, INTERIOR, .005, "B")["solo"]
        np.testing.assert_allclose(x[:, 0], np.arange(COUNT)+1.5)
        draws = np.eye(COUNT)
        pair = paired(x, x+3., draws)
        for k in METRICS:
            self.assertEqual(pair[k]["ci95"], [-3., -3.])
            self.assertEqual(pair[k]["lower"], COUNT)

    def test_same_hull_parameters_across_water_levels(self):
        plant = dict(beta_m_per_s=.1, horizontal_thrust_multipliers=[1.]*4, drag_multipliers=[1.]*4, law="linear")
        a = parameters(plant, FIRST)
        b = parameters(plant, FIRST+1)
        self.assertEqual(set(a), set(ARMS))
        self.assertEqual(len(INTERIOR), 4)
        for name in ("drag", "thrust"):
            self.assertEqual(len({tuple(a[k][name]) for k in LEVELS}), 1)
            self.assertNotEqual(a["b100"][name], b["b100"][name])
        for k in INTERIOR:
            self.assertTrue(.05 < a[k]["beta"] < .15 and a[k]["beta"] != .1)

    def test_no_delivery_and_constant_profile(self):
        data = data_for()
        t, h, _ = replay(data)
        n = len(t)
        never = np.zeros((n, 4), bool)
        for est in replay(data, delivery=never)[2].values():
            x = est.values
            for tag in ("cooperative", "same_gate_midpoint", "all_fresh", "mirrored"):
                np.testing.assert_allclose(x[tag], x["solo"], rtol=0., atol=1e-12)
            np.testing.assert_allclose(x["profile_pool"], x["profile_solo"], rtol=0., atol=1e-12)
            self.assertFalse(est.flags["moved"].any())
        batch = extract(data.history, t[::4], D, .005, 3., "same")
        inbox = replay_inbox(batch, t, h, D)
        packet = np.tile([.025, 1.], (n, 1))
        np.testing.assert_allclose(pool(packet, inbox, h)[1], .125)
        np.testing.assert_allclose(pool(np.zeros_like(packet), inbox, h)[1], .1)

    def test_profile_coefficients_and_duplicate_self(self):
        t, h, outputs = replay(data_for())
        rx = outputs["B"].receiver
        fit = rx.white
        data = data_for()
        batch = extract(data.history, t[::4], D, .005, 3., "test")
        inbox = replay_inbox(batch, t, h, D)
        p = messages(fit, rx.region.valid, D)
        solo, pooled = pool(p, inbox, h)
        for i in range(len(t)):
            if not (fit.supported[i] and rx.region.valid[i]):
                np.testing.assert_array_equal(p[i], 0.)
                continue
            d = np.clip(fit.coef[i, 1], fit.d0[i]*.85, fit.d0[i]*1.2)
            c = np.array([0., -.1, 1.])
            var = c @ np.linalg.solve(fit.gram[i], c)
            self.assertAlmostEqual(solo[i], .1+(fit.coef[i, 2]-.1*fit.coef[i, 1])/d)
            self.assertAlmostEqual(p[i, 1]/(d*d/var), 1.)
            idx = [i]+[i-h[i]+j for j in range(4) if inbox.usable[i, j+1]]
            self.assertAlmostEqual(pooled[i], .1+p[idx, 0].sum()/p[idx, 1].sum())
        bad = inbox.usable.copy()
        bad[0, 1] = True
        self.assertRaises(ValueError, pool, p, replace(inbox, usable=bad), h)

    def test_future_guard_all_causal_paths(self):
        full = data_for()
        cut = Evaluation.from_run(dict(sample_run(), records=sample_run()["records"][:34]),
                                  dict(dt=.2, rho=.15), 0, .005, 0)
        outputs, prefix = replay(full)[2], replay(cut)[2]
        for r in ROUTES:
            for tag, values in prefix[r].values.items():
                np.testing.assert_allclose(values, outputs[r].values[tag][:len(values)], rtol=0., atol=1e-10)
            for tag, flags in prefix[r].flags.items():
                np.testing.assert_array_equal(flags, outputs[r].flags[tag][:len(flags)])

    def test_truth_isolation_counts_and_step43_equivalence(self):
        d = data_for()
        m, counts = evaluate(d, TRUE[d.hulls], D, .005, 3., verify=True)
        # Different labels and future scores may not change estimator decisions.
        m2, other = evaluate(replace(d, velocities=d.velocities+1.), np.tile(PRIOR, (len(d.hulls), 1)),
                             D, .005, 3., verify=True)
        for route in ROUTES:
            self.assertNotEqual(m[route+"_cooperative"]["v5_mps"], m2[route+"_cooperative"]["v5_mps"])
            a = counts[route]["all"]
            for k in ("peer", "wide", "offered", "accepted", "moved", "profile_moved"):
                self.assertEqual(a[k], other[route]["all"][k])
                self.assertEqual(a[k], sum(counts[route][g][k] for g in ("early", "middle", "late")))
            self.assertEqual(a["n5"], m[route+"_solo"]["n5"])
            self.assertGreaterEqual(a["offered"], a["accepted"])
            self.assertGreaterEqual(a["accepted"], a["moved"])
            effect = m[route+"_solo"]["v5_mps"]-m[route+"_cooperative"]["v5_mps"]
            self.assertAlmostEqual(effect, a["moved5_gain"]/a["n5"])
            self.assertTrue(all(np.isfinite(m[route+"_cooperative"][f]) for f in METRICS))


if __name__ == "__main__":
    unittest.main()
