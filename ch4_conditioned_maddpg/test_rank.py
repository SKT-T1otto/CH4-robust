"""Model support, ranking and regret counterexamples, with no environment run."""
import unittest

import numpy as np

from ch4_identification.benchmark import Evaluation
from ch4_identification.test_identification import sample_run
from .test_conditioning import stream
from .rank import compare, supported_models
from .online import DOMAIN


class RankTests(unittest.TestCase):
    def test_different_values_same_choice(self):
        test = compare([[1, 2, 3], [7, 8, 9]], .025)
        self.assertFalse(test["material_pair"])
        self.assertFalse(test["actionable"])

    def test_rank_flip_does_not_imply_regret_improvement(self):
        test = compare([[5, 0, 3], [0, 5, 3]], .025)
        self.assertTrue(test["material_pair"])
        self.assertEqual(test["mean_index"], test["minimax_index"])
        self.assertEqual(test["headroom"], 0.)

    def test_genuine_compromise_and_tie(self):
        x = compare([[12, 7, 4], [4, 8, 10]], .025)
        self.assertEqual((x["mean_index"], x["minimax_index"]), (0, 1))
        self.assertTrue(x["actionable"])
        y = compare([[6, 2, 0], [0, 4, 2]], .025)
        self.assertEqual(y["headroom"], 0.)  # one of two equal mean choices is minimax
        self.assertFalse(y["actionable"])
        self.assertRaises(ValueError, compare, [[0, 1, 2], [1, np.nan, 3]], .01)

    def test_joint_physical_support_and_empty_intersection(self):
        r = sample_run()
        d = Evaluation.from_run(r, dict(dt=.2, rho=.15), 14, .005, 0)
        x, _ = stream(d, [row["command_mps2"] for row in r["records"][:13]])
        region = x.current_region
        i = np.flatnonzero(x.context[:, 8])[0]
        models = supported_models(x, i)
        self.assertEqual(len(models), 2)
        for m in models:
            coef = DOMAIN.encode(np.column_stack((np.full(4, m.beta), m.drag, m.thrust)), x.d0)
            self.assertTrue((coef >= region.coef_lower-1e-10).all())
            self.assertTrue((coef <= region.coef_upper+1e-10).all())
        j = np.flatnonzero(x.context[:, 8])[1]
        region.lower[i, 0], region.upper[j, 0] = .15, .05
        self.assertEqual(supported_models(x, i), ())
