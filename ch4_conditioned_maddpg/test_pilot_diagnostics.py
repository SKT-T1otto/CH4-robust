"""Synthetic checks for the offline comparisons. No simulator or weight files."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from . import paired_review, role_probe


def result(success, value, step=23, start="reset"):
    return dict(start_sha256=start, outcome="success" if success else "pre_collision",
                steps=step, cost=step if success else 500, team_return=value)


class ReviewTests(unittest.TestCase):
    def test_one_case_explains_the_success_change(self):
        a = {i: result(i != 1, i) for i in range(4)}
        b = deepcopy(a)
        b[1] = result(True, 3)
        b[3] = result(True, 5, step=80)
        change = paired_review.contrast(a, b)
        self.assertEqual(change["gained"], [1])
        self.assertEqual(change["lost"], [])
        self.assertEqual(change["success_rate"]["delta"], .25)
        self.assertEqual(change["success_rate"]["without_scene"][1], 0)
        self.assertEqual(change["mean_cost"]["without_scene"][1], 19)
        self.assertEqual(change["higher_return_but_higher_cost"], [3])

    def test_invalid_pairs_and_fractional_tail_rejected(self):
        a = {i: result(True, i) for i in range(4)}
        b = deepcopy(a)
        b[2]["start_sha256"] = "other"
        with self.assertRaises(ValueError):
            paired_review.contrast(a, b)
        with self.assertRaises(ValueError):
            paired_review.contrast(a, {3: a[3]})
        with self.assertRaises(ValueError):
            paired_review.endpoints([a[1], a[2], a[3]])

    def test_additional_cases_exclude_the_first_panel(self):
        def fake_read(path):
            if path.name == "study.json":
                return dict(seeds=[2729], conditions=["combined"], design=list(range(12)))
            i = int(path.stem[-3:])
            good = (i < 4) == (path.parent.name == "full")
            return dict(pair=dict(runs=dict(combined=result(good, i))))
        with (patch.object(paired_review, "audit", return_value=dict(study="control")),
              patch.object(paired_review, "read", side_effect=fake_read)):
            summary = paired_review.analyze(Path("out"), True)
        s = summary["by_seed"]["2729"]
        self.assertEqual(s["additional"]["combined"]["methods"]["full"]["n"], 8)
        self.assertEqual(s["additional"]["combined"]["methods"]["full"]["low25_return"], 4.5)
        self.assertEqual(s["first_four"]["combined"]["changes"]["full-vs-none"]["gained"], list(range(4)))
        self.assertEqual(s["additional"]["combined"]["changes"]["full-vs-none"]["lost"], list(range(4, 12)))
        self.assertIn("新增场景", paired_review.report(summary))


class RoleTests(unittest.TestCase):
    def test_policy_roles_never_change_original_action_or_request_noise(self):
        actions = [torch.full((1, 3), i+1.)/4 for i in range(4)]
        original = deepcopy(actions)

        class Frozen:
            def step(self, observations, explore):
                if explore:
                    raise AssertionError()
                return actions

        for role, kept in (("search", (0, 1, 2)), ("executor", (3,)), ("both", range(4))):
            policy = role_probe.MixedPolicy(Frozen(), role)
            actual = policy.step(None)
            for i, row in enumerate(actual):
                torch.testing.assert_close(row, original[i] if i in kept else torch.zeros_like(row))
                torch.testing.assert_close(actions[i], original[i])
            with self.assertRaises(ValueError):
                policy.step(None, explore=True)
        self.assertEqual(sum(map(len, role_probe.BRANCHES.values())), 8)
        self.assertEqual(role_probe.HORIZON, 32)

    def test_reproduction_rejects_changed_returns_and_incomplete_prefixes(self):
        expected = dict(start_sha256="reset", steps=28, reason="obstacle_collision",
                        found_step=None, delivery_step=None, collision_boats=[3], team_return=-1.)
        role_probe.validate_reproduction(dict(expected, terminal=True), expected)
        for key, other in (("terminal", False), ("team_return", .1), ("steps", 29),
                           ("collision_boats", [2]), ("delivery_step", 1), ("start_sha256", "different")):
            item = dict(expected, terminal=True)
            item[key] = other
            with self.subTest(key=key), self.assertRaises(ValueError):
                role_probe.validate_reproduction(item, expected)

    def test_prefix_is_not_an_outcome_and_alignment_is_required(self):
        baseline = dict(steps=32, terminal=False, reason=None, collision_boats=[], delivery_step=None,
                        rows=[dict(step=i, applied=[[0., 0., 0.] for _ in range(4)],
                                   physics_waypoint_m=[1.]*3, final_waypoint_m=[2.]*3,
                                   command_mps2=[0.]*3, end_m=[3.]*3, gates=[True]*4,
                                   nearest_obstacle_end_m=.8) for i in range(1, 33)])
        changed = deepcopy(baseline)
        changed["rows"][2]["applied"][3][1] = .2
        changed["rows"][5]["end_m"][0] += .02
        traces = dict(D2_zero=baseline, model=changed)
        s = role_probe.summarize(traces)["model"]
        self.assertFalse(s["terminal"])
        self.assertIsNone(s["reason"])
        self.assertEqual(s["first_vs_d2"], dict(executor_residual=3, position=6))
        changed["rows"][0]["step"] = 0
        with self.assertRaises(ValueError):
            role_probe.summarize(traces)


if __name__ == "__main__":
    unittest.main()
