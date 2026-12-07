"""Regression checks for scene alignment, hidden radius excursions and late handoff."""
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import torch

from core.env.target_motion import TargetState, advance_target_state
from ch4_nominal_baseline_v2.frozen_replay import checked_trace, step_separation
from ch4_nominal_baseline_v2.replay_metrics import (box_distances, collision_approaches, plot_timeouts, reachable_distance,
                                                    same_input_actions, separation_events, timeout_summary, write_report)


def frame(step):
    zero = np.zeros((4, 3)).tolist()
    return dict(step=step, gate=[True] * 4, observations=np.zeros((4, 28)).tolist(),
                actor=copy.deepcopy(zero), applied=copy.deepcopy(zero), residual_mps2=zero,
                command_mps2=zero, start_m=zero, end_m=copy.deepcopy(zero), clearance_before_m=[1.] * 4,
                clearance_after_m=[1.] * 4, collision_records=[])


def windows(n):
    return [dict(step=100+i, found_step=99, delivery_step=100, start_distance_m=2., end_distance_m=1.5,
                 step_min_m=1., hold=0, entries=0, exits=0, reachable_distance_lower_bound_m=0.) for i in range(n)]


class ReplayDiagnosticsTests(unittest.TestCase):
    def test_first_mover_not_necessarily_collision_hull(self):
        ref = [frame(i) for i in (1, 2, 3)]
        policy = copy.deepcopy(ref[:2])
        policy[0]["end_m"][0][0] = .5
        policy[0]["actor"][1][0] = .9
        policy[0]["gate"][1] = False
        policy[0]["applied"][0][0] = .5
        policy[1]["end_m"][1][0] = .8
        policy[1]["collision_records"] = [dict(agent_id=1, obstacle_id=0)]
        result = separation_events(ref, policy)
        self.assertEqual(result["common_steps"], 2)
        self.assertEqual([r["hull"] for r in result["first_position_difference"]["hulls"]], [0])
        self.assertEqual([r["hull"] for r in result["first_applied_difference"]["hulls"]], [0])
        box = dict(center=[1., 0., 0.], size=[.4, .2, .2])
        approach, = collision_approaches(ref, policy, [box])
        self.assertEqual(approach["first_hull_divergence"]["step"], 2)
        self.assertEqual(approach["first_closer_to_hit_box_than_d2"]["step"], 2)
        self.assertAlmostEqual(approach["final_five_paired_steps"][-1]["obstacle_before_m"], .8)
        self.assertAlmostEqual(approach["final_five_paired_steps"][-1]["obstacle_after_m"], 0.)
        self.assertAlmostEqual(box_distances([[1.5, .5, .1]], [box])[0], .5)

    def test_tolerance_and_shared_input_with_closed_gates(self):
        a, b = frame(1), frame(1)
        b["end_m"][0][0] = 1.e-7
        self.assertIsNone(separation_events([a], [b])["first_position_difference"])
        class Constant:
            def __init__(self, value):
                self.value = value
            def step(self, observations, explore):
                assert not explore and observations.shape == (4, 28)
                return [torch.full((1, 3), self.value) for _ in range(4)]
        a["gate"][1] = False
        rows = same_input_actions([a], Constant(0.), Constant(1.))
        self.assertEqual(rows[0]["open_max_abs_difference"], 1.)
        self.assertEqual(rows[0]["alternative_open_fraction_abs_ge_099"], 1.)
        self.assertIsNone(rows[1]["open_max_abs_difference"])

    def test_reflection_exits_and_reenters_with_both_ends_inside(self):
        bounds = torch.tensor([20., 20., 8.])
        start = TargetState([19.96, 8., 4.], [.4, 0., 0.], 0, "constant_velocity_reflect_v1")
        native = SimpleNamespace(dt=.2, target_state=advance_target_state(start, .2, bounds.numpy()),
                                 space_size=bounds, ground_truth_obstacles=[], target_obstacle_clearance=.2,
                                 target_capture_radius=.8)
        boat = np.array([19.18, 8., 4.])
        lo, hi, entries, exits = step_separation(native, start, boat, boat)
        np.testing.assert_allclose([lo, hi], [.78, .82], atol=1e-7)
        self.assertEqual((entries, exits), (1, 1))

    def test_budget_is_a_necessary_bound_not_a_fixed_late_step(self):
        self.assertAlmostEqual(reachable_distance(np.zeros(3), [3., 4., 3.], 2., 1., 1.), np.hypot(3., 1.))
        self.assertEqual(timeout_summary(windows(5), 5, .8)["diagnosis"], "insufficient_time_even_at_speed_limit")
        self.assertEqual(timeout_summary(windows(6), 5, .8)["diagnosis"], "never_reached_radius")
        inside = windows(5)
        inside[0]["start_distance_m"] = .75
        self.assertFalse(timeout_summary(inside, 5, .8)["insufficient_time_even_at_speed_limit"])

    def test_repeated_exits_and_late_first_contact(self):
        rows = windows(12)
        rows[-1]["step_min_m"] = .7
        self.assertEqual(timeout_summary(rows, 5, .8)["diagnosis"], "first_contact_in_final_incomplete_window")
        rows[3].update(step_min_m=.7, entries=1, hold=1)
        rows[4].update(step_min_m=.7, exits=1)
        rows[-1].update(entries=1, exits=1)
        summary = timeout_summary(rows, 5, .8)
        self.assertEqual((summary["diagnosis"], summary["first_contact_step"], summary["hold_resets"]),
                         ("repeated_exits", 103, 1))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "REPORT.md"
            write_report(dict(first_differences={}, approaches_to_hit_box={}, same_observation_actions={},
                              timeout_diagnoses={3: summary}), path)
            self.assertIn("003", path.read_text(encoding="utf-8"))

    def test_receipt_detects_difference_despite_same_termination_and_step(self):
        expected = dict(steps=36, termination="obstacle_collision", team_return=.5)
        with patch("ch4_nominal_baseline_v2.frozen_replay.trace_mission",
                   return_value=(dict(expected, team_return=.6), [frame(1)])):
            with self.assertRaisesRegex(ValueError, "team_return"):
                checked_trace(None, 28, None, expected, collision=True)

    def test_offline_plot_contains_all_five_distance_and_hold_curves(self):
        traces = {scene: windows(10) for scene in (3, 8, 15, 20, 27)}
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"matplotlib": None}):
            path = plot_timeouts(traces, Path(folder) / "handoff_timeouts.png", .8, 5)
            svg = ElementTree.parse(path).getroot()
            self.assertEqual(path.suffix, ".svg")
            self.assertEqual(len(svg.findall(".//{*}polyline")), 10)
            self.assertIn("Scene 027", "".join(svg.itertext()))


if __name__ == "__main__":
    unittest.main()
