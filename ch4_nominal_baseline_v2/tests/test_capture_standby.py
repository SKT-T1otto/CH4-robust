"""Exercise Chapter 4 capture, terminal reward and standby observation through actual mission steps."""
import unittest

import numpy as np
import torch

from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from chapter4_interval_robust.nominal_maddpg.replay import NominalReplay
from chapter4_interval_robust.nominal_maddpg.runtime import NominalRuntime
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from ch4_nominal_baseline_v2.capture import reflected_separation
from ch4_nominal_baseline_v2.mission_feedback import mission_feedback
from core.env.target_motion import TargetState, advance_target_state


def capture_case(catalog, executor_x):
    scene = catalog.scene("validation", 1)
    rows = []
    with NominalRuntime(catalog.config, scene, ZeroResidualPolicy(), NominalReplay(16, 7), 1) as run:
        core = run.world.core
        # Isolate separation: a stationary executor and a target travelling at 0.4 m/s towards the wall.
        core._agent_pos[3] = core._vec([executor_x, 10., 4.])
        core._agent_vel[3].zero_()
        core._prior_strength[3] = 0.
        core._buoyancy_bias[3] = 0.
        run.world.plant.native_drag[3] = 0.
        core.target_state = TargetState([19.64, 10., 4.], [.4, 0., 0.], 0, scene["target_motion_mode"],
                                        obstacle_layout_id=core.obstacle_layout_id)
        core._task_target.copy_(core._vec(core.target_state.position))
        core._publish_detection(0)
        boat = core._agent_pos[3].numpy().copy()
        with mission_feedback(run.rt):
            for tick in range(1, 11):
                start = core.target_state
                middle = advance_target_state(start, core.dt / 2, core.space_size.numpy(), core.ground_truth_obstacles,
                                              clearance=core.target_obstacle_clearance)
                row = run.advance()
                np.testing.assert_array_equal(core._agent_pos[3].numpy(), boat)
                end = core.target_state
                rows.append(dict(step=tick, distances=[float(np.linalg.norm(boat - point.position))
                                                       for point in (start, middle, end)],
                                 reflections=end.reflection_count - start.reflection_count,
                                 hold=core._capture_hold_counter, observed_hold=float(row["next_observations"][3][21]),
                                 contact_steps=core.capture_contact_step_count, full_hold_steps=core.capture_full_hold_step_count,
                                 replay_done=bool(run.replay.done_buffs[3][tick-1]), terminal=run.terminal,
                                 success=bool(run.rt.env.get_episode_result()["success"]),
                                 completion_award=float(core.last_reward_components["reward_completion_event"][3])))
                if run.terminal:
                    break
    return rows


def standby_case(catalog):
    scene = catalog.scene("validation", 1)
    policy = FrozenEvaluationPolicy(SingleCriticLearner(catalog.config, 17))
    weights = policy.verify_frozen()
    actor_inputs = []

    def record_input(module, args):
        actor_inputs.append(float(args[0][0, 21]))

    rows = []
    with (NominalRuntime(catalog.config, scene, policy, NominalReplay(32, 7), 1, mode="evaluation", catalog=catalog) as run,
          mission_feedback(run.rt), policy.networks.actors[3].register_forward_pre_hook(record_input)):
        core = run.world.core
        for tick in range(1, 23):
            old_goal = run.rt.guidance.agent_assignments[3].final_waypoint
            nav = core._nav_targets[3].clone()
            distance_before = float(torch.norm(nav - core._agent_pos[3]))
            row = run.advance()
            if 16 <= tick <= 22:
                new_goal = run.rt.guidance.agent_assignments[3].final_waypoint
                distance_after = float(torch.norm(nav - core._agent_pos[3]))
                raw_progress = float(core.last_reward_components["reward_progress"][3])
                rows.append(dict(step=tick, old_goal=list(old_goal), new_goal=list(new_goal),
                                 distance_to_next=float(np.linalg.norm(core._agent_pos[3].numpy() - np.array(new_goal))),
                                 actor_input=actor_inputs[-1], replay_input=float(run.replay.obs_buffs[3][tick-1][21]),
                                 next_obs=float(row["next_observations"][3][21]),
                                 replay_next=float(run.replay.next_obs_buffs[3][tick-1][21]),
                                 applied_gate=bool(row["action_enabled"][3]), paid=bool(core._executor_wait_hold_event),
                                 hold_last_step=int(core.hold_counters[3]), rewards_paid=int(core.hold_success_counts[3]),
                                 measured_standby_bonus=raw_progress - 8. * (distance_before - distance_after)))
    assert len(actor_inputs) == 22 and weights == policy.verify_frozen()
    return dict(scene=scene["scenario_id"], weights_sha256=weights, steps=rows)


class CaptureAndStandbyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = SceneCatalog()

    def test_reflection_breaks_hold_and_five_new_steps_are_required(self):
        rows = capture_case(self.catalog, 19.18)
        self.assertEqual([r["hold"] for r in rows], [1, 2, 3, 4, 0, 1, 2, 3, 4, 5])
        bounce = rows[4]
        np.testing.assert_allclose(bounce["distances"], [.78, .82, .78], atol=2e-6)
        self.assertEqual((bounce["reflections"], bounce["contact_steps"], bounce["full_hold_steps"]), (1, 5, 4))
        self.assertEqual(bounce["observed_hold"], 0.)
        for r in rows:
            complete = r["step"] == 10
            self.assertEqual((r["success"], r["terminal"], r["replay_done"]), (complete,) * 3)
            self.assertEqual(r["completion_award"], 500. if complete else 0.)

    def test_reflection_entirely_inside_can_complete(self):
        rows = capture_case(self.catalog, 19.24)
        self.assertEqual([r["hold"] for r in rows], [1, 2, 3, 4, 5])
        self.assertEqual(rows[-1]["reflections"], 1)
        self.assertLess(max(rows[-1]["distances"]), .8)
        self.assertTrue(rows[-1]["success"])

    def test_two_reflections_with_a_moving_executor_and_obstacle_clearance(self):
        bounds = np.array([20., 20., 8.])
        boxes = [dict(center=[18.5, 10., 4.], size=[2.4, 1., 1.])]
        start = TargetState([19.95, 10., 4.], [1., 0., 0.], 0, "constant_velocity_reflect_v1")
        end = advance_target_state(start, .2, bounds, boxes, clearance=.2)
        self.assertEqual(end.reflection_count, 2)
        # Wall at t=.05 s, expanded obstacle face at t=.15 s. Lateral separation is fixed at 2 m.
        distances = reflected_separation(start, end, np.array([19.15, 8., 4.]), np.array([19.19, 8., 4.]),
                                         .2, bounds, boxes, .2)
        np.testing.assert_allclose(distances, [np.hypot(.72, 2.), np.hypot(.84, 2.)], atol=1e-12, rtol=0)

    def test_simultaneous_corner_reflection(self):
        bounds = np.array([20., 20., 8.])
        start = TargetState([19.96, 19.96, 4.], [.4, .4, 0.], 0, "constant_velocity_reflect_v1")
        end = advance_target_state(start, .2, bounds)
        self.assertEqual(end.reflection_count, 1)
        distances = reflected_separation(start, end, np.array([19.4, 19.4, 4.]), np.array([19.44, 19.44, 4.]),
                                         .2, bounds, [], 0.)
        np.testing.assert_allclose(distances, np.array([.52, .58])*np.sqrt(2), atol=1e-12, rtol=0)

    def test_excursion_at_quarter_step_is_missed_by_midpoint_sampling(self):
        bounds = [20., 20., 8.]
        boat = [19.19, 10., 4.]
        start = TargetState([19.98, 10., 4.], [.4, 0., 0.], 0, "constant_velocity_reflect_v1")
        middle = advance_target_state(start, .1, bounds)
        end = advance_target_state(start, .2, bounds)
        self.assertTrue(all(np.linalg.norm(state.position - boat) < .8 for state in (start, middle, end)))
        distances = reflected_separation(start, end, boat, boat, .2, bounds, [], 0.)
        np.testing.assert_allclose(distances, [.75, .81], atol=1e-12, rtol=0)

    def test_natural_reassignment_resets_real_actor_and_replay(self):
        rows = standby_case(self.catalog)["steps"]
        before, at, after = rows[3:6]
        self.assertEqual([r["hold_last_step"] for r in rows[:5]], [1, 2, 3, 4, 5])
        self.assertAlmostEqual(before["next_obs"], .8)
        self.assertEqual((at["step"], at["old_goal"], at["new_goal"]), (20, [7., 7., 1.5], [9., 11., 3.5]))
        self.assertGreater(at["distance_to_next"], .8)
        self.assertEqual((at["next_obs"], at["replay_next"], after["actor_input"], after["replay_input"]), (0.,)*4)
        self.assertTrue(after["applied_gate"])
        self.assertEqual([r["step"] for r in rows if r["paid"]], [20])
        self.assertAlmostEqual(at["measured_standby_bonus"], 1.2, places=5)
        self.assertEqual(rows[-1]["rewards_paid"], 1)


if __name__ == "__main__":
    unittest.main()
