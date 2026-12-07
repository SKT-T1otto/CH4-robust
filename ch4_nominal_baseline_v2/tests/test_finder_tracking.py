"""Bounded physical tests for local tracking, delayed updates and executor-only completion."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chapter3_bser.integration.control_context import AgentAssignmentContextV1
from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from chapter4_interval_robust.nominal_maddpg.replay import NominalReplay
from chapter4_interval_robust.nominal_maddpg.runtime import NominalRuntime
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from ch4_nominal_baseline_v2.finder_tracking import FinderTrack, tracking_feedback
from ch4_nominal_baseline_v2.nominal_missions import evaluate_one
from ch4_nominal_baseline_v2.retrain import NominalTrainer
from core.env.target_motion import TargetState
from experiments.ch4_work1_recoverability.records import Branch, RepairedMissionRuntime


def place_target(core, position, velocity):
    core.target_state = TargetState(position, velocity, core.step_count, core.target_state.motion_mode,
                                    obstacle_layout_id=core.obstacle_layout_id)
    core._task_target.copy_(core._vec(position))


class FinderTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = SceneCatalog()

    @contextmanager
    def mission(self, policy=None):
        scene = self.catalog.scene("validation", 3)
        options = {"mode": "evaluation", "catalog": self.catalog} if policy is not None else {}
        with NominalRuntime(self.catalog.config, scene, policy or ZeroResidualPolicy(), NominalReplay(32, 7),
                            episode_id=3, **options) as run, tracking_feedback(run.rt) as (_, track):
            yield run, run.world.core, track

    def test_native_discovery_moves_only_finder_and_replay_matches_actor(self):
        policy = FrozenEvaluationPolicy(SingleCriticLearner(self.catalog.config, 17))
        with self.mission(policy) as (run, core, track):
            first = run.advance()
            self.assertEqual((core.found_step, core.finder_idx), (1, 0))
            self.assertIsNone(run.rt.env.get_public_delivered_target())
            np.testing.assert_array_equal(np.asarray(first["next_observations"])[:3, 20], [0, 1, 1])
            anchor = core._agent_pos[:3].clone()
            receipt_steps, executor_goals = [], []
            samples = {1: core.target_state.position.copy()}
            for t in range(2, 26):
                row = run.advance()
                samples[t] = core.target_state.position.copy()
                receipt = run.rt.env.get_public_delivered_target()
                sample = receipt["payload"]["sample_step"]
                receipt_steps.append((sample, receipt["received_step"]))
                np.testing.assert_array_equal(receipt["payload"]["position"], samples[sample])
                self.assertEqual(run.rt.guidance.agent_assignments[0].assignment_kind, "finder_tracking")
                np.testing.assert_array_equal(row["action_enabled"][:3], [True, False, False])
                self.assertTrue(np.array_equal(row["actions"][0], row["proposed_actions"][0]))
                self.assertTrue(torch.equal(core._agent_pos[1:3], anchor[1:]))
                self.assertEqual(int(torch.count_nonzero(core._agent_vel[1:3])), 0)
                self.assertEqual(int(torch.count_nonzero(core.last_reward_components["reward_find_event"])), 0)
                self.assertFalse(bool(row["dones"][0]))
                self.assertTrue(torch.equal(run.replay.ac_buffs[0][t-1], torch.as_tensor(row["actions"][0])))
                np.testing.assert_array_equal(np.asarray(row["next_observations"])[0, 12:15],
                                              (core._agent_task_est[0] - core._agent_pos[0]).numpy())
                np.testing.assert_array_equal(np.asarray(row["next_observations"])[3, 12:15],
                                              (core._agent_task_est[3] - core._agent_pos[3]).numpy())
                executor_goals.append(run.rt.guidance.executor_assignment.target_region)
            self.assertEqual(receipt_steps, [(i-1, i) for i in range(2, 26)])
            self.assertGreater(float(torch.linalg.vector_norm(core._agent_pos[0] - anchor[0])), .1)
            self.assertGreater(len(set(executor_goals)), 1)
            self.assertEqual((core.found_step, core.handoff_step, core.executor_received_target_step,
                              core.ch3_handoff_count, track.delivered_updates), (1, 1, 2, 1, 23))
            self.assertEqual(core._capture_hold_counter, 0)
            policy.verify_frozen()

    def test_reflection_loss_and_reacquisition_use_only_finder_samples(self):
        with self.mission() as (run, core, track):
            core._agent_pos[1] = core._vec([19., 10., 4.])
            core._agent_vel[1].zero_()
            place_target(core, [19.91, 10., 4.], [.4, 0., 0.])
            run.advance()
            self.assertEqual(core.finder_idx, 1)
            run.advance()
            packet = run.rt.env.get_public_delivered_target()
            self.assertGreater(packet["payload"]["velocity"][0], 0.)
            self.assertLess(core.target_state.velocity[0], 0.)
            reflected = core.target_state.position.copy()
            run.advance()
            packet = run.rt.env.get_public_delivered_target()
            self.assertEqual((packet["payload"]["sample_step"], packet["received_step"]), (2, 3))
            np.testing.assert_array_equal(packet["payload"]["position"], reflected)
            self.assertLess(packet["payload"]["velocity"][0], 0.)
            last = track.last_seen.copy()
            # Move the fixture close to an idle vessel, beyond the finder's range.
            place_target(core, core._agent_pos[0].tolist(), [.05, 0., 0.])
            run.advance()
            in_flight = run.rt.env.get_public_delivered_target()
            self.assertEqual((in_flight["payload"]["sample_step"], in_flight["received_step"]), (3, 4))
            for _ in range(2):
                run.advance()
                stale = run.rt.env.get_public_delivered_target()
                self.assertEqual(stale["payload"], in_flight["payload"])
                self.assertEqual(stale["received_step"], 4)
                self.assertEqual(track.last_seen.sample_step, 3)
                expected = last.position + last.velocity * (core.step_count - 3) * core.dt
                np.testing.assert_allclose(core._agent_task_est[1].numpy(), expected, atol=2e-5)
                self.assertFalse(core._agent_task_known[0].item())
            place_target(core, core._agent_pos[1].tolist(), [0., .08, 0.])
            run.advance()
            self.assertEqual(track.last_seen.sample_step, 7)
            self.assertEqual(run.rt.env.get_public_delivered_target()["payload"]["sample_step"], 3)
            run.advance()
            fresh = run.rt.env.get_public_delivered_target()
            self.assertEqual((fresh["payload"]["sample_step"], fresh["received_step"]), (7, 8))
            self.assertEqual((track.missed_steps, core.ch3_handoff_count), (3, 1))

    def test_only_executor_completes_after_five_steps_in_radius(self):
        with self.mission() as (run, core, track):
            target = core._agent_pos[2].numpy().copy()
            place_target(core, target, [.03, 0., 0.])
            core._agent_pos[3] = core._vec(target + [.15, 0., 0.])
            core._agent_vel[3].zero_()
            for t in range(1, 7):
                row = run.advance()
                self.assertEqual(core.finder_idx, 2)
                self.assertEqual(core._capture_hold_counter, t-1)
                self.assertEqual(bool(core.agent_finished[2]), t == 6)
                self.assertEqual(bool(row["dones"][0]), t == 6)
            self.assertTrue(core.mission_complete)
            self.assertEqual((core.success_step, core.ch3_handoff_count, track.delivered_updates), (6, 1, 4))
            self.assertFalse(row["next_action_enabled"].any())

    def test_known_map_detour_alternate_observation_point_and_braking(self):
        start, turn, goal = (2., 4., 2.), (3., 5., 2.), (6., 4., 2.)
        mapper = SimpleNamespace(segment_is_free=lambda a, b: tuple(b) in (start, turn),
                                 grid_astar_path=lambda a, b, role: dict(reachable=True, points=[start, turn, goal]))
        core = SimpleNamespace(finder_idx=0, _agent_pos=torch.tensor([start]), map_module=mapper,
                               _agent_task_est=torch.tensor([[5., 4., 2.]]), space_size=torch.tensor([20.,20.,8.]))
        track = FinderTrack(core)
        track.offset = np.array([1., 0., 0.])
        item = AgentAssignmentContextV1(0, "searcher", "hold", "UNASSIGNED", start, (), start, start, True, False, False)
        route = track.assignment(item)
        self.assertEqual((route.final_waypoint, route.tracking_waypoint, route.hold_state), (goal, turn, False))
        mapper.grid_astar_path = lambda a, b, role: dict(reachable=False, points=[])
        mapper.segment_is_free = lambda a, b: tuple(b) == (4., 4., 2.)
        alternate = track.assignment(item)
        self.assertEqual((alternate.final_waypoint, alternate.hold_state), ((4., 4., 2.), False))
        mapper.segment_is_free = lambda a, b: False
        hold = track.assignment(item)
        self.assertEqual((hold.hold_state, hold.reachable, hold.tracking_waypoint), (True, False, start))

    def test_completed_training_and_d2_evaluation_export_tracking(self):
        initialize = Branch.__init__
        advance = RepairedMissionRuntime.advance

        def close_start(branch, *args, **kwargs):
            initialize(branch, *args, **kwargs)
            core = branch.core
            target = core._agent_pos[2].numpy().copy()
            place_target(core, target, [.03, 0., 0.])
            core._agent_pos[3] = core._vec(target + [.10, 0., 0.])
            core._agent_vel[3].zero_()

        def bounded(runtime, model, *, explore):
            self.assertLess(runtime.step, 8, "the controlled close-start mission should already have finished")
            return advance(runtime, model, explore=explore)

        with (TemporaryDirectory() as tmp, patch.object(Branch, "__init__", close_start),
              patch.object(RepairedMissionRuntime, "advance", bounded)):
            trainer = NominalTrainer(2729, Path(tmp) / "attempt", catalog=self.catalog)
            trained = trainer.run_episode()
            reference = evaluate_one(self.catalog, "validation", 3, ZeroResidualPolicy())
            self.assertEqual(trainer.team_steps, 6)
            self.assertEqual(trainer.replay.insertions, 6)
            self.assertEqual(trainer.learner.rounds, 0)
            expected = dict(finder=2, post_discovery_observations=5, out_of_range_steps=0,
                            delivered_updates=4, last_sample_step=6, last_update_delivery_step=6)
            for row in (trained, reference):
                self.assertTrue(row["success"])
                self.assertEqual(row["finder_tracking"], expected)


if __name__ == "__main__":
    unittest.main()
