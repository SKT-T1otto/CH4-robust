from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.replay import NominalReplay
from chapter4_interval_robust.nominal_maddpg.runtime import NominalRuntime
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from ch4_nominal_baseline_v2.navigation import install_executor_navigation
from ch4_nominal_baseline_v2.mission_feedback import mission_feedback
from ch4_nominal_baseline_v2.search_arrival import SearchArrival, assigned_search_arrivals


def point(x):
    return [x, 2., 3.]


def assignment(x, **changes):
    goal = point(x)
    fields = dict(agent_id=0, assignment_kind="search", assignment_id="first", hold_state=False,
                  reachable=True, final_waypoint=goal, planned_path=[goal])
    fields.update(changes)
    return SimpleNamespace(**fields)


class ArrivalTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SearchArrival()
        self.mapper = SimpleNamespace(endpoint_status=lambda pos, role: {"reachable": True})

    def move(self, target, start, end):
        self.tracker.before_action(target, point(start), 1.)
        return self.tracker.after_action(point(end), 1., self.mapper)

    def test_snapshot_final_endpoint_and_strict_radius(self):
        goal = assignment(8., planned_path=[point(4.), point(8.)])
        self.assertIsNone(self.move(goal, 3., 4.))  # intermediate waypoint
        self.assertIsNone(self.move(goal, 6., 7.))  # ends on the boundary
        self.tracker.before_action(goal, point(7.), 1.)
        goal.final_waypoint[0] = 15.  # new live coordinates cannot alter the pending physical action
        event = self.tracker.after_action(point(7.1), 1., self.mapper)
        self.assertEqual(event, dict(assignment=1, endpoint=point(8.), start=point(7.), end=point(7.1)))
        self.assertIsNone(self.tracker.after_action(point(8.), 1., self.mapper))

    def test_only_a_different_served_endpoint_rearms(self):
        a = assignment(8.)
        self.assertIsNotNone(self.move(a, 6., 8.))
        self.assertIsNone(self.move(a, 8., 8.))
        for inactive in (None, assignment(12., hold_state=True), assignment(12., reachable=False),
                         assignment(12., assignment_kind="hold"), assignment(12., planned_path=[]),
                         assignment(12., planned_path=[point(9.)])):
            self.assertIsNone(self.move(inactive, 10., 12.))
        a = assignment(8., assignment_id="resent", planned_path=[point(6.), point(8.)])
        self.assertIsNone(self.move(a, 6., 8.))
        self.assertEqual(self.move(assignment(12.), 10., 12.)["assignment"], 2)
        self.assertEqual(self.move(a, 6., 8.)["assignment"], 3)

    def test_occupied_assignment_and_unreachable_entry(self):
        self.assertIsNone(self.move(assignment(8.), 8., 8.))
        self.assertIsNone(self.move(assignment(8.), 6., 8.))
        self.mapper.endpoint_status = lambda pos, role: {"reachable": False}
        self.assertIsNone(self.move(assignment(12.), 10., 12.))
        self.mapper.endpoint_status = lambda pos, role: {"reachable": True}
        self.assertIsNone(self.move(assignment(12.), 12., 10.))
        self.assertIsNotNone(self.move(assignment(12.), 10., 12.))

    def test_boat_and_episode_isolation_and_native_terminal_priority(self):
        core = SimpleNamespace(task_found=False, agent_finished=[False]*4, search_arrive_eps=1.,
                               step_count=1, map_module=self.mapper, just_reached_waypoint=[False]*4,
                               _agent_pos=np.array([point(6.)]*4))
        def integrate(discover):
            core._agent_pos[:, 0] = 8.
            core.task_found = discover
        core._apply_agent_dynamics = integrate
        core._capture_search_arrival_rewards = lambda: None
        goals = [assignment(8., agent_id=i) for i in (3, 2, 1, 0)]
        env = SimpleNamespace(unwrapped=core, installed_context=SimpleNamespace(agent_assignments=goals))
        for _ in range(2):  # a new mission can earn the same endpoint again
            with assigned_search_arrivals(env) as events:
                core.task_found = False
                core._agent_pos[:, 0] = 6.
                core.agent_finished[1] = True
                core.just_reached_waypoint = [False]*4
                core._apply_agent_dynamics(True)
                core._capture_search_arrival_rewards()
                self.assertEqual(events, [])  # discovery on this action
                core.task_found = False
                core._agent_pos[:, 0] = 6.
                core._apply_agent_dynamics(False)
                core._capture_search_arrival_rewards()
                self.assertEqual([e["agent"] for e in events], [0, 2])
                self.assertEqual(core.just_reached_waypoint, [True, False, True, False])
            self.assertIs(core._apply_agent_dynamics, integrate)


class NativeRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = SceneCatalog()

    def one_step(self, corrected, *, current_protocol=False):
        # Same registered physical scene in both runs. Only the test fixture's goals are staged:
        # boat 0 enters A only, boat 1 enters B only, boat 2 reaches neither.
        index = 20
        scene = self.catalog.scene("validation", index)
        replay = NominalReplay(4, 42)
        with NominalRuntime(self.catalog.config, scene, ZeroResidualPolicy(), replay, episode_id=index) as runtime:
            rt, core = runtime.rt, runtime.world.core
            install_executor_navigation(rt)
            guidance = rt.env.installed_context
            searcher = next(a for a in guidance.agent_assignments if a.agent_id == 0)
            start = core._agent_pos[0].numpy().astype(float)
            direction = np.asarray(searcher.tracking_waypoint) - start
            goal = tuple(start + (core.search_arrive_eps + 0.0001)*direction/np.linalg.norm(direction))
            new_assignment = replace(searcher, final_waypoint=goal, tracking_waypoint=goal,
                                     planned_path=(tuple(start), goal))
            items = tuple(new_assignment if a.agent_id == 0 else a for a in guidance.agent_assignments)
            rt.guidance = replace(guidance, agent_assignments=items)
            rt.env.install_guidance(rt.guidance)
            rt.observations = rt.env.refresh_observation_after_guidance()
            core._search_waypoints[1].copy_(core._agent_pos[1])
            feedback = mission_feedback(rt) if current_protocol else assigned_search_arrivals(rt.env)
            with feedback if corrected else nullcontext([]) as events:
                row = runtime.advance()
            np.testing.assert_array_equal([buf[0].item() for buf in replay.rew_buffs], row["rewards"])
            self.assertEqual(runtime.undiscounted_return, row["team_reward"])
            self.assertEqual(runtime.undiscounted_return, rt.env.reward_accounting.team_undiscounted_return)
            self.assertTrue(core.just_reached_waypoint[1])  # B still advances its native map bookkeeping
            self.assertTrue(np.linalg.norm(core._agent_pos[0].numpy() - goal) < core.search_arrive_eps)
            return row, core.last_reward_components["reward_coverage"].clone(), events, core._agent_pos.clone()

    def test_current_observation_credits_only_the_boat_that_physically_reaches_A(self):
        row, _, events, _ = self.one_step(True, current_protocol=True)
        self.assertEqual([(e["agent"], e["assignment"]) for e in events], [(0, 1)])
        self.assertEqual([o[19] for o in row["observations"][:3]], [0., 0., 0.])
        self.assertEqual([o[19] for o in row["next_observations"][:3]], [1., 0., 0.])

    def test_real_physics_swaps_only_the_arrival_award_and_replay_receives_it(self):
        old, old_coverage, _, old_positions = self.one_step(False)
        new, new_coverage, events, new_positions = self.one_step(True)
        self.assertTrue(torch.equal(new_positions, old_positions))
        for field in ("observations", "actions", "next_observations", "dones", "action_enabled"):
            np.testing.assert_array_equal(new[field], old[field])
        torch.testing.assert_close(new_coverage - old_coverage, torch.tensor([12., -10., 0., 0.]))
        self.assertEqual([(e["step"], e["agent"], e["assignment"]) for e in events], [(1, 0, 1)])
        self.assertGreater(new["source_reward_by_agent"][0], old["source_reward_by_agent"][0])
        self.assertLess(new["source_reward_by_agent"][1], old["source_reward_by_agent"][1])
        self.assertNotEqual(new["team_reward"], old["team_reward"])
