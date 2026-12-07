import copy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chapter3_bser.learning.evaluate import preserved_rng
from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.config import ROOT, read_json, task_config
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from experiments.ch4_work1_recoverability import records
from ch4_nominal_baseline_v2.intervention_trace import observe_branch, run_pair, verify_pair
from ch4_nominal_baseline_v2.interventions import run
from ch4_nominal_baseline_v2.mission_feedback import mission_feedback
from ch4_nominal_baseline_v2.nominal_missions import evaluate_one
from ch4_nominal_baseline_v2.saturation_panel import fixed_panel, measure
from ch4_nominal_baseline_v2.frozen_replay import v4_replay_registration


class Probe(ZeroResidualPolicy):
    def step(self, observations, explore=False):
        if explore:
            raise AssertionError("probe must be deterministic")
        return [torch.tensor([[.3, -.4, .2]]) for _ in range(4)]


class FrozenInterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = SceneCatalog()
        cls.rule = read_json(ROOT/"experiments/ch4_work1_recoverability/protocol.json")["task"]["approach_rule"]

    def prefix(self, scene, hull, start, length=8):
        rows, maps = [], {}
        where = self.catalog.scene("validation", scene)
        with (records.Branch(task_config(self.catalog.config), where, scene, self.rule) as world,
              observe_branch(world, hull, start, rows, maps), mission_feedback(world.rt)):
            for _ in range(length):
                with preserved_rng():
                    py, npstate, cpu = world.rng
                    random.setstate(py)
                    np.random.set_state(npstate)
                    torch.set_rng_state(cpu)
                    world.rt.advance(Probe(), explore=False)
                world.rng = records.step_stream(world.seed, world.rt.step)
        return dict(rows=rows, known_maps=maps)

    def test_028_only_one_hull_changes_and_prefix_tampering_is_rejected(self):
        a = self.prefix(28, 2, None)
        b = self.prefix(28, 2, 1)
        check = verify_pair(a, b, 2, 1)
        self.assertEqual(check["first_nonzero_removed"], 1)
        self.assertNotEqual(a["rows"][0]["end_m"], b["rows"][0]["end_m"])
        for row in b["rows"]:
            np.testing.assert_array_equal(row["applied"][2], [0.]*3)
            for i in (0, 1, 3):
                np.testing.assert_array_equal(row["applied"][i], np.asarray(row["raw_actor"][i])*row["gates"][i])
        b["rows"][0]["physics_start_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "physics_start"):
            verify_pair(a, b, 2, 1)

    def test_delivery_inside_step_starts_at_physics_with_matched_prior_trajectory(self):
        control = self.prefix(3, 3, None, 12)
        start = next(r["step"] for r in control["rows"] if r["delivered"])
        self.assertGreater(start, 1)
        alt = self.prefix(3, 3, start, 12)
        check = verify_pair(control, alt, 3, start)
        arrival = alt["rows"][start-1]
        self.assertFalse(arrival["actor_knows_delivery"])
        self.assertEqual(arrival["delivery_step"], start)
        self.assertEqual(check["identical_prior_steps"], start-1)
        self.assertIsNotNone(check["first_nonzero_removed"])
        self.assertIn(arrival["known_cells_sha256"], alt["known_maps"])
        self.assertAlmostEqual(np.linalg.norm(arrival["relative_velocity_mps"]), arrival["relative_speed_mps"])
        mutated = copy.deepcopy(alt)
        mutated["rows"][0]["step_reward"][0] += .01
        with self.assertRaisesRegex(ValueError, "before intervention"):
            verify_pair(control, mutated, 3, start)

    def test_complete_control_receipt_is_checked_before_intervention(self):
        with patch("ch4_nominal_baseline_v2.intervention_trace.trace", return_value=dict(outcome={"steps":36,"cost":501})) as f:
            with self.assertRaisesRegex(ValueError, "receipt"):
                run_pair(None, 28, None, 2, {"steps":36,"cost":500})
            self.assertEqual(f.call_count, 1)

    def test_native_complete_mission_with_already_zero_residuals(self):
        # This nominal D2 case ends by an actual collision within the bounded test horizon.
        policy = ZeroResidualPolicy()
        receipt = evaluate_one(self.catalog, "validation", 16, policy, replay_v4=True)
        self.assertLessEqual(receipt["steps"], 32)
        self.assertEqual(receipt["termination"], "obstacle_collision")
        pair = run_pair(self.catalog, 16, policy, 2, receipt)
        self.assertEqual(pair["muted"]["outcome"], receipt)
        self.assertEqual(pair["original"]["rows"], pair["muted"]["rows"])
        self.assertIsNone(pair["comparison"]["first_nonzero_removed"])

    def test_panel_raw_actions_gates_phase_and_denominators(self):
        n = 4
        sources = []
        for i in range(n):
            scene = self.catalog.scene("train", i//2)
            source = self.catalog.origin(scene, i//2, allowed_groups=("train",)).as_dict()
            sources.append(dict(**source, transition_step=i%2, executor_post_handoff=i%2==1))
        gates = torch.tensor([[1,0,1,1],[0,0,1,1],[1,0,1,1],[1,0,1,1]],dtype=torch.bool)
        replay = dict(filled_i=n, slot_sources=sources, obs_buffs=[torch.zeros(n,28) for _ in range(4)],
                      enabled=gates, gate_initialized=torch.ones(n,dtype=torch.bool), catalog_sha256=self.catalog.sha256)
        panel = fixed_panel(replay,self.catalog)
        learner = SingleCriticLearner(self.catalog.config, 21)
        with torch.no_grad():
            for actor in learner.networks.actors:
                actor.fc3.weight.zero_()
                actor.fc3.bias.copy_(torch.tensor([8.,0.,-8.]))
        policy = FrozenEvaluationPolicy(learner)
        overall, detail = measure(policy,panel)
        policy.verify_frozen()
        a, b, empty = overall[:3]
        self.assertEqual((a["components"],a["saturated"],a["scenes"]), (6,4,2))
        self.assertEqual((b["components"],b["saturated"],b["scenes"]), (3,2,1))
        self.assertIsNone(empty["fraction"])
        self.assertEqual(len([r for r in detail if r["hull"] == 0 and r["phase"] == "pre_handoff"]),2)
        replay["slot_sources"][0]["group"] = "validation"
        with self.assertRaises(ValueError):
            fixed_panel(replay,self.catalog)

    def test_missing_linux_study_is_reported_before_any_work(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "original Linux v4"):
                run(Path(tmp), execute=True)

    def test_preflight_selects_registered_cpu_mode_before_verifying_study(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"study.json").write_text(json.dumps(v4_replay_registration()), encoding="utf-8")
            torch.set_num_threads(2)
            try:
                with self.assertRaisesRegex(ValueError, "Missing validation point"):
                    run(root)
            finally:
                torch.set_num_threads(1)


if __name__ == "__main__":
    unittest.main()
