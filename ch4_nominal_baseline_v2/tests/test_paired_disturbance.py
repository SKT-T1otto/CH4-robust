"""Regression checks for the frozen four-condition study; no training is performed."""
from contextlib import contextmanager
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import read_json, task_config
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from experiments.ch4_work1_recoverability import records
from ch4_nominal_baseline_v2 import nominal_missions
from ch4_nominal_baseline_v2.paired_disturbance import GROUP, PROTOCOL, conditions, replay, run
from ch4_nominal_baseline_v2.paired_outcomes import CONDITIONS, compare, terminal_label
from ch4_nominal_baseline_v2.paired_weights import check_study, export_bundle, load_weights, select_points
from ch4_nominal_baseline_v2.retrain import study_plan
from ch4_nominal_baseline_v2.search_arrival import installed_hooks


class PairedDisturbanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = SceneCatalog()
        cls.protocol = read_json(PROTOCOL)
        cls.plant = cls.catalog.config["plant"]
        cls.bounds = cls.protocol["future_physical_design"]

    def test_registered_factorial_design(self):
        entries = self.catalog.registry["groups"][GROUP]
        amplitudes = []
        for i, entry in enumerate(entries):
            seed = entry["scene"]["scenario_seed"]
            arms = conditions(self.plant, seed, i, self.bounds)
            self.assertEqual(arms, conditions(self.plant, seed, i, self.bounds))
            base, vehicle, flow, both = (arms[k] for k in CONDITIONS)
            self.assertEqual((base.beta, vehicle.beta), (.10, .10))
            self.assertEqual(flow.beta, both.beta)
            self.assertEqual((flow.drag, flow.thrust), (base.drag, base.thrust))
            sampled = nominal_missions.episode_parameters(self.plant, random_key=[47302, seed])
            self.assertEqual((vehicle.drag, vehicle.thrust), (sampled.drag, sampled.thrust))
            self.assertEqual((vehicle.drag, vehicle.thrust), (both.drag, both.thrust))
            self.assertNotEqual((vehicle.drag, vehicle.thrust), (base.drag, base.thrust))
            self.assertEqual({p.law for p in arms.values()}, {"linear"})
            amplitudes.append(flow.beta)
        self.assertEqual((amplitudes.count(.05), amplitudes.count(.15)), (12, 12))

    def test_delivery_boundary_and_new_vs_converted_failures(self):
        self.assertEqual(terminal_label("obstacle_collision", 12, 12), "post_collision")
        self.assertEqual(terminal_label("timeout", 400, None), "pre_timeout")
        self.assertEqual(terminal_label("timeout", 400, 14), "post_timeout")
        with self.assertRaises(ValueError):
            terminal_label("success", 12, None)
        with self.assertRaises(ValueError):
            terminal_label("obstacle_collision", 12, 13)
        outcomes = [("success", "pre_collision"), ("post_timeout", "pre_collision"), ("pre_timeout", "success")]
        pairs = [dict(runs={k: dict(outcome=a if k == "nominal" else b) for k in CONDITIONS}) for a, b in outcomes]
        shifted = compare(pairs)["combined"]
        self.assertEqual(shifted["totals"]["pre_collision"], 2)
        self.assertEqual(shifted["new_failures"]["pre_collision"], 1)
        self.assertEqual(shifted["recovered"], 1)
        self.assertEqual(shifted["transitions"]["post_timeout"]["pre_collision"], 1)

    def test_checkpoint_selection_does_not_use_outcomes(self):
        points = {(2729, 80): "a", (2729, 200): "b", (4751, 80): "c"}
        self.assertEqual(select_points(points), {2729: "a", 4751: "c"})
        self.assertEqual(select_points(points, [2729]), {2729: "b"})
        with self.assertRaises(ValueError):
            select_points(points, [2729, 4751], 200)
        with self.assertRaises(ValueError):
            check_study(dict(schema="ch4.repaired_nominal_training.v4", training_domain="nominal"))

    def test_portable_inference_checks_weights_against_point(self):
        plan = study_plan()
        policy = FrozenEvaluationPolicy(SingleCriticLearner(self.catalog.config, 7))
        point = dict(study_sha256=digest(plan), episode=20, seed=2729, validation=dict(n=32),
                     weights_sha256=policy.verify_frozen())
        with TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pt"
            export_bundle(path, plan, {2729: point}, {2729: policy})
            _, _, points, policies = load_weights(path, self.catalog)
            self.assertEqual(points, {2729: point})
            self.assertEqual(policies[2729].verify_frozen(), point["weights_sha256"])
            f = torch.load(path, weights_only=True)
            next(iter(f["policies"][0]["networks"].values())).flatten()[0] += 1
            torch.save(f, path)
            with self.assertRaisesRegex(ValueError, "differ from their sealed"):
                load_weights(path, self.catalog)

    def test_four_arms_follow_native_v5_through_a_physical_terminal(self):
        # Use a short controlled contact to test parity without producing research outcomes.
        native_branch = records.Branch
        @contextmanager
        def contact(*args):
            with native_branch(*args) as world:
                advance = world.rt.advance
                def short_mission(policy, *, explore):
                    core = world.core
                    if world.rt.step == 3:
                        if not core.task_found:
                            core._publish_detection(0)
                        core._agent_pos[3].copy_(core._vec(core.ground_truth_obstacles[0]["center"]))
                    return advance(policy, explore=explore)
                with installed_hooks(world.rt, advance=short_mission):
                    yield world
        scene = self.catalog.scene(GROUP, 0)
        arms = conditions(self.plant, scene["scenario_seed"], 0, self.bounds)
        policy = FrozenEvaluationPolicy(SingleCriticLearner(self.catalog.config, 123))
        weights = policy.verify_frozen()
        starts = set()
        with patch.object(records, "Branch", contact):
            for name, params in arms.items():
                with self.subTest(name=name):
                    ours = replay(task_config(self.catalog.config), scene, 0, policy, params, self.protocol)
                    with patch.object(nominal_missions, "episode_parameters", return_value=params):
                        stock = nominal_missions.evaluate_one(self.catalog, GROUP, 0, policy)
                    self.assertEqual((ours["reason"], ours["steps"], ours["team_return"], ours["cost"]),
                                     (stock["termination"], stock["steps"], stock["team_return"], stock["cost"]))
                    self.assertEqual(ours["outcome"], "post_collision")
                    self.assertEqual((ours["found_step"], ours["delivery_step"], ours["steps"]), (3, 4, 4))
                    self.assertTrue(stock["handoff"])
                    self.assertIn(3, ours["collision_boats"])
                    starts.add(ours["start_sha256"])
        self.assertEqual(len(starts), 1)
        self.assertEqual(policy.verify_frozen(), weights)

    def test_interrupted_quartet_resumes_and_exports_all_pairs(self):
        group = self.catalog.registry["groups"][GROUP][:2]
        groups = dict(self.catalog.config["scene_groups"], **{GROUP: {"count": 2}})
        catalog = SimpleNamespace(config=dict(self.catalog.config, scene_groups=groups), registry={"groups": {GROUP: group}},
                                  scene=self.catalog.scene, origin=self.catalog.origin, sha256=self.catalog.sha256)
        plan = {"base": {"environment": {}}}
        points = {2729: {"episode": 20, "weights_sha256": "fixture"}}
        policies = {2729: SimpleNamespace(verify_frozen=lambda: "fixture")}
        calls = []
        def fixture(config, scene, index, policy, params, protocol):
            calls.append(index)
            if len(calls) == 6:
                raise InterruptedError("test a partial second scene")
            reason = "success" if params.beta == .10 else "timeout"
            steps = 20 if reason == "success" else 400
            return dict(outcome=terminal_label(reason, steps, 10), reason=reason, steps=steps,
                        delivery_step=10, found_step=9, collision_boats=[], start_sha256=str(index))
        with TemporaryDirectory() as temp, patch("ch4_nominal_baseline_v2.paired_disturbance.replay", fixture):
            directory = Path(temp)
            with self.assertRaises(InterruptedError):
                run(catalog, plan, {}, points, policies, directory)
            self.assertFalse((directory / "summary.json").exists())
            run(catalog, plan, {}, points, policies, directory)
            self.assertEqual(calls.count(0), 4)
            self.assertEqual(calls.count(1), 6)
            result = read_json(directory / "summary.json")
            self.assertEqual(result["pooled"]["combined"]["new_failures"]["post_timeout"], 2)
            self.assertIn("交接后较多", (directory / "REPORT.md").read_text(encoding="utf-8"))
            with (directory / "cases.csv").open(encoding="utf-8", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)


if __name__ == "__main__":
    unittest.main()
