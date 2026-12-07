import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.config import load, read_json
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from chapter4_interval_robust.nominal_maddpg.replay import NominalReplay
from chapter4_interval_robust.nominal_maddpg.runtime import NominalRuntime
from checks.chapter4.test_nominal_exploration import synthetic_row
from ch4_nominal_baseline_v2 import nominal_missions as missions
from ch4_nominal_baseline_v2 import retrain as study
from ch4_nominal_baseline_v2 import nominal_selection as selection


class NominalStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = study.SceneCatalog()

    def test_stability_needs_three_seeds_and_consecutive_points(self):
        curves = {(s,e):dict(successes=23, mean_cost=240) for s in study.SEEDS for e in (20,40,60,80)}
        d2 = dict(mean_cost=300)
        self.assertEqual(selection.select(curves,d2,80)["episode"],60)
        self.assertIsNone(selection.select(curves,d2,40))
        curves[2729,40]["successes"] = 19
        self.assertIsNone(selection.select(curves,d2,80))
        curves[2729,40]["successes"] = 20
        self.assertIsNone(selection.select(curves,d2,80))  # swing of three
        curves[2729,40]["successes"] = 23
        self.assertIsNone(selection.select(curves,dict(mean_cost=230),80))
        del curves[4751,40]
        self.assertIsNone(selection.select(curves,d2,80))

    def test_heldout_paired_cost_and_seed_floors(self):
        def row(i):
            return dict(source=dict(physical_fingerprint=str(i),group="nominal_admission",episode_id=i),
                        success=i<70, handoff=i<75, cost=250 if i<70 else 500,
                        termination="success" if i<70 else "timeout", team_return=0.,
                        search_window=i<85, executor_window=i<55)
        rows = [row(i) for i in range(100)]
        ref = [dict(r,cost=r["cost"]+10 if r["success"] else r["cost"]) for r in rows]
        policies = {s:list(rows) for s in study.SEEDS}
        cfg = self.catalog.config["admission"]
        result = selection.admission(ref,policies,cfg)
        self.assertTrue(result["admitted"])
        self.assertTrue(result["meets_high_success_target"])
        all_ten = selection.admission([dict(r, cost=r["cost"]+10) for r in rows], policies, cfg)
        self.assertEqual(all_ten["paired_cost_ci95"], [10.0, 10.0])
        self.assertTrue(all(type(v) is float for v in all_ten["paired_cost_ci95"]))
        self.assertFalse(selection.admission(rows,policies,cfg)["checks"]["paired_cost"])
        policies[4751] = [dict(r,success=i<40,executor_window=False) for i,r in enumerate(rows)]
        checks = selection.admission(ref,policies,cfg)["checks"]
        self.assertFalse(checks["each_seed_success"])
        self.assertFalse(checks["executor_coverage"])
        policies[4751].reverse()
        with self.assertRaisesRegex(ValueError,"Unpaired"):
            selection.admission(ref,policies,cfg)

    def test_repaired_evaluation_matches_native_prefix_and_reward(self):
        # Compare each transition, including physical positions and gates, under
        # a genuine frozen learned policy. Stop both branches after two steps.
        learner = study.SingleCriticLearner(load(), 17)
        policy = FrozenEvaluationPolicy(learner)
        weights = policy.verify_frozen()
        scene = self.catalog.scene("validation",3)
        with (NominalRuntime(self.catalog.config, scene, policy, NominalReplay(400,9100003),
                             episode_id=3, mode="evaluation", catalog=self.catalog) as runtime,
              missions.tracking_feedback(runtime.rt)):
            expected = []
            for _ in range(2):
                row = runtime.advance()
                expected.append((row, runtime.world.core._agent_pos.clone()))
            cls = type(runtime.rt)
        advance = cls.advance
        seen = []
        class EndPrefix(Exception): pass
        def observe(rt, actor, *, explore):
            self.assertFalse(explore)
            self.assertIn("_capture_search_arrival_rewards", vars(rt.env.unwrapped))
            result = advance(rt,actor,explore=explore)
            other,pos = expected[len(seen)]
            for k in ("observations","actions","next_observations","action_enabled","rewards"):
                np.testing.assert_array_equal(result[k],other[k])
            self.assertTrue(torch.equal(pos,rt.env.unwrapped._agent_pos))
            seen.append(rt.step)
            if len(seen)==2: raise EndPrefix
            return result
        with patch.object(cls,"advance",observe), self.assertRaises(EndPrefix):
            missions.evaluate_one(self.catalog,"validation",3,policy)
        self.assertEqual(seen,[1,2])
        self.assertEqual(weights,policy.verify_frozen())

    def test_real_training_entry_uses_live_policy_and_repair(self):
        self.check_training_entry(None)

    def test_randomized_training_uses_same_live_maddpg_and_applies_physical_parameters(self):
        self.check_training_entry("randomized")

    def check_training_entry(self, domain):
        class EndPrefix(Exception): pass
        original = NominalRuntime.advance
        with TemporaryDirectory() as temp:
            session = study.NominalTrainer(2729, Path(temp)/"attempt", catalog=self.catalog, profile=domain)
            self.assertIs(type(session.learner), study.SingleCriticLearner)
            key = [47301, 2729, 0] if domain == "randomized" else None
            expected = missions.episode_parameters(session.config["plant"], random_key=key)
            # Fill only a disposable synthetic buffer so the two real transitions
            # reach the first registered optimizer update without a training job.
            source = session.replay.bind_scene(self.catalog.scene("train",0),0)
            transition = synthetic_row()
            for i in range(255):
                session.replay.push_transition(dict(transition,t=i),source=source)
                session.replay.slot_sources[i]["executor_post_handoff"] = False
            session.team_steps = 255
            def bounded(rt):
                self.assertEqual(rt.mode,"train")
                self.assertTrue(rt.explore)
                self.assertEqual(rt.world.plant.parameters, expected)
                self.assertIn("_capture_search_arrival_rewards", vars(rt.rt.env.unwrapped))
                self.assertIn("_maybe_detect_swept", vars(rt.rt.env.unwrapped))
                self.assertEqual(type(rt.rt.controller.allocator.execution).__name__,"CurrentEndpointExecutionManager")
                if rt.step==2: raise EndPrefix
                return original(rt)
            with patch.object(NominalRuntime,"advance",bounded), self.assertRaises(EndPrefix):
                session.run_episode()
            self.assertEqual(session.team_steps,257)
            self.assertEqual(session.replay.insertions,257)
            self.assertEqual(session.learner.rounds,2)
            self.assertEqual(session.completed_episodes,0)
            with self.assertRaises(RuntimeError): session.run_episode()

    def test_cohort_resume_and_refusal_before_opening_holdout(self):
        def fake(c,g,i,p):
            return dict(source=c.origin(c.scene(g,i),i,allowed_groups=(g,)).as_dict(), success=False,
                        termination="timeout",steps=400,cost=500,team_return=0.,handoff=False,
                        search_window=True,executor_window=False)
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            with patch.object(study,"evaluate_one",side_effect=fake) as calls:
                first=study.frozen_cohort(self.catalog,"validation",ZeroResidualPolicy(),root/"validation_d2","test")
                second=study.frozen_cohort(self.catalog,"validation",ZeroResidualPolicy(),root/"validation_d2","test")
                self.assertEqual(first,second)
                self.assertEqual(calls.call_count,32)
                with self.assertRaisesRegex(ValueError,"qualifying"):
                    study.confirm(root,self.catalog,"test",200)
                self.assertFalse((root/"admission").exists())
                self.assertEqual(calls.call_count,32)
            with self.assertRaises(ValueError):
                study.frozen_cohort(self.catalog,"validation",ZeroResidualPolicy(),root/"validation_d2","other")

    def test_preview_never_starts_training(self):
        with contextlib.redirect_stdout(io.StringIO()) as output, patch.object(study,"train_seed",side_effect=AssertionError):
            study.main(["train","--until","200"])
        preview = json.loads(output.getvalue())
        self.assertEqual(Path(preview["output"]).name, "nominal_retrained_v5")
        self.assertEqual(preview["plan"]["schema"], "ch4.repaired_nominal_training.v5")
        self.assertIn("finder_tracking.py", preview["plan"]["sources"])
        self.assertIn("capture.py", preview["plan"]["sources"])
        self.assertEqual(preview["plan"]["learner"], "MADDPG")
        self.assertEqual(preview["plan"]["search_arrival_reward"], "assigned_search_endpoint_once_v1")

    def test_old_study_rejected_before_training_or_evaluation(self):
        with TemporaryDirectory() as tmp, patch.object(study, "OUTPUT_ROOT", Path(tmp)):
            old = Path(tmp)/"nominal_retrained_v1"
            old.mkdir()
            marker = {"schema": "ch4.repaired_nominal_training.v1"}
            study.publish(old/"study.json", marker)
            with patch.object(study, "frozen_cohort", side_effect=AssertionError), self.assertRaisesRegex(
                    ValueError, "Different experiment"):
                study.main(["train", "--execute", "--output", str(old)])
            self.assertEqual(read_json(old/"study.json"), marker)
            self.assertEqual([p.name for p in old.iterdir()], ["study.json"])

    def test_confirmation_freezes_common_weights_before_any_independent_scene(self):
        # Synthetic outcomes exercise the admission CLI workflow; no reserved scene is read.
        ep = 60
        learner = study.SingleCriticLearner(load(),17)
        frozen = FrozenEvaluationPolicy(learner)
        net = learner.networks.state_dict()
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            for s in study.SEEDS:
                for k in (20,40,60):
                    boundary = root/f"seed_{s}/checkpoints/{k:06d}"
                    boundary.mkdir(parents=True)
                    study.publish(boundary/"committed.json", {"seed":s,"ep":k})
                    val = dict(n=32,successes=24,mean_cost=230,success_rate=.75,mean_return=1.,
                               collisions=1,handoffs=26,success_given_handoff=24/26)
                    point = dict(study_sha256="test",seed=s,episode=k,validation=val,
                                 training=dict(success_rate=.5,mean_return=.8),
                                 checkpoint=boundary.relative_to(root).as_posix(),
                                 marker_sha256=study.file_sha(boundary/"committed.json"),weights_sha256=frozen.initial_sha256)
                    directory = root/f"seed_{s}/points"
                    directory.mkdir(exist_ok=True)
                    study.publish(directory/f"ep_{k:04d}.json",dict(point=point,sha256=study.digest(point)))
            (root/"validation_d2").mkdir()
            study.publish(root/"validation_d2/summary.json",
                          dict(key=dict(study_sha256="test",group="validation",episodes=32,weights="D2"),
                               metrics=dict(mean_cost=300)))
            def boundary_state(path, identity):
                marker = read_json(path/"committed.json")
                return dict(completed_episodes=marker["ep"],run_seed=marker["seed"],learner=dict(networks=net))
            def cohort(catalog,group,p,folder,sha):
                lock = read_json(root/"admission/selection.json")
                self.assertEqual(lock["epoch"],ep)
                self.assertEqual(group,"nominal_admission")
                is_d2 = isinstance(p,ZeroResidualPolicy)
                rows = [dict(source=dict(group=group,episode_id=i,physical_fingerprint=str(i)),success=i<70,
                             cost=(260 if is_d2 else 250) if i<70 else 500,
                             termination="success" if i<70 else "timeout",handoff=i<75,team_return=0.,
                             search_window=i<85,executor_window=i<55) for i in range(100)]
                return selection.score(rows),rows,"D2" if is_d2 else frozen.initial_sha256
            with patch.object(study.NominalTrainer,"settings",return_value=({},{})), \
                    patch.object(study,"read_boundary",side_effect=boundary_state), \
                    patch.object(study,"frozen_cohort",side_effect=cohort) as calls:
                study.confirm(root,self.catalog,"test",ep)
                self.assertEqual(calls.call_count,4)
                self.assertTrue(read_json(root/"admission/result.json")["meets_high_success_target"])


if __name__ == "__main__":
    unittest.main()
