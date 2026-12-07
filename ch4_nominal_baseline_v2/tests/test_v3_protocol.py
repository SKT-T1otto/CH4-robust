import contextlib
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import ch4_cli
from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.replay import NominalReplay
from chapter4_interval_robust.nominal_maddpg.runtime import NominalRuntime
from ch4_nominal_baseline_v2 import nominal_missions as missions, retrain as study
from ch4_nominal_baseline_v2.archived_reports import DEFAULT_CONFIG, recompute_admission


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = study.SceneCatalog()

    def scene_one(self):
        c = self.catalog
        return NominalRuntime(c.config, c.scene("validation", 1), ZeroResidualPolicy(), NominalReplay(32, 1), 1)

    def test_replay_of_reported_errors_in_scene_001(self):
        with self.scene_one() as rt, missions.mission_feedback(rt.rt) as awards:
            core = rt.world.core
            counters, paid = [], []
            for step in range(1, 25):
                row = rt.advance()
                if 16 <= step <= 20:
                    counters.append(int(core.hold_counters[3]))
                if 16 <= step < 20:
                    self.assertAlmostEqual(row["next_observations"][3][21], counters[-1]/5, places=6)
                if step == 20:
                    self.assertEqual(row["next_observations"][3][21], 0.)
                    self.assertEqual(rt.replay.next_obs_buffs[3][19][21], 0.)
                if step == 21:
                    self.assertEqual(row["observations"][3][21], 0.)
                if core._executor_wait_hold_event:
                    paid.append(step)
                    self.assertGreater(float(core.last_reward_components["reward_progress"][3]), 0.)
            self.assertEqual((counters, paid), ([1, 2, 3, 4, 5], [20]))
            self.assertFalse(core.mission_complete)
            self.assertTrue(core.just_reached_waypoint[2])
            self.assertFalse([a for a in awards if a["agent"] == 2])
            self.assertEqual((row["observations"][2][19], row["next_observations"][2][19]), (0., 0.))
            self.assertEqual(rt.replay.next_obs_buffs[2][23][19], 0.)

    def test_hold_resets_on_reassignment_speed_and_handoff(self):
        with self.scene_one() as rt, missions.mission_feedback(rt.rt):
            core, env = rt.world.core, rt.rt.env
            ctx = env.installed_context
            position = tuple(core._agent_pos[3].tolist())
            zero = torch.zeros(4)

            def install(offset, reachable=True):
                goal = (position[0] + offset, *position[1:])
                items = tuple(replace(a, final_waypoint=goal, planned_path=(goal,), reachable=reachable)
                              if a.agent_id == 3 else a for a in ctx.agent_assignments)
                env.install_guidance(replace(ctx, agent_assignments=items))

            def hold(speed=0.):
                core.hold_counters[3] = 0  # native pre-handoff capture resets the public counter each step
                core._executor_wait_hold_event = False
                speeds = zero.clone()
                speeds[3] = speed
                core._update_executor_hold_events(zero, speeds)
                return int(core.hold_counters[3]), bool(core._executor_wait_hold_event)

            install(0.)
            self.assertEqual([hold() for _ in range(3)], [(1, False), (2, False), (3, False)])
            install(.1)
            self.assertEqual(hold(), (1, False))
            self.assertEqual(hold(core.hold_speed_thresh), (0, False))
            install(3.)
            core.current_target_arrived[3] = False
            previous = int(core.waypoint_reached_counts[3])
            self.assertEqual(hold(), (0, False))  # even though the tracking subpoint distance is zero
            self.assertEqual(int(core.waypoint_reached_counts[3]), previous + 1)
            install(0., reachable=False)
            self.assertEqual(hold(), (0, False))
            install(0.)
            self.assertEqual([hold() for _ in range(6)], [(1,False),(2,False),(3,False),(4,False),(5,True),(5,False)])
            core.task_found = core.executor_target_assigned = True
            core.target_state.position = np.array(position)
            for tick in range(1, 6):
                core.step_count = tick
                core._update_capture(core._agent_pos.numpy(), core.target_state.position)
                self.assertEqual(core.mission_complete, tick == 5)
                self.assertEqual(int(core.hold_counters[3]), tick)

    def test_maddpg_is_main_and_sac_requires_its_own_command(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ch4_cli.main(["train", "--training-domain", "randomized"])
        preview = json.loads(out.getvalue())
        self.assertEqual(preview["plan"]["learner"], "MADDPG")
        self.assertEqual(preview["plan"]["training_domain"], "randomized")
        self.assertEqual(Path(preview["output"]).name, "randomized_maddpg_v5")
        with patch("chapter4_interval_robust.cli.main") as old:
            ch4_cli.main(["compare-sac", "matrix"])
            old.assert_called_once_with(["matrix"])

    def test_randomized_development_and_training_use_private_reproducible_draws(self):
        plant = self.catalog.config["plant"]
        def sample(stream):
            return missions.episode_parameters(plant, random_key=stream)
        state = np.random.get_state()
        a = sample([47301, 2729, 3])
        self.assertEqual(a, sample([47301, 2729, 3]))
        self.assertNotEqual(a, sample([47301, 2729, 4]))
        self.assertNotEqual(a, sample([47302, 6400000]))
        self.assertNotEqual(a, missions.episode_parameters(plant))
        np.testing.assert_array_equal(np.random.get_state()[1], state[1])
        self.assertEqual(np.random.get_state()[2:], state[2:])
        np.testing.assert_equal(len(set(a.drag)), 4)

    def test_disturbed_frozen_policies_face_the_same_physical_sample(self):
        class EndPrefix(Exception):
            pass
        seen = []
        original = missions.records.RepairedMissionRuntime.advance
        def first_step(rt, actor, explore):
            self.assertFalse(explore)
            plant = rt.env.unwrapped._flow_at.__self__
            observations = np.asarray(rt.observations).copy()
            original(rt, actor, explore=explore)
            seen.append((plant.parameters, observations))
            raise EndPrefix
        learned = study.FrozenEvaluationPolicy(study.SingleCriticLearner(self.catalog.config, 17))
        with patch.object(missions.records.RepairedMissionRuntime, "advance", first_step):
            for policy in (ZeroResidualPolicy(), learned):
                with self.assertRaises(EndPrefix):
                    missions.evaluate_one(self.catalog, "mismatch_development", 0, policy)
        key = [47302, self.catalog.scene("mismatch_development", 0)["scenario_seed"]]
        expected = missions.episode_parameters(self.catalog.config["plant"], random_key=key)
        self.assertEqual([item[0] for item in seen], [expected, expected])
        np.testing.assert_array_equal(seen[0][1], seen[1][1])
        self.assertEqual(seen[0][1].shape, (4, 28))
        learned.verify_frozen()

    def test_plot_and_csv_consume_only_requested_points(self):
        import matplotlib.axes
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            points = root/"seed_2729/points"
            points.mkdir(parents=True)
            for ep in (20, 40):
                val = dict(n=32, success_rate=.5, mean_return=1., collisions=1, handoffs=20,
                           success_given_handoff=.8, mean_cost=300.)
                p = dict(seed=2729, episode=ep, study_sha256="test", training=dict(mean_return=1., success_rate=.5),
                         validation=val)
                study.publish(points/f"ep_{ep:04d}.json", dict(point=p, sha256=study.digest(p)))
            study.write_curves(root, study.read_points(root, "test", 40), False)
            whole = (root/"curves.csv").read_bytes()
            actual_plot = matplotlib.axes.Axes.plot
            x_data = []
            def spy(axes, x, y, *args, **kwargs):
                x_data.append(list(x))
                return actual_plot(axes, x, y, *args, **kwargs)
            out = root/"reports/until_0020"
            with patch.object(matplotlib.axes.Axes, "plot", spy):
                study.report(root, "test", 20, True, destination=out)
            self.assertEqual([x for x in x_data if x], [[20]]*4)
            with (out/"curves.csv").open(newline="") as stream:
                self.assertEqual([r["episode"] for r in csv.DictReader(stream)], ["20"])
            self.assertTrue((out/"curves.png").read_bytes().startswith(b"\x89PNG"))
            self.assertEqual((root/"curves.csv").read_bytes(), whole)

    def test_archived_csv_only_exports_to_separate_directory(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as stdout:
            root, work = Path(tmp)/"linux_copy", Path(tmp)/"work"
            root.mkdir()
            study.publish(root/"study.json", dict(schema="ch4.repaired_nominal_training.v3"))
            row = dict(validation=dict(success_rate=.5, mean_return=1., collisions=1, handoffs=20,
                                       success_given_handoff=.8, mean_cost=300.),
                       training=dict(success_rate=.5, mean_return=1.))
            study.write_curves(root, {(2729,20):row, (2729,40):row}, False)
            before = {f.name:f.read_bytes() for f in root.iterdir()}
            out = work/"short"
            with patch.object(study, "OUTPUT_ROOT", work):
                study.main(["report","--execute","--until","20","--output",str(root),"--report-dir",str(out)])
            self.assertEqual({f.name:f.read_bytes() for f in root.iterdir()}, before)
            result = json.loads(stdout.getvalue())
            self.assertEqual((result["sealed_points"], result["csv_only_points"], result["development_candidate"]), (0,1,None))
            with (out/"curves.csv").open(newline="") as f:
                self.assertEqual([r["episode"] for r in csv.DictReader(f)], ["20"])

    def test_recalculate_completed_admission_only_from_verified_receipts(self):
        cfg = self.catalog.config["admission"]
        def origin(scene, i, allowed_groups):
            return SimpleNamespace(as_dict=lambda:dict(group=allowed_groups[0], episode_id=i, physical_fingerprint=str(i)))
        catalog = SimpleNamespace(config={"admission":cfg}, scene=lambda group, i:i, origin=origin)
        def save(path, value):
            path.write_text(json.dumps(value), encoding="utf-8")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"admission"
            folder.mkdir()
            plan = dict(schema="ch4.repaired_nominal_training.v2", base=dict(config_sha256=study.file_sha(DEFAULT_CONFIG)))
            selected = {str(s):dict(weights_sha256=str(s)) for s in study.SEEDS}
            save(folder/"selection.json", dict(study_sha256=study.digest(plan), policies=selected))
            original = dict(selection_sha256=study.file_sha(folder/"selection.json"), paired_cost_ci95=[10.,True])
            save(folder/"result.json", original)
            for name, weights in [("D2","D2"), *((f"seed_{s}",str(s)) for s in study.SEEDS)]:
                directory = folder/name
                directory.mkdir()
                key = dict(study_sha256=study.digest(plan), group="nominal_admission", episodes=100, weights=weights)
                rows = []
                for i in range(100):
                    row = dict(source=origin(i,i,["nominal_admission"]).as_dict(), success=True, handoff=True,
                               cost=170 if name=="D2" else 160, termination="success", team_return=1.,
                               search_window=True, executor_window=True)
                    rows.append(row)
                    save(directory/f"scene_{i:03d}.json", dict(key=study.digest(key), sha256=study.digest(row), row=row))
                save(directory/"summary.json", dict(key=key, metrics=study.score(rows), rows_sha256=study.digest(rows)))
            result = recompute_admission(root, plan, catalog)
            self.assertEqual(result["paired_cost_ci95"], [10.0,10.0])
            self.assertIs(type(result["paired_cost_ci95"][1]), float)
            self.assertIs(study.read_json(folder/"result.json")["paired_cost_ci95"][1], True)
            path = folder/"D2/scene_000.json"
            damaged = study.read_json(path)
            damaged["row"]["cost"] = 0
            save(path, damaged)
            with self.assertRaisesRegex(ValueError, "Invalid admission receipt"):
                recompute_admission(root, plan, catalog)


if __name__ == "__main__":
    unittest.main()
