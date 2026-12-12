"""Small synthetic or read-only checks for the Step 3.1 development protocol."""
import copy
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from chapter4_interval_robust.nominal_maddpg.trainer import rounds_due
from ch4_nominal_baseline_v2.paired_outcomes import CONDITIONS, terminal_label
from . import ablation as cli
from .pilot_metrics import (MODES, compare_actions, exports, metric_table, paired_change,
                            quarter, summarize_seed)
from .pilot_training import command, expected_rounds, schedule


def mock_arm(mode):
    outcomes = ["success", "success", "pre_timeout", "post_collision"]
    affected = ["post_timeout", "success", "pre_collision", "success"]
    pairs = []
    for i in range(4):
        runs = {c: dict(start_sha256=str(i), outcome=(affected if c == "combined" else outcomes)[i],
                        team_return=float([4, -2, 0, 1][i])) for c in CONDITIONS}
        pairs.append(dict(seed=2729, source=dict(scenario_id=str(i)), parameters={"k": i},
                          mode=mode, runs=runs))
    probe = dict(warmup_sha256="abc", gates=[[True, False, False, False]],
                 residual=np.zeros((1, 4, 3)).tolist(), command_mps2=np.zeros((1, 4, 3)).tolist())
    training = dict(initial_actor_sha256="same", warmup_sha256="abc", steps=512, sampled_rows=16640,
                    counts=dict(rounds=130), episodes=[dict(episode=1, scenario="first", completed=True,
                    sensor_seed=10, parameters={"p": 2}), dict(episode=2, scenario="second", completed=False,
                    sensor_seed=11, parameters={"p": 4})])
    return dict(pairs=pairs, probe=probe, training=training)


class MetricTests(unittest.TestCase):
    def test_exact_lower_quarter_not_percentile_or_pooled(self):
        self.assertEqual(quarter([5, -3, 7, 1])["low25_return"], -3)
        q = quarter([1, -5, -3, 7, 7, 5, -3, 8])
        self.assertEqual((q["low25_return"], q["low25_indices"]), (-4, [1, 2]))
        for bad in ([], [1, 2, 3], [0, 0, 0, np.nan]):
            with self.assertRaises(ValueError):
                quarter(bad)

    def test_distinguish_new_failure_and_conversion(self):
        c = metric_table(mock_arm("none")["pairs"])["combined"]
        self.assertEqual(c["success_rate"], .5)
        self.assertEqual(c["totals"]["pre_collision"], 1)
        self.assertEqual(c["new_failures"]["pre_collision"], 0)
        self.assertEqual(c["new_failures"]["post_timeout"], 1)
        self.assertEqual(c["recovered"], 1)
        self.assertEqual(terminal_label("timeout", 400, 400), "post_timeout")
        self.assertEqual(terminal_label("obstacle_collision", 6, None), "pre_collision")

    def test_paired_tail_and_fixed_reference_have_different_meanings(self):
        x = mock_arm("none")["pairs"]
        y = copy.deepcopy(x)
        y[1]["runs"]["combined"]["team_return"] = 7
        y[2]["runs"]["combined"]["team_return"] = -4
        y[0]["runs"]["combined"]["outcome"] = "success"
        y[1]["runs"]["combined"]["outcome"] = "pre_timeout"
        d = paired_change(x, y, "combined")
        self.assertEqual((d["gained_success"], d["lost_success"]), (1, 1))
        self.assertEqual(d["low25_delta"], -2)
        self.assertEqual(d["delta_on_reference_low25"], 9)
        self.assertEqual(d["mean_return_delta"], 1.25)

    def test_same_state_open_components_only(self):
        left = mock_arm("none")["probe"]
        right = copy.deepcopy(left)
        right["residual"][0][0][1] = .3
        s = compare_actions(left, right)
        self.assertAlmostEqual(s["all"]["residual_mae"], .1)
        self.assertEqual(s["search"]["command_mae_mps2"], 0)
        self.assertIsNone(s["executor"]["residual_mae"])
        right["command_mps2"][0][1][1] = .0001
        with self.assertRaises(ValueError):
            compare_actions(left, right)

    def test_reject_unpaired_design_budget_and_initialization(self):
        for edit in ("seed", "reset", "parameter", "warmup", "actor", "scene", "counts", "budget", "incomplete"):
            data = {m: mock_arm(m) for m in MODES}
            arm = data["full"]
            p, t = arm["pairs"][0], arm["training"]
            if edit == "seed":
                p["seed"] += 1
            elif edit == "reset":
                p["runs"]["combined"]["start_sha256"] = "other"
            elif edit == "parameter":
                p["parameters"]["k"] += 1
            elif edit == "warmup":
                arm["probe"]["warmup_sha256"] = "other"
            elif edit == "actor":
                t["initial_actor_sha256"] = "other"
            elif edit == "scene":
                t["episodes"][0]["scenario"] = "different"
            elif edit == "counts":
                t["counts"]["rounds"] = 129
            elif edit == "budget":
                t["steps"] = 511
            else:
                arm["pairs"].pop()
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                summarize_seed(data)

    def test_incomplete_training_episode_and_macro(self):
        data = {s: {m: mock_arm(m) for m in MODES} for s in (2729, 3733)}
        for arm in data[3733].values():
            for p in arm["pairs"]:
                p["seed"] = 3733
                for r in p["runs"].values():
                    r["team_return"] += 100
        result, files = exports(dict(steps=512, rounds=130, design=list(range(4))), data)
        self.assertEqual(result["macro"]["point"]["combined"]["low25_return"], 48)
        self.assertEqual(result["by_seed"]["2729"]["training"]["none"]["completed"], 1)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(files["cases.csv"])))), 96)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(files["metrics.csv"])))), 24)

    def test_command_clipping_can_erase_an_action_change(self):
        limits, scale = torch.ones(4, 3), torch.full((4, 1), .2)
        self.assertTrue(torch.equal(command(torch.ones(4, 3), limits, scale, limits), limits))


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = SceneCatalog()

    def test_update_clocks_and_streams(self):
        learning = self.catalog.config["learning"]
        for steps in (255, 256, 257, 260, 512, 2048):
            self.assertEqual(expected_rounds(steps, learning),
                             sum(rounds_due(i+1, learning) for i in range(steps)))
        a, b = (schedule(self.catalog, 2729) for _ in range(2))
        for _ in range(4):
            x, y = next(a), next(b)
            self.assertEqual(x, y)
            self.assertEqual(x[0]["ch4_nominal_group"], "train")

    def test_preview_and_refuse_bad_inputs(self):
        with TemporaryDirectory() as name, patch.object(cli, "OUTPUT_ROOT", Path(name)), patch.object(
                cli, "study_plan", return_value={"base": {"environment": {}}}):
            path = Path(name)/"pilot"
            cli.main(["--output", str(path)])
            self.assertFalse(path.exists())
            for seeds, steps, scenes in [([2729, 2729], 256, 4), ([2729], 255, 4), ([2729], 512, 6)]:
                with self.assertRaises(ValueError):
                    cli.register(self.catalog, seeds, steps, scenes)
            with self.assertRaises(ValueError):
                cli.run(path, {}, 1, True)
            self.assertFalse(path.exists())

    def test_reuse_sealed_inputs_and_reject_damage(self):
        with TemporaryDirectory() as name, patch.object(cli, "resume_evaluation") as restore, patch.object(
                cli, "replay") as replay:
            folder = Path(name)
            key = dict(study="pilot", seed=2729, mode="none")
            training = dict(episodes=[dict(completed=False)], weights_sha256="actor", steps=512)
            design = cli.make_design(self.catalog, cli.read_json(cli.PROTOCOL))[:1]
            restore.return_value.verify_frozen.return_value = "actor"
            replay.return_value = dict(start_sha256="start", outcome="pre_timeout", steps=400,
                                       delivery_step=None, reason="timeout", collision_boats=[], team_return=0.)
            args = (folder, key, training, None, self.catalog, design)
            first = cli.evaluate(*args)
            self.assertEqual(cli.evaluate(*args), first)
            self.assertEqual(replay.call_count, 4)
            restore.assert_called_once()
            with self.assertRaises(ValueError):
                cli.evaluate(folder, dict(key, mode="point"), *args[2:])
            path = folder/"scene_000.json"
            path.write_text(path.read_text(encoding="utf-8").replace("pre_timeout", "success"), encoding="utf-8")
            with self.assertRaises(ValueError):
                cli.evaluate(*args)

    def test_training_commit_requires_matching_files_and_method(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            identity = dict(seed=2729, mode="point", study="123")
            frozen = SimpleNamespace(networks=torch.nn.Linear(3, 1))
            cli.save_arm(folder, identity, frozen, {"steps": 512}, {"gates": []})
            self.assertEqual(cli.read_arm(folder, identity), ({"steps": 512}, {"gates": []}))
            with self.assertRaises(ValueError):
                cli.read_arm(folder, dict(identity, mode="none"))
            path = folder/"trained/networks.pt"
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                cli.read_arm(folder, identity)

    def test_complete_rerun_is_idempotent_and_wrong_budget_refused(self):
        with TemporaryDirectory() as name, patch.object(cli, "study_plan") as native, patch.object(
                cli, "run_arm", side_effect=lambda job: mock_arm(job[2])):
            native.return_value = {"base": {"environment": {}}}
            folder = Path(name)/"trial"
            plan = cli.register(self.catalog, [2729], 512, 4)
            cli.run(folder, plan, 1, False)
            data = {f.name: f.read_bytes() for f in folder.iterdir()}
            cli.run(folder, plan, 1, True)
            self.assertEqual(data, {f.name: f.read_bytes() for f in folder.iterdir()})
            with self.assertRaises(ValueError):
                cli.run(folder, dict(plan, steps=2048), 1, True)
            with self.assertRaises(FileExistsError):
                cli.run(folder, plan, 1, False)


if __name__ == "__main__":
    unittest.main()
