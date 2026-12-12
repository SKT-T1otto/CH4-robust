import unittest

import torch

from ch4_nominal_baseline_v2.learning import (
    ACTOR_LR, actor_output_diagnostics, configure_actor_updates,
)
from chapter4_interval_robust.nominal_maddpg.checkpoint import learner_state, restore_learner
from chapter4_interval_robust.nominal_maddpg.config import load
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from checks.chapter4.test_nominal_learner import synthetic_sample


class BaselineLearningTests(unittest.TestCase):
    def test_only_actor_step_size_changes_on_shared_first_batch(self):
        config = load()
        original = SingleCriticLearner(config, 29)
        revised = SingleCriticLearner(config, 29)
        configure_actor_updates(revised)
        self.assertEqual([opt.param_groups[0]["lr"] for opt in revised.actor_optimizers], [ACTOR_LR] * 4)
        before = torch.nn.utils.parameters_to_vector(original.networks.actors.parameters()).detach()
        torch.testing.assert_close(before, torch.nn.utils.parameters_to_vector(revised.networks.actors.parameters()))
        sample = synthetic_sample()
        original.update(sample)
        revised.update(sample)
        old_change = torch.nn.utils.parameters_to_vector(original.networks.actors.parameters()).detach() - before
        new_change = torch.nn.utils.parameters_to_vector(revised.networks.actors.parameters()).detach() - before
        self.assertGreater(float(old_change.norm()), 0.0)
        torch.testing.assert_close(new_change, old_change * (ACTOR_LR / config["learning"]["actor_lr"]),
                                   rtol=1e-4, atol=2e-7)
        for old, new in zip(original.networks.critics.parameters(), revised.networks.critics.parameters()):
            torch.testing.assert_close(old, new, rtol=0, atol=0)
        self.assertEqual(original.counters(), revised.counters())
        with self.assertRaisesRegex(ValueError, "fresh learner"):
            configure_actor_updates(revised)
        resumed = SingleCriticLearner(config, 29)
        configure_actor_updates(resumed)
        restore_learner(resumed, learner_state(revised))
        self.assertEqual(resumed.counters(), revised.counters())
        with self.assertRaisesRegex(ValueError, "optimizer configuration"):
            restore_learner(resumed, learner_state(original))

    def test_direction_and_saturation_are_distinct(self):
        no_rows = actor_output_diagnostics(torch.empty(0, 3))
        self.assertIsNone(no_rows["near_saturation_fraction"])
        magnitudes = torch.tensor([[0.1, -0.1, 0.1], [0.99, -0.99, 0.99], [1., -1., 1.]])
        result = actor_output_diagnostics(magnitudes)
        self.assertEqual(result["dominant_signs"], [1, -1, 1])
        self.assertEqual(result["dominant_sign_fraction"], 1.0)
        self.assertAlmostEqual(result["near_saturation_fraction"], 2 / 3, places=6)
        self.assertGreater(min(result["axis_std"]), 0.)
        with self.assertRaisesRegex(ValueError, "finite normalized"):
            actor_output_diagnostics(torch.full((2, 3), float("nan")))


if __name__ == "__main__":
    unittest.main()
