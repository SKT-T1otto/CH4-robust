"""Causal prefixes, replay integrity, learning and anti-leakage. No live missions."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from ch4_identification import consistency_replay as offline
from ch4_identification.benchmark import Evaluation
from ch4_identification.consistency_context import context
from ch4_identification.test_identification import BASE, sample_run
from ch4_nominal_baseline_v2.learning import configure_actor_updates
from chapter4_interval_robust.nominal_maddpg.config import load
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from .learner import ConditionedLearner, MODES
from .online import DEFAULT, DOMAIN, FACTORS, OnlineIdentifier
from .replay import ContextReplay


def stream(data, commands, *, route="profile_shared", sharing="robust", disconnect=False):
    observer = OnlineIdentifier(BASE, route=route, sharing=sharing)
    rows = [observer.reset(data.measured[0])]
    for t, command in enumerate(commands):
        delivery = np.zeros((4, 4), bool) if disconnect and t >= 7 and (t-7) % 5 == 0 else None
        rows.append(observer.observe(t, data.positions[t], command, data.measured[t+1],
                                     data.free[t], np.ones(4, bool), delivered=delivery))
    return observer, np.array(rows)


class OnlineTests(unittest.TestCase):
    def setUp(self):
        run = sample_run()
        self.data = Evaluation.from_run(run, dict(dt=.2, rho=.15), 14, .005, 0)
        self.commands = np.array([r["command_mps2"] for r in run["records"][:32]])

    def test_tick_hold_offline_equivalence(self):
        d = self.data
        local = offline.prepare(d.history, d.measured, d.positions, d.filtered, d.free, DOMAIN, .005, FACTORS[.005])
        inbox, peers, _ = offline.transmissions(local, "clean", 0)
        result = offline.estimate(local, inbox, peers, .005)
        for route in ("profile_shared", "B"):
            ref = context(local, result, route)
            observer, out = stream(d, self.commands, route=route)
            np.testing.assert_allclose(out, [ref.at(t) for t in range(33)], atol=1e-9, rtol=0.)
            np.testing.assert_array_equal(out[8], out[12])
            self.assertTrue(np.all(out[:8] == DEFAULT))
            self.assertEqual(observer.last_fit, 28)

    def test_future_invariance_and_sender_mask(self):
        d = self.data
        perturbed = deepcopy(d)
        perturbed.measured[14:] += .4
        cmd = self.commands.copy()
        cmd[13:] *= -1.
        a = stream(d, self.commands)[1]
        b = stream(perturbed, cmd)[1]
        np.testing.assert_array_equal(a[:14], b[:14])
        self.assertFalse(np.array_equal(a[18:], b[18:]))
        alone = stream(d, self.commands, sharing="solo")[1]
        missing = stream(d, self.commands, disconnect=True)[1]
        np.testing.assert_array_equal(alone, missing)
        self.assertTrue((a[:, :, 5] > 0).any())
        self.assertFalse(alone[:, :, 4:8].any())

    def test_reset_done_and_stale_hulls(self):
        d = self.data
        observer, rows = stream(d, self.commands[:8])
        idx = np.flatnonzero(rows[-1, :, -1])[0]
        alive = np.arange(4) != idx
        args = (d.positions[8], self.commands[8], d.measured[9], alive, alive)
        self.assertRaises(ValueError, observer.observe, 7, *args)
        after = observer.observe(8, *args)
        np.testing.assert_array_equal(after[idx], DEFAULT)
        after[:] = -2
        self.assertFalse((observer.context < 0).any())
        self.assertTrue((observer.observe(9, *args, terminal=True) == DEFAULT).all())
        self.assertRaises(ValueError, observer.observe, 10, *args)
        self.assertTrue((observer.reset(d.measured[0]) == DEFAULT).all())
        self.assertEqual((len(observer.valid), observer.last_fit), (0, None))


def sample_row(i):
    rng = np.random.default_rng(i)
    frame = np.tile([.08+.001*i, .91, 1.04, .04, .5, 2., 0., 0., 1.], (4, 1))
    enabled = np.array([1, 1, 1, 0], bool)
    done = i == 4
    return dict(t=i, observations=rng.standard_normal((4, 28)), next_observations=rng.standard_normal((4, 28)),
                actions=.3*enabled[:, None]*rng.uniform(-1, 1, (4, 3)), rewards=[.05*i]*4,
                action_enabled=enabled, next_action_enabled=enabled & (not done), dones=[done]*4,
                success_flags=[False]*4, context=frame, next_context=np.tile(DEFAULT, (4, 1)) if done
                else frame+np.array([.001]+[0.]*8))


def buffer(capacity=5):
    store = ContextReplay(capacity, 95)
    for i in range(5):
        store.push_transition(sample_row(i))
    return store


class StorageTests(unittest.TestCase):
    def test_ring_order_copy_resume(self):
        store = buffer(3)
        sample = store.sample(3)
        for j, index in enumerate(sample[6].tolist()):
            row = sample_row([3, 4, 2][index])
            store.verify_slot(index, row)
            np.testing.assert_allclose(sample.context[j], row["context"])
            np.testing.assert_allclose(sample.next_context[j], row["next_context"])
        sample.context.zero_()
        self.assertFalse((store.contexts["context"] == 0).all())
        restored = ContextReplay(3, 110)
        restored.load_state_dict(store.state_dict())
        a, b = store.sample(3), restored.sample(3)
        for x, y in ((a[6], b[6]), (a.context, b.context), (a.next_context, b.next_context)):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_reject_before_mutation(self):
        store = buffer(3)
        index = store.next_idx
        for key in ("context", "next_context"):
            bad = sample_row(3)
            bad[key][0, 1] = float("nan")
            self.assertRaises(ValueError, store.push_transition, bad)
        bad = sample_row(4)
        bad["next_context"] = bad["context"]
        self.assertRaises(ValueError, store.push_transition, bad)
        self.assertEqual(store.next_idx, index)
        state = store.state_dict()
        state["schema"] = "auv.ch4.executed_replay.v1"
        self.assertRaises(ValueError, store.load_state_dict, state)
        store.verify_slot(index, sample_row(2))


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = load()

    def test_shared_initialization_and_none_native_equivalence(self):
        sample = buffer().sample(5)
        ref = SingleCriticLearner(self.config, 17)
        configure_actor_updates(ref)
        obs = torch.stack(sample[0], 1)
        y, u = ref.td_targets(sample)
        for mode, k in MODES.items():
            learner = ConditionedLearner(self.config, 17, mode)
            self.assertEqual(learner.networks.critics[0].fc1.in_features, 124+4*k)
            self.assertEqual(learner.networks.actors[0].fc1.in_features, 28)
            torch.testing.assert_close(learner.networks.actions(obs), ref.networks.actions(obs), rtol=0, atol=0)
            a, b = learner.td_targets(sample)
            torch.testing.assert_close(a, y, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(b, u, rtol=0, atol=0)
        other = ConditionedLearner(self.config, 17, "none")
        self.assertEqual(ref.update(sample), other.update(sample))
        for k, v in ref.networks.state_dict().items():
            torch.testing.assert_close(v, other.networks.state_dict()[k], rtol=0, atol=0)

    def test_conditioning_gradient_td_timing_and_masking(self):
        sample = buffer().sample(5)
        terminal = sample[4][0].bool()
        for mode in ("point", "full"):
            model = ConditionedLearner(self.config, 1, mode)
            before = deepcopy(model.networks.actors[3].state_dict())
            report = model.update(sample)
            self.assertTrue(report["closed_target_actions_zero"])
            self.assertTrue(report["actors"][3]["skipped"])
            for key, val in before.items():
                torch.testing.assert_close(val, model.networks.actors[3].state_dict()[key], rtol=0, atol=0)
            for q, q_target in zip(model.networks.critics, model.networks.target_critics):
                self.assertGreater(q.fc1.weight[:, 124:].abs().sum().item(), 0.)
                torch.testing.assert_close(q_target.fc1.weight[:, 124:], model.tau*q.fc1.weight[:, 124:])
                self.assertFalse(any(p.grad is not None or p.requires_grad for p in q_target.parameters()))
            td, target_actions = model.td_targets(sample)
            self.assertFalse(target_actions[~sample.next_enabled].any())
            torch.testing.assert_close(td[terminal], torch.stack(sample[2], 1)[terminal], atol=0, rtol=0)
            # Changing only future estimates affects only the bootstrap, never current actor loss.
            old = model.actor_loss(sample, 0).item()
            sample.next_context[~terminal, :, 0] += .02
            changed, _ = model.td_targets(sample)
            self.assertGreater((td-changed).abs().max().item(), 0.)
            self.assertEqual(old, model.actor_loss(sample, 0).item())
            sample.next_context[~terminal, :, 0] -= .02
            # Changing reliability at fixed estimates must be invisible in point mode.
            sample.context[:, :, 3] = .095
            self.assertEqual(model.actor_loss(sample, 0).item() == old, mode == "point")
            sample.context[:, :, 3] = .04

    def test_reject_invalid_source_before_optimizer_step(self):
        sample = buffer().sample(5)
        model = ConditionedLearner(self.config, 71, "point")
        sample.next_context[0, 0, 6] = 4.
        self.assertRaises(ValueError, model.update, sample)
        self.assertEqual(model.counters()["rounds"], 0)
        self.assertFalse(any(opt.state for opt in model.critic_optimizers))

    def test_executor_open_with_frozen_searchers_and_explicit_td(self):
        # The real 32-step prefix may not reach handoff. Exercise its other gate pattern separately.
        store = ContextReplay(5, 71)
        for i in range(5):
            row = sample_row(i)
            gate = np.array([False, False, False, True])
            row.update(action_enabled=gate, next_action_enabled=gate & (i != 4), actions=np.zeros((4, 3)))
            store.push_transition(row)
        model = ConditionedLearner(self.config, 1212, "full")
        sample = store.sample(5)
        pre = deepcopy(model.networks.actors.state_dict())
        stats = model.update(sample)
        self.assertEqual(stats["counters"]["actor_steps"], [0, 0, 0, 1])
        for i in range(4):
            changed = any(not torch.equal(pre[k], v) for k, v in model.networks.actors.state_dict().items()
                          if k.startswith(str(i)+"."))
            self.assertEqual(changed, i == 3)
        with torch.no_grad():
            targets, acts = model.td_targets(sample)
            self.assertFalse(acts[:, :3].any())
            nxt = torch.stack(sample[3], 1)
            raw = sample.next_context
            scales = torch.tensor([.05, .2, .15, .1, 1., 3., 3., 1., 1.])
            means = torch.tensor([.1, 1., 1., 0., 0., 0., 0., 0., 0.])
            design = torch.cat((nxt.flatten(1), acts.flatten(1), ((raw-means)/scales).flatten(1)), 1)
            q = torch.cat([c(design) for c in model.networks.target_critics], 1)
            expected = torch.stack(sample[2], 1)+.95*q*(1.-sample[4][0][:, None])
            torch.testing.assert_close(targets, expected, atol=1e-6, rtol=1e-6)

    def test_role_gates_do_not_change_other_action_gradients(self):
        model = ConditionedLearner(self.config, 7, "full")
        sample = buffer().sample(5)
        model.actor_loss(sample, 1).backward()
        for i, actor in enumerate(model.networks.actors):
            self.assertEqual(any(p.grad is not None for p in actor.parameters()), i == 1)
        self.assertFalse(any(p.grad is not None for p in model.networks.critics.parameters()))
