"""MADDPG with an optional auxiliary training input on each centralized critic."""
import copy
from dataclasses import dataclass

import torch
from torch import nn

from ch4_nominal_baseline_v2.learning import configure_actor_updates
from chapter4_interval_robust.nominal_maddpg.learner import (
    SingleCriticLearner, SingleCriticNetworks, LearnerBatch, prepare_batch, _finite,
)
from .online import FIELDS
from .replay import checked


MODES = {"none": 0, "point": 3, "full": len(FIELDS)}


def features(raw, mode):
    """Fixed physical scales. No fitted statistics, labels or post-action metadata."""
    n = MODES[mode]
    if n == 0:
        return None
    centered = raw[..., :n]-raw.new_tensor([.1, 1., 1., 0., 0., 0., 0., 0., 0.])[:n]
    scale = raw.new_tensor([.05, .2, .15, .1, 1., 3., 3., 1., 1.])[:n]
    return (centered/scale).flatten(1)


class _SplitNorm(nn.Module):
    """Keep original LayerNorm statistics independent of context and missingness."""
    def __init__(self, original):
        super().__init__()
        self.base = original

    def forward(self, joint):
        return torch.cat((self.base(joint[:, :124]), joint[:, 124:]), dim=1)


class ContextNetworks(SingleCriticNetworks):
    def __init__(self, config, seed, mode):
        if mode not in MODES:
            raise ValueError("Choose none, point or full")
        super().__init__(config, seed)
        self.mode = mode
        self.input_dim = 124+4*MODES[mode]
        if mode != "none":
            # Preserve every common parameter. Learn the extra columns from zero.
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                for net in self.critics:
                    old = net.fc1
                    net.in_fn = _SplitNorm(net.in_fn)
                    net.fc1 = nn.Linear(self.input_dim, old.out_features)
                    net.fc1.weight.zero_()
                    net.fc1.weight[:, :124].copy_(old.weight)
                    net.fc1.bias.copy_(old.bias)
            self.target_critics = copy.deepcopy(self.critics).requires_grad_(False)
        self.eval()

    def joint(self, obs, actions, frame):
        original = SingleCriticLearner._joint(obs, actions)
        tail = features(frame, self.mode)
        return original if tail is None else torch.cat((original, tail), dim=1)

    def values(self, observations, applied_actions, context=None):
        if self.mode == "none":
            return super().values(observations, applied_actions)
        if (observations.ndim != 3 or observations.shape[1:] != (4, 28) or len(observations) < 1
                or applied_actions.shape != (*observations.shape[:2], 3) or (applied_actions.abs() > 1).any()):
            raise ValueError("Invalid joint observations or actions")
        data = self.joint(observations, applied_actions, checked(context, len(observations)))
        return torch.cat([q(_finite(data, "contextual critic input")) for q in self.critics], dim=1)


@dataclass(frozen=True)
class ContextBatch(LearnerBatch):
    context: torch.Tensor
    next_context: torch.Tensor


class ConditionedLearner(SingleCriticLearner):
    """Same real reward, actor inputs, gated residuals, Adam steps and target timing as v5."""
    def __init__(self, config, seed, mode):
        # The parent configuration describes the unchanged v5 backbone. Keep a
        # separate identity for each new learner, never restore a v5 checkpoint here.
        super().__init__(config, seed)
        self.networks = ContextNetworks(self.config, seed, mode)
        for optimizers, nets in ((self.actor_optimizers, self.networks.actors),
                                 (self.critic_optimizers, self.networks.critics)):
            for opt, net in zip(optimizers, nets):
                if opt.state or len(opt.param_groups) != 1:
                    raise RuntimeError("Expected a fresh v5 optimizer")
                opt.param_groups[0]["params"] = list(net.parameters())
        configure_actor_updates(self)
        self.identity = dict(schema="ch4.work2.critic.v1", mode=mode, actor_dim=28,
                             critic_dim=self.networks.input_dim, fields=FIELDS[:MODES[mode]])

    def _prepare(self, sample):
        base = prepare_batch(sample)
        if self.networks.mode == "none":
            return ContextBatch(**vars(base), context=None, next_context=None)
        now = checked(getattr(sample, "context", None), base.size)
        nxt = checked(getattr(sample, "next_context", None), base.size)
        if nxt[base.dones, :, -1].any():
            raise ValueError("Terminal context must be inactive")
        return ContextBatch(**vars(base), context=now, next_context=nxt)

    @torch.no_grad()
    def _targets(self, batch):
        if self.networks.mode == "none":
            return super()._targets(batch)
        active = ~batch.dones
        actions = torch.zeros_like(batch.actions)
        targets = batch.rewards.clone()
        for i, actor in enumerate(self.networks.target_actors):
            eligible = active & batch.next_enabled[:, i]
            if eligible.any():
                a = _finite(actor(batch.next_observations[eligible, i]), "target action")
                if a.shape != (int(eligible.sum()), 3) or (a.abs() > 1).any():
                    raise ValueError("Invalid target action")
                actions[eligible, i] = a
        if active.any():
            x = self.networks.joint(batch.next_observations[active], actions[active], batch.next_context[active])
            for i, critic in enumerate(self.networks.target_critics):
                targets[active, i] += self.gamma*critic(x).squeeze(-1)
        return _finite(targets, "TD targets"), actions

    def _critic_prediction(self, batch, agent_i):
        x = self.networks.joint(batch.observations, batch.actions, batch.context)
        return _finite(self.networks.critics[agent_i](x).squeeze(-1), "critic output")

    def _actor_loss(self, batch, agent_i):
        if self.networks.mode == "none":
            return super()._actor_loss(batch, agent_i)
        use = batch.enabled[:, agent_i]
        if not use.any():
            return None
        obs = batch.observations[use]
        applied = batch.actions[use].clone()
        applied[:, agent_i] = self.networks.actors[agent_i](obs[:, agent_i])
        x = self.networks.joint(obs, applied, batch.context[use])
        critic = self.networks.critics[agent_i]
        # Gradient to this actor only. Other actions are real gated replay entries.
        flags = [p.requires_grad for p in critic.parameters()]
        try:
            critic.requires_grad_(False)
            return _finite(-critic(x).mean(), "actor loss")
        finally:
            for param, flag in zip(critic.parameters(), flags):
                param.requires_grad_(flag)

    def td_targets(self, sample):
        return self._targets(self._prepare(sample))

    def critic_loss(self, sample, agent_i):
        self._agent(agent_i)
        batch = self._prepare(sample)
        return self._critic_loss(batch, agent_i, self._targets(batch)[0])

    def actor_loss(self, sample, agent_i):
        self._agent(agent_i)
        return self._actor_loss(self._prepare(sample), agent_i)

    def update_critic(self, sample, agent_i):
        self._require_grad()
        self._agent(agent_i)
        batch = self._prepare(sample)
        return self._step_critic(batch, agent_i, self._targets(batch)[0])

    def update_actor(self, sample, agent_i):
        self._require_grad()
        self._agent(agent_i)
        return self._step_actor(self._prepare(sample), agent_i)

    def update(self, sample):
        self._require_grad()
        batch = self._prepare(sample)
        targets, actions = self._targets(batch)
        critics = [self._step_critic(batch, i, targets) for i in range(4)]
        actors = [self._step_actor(batch, i) for i in range(4)]
        self.soft_update_targets()
        self.rounds += 1
        return dict(batch_size=batch.size, terminal_rows=int(batch.dones.sum()),
                    target_min=float(targets.min()), target_max=float(targets.max()),
                    closed_target_actions_zero=not bool(actions[~batch.next_enabled].any()),
                    critics=critics, actors=actors, counters=self.counters())
