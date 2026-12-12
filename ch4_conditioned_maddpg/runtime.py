"""Explicit v5 integration. Neither the policy observation nor the simulator is changed."""
from contextlib import contextmanager

import numpy as np

from ch4_identification.collect import exclusions
from ch4_nominal_baseline_v2.finder_tracking import tracking_feedback
from chapter4_interval_robust.nominal_maddpg.runtime import NominalRuntime

from .online import DOMAIN, OnlineIdentifier
from .replay import ContextReplay, ContextTrainingReplay


class ContextRuntime(NominalRuntime):
    """Bridge the checked physical command and sensor to the existing insertion point."""
    def __init__(self, config, scene, policy, replay, episode_id=0, *, sensor_seed, sigma=.005,
                 route="profile_shared", sharing="robust", **kwargs):
        if not isinstance(replay, (ContextReplay, ContextTrainingReplay)):
            raise TypeError("ContextRuntime needs contextual replay")
        self._sensor = np.random.default_rng(sensor_seed)
        super().__init__(config, scene, policy, replay, episode_id, **kwargs)
        try:
            core = self.world.core
            if core.dt != DOMAIN.dt:
                raise ValueError("Unexpected physical sample rate")
            self.observer = OnlineIdentifier([x["drag_xy"] for x in core.agent_specs], sigma, route, sharing)
            self.observer.reset(self._velocity())
        except BaseException:
            self.close()
            raise

    def _velocity(self):
        # Exactly one measurement per boundary. No draw from simulator or OU streams.
        velocity = self.world.core._agent_vel[:, :2].cpu().numpy().astype(float)
        return velocity+self.observer.sigma*self._sensor.standard_normal((4, 2))

    def advance(self):
        self._inactive = self.world.core.agent_finished.tolist()
        return super().advance()

    def _check_transition(self, before, observations, row):
        super()._check_transition(before, observations, row)
        core = self.world.core
        flags = exclusions(core, self._inactive)
        free = ~np.any(list(flags.values()), axis=0)
        row["context"] = self.observer.context
        # Only the clipped command BEFORE unknown thrust enters identification.
        row["next_context"] = self.observer.observe(
            before["t"], np.asarray(before["position_m"])[:, :2],
            self.world.plant.command[:, :2].cpu().numpy(), self._velocity(), free,
            ~np.asarray(flags["finished"]), terminal=self.terminal)


@contextmanager
def mission(config, scene, policy, replay, *, parameters, **kwargs):
    """Use v5 tracking for train, frozen evaluation and regression collections alike."""
    with (ContextRuntime(config, scene, policy, replay, **kwargs) as rt,
          tracking_feedback(rt.rt) as feedback):
        rt.world.plant.set_parameters(parameters)
        yield rt, feedback
