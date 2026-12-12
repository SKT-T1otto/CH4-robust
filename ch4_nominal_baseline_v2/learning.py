"""Actor optimizer settings and feedback diagnostics for the second nominal baseline."""

import torch

from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner


ACTOR_LR = 0.0001
NEAR_SATURATION = 0.98


def configure_actor_updates(learner: SingleCriticLearner) -> None:
    """Configure a fresh learner before its first update or a v2 boundary restore."""
    if not isinstance(learner, SingleCriticLearner):
        raise TypeError("expected the nominal single-critic MADDPG learner")
    if learner.rounds or any(learner.actor_steps) or any(learner.critic_steps):
        raise ValueError("configure the v2 actor optimizer on a fresh learner")
    for optimizer in learner.actor_optimizers:
        for group in optimizer.param_groups:
            group["lr"] = ACTOR_LR


@torch.no_grad()
def actor_output_diagnostics(actions: torch.Tensor) -> dict:
    """Summarize one hull's noise-free proposals on rows where its gate is open."""
    if actions.ndim != 2 or actions.shape[1] != 3 or not actions.is_floating_point():
        raise ValueError("expected floating-point actions with shape [rows, 3]")
    if not torch.isfinite(actions).all() or (actions.abs() > 1).any():
        raise ValueError("expected finite normalized actions")
    if not len(actions):
        return dict(rows=0, near_saturation_fraction=None, dominant_signs=None,
                    dominant_sign_fraction=None, axis_std=None)
    signs, counts = torch.unique(actions.sign().to(torch.int8), dim=0, return_counts=True)
    index = int(counts.argmax())
    return dict(rows=len(actions),
                near_saturation_fraction=float((actions.abs() >= NEAR_SATURATION).float().mean()),
                dominant_signs=signs[index].tolist(),
                dominant_sign_fraction=float(counts[index]) / len(actions),
                axis_std=actions.double().std(dim=0, unbiased=False).tolist())
