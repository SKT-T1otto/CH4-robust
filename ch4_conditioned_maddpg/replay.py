"""Keep the two causal context frames in the same v5 replay ring and sampling stream."""
import torch

from chapter4_interval_robust.nominal_maddpg.replay import TrainingReplay, NominalReplay
from .online import DEFAULT, DOMAIN, FIELDS

SCHEMA = "ch4.conditioning.replay.v1"
NATIVE = "auv.ch4.executed_replay.v1"
KEYS = ("context", "next_context")


def checked(frame, size):
    if (not torch.is_tensor(frame) or frame.dtype != torch.float32 or frame.device.type != "cpu"
            or frame.shape != (size, 4, len(FIELDS)) or not torch.isfinite(frame).all()):
        raise ValueError("Expected finite CPU float32 [batch, 4, 9] context")
    lo, hi = torch.tensor(DOMAIN.bounds.T, dtype=frame.dtype)
    if ((frame[..., :3] < lo-1e-6).any() or (frame[..., :3] > hi+1e-6).any()
            or (frame[..., 3:5] < 0.).any() or (frame[..., 3] > .100001).any() or (frame[..., 4] > 1.).any()
            or (frame[..., 5:] != frame[..., 5:].round()).any() or (frame[..., 5:] < 0).any()
            or (frame[..., 5] > 3).any() or (frame[..., 6] > frame[..., 5]).any()
            or (frame[..., 7:] > 1).any()):
        raise ValueError("Out-of-domain context")
    fallback = (frame[..., 5] > 0) & (frame[..., 5] == frame[..., 6])
    if ((fallback != frame[..., 7].bool()).any() or (frame[..., 4][fallback] != 0).any()
            or (frame[..., 4][frame[..., 5] == 0] != 0).any()
            or (frame[frame[..., 8] == 0] != frame.new_tensor(DEFAULT)).any()):
        raise ValueError("Invalid support, source count, or fallback")
    return frame.detach().clone()


class _ContextSlots:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contexts = {k: torch.zeros((self.max_steps, 4, len(FIELDS))) for k in KEYS}

    def push_transition(self, transition, **kwargs):
        if not all(k in transition for k in KEYS):
            raise ValueError("Both decision frames required")
        frames = {k: checked(torch.as_tensor(transition[k], dtype=torch.float32).unsqueeze(0), 1)[0]
                  for k in KEYS}
        if bool(transition["dones"][0]) and frames["next_context"][:, -1].any():
            raise ValueError("Terminal rows must retire all hulls")
        index = self.next_idx
        super().push_transition(transition, **kwargs)
        for name, frame in frames.items():
            self.contexts[name][index].copy_(frame)

    def verify_slot(self, index, transition, **kwargs):
        super().verify_slot(index, transition, **kwargs)
        for k, buf in self.contexts.items():
            if not torch.equal(buf[index], torch.as_tensor(transition[k], dtype=buf.dtype)):
                raise AssertionError(f"Replay frame mismatch: {k}")

    def sample(self, n, *, norm_rews=False, device="cpu"):
        sample = super().sample(n, norm_rews=norm_rews, device=device)
        indices = sample[6].cpu()
        for k, buf in self.contexts.items():
            setattr(sample, k, buf[indices].to(sample[6].device))
        return sample

    def state_dict(self):
        state = super().state_dict()
        if state["schema"] != NATIVE:
            raise ValueError("Unexpected parent replay schema")
        state.update(schema=SCHEMA, context_fields=FIELDS, training=isinstance(self, TrainingReplay))
        state.update({k: v[:len(self)].clone() for k, v in self.contexts.items()})
        return state

    def load_state_dict(self, state):
        if (state.get("schema") != SCHEMA or state.get("context_fields") != FIELDS
                or state.get("training") is not isinstance(self, TrainingReplay)):
            raise ValueError("Require the matching contextual replay schema")
        n = state.get("filled_i")
        if type(n) is not int or not 0 <= n <= self.max_steps:
            raise ValueError("Bad slot count")
        values = {k: checked(state.get(k), n) for k in KEYS}
        if (values["next_context"][state["done_buffs"][0].bool(), :, -1] != 0).any():
            raise ValueError("Terminal next context is live")
        parent = {k: v for k, v in state.items() if k not in (*KEYS, "context_fields", "training")}
        super().load_state_dict(dict(parent, schema=NATIVE))
        for k, v in self.contexts.items():
            v.zero_()
            v[:n].copy_(values[k])


class ContextReplay(_ContextSlots, NominalReplay):
    """Separate regression/evaluation storage."""


class ContextTrainingReplay(_ContextSlots, TrainingReplay):
    """Training-only registry checks and source metadata are inherited unchanged."""
