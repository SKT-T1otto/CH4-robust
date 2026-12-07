"""Compare frozen local actors on one common set of real training decision observations."""
import numpy as np
import torch

from chapter4_interval_robust.nominal_maddpg.train_config import SceneOrigin
from experiments.ch4_work1_recoverability.records import stamp


def fixed_panel(replay, catalog):
    n = replay["filled_i"]
    sources = replay["slot_sources"]
    obs = replay["obs_buffs"]
    gates = replay["enabled"]
    if (not n or len(sources) != n or len(obs) != 4 or gates.shape != (n, 4) or gates.dtype != torch.bool
            or replay["catalog_sha256"] != catalog.sha256 or not replay["gate_initialized"].all()
            or any(x.shape != (n, 28) or x.dtype != torch.float32 or not torch.isfinite(x).all() for x in obs)):
        raise ValueError("invalid training observation panel")
    checked = set()
    names, phases = [], []
    for row in sources:
        origin = SceneOrigin(**{key: row[key] for key in SceneOrigin.__dataclass_fields__})
        if origin not in checked:
            catalog.validate_origin(origin, allowed_groups=("train",))
            checked.add(origin)
        if type(row.get("executor_post_handoff")) is not bool:
            raise ValueError("missing pre-decision handoff flag")
        names.append(origin.scenario_id)
        phases.append(row["executor_post_handoff"])
    scenes, indices = np.unique(names, return_inverse=True)
    post = np.array(phases, dtype=bool)
    panel_hash = stamp([catalog.sha256, names, [r["transition_step"] for r in sources], post, gates, obs])
    return dict(sha256=panel_hash, observations=obs, gates=gates.numpy(), post=post, indices=indices,
                scenes=scenes.tolist(), steps=n)


@torch.inference_mode()
def measure(policy, panel):
    """Only enabled components enter the fraction. Empty hull/phase cells have no rate."""
    summary, breakdown = [], []
    scenes = panel["scenes"]
    for hull, actor in enumerate(policy.networks.actors):
        for post in (False, True):
            phase = "post_handoff" if post else "pre_handoff"
            slots = np.flatnonzero(panel["gates"][:, hull] & (panel["post"] == post))
            n_rows = np.bincount(panel["indices"][slots], minlength=len(scenes))
            hits = np.zeros(len(scenes), dtype=np.int64)
            for offset in range(0, len(slots), 512):
                block = slots[offset:offset+512]
                actions = actor(panel["observations"][hull][block])
                if actions.shape != (len(block), 3) or not torch.isfinite(actions).all():
                    raise ValueError("invalid noise-free actor output")
                counts = (actions.abs() >= .99).sum(dim=1).numpy()
                np.add.at(hits, panel["indices"][block], counts)
            base = dict(hull=hull, phase=phase)
            for i in np.flatnonzero(n_rows):
                breakdown.append(dict(**base, scene=scenes[i], open_rows=int(n_rows[i]),
                                      components=int(3*n_rows[i]), saturated=int(hits[i]),
                                      fraction=float(hits[i]/(3*n_rows[i]))))
            total = len(slots) * 3
            summary.append(dict(**base, scenes=int(np.count_nonzero(n_rows)), open_rows=len(slots),
                                components=total, saturated=int(hits.sum()),
                                fraction=float(hits.sum()/total) if total else None,
                                fully_saturated_scenes=int(((n_rows > 0) & (hits == 3*n_rows)).sum())))
    return summary, breakdown
