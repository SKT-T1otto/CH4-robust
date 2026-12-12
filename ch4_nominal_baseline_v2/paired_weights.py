"""Read sealed nominal v5 validation weights locally or from a portable inference bundle."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import torch

from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import read_json
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from .nominal_selection import SEEDS
from .retrain import SCHEMA, boundary_identity, load_frozen_policy, read_points, study_plan


BUNDLE = "ch4.v5.paired_replay.weights.v1"


def check_study(plan):
    if plan.get("schema") != SCHEMA or plan.get("training_domain") != "nominal":
        raise ValueError("A nominal MADDPG v5 study is required.")
    local = study_plan("nominal")
    environment = local["base"]["environment"]
    # Inference on a second platform may have a different Python/Torch build.
    # All source, navigation, plant, catalog and learning identities still agree.
    local["base"]["environment"] = plan["base"]["environment"]
    if local != plan:
        raise ValueError("The saved study and installed v5 source or configuration differ.")
    return environment


def select_points(points, seeds=None, episode=None):
    selected = list(seeds) if seeds is not None else [s for s in SEEDS if any(k[0] == s for k in points)]
    if not selected or len(set(selected)) != len(selected) or any(s not in SEEDS for s in selected):
        raise ValueError("No matching sealed v5 weights. Supply the original v5 run or an exported bundle.")
    common = set.intersection(*[{ep for s, ep in points if s == seed} for seed in selected])
    if episode is None:
        common = {e for e in common if e <= 200}
        if not common:
            raise ValueError("The available seeds have no shared sealed checkpoint at or before episode 200.")
        episode = max(common)
    if episode not in common:
        raise ValueError(f"Missing sealed weights for one or more requested seeds at episode {episode}.")
    return {s: points[s, episode] for s in selected}


def directory_points(source, plan, episode):
    points = read_points(source, digest(plan), episode or 200)
    available = {}
    for key, point in points.items():
        boundary = (source / point["checkpoint"]).resolve()
        if not boundary.is_relative_to(source.resolve()):
            raise ValueError("Checkpoint path escapes its registered training run.")
        if (boundary / "committed.json").is_file() and (boundary / "state.pt").is_file():
            available[key] = point
    return available


def load_weights(source, catalog, seeds=None, episode=None):
    if source.is_dir():
        if not (source / "study.json").is_file():
            raise ValueError(f"No study.json in {source}")
        plan = read_json(source / "study.json")
        environment = check_study(plan)
        points = select_points(directory_points(source, plan, episode), seeds, episode)
        policies = {s: load_frozen_policy(source, p, s, catalog, boundary_identity(plan, s))
                    for s, p in points.items()}
    else:
        if not source.is_file():
            raise ValueError(f"Missing v5 training directory or portable weights: {source}")
        bundle = torch.load(source, map_location="cpu", weights_only=True)
        if bundle.get("schema") != BUNDLE:
            raise ValueError("Not a paired-replay v5 weights bundle.")
        plan = bundle["study"]
        environment = check_study(plan)
        candidates = {}
        for item in bundle["policies"]:
            point = item["point"]
            key = (point["seed"], point["episode"])
            if (key in candidates or item["point_sha256"] != digest(point) or
                    point["study_sha256"] != digest(plan) or point["validation"]["n"] != 32 or
                    point["seed"] not in SEEDS or point["episode"] <= 0 or
                    point["episode"] % plan["validation_interval"]):
                raise ValueError("Invalid or duplicate portable validation point.")
            candidates[key] = item
        points = select_points({k: v["point"] for k, v in candidates.items()}, seeds, episode)
        policies = {}
        for s, point in points.items():
            learner = SingleCriticLearner(catalog.config, 0)
            learner.networks.load_state_dict(candidates[s, point["episode"]]["networks"], strict=True)
            policy = FrozenEvaluationPolicy(learner)
            if policy.verify_frozen() != point["weights_sha256"]:
                raise ValueError("Portable weights differ from their sealed validation point.")
            policies[s] = policy
    return plan, environment, points, policies


def export_bundle(path, plan, points, policies):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(schema=BUNDLE, study=plan,
                policies=[dict(point=p, point_sha256=digest(p), networks=policies[s].networks.state_dict())
                          for s, p in points.items()])
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(data, tmp)
        if os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
