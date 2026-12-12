"""Bounded Windows verification for work 2. No long training or saved model."""
import argparse
from pathlib import Path

import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.nominal_missions import episode_parameters, parameter_record
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter4_interval_robust.nominal_maddpg.config import ROOT, read_json, file_sha
from chapter4_interval_robust.nominal_maddpg.train_config import (
    SceneCatalog, SceneOrder, stream_seeds, load_training_protocol,
)
from . import live, learner, runtime, replay, online, rank


DEFAULT = OUTPUT_ROOT/"conditioned_maddpg_steps12"
PARENT = ROOT/"verification/ch4_motion_identification_step45_20261212/FILES.json"
PIN = "23db55ed3f9ab29dad5d94c1b19f01bda49e6fbf9429484f483123202a7925bd"


def verify_inputs():
    if file_sha(PARENT) != PIN:
        raise ValueError("Unexpected Step 4.5 manifest")
    for name, spec in read_json(PARENT)["files"].items():
        if file_sha(ROOT/name) != spec["sha256"]:
            raise ValueError(f"Changed Step 4.5 input: {name}")
    old = read_json(OUTPUT_ROOT/"identification_d2_v5_consistency_scores/protocol.json")
    physical = read_json(OUTPUT_ROOT/"identification_d2_v5_consistency/registration.json")
    if (online.FACTORS != {float(k): v for k, v in old["factor"].items()}
            or online.THRESHOLD != old["threshold"] or online.DOMAIN != online.Domain.from_plan(physical)
            or physical["rho"] != online.RHO):
        raise ValueError("Not the frozen v5 calibration")
    return physical


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", choices=("all", *learner.MODES), default="all")
    p.add_argument("--route", choices=("profile_shared", "B"), default="profile_shared")
    p.add_argument("--sharing", choices=("robust", "solo"), default="robust")
    p.add_argument("--sigma", type=float, choices=tuple(online.FACTORS), default=.005)
    p.add_argument("--seed", type=int, default=2729)
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    folder = args.output.resolve()
    if folder.parent != OUTPUT_ROOT.resolve():
        p.error("Use a new direct child of work/ch4")
    torch.set_num_threads(1)
    verify_inputs()
    limits = load_training_protocol()
    catalog = SceneCatalog()
    seeds = stream_seeds(args.seed)
    scene = SceneOrder(catalog, seeds["scene_order"]).next_scene()
    parameters = episode_parameters(catalog.config["plant"], random_key=[47301, args.seed, 0])
    modes = list(learner.MODES) if args.condition == "all" else [args.condition]
    sources = [Path(p) for p in (__file__, live.__file__, learner.__file__, replay.__file__,
                                  runtime.__file__, online.__file__, rank.__file__)]
    plan = dict(schema="ch4.work2.mechanism.v1", seed=args.seed, streams=seeds, calibration_parent=PIN,
                code={p.name: file_sha(p) for p in sources}, source=catalog.origin(
                    scene, 0, allowed_groups=("train",)).as_dict(), parameters=parameter_record(parameters),
                modes=modes, sharing=args.sharing, route=args.route, sensor_sigma=args.sigma,
                training_checkpoints=0, warmup_steps=catalog.config["learning"]["warmup_steps"],
                optimizer_test="manual, four rounds per temporary learner on matched prefix",
                policy="same fresh v5 actors, no exploration, frozen before first update for branching",
                protocol="first open controllable hull with joint support at t=8,13,18, tracking direction",
                check_times=[8, 13, 18], branches_per_decision=6, reference_levels=list(rank.LEVELS),
                horizon=12, gamma=catalog.config["task"]["gamma"], reward_margin=rank.REWARD_MARGIN,
                max_prefixes=limits["maximum_prefix_episodes"], max_steps=limits["maximum_steps_per_prefix"],
                velocity_margin_mps=rank.VELOCITY_MARGIN, selection="development diagnostics only")
    print(f"Checked inputs. {scene['scenario_id']}, {modes}, {args.route}, {args.sharing}.", flush=True)
    if args.execute:
        folder.mkdir(exist_ok=False)
        with writer_lock(folder):
            publish(folder/"plan.json", plan)
            result = live.run(catalog, scene, seeds, parameters, modes, args.route, args.sharing, args.sigma)
            probe = result["task_probe"]
            if (result["training_prefixes"]+probe["episodes"] > plan["max_prefixes"]
                    or max([result["prefix_steps"]]+[r["steps"] for r in probe.get("branches", [])]) > plan["max_steps"]):
                raise AssertionError("Unexpected study budget")
            publish(folder/"live.json", dict(plan=file_sha(folder/"plan.json"), **result))
            print(f"Verified task probe: {probe['status']}. {folder}", flush=True)


if __name__ == "__main__":
    main()
