"""Work 2 Step 3.1. Matched randomized MADDPG pilots and paired frozen evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import mkdtemp

import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.learning import ACTOR_LR
from ch4_nominal_baseline_v2.nominal_selection import SEEDS
from ch4_nominal_baseline_v2.paired_disturbance import (
    GROUP, PROTOCOL, make_design, replay, validate_pair, write_text,
)
from ch4_nominal_baseline_v2.paired_outcomes import CONDITIONS
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, study_plan, writer_lock
from chapter3_bser.learning.checkpoint import digest, state_digest
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json, task_config
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog, stream_seeds
from experiments.ch4_work1_recoverability.plant_adapter import WaterParameters
from .learner import ConditionedLearner, MODES as DIMENSIONS
from .pilot_metrics import MODES, exports
from .pilot_training import expected_rounds, train


SCHEMA = "ch4.work2.step31.pilot.v1"
SOURCES = {
    "ch4_conditioned_maddpg": "__init__ learner online replay runtime pilot_training pilot_metrics ablation",
    "ch4_nominal_baseline_v2": "__init__ learning paired_disturbance paired_outcomes paired_weights",
    "ch4_identification": ("__init__ estimators benchmark adaptive differentiated consistency_context "
                           "consistent_flow collect study adaptive_study adaptive_report flow_evidence "
                           "flow_fusion split_flow_study fusion_study hull_feedback feedback_study "
                           "feedback_control joint_flow"),
    "tools": "check_ch4_motion_identification",
}


def source_hashes():
    return {f"{folder}/{m}.py": file_sha(ROOT/folder/f"{m}.py")
            for folder, names in SOURCES.items() for m in names.split()}


def register(catalog, seeds, steps, scenes):
    base = study_plan("randomized")
    learning = dict(catalog.config["learning"], actor_lr=ACTOR_LR)
    rounds = expected_rounds(steps, learning)
    design = make_design(catalog, read_json(PROTOCOL))
    if (not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS)
            or not 0 < scenes <= len(design) or scenes % 4 or rounds == 0):
        raise ValueError("Use unique registered seeds, at least one scheduled update and 4n scenes")
    return dict(schema=SCHEMA, base_sha256=digest(base), environment=base["base"]["environment"],
                sources=source_hashes(), physical_protocol=file_sha(PROTOCOL),
                seeds=list(seeds), streams={str(s): stream_seeds(s) for s in seeds},
                steps=steps, rounds=rounds, learning=learning,
                observer=dict(route="profile_shared", sharing="robust", sigma=.005),
                train_domain="randomized", scene_order="v5 SceneOrder per seed, reset on native terminal",
                draw_keys=dict(plant="[47301, seed, episode0]", sensor="[121213, seed, episode0, scene_seed]"),
                training_objective="v5 single critic, discounted team return",
                modes={k: 124+4*DIMENSIONS[k] for k in MODES}, actor_input=28,
                evaluation_group=GROUP, design=design[:scenes], conditions=list(CONDITIONS),
                evaluation="native termination, no exploration, lower quarter per seed/mode/condition")


def save_arm(folder, identity, frozen, training, probe):
    """Publish a complete inference-only point atomically. No live Replay restoration."""
    staging = Path(mkdtemp(dir=folder, prefix=".incomplete-"))
    file = staging/"networks.pt"
    with file.open("xb") as f:
        torch.save(dict(identity=identity, networks=frozen.networks.state_dict()), f)
        f.flush()
        os.fsync(f.fileno())
    publish(staging/"training.json", training)
    publish(staging/"probe.json", probe)
    publish(staging/"sealed.json", dict(identity=identity, files={
        name: file_sha(staging/name) for name in ("networks.pt", "training.json", "probe.json")}))
    staging.rename(folder/"trained")


def read_arm(folder, identity):
    point = folder/"trained"
    marker = read_json(point/"sealed.json")
    files = {name: file_sha(point/name) for name in ("networks.pt", "training.json", "probe.json")}
    if marker != dict(identity=identity, files=files):
        raise ValueError(f"Different run or damaged training point: {point}")
    return read_json(point/"training.json"), read_json(point/"probe.json")


def resume_evaluation(folder, catalog, identity, training):
    payload = torch.load(folder/"trained/networks.pt", map_location="cpu", weights_only=True)
    if payload["identity"] != identity:
        raise ValueError("Incompatible pilot snapshot")
    initial = stream_seeds(identity["seed"])["initialization"]
    learner = ConditionedLearner(catalog.config, initial, identity["mode"])
    learner.networks.load_state_dict(payload["networks"], strict=True)
    policy = FrozenEvaluationPolicy(learner)
    if (policy.verify_frozen() != training["weights_sha256"]
            or state_digest(policy.networks.actors.state_dict()) != training["actor_sha256"]):
        raise ValueError("Frozen checkpoint changed")
    return policy


def evaluate(folder, identity, training, policy, catalog, design):
    protocol, config = read_json(PROTOCOL), task_config(catalog.config)
    key = digest(identity)
    point = dict(episode=sum(e["completed"] for e in training["episodes"]),
                 weights_sha256=training["weights_sha256"])
    pairs = []
    for i, assignment in enumerate(design):
        source, params = assignment["source"], assignment["parameters"]
        path = folder/f"scene_{i:03d}.json"
        if path.exists():
            receipt = read_json(path)
            pair = receipt["pair"]
            if receipt["key"] != key or receipt["sha256"] != digest(pair):
                raise ValueError(f"Inconsistent paired result: {path}")
        else:
            if policy is None:
                policy = resume_evaluation(folder, catalog, identity, training)
            scene = catalog.scene(GROUP, i)
            runs = {c: replay(config, scene, i, policy, WaterParameters(**params[c]), protocol)
                    for c in CONDITIONS}
            pair = dict(seed=identity["seed"], mode=identity["mode"], team_steps=training["steps"],
                        **point, source=source, parameters=params, runs=runs)
        if pair["mode"] != identity["mode"] or pair["team_steps"] != training["steps"]:
            raise ValueError("Method or training budget mismatch")
        validate_pair(pair, source, params, identity["seed"], point)
        if not path.exists():
            publish(path, dict(key=key, pair=pair, sha256=digest(pair)))
        pairs.append(pair)
        print(f"{identity['seed']} {identity['mode']} paired scenes {i+1}/{len(design)}", flush=True)
    if policy is not None and policy.verify_frozen() != point["weights_sha256"]:
        raise AssertionError("Evaluation changed the networks")
    return pairs


def run_arm(job):
    output, seed, mode, signature = job
    torch.set_num_threads(1)
    catalog = SceneCatalog()
    plan = read_json(output/"study.json")
    if digest(plan) != signature or plan["sources"] != source_hashes():
        raise ValueError("Pilot or code changed after registration")
    identity = dict(study=signature, seed=seed, mode=mode)
    folder = output/f"seed_{seed}"/mode
    folder.mkdir(parents=True, exist_ok=True)
    frozen = None
    if not (folder/"trained").exists():
        if any(folder.glob("scene_*.json")):
            raise ValueError("Evaluation without the original sealed policy")
        frozen, training, probe = train(catalog, seed, mode, plan)
        save_arm(folder, identity, frozen, training, probe)
    training, probe = read_arm(folder, identity)
    if (training["steps"] != plan["steps"] or training["counts"]["rounds"] != plan["rounds"]
            or training["critic_input"] != plan["modes"][mode]):
        raise ValueError("Point has the wrong update schedule or mode")
    pairs = evaluate(folder, identity, training, frozen, catalog, plan["design"])
    return dict(training=training, probe=probe, pairs=pairs)


def run(output, plan, workers, resume):
    signature = digest(plan)
    if resume:
        if not (output/"study.json").is_file() or digest(read_json(output/"study.json")) != signature:
            raise ValueError("Resume requires the same study, source, environment and budget")
    else:
        output.mkdir(exist_ok=False, parents=True)
    with writer_lock(output):
        publish(output/"study.json", plan)
        jobs = [(output, s, m, signature) for s in plan["seeds"] for m in MODES]
        if workers == 1:
            arms = list(map(run_arm, jobs))
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
                arms = list(pool.map(run_arm, jobs))
        if source_hashes() != plan["sources"] or digest(study_plan("randomized")) != plan["base_sha256"]:
            raise ValueError("Source changed during the study")
        data = {s: {} for s in plan["seeds"]}
        for (_, s, m, _), arm in zip(jobs, arms):
            data[s][m] = arm
        summary, files = exports(plan, data)
        publish(output/"summary.json", dict(study=signature, **summary))
        for name, content in files.items():
            write_text(output/name, content)
    print(f"Completed: {output/'REPORT.md'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=[2729])
    parser.add_argument("--steps", type=int, default=512, help="real training team steps per seed and mode")
    parser.add_argument("--scenes", type=int, choices=range(4, 25, 4), default=4)
    parser.add_argument("--workers", type=int, default=1, help="independent CPU processes")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT/"conditioned_step31")
    parser.add_argument("--resume", action="store_true", help="reuse sealed pilot arms and validated quartets")
    parser.add_argument("--execute", action="store_true", help="otherwise preview inputs without writing")
    args = parser.parse_args(argv)
    folder = args.output.resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or args.workers < 1:
        parser.error("Use a direct child of work/ch4 and a positive worker count")
    if not args.resume and folder.exists():
        parser.error("Choose a new output, or specify --resume for an identical run")
    torch.set_num_threads(1)
    try:
        plan = register(SceneCatalog(), args.seeds, args.steps, args.scenes)
        if args.resume and (not (folder/"study.json").is_file() or read_json(folder/"study.json") != plan):
            raise ValueError("No matching saved pilot for --resume")
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Step 3.1: seeds {args.seeds}, {plan['modes']}, {args.steps} team steps, "
          f"{plan['rounds']} updates per arm, {len(args.seeds)*3*args.scenes*4} frozen missions. "
          f"Study {digest(plan)[:12]} -> {folder}", flush=True)
    if args.execute:
        run(folder, plan, args.workers, args.resume)


if __name__ == "__main__":
    main()
