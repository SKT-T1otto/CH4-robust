"""Train, compare and independently confirm a nominal MADDPG on repaired navigation."""
import argparse
from contextlib import contextmanager
import csv
import io
import json
import os
from pathlib import Path
import uuid

import torch

from chapter3_bser.learning.checkpoint import digest
from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.checkpoint import read_boundary
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json
from chapter4_interval_robust.nominal_maddpg.development import attempt, latest_boundary, study_lock
from chapter4_interval_robust.nominal_maddpg.development_metrics import summarize
from chapter4_interval_robust.nominal_maddpg.execution import build_identity, load_execution
from chapter4_interval_robust.nominal_maddpg.learner import SingleCriticLearner
from chapter4_interval_robust.nominal_maddpg.policy import FrozenEvaluationPolicy
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from chapter4_interval_robust.nominal_maddpg.trainer import Trainer
from .amplitude import publish
from .nominal_missions import evaluate_one, train_episode
from .search_arrival import SEARCH_ARRIVAL_REWARD
from .nominal_selection import (HIGH_TARGET_SEED_FLOOR, INTERVAL, MAX_SWING, MEAN_SUCCESS,
                                MIN_PER_SEED, SEEDS, admission, score, select)


OUTPUT_ROOT = ROOT / "work/ch4"


def study_plan():
    files = ("retrain.py", "nominal_selection.py", "nominal_missions.py", "navigation.py", "amplitude.py",
             "search_arrival.py")
    return dict(schema="ch4.repaired_nominal_training.v2", base=build_identity(),
                search_arrival_reward=SEARCH_ARRIVAL_REWARD,
                sources={f:file_sha(Path(__file__).with_name(f)) for f in files},
                seeds=list(SEEDS), primary_seed=SEEDS[0], residual_multiplier=1, validation_interval=INTERVAL,
                validation_scenes=32, initial_budget=200, extension_limit=500,
                independent_high_target=dict(mean_rate=MEAN_SUCCESS, each_seed_rate=HIGH_TARGET_SEED_FLOOR),
                selection=dict(consecutive_points=3, mean_rate=MEAN_SUCCESS, minimum_successes=MIN_PER_SEED,
                               max_swing_in_scenes=MAX_SWING, cost_reference="repaired D2"))


class NominalTrainer(Trainer):
    def run_episode(self):
        return train_episode(self)

    @staticmethod
    def settings(run_seed, profile):
        if run_seed not in SEEDS or profile is not None:
            raise ValueError("Unexpected training profile or seed.")
        plan = study_plan()
        execution = dict(schema=plan["schema"], schedule=load_execution()["schedule"],
                         validation_interval=INTERVAL, residual_multiplier=1, navigation="current_public_endpoints",
                         search_arrival_reward=SEARCH_ARRIVAL_REWARD)
        return execution, dict(**plan["base"], repaired_study=digest(plan), run_seed=run_seed)


@contextmanager
def writer_lock(folder):
    if os.name != "nt":
        with study_lock(folder):
            yield
        return
    import msvcrt
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"study.lock").open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def frozen_cohort(catalog, group, policy, folder, study_sha):
    folder.mkdir(exist_ok=True, parents=True)
    n = len(catalog.registry["groups"][group])
    expected = 32 if group == "validation" else catalog.config["admission"]["scenes"]
    if n != expected or group not in ("validation", "nominal_admission"):
        raise ValueError("Unexpected frozen evaluation group.")
    weights = policy.verify_frozen() if isinstance(policy, FrozenEvaluationPolicy) else "D2"
    key = dict(study_sha256=study_sha, group=group, episodes=n, weights=weights)
    publish(folder/"registration.json", key)
    if not (folder/"summary.json").is_file():
        print(f"Frozen {group}: {folder.name}, {n} scenes, outputs in {folder}", flush=True)
    rows = []
    for i in range(n):
        path = folder / f"scene_{i:03d}.json"
        if not path.is_file():
            row = evaluate_one(catalog, group, i, policy)
            publish(path, dict(key=digest(key), row=row, sha256=digest(row)))
            if (i+1) % 8 == 0 or i+1 == n:
                print(f"  {folder.name} {i+1}/{n}", flush=True)
        receipt = read_json(path)
        row = receipt["row"]
        expected_source = catalog.origin(catalog.scene(group, i), i, allowed_groups=(group,)).as_dict()
        if receipt["key"] != digest(key) or receipt["sha256"] != digest(row) or row["source"] != expected_source:
            raise ValueError(f"Damaged or unpaired scene receipt at {path}")
        rows.append(row)
    if isinstance(policy, FrozenEvaluationPolicy) and policy.verify_frozen() != weights:
        raise ValueError("Evaluation weights changed.")
    result = dict(key=key, metrics=score(rows), rows_sha256=digest(rows))
    publish(folder/"summary.json", result)
    return result["metrics"], rows, weights


def seal_curve(root, directory, session, study_sha):
    ep = session.completed_episodes
    stats, _, weights = frozen_cohort(session.catalog, "validation", session.policy.evaluation_snapshot(),
                                     directory/f"validation/ep_{ep:04d}", study_sha)
    block = summarize(session.episodes[-INTERVAL:])
    point = dict(study_sha256=study_sha, seed=session.run_seed, episode=ep, validation=stats,
                 training=dict(success_rate=block["success_rate"], mean_return=block["mean_team_return"],
                               collisions=block["terminations"].get("obstacle_collision",0)),
                 checkpoint=session.last_boundary.relative_to(root).as_posix(),
                 marker_sha256=file_sha(session.last_boundary/"committed.json"), weights_sha256=weights)
    folder = directory/"points"
    folder.mkdir(exist_ok=True)
    publish(folder/f"ep_{ep:04d}.json", dict(point=point, sha256=digest(point)))
    write_curves(root, read_points(root, study_sha, 500), plot=False)
    print(f"seed {session.run_seed}, ep {ep}, validation {stats['successes']}/{stats['n']}, "
          f"collisions {stats['collisions']}, mean return {stats['mean_return']:.3f}", flush=True)


def train_seed(root, catalog, seed, until, study_sha):
    directory = root/f"seed_{seed}"
    boundary = latest_boundary(directory)
    completed = int(boundary.name) if boundary else 0
    if completed >= until and (directory/f"points/ep_{until:04d}.json").is_file():
        return
    output = attempt(directory)
    session = (NominalTrainer.resume(boundary, output, run_seed=seed, catalog=catalog) if boundary
               else NominalTrainer(seed, output, catalog=catalog))
    if not boundary:
        session.commit_boundary()
    elif completed and not (directory/f"points/ep_{completed:04d}.json").is_file():
        seal_curve(root, directory, session, study_sha)
    while session.completed_episodes < until:
        row = session.run_episode()
        ep = session.completed_episodes
        print(f"seed {seed}, train {ep}/{until}, {row['termination']}, "
              f"return {row['team_undiscounted_return']:.3f}, updates {session.learner.rounds}", flush=True)
        if ep % INTERVAL == 0:
            session.commit_boundary()
            seal_curve(root, directory, session, study_sha)
    # Full checkpoints include per-episode returns, success, Replay, optimizers and RNG.


def read_points(root, study_sha, until):
    points = {}
    for seed in SEEDS:
        for ep in range(INTERVAL, until+1, INTERVAL):
            path = root/f"seed_{seed}/points/ep_{ep:04d}.json"
            if not path.is_file():
                continue
            record = read_json(path)
            p = record["point"]
            if (p["study_sha256"] != study_sha or p["episode"] != ep or p["seed"] != seed
                    or p["validation"]["n"] != 32 or digest(p) != record["sha256"]):
                raise ValueError(f"Unexpected validation record at {path}")
            points[seed,ep] = p
    return points


def write_curves(root, points, plot):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["seed","episode","train_success_last20","train_return_last20","validation_success",
                     "validation_return","validation_collisions","handoffs","success_given_handoff","validation_cost"])
    for (seed,ep), p in sorted(points.items()):
        v, t = p["validation"], p["training"]
        writer.writerow([seed, ep, t["success_rate"], t["mean_return"], v["success_rate"], v["mean_return"],
                         v["collisions"], v["handoffs"], v["success_given_handoff"], v["mean_cost"]])
    table = root/"curves.csv"
    tmp = table.with_suffix(f".{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(buffer.getvalue().encode("utf-8"))
    tmp.replace(table)
    if not plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(10,6),sharex=True,layout="constrained")
    for seed in SEEDS:
        epochs = sorted(ep for s,ep in points if s == seed)
        for ax,group,key in zip(axes.flat, ("training","validation","training","validation"),
                                ("success_rate","success_rate","mean_return","mean_return")):
            ax.plot(epochs, [points[seed,e][group][key] for e in epochs], ".-", label=str(seed))
    for ax,title in zip(axes.flat, ("Training success (last 20)", "Frozen validation success (32 scenes)",
                                    "Training team return (last 20)", "Frozen validation team return")):
        ax.set_title(title)
        ax.grid(alpha=.2)
    for ax in axes[0]: ax.set_ylim(0,1)
    ref_path = root/"validation_d2/summary.json"
    if ref_path.exists():
        ref = read_json(ref_path)["metrics"]
        for ax,metric in ((axes[0,1],"success_rate"),(axes[1,1],"mean_return")):
            ax.axhline(ref[metric],color="gray",linestyle="--",label="D2")
        axes[0,1].legend()
    for ax in axes[1]: ax.set_xlabel("Training episode")
    axes[0,0].legend()
    fig.savefig(root/"curves.png", dpi=150)
    plt.close(fig)


def report(root, study_sha, until, plot=False):
    points = read_points(root, study_sha, until)
    if plot:
        write_curves(root, read_points(root, study_sha, 500), plot=True)
    d2_path = root/"validation_d2/summary.json"
    candidate = None
    if d2_path.exists():
        ref = read_json(d2_path)
        if ref["key"] != dict(study_sha256=study_sha, group="validation", episodes=32, weights="D2"):
            raise ValueError("Incompatible D2 reference.")
        candidate = select({k:p["validation"] for k,p in points.items()}, ref["metrics"], until)
    print(json.dumps(dict(validations_by_seed={s:sum(k[0]==s for k in points) for s in SEEDS},
                          development_candidate=candidate, curves=str(root/"curves.csv"))))
    return points, candidate


def confirm(root, catalog, study_sha, until):
    points, candidate = report(root, study_sha, until)
    if candidate is None or any((s,e) not in points for s in SEEDS for e in range(INTERVAL,until+1,INTERVAL)):
        raise ValueError("All three development runs must reach this budget and have a qualifying common window.")
    ep = candidate["episode"]
    selected = {str(s):points[s,ep] for s in SEEDS}
    policies = {}
    for s in SEEDS:
        p = selected[str(s)]
        boundary = root/p["checkpoint"]
        if file_sha(boundary/"committed.json") != p["marker_sha256"]:
            raise ValueError("Selected checkpoint marker changed.")
        state = read_boundary(boundary, NominalTrainer.settings(s,None)[1])
        if state["completed_episodes"] != ep or state["run_seed"] != s:
            raise ValueError("Selected checkpoint does not match its training run.")
        learner = SingleCriticLearner(catalog.config, 0)
        learner.networks.load_state_dict(state["learner"]["networks"], strict=True)
        del state
        policies[s] = FrozenEvaluationPolicy(learner)
        if policies[s].verify_frozen() != p["weights_sha256"]:
            raise ValueError("Selected weights differ from development validation.")
    folder = root/"admission"
    folder.mkdir(exist_ok=True)
    publish(folder/"selection.json", dict(study_sha256=study_sha, until=until, epoch=ep,
                                          primary_seed=SEEDS[0], policies=selected))
    group = "nominal_admission"
    _, reference, _ = frozen_cohort(catalog, group, ZeroResidualPolicy(), folder/"D2", study_sha)
    rows = {s:frozen_cohort(catalog, group, policies[s], folder/f"seed_{s}", study_sha)[1] for s in SEEDS}
    result = admission(reference, rows, catalog.config["admission"])
    publish(folder/"result.json", dict(selection_sha256=file_sha(folder/"selection.json"), **result))
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train","report","admit"))
    parser.add_argument("--execute", action="store_true", help="run the requested mode; otherwise preview")
    parser.add_argument("--until", type=int, default=200, help="total episodes per seed, multiple of 20 up to 500")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT/"nominal_retrained_v2")
    parser.add_argument("--plot", action="store_true", help="also render curves.png (requires matplotlib)")
    args = parser.parse_args(argv)
    if not INTERVAL <= args.until <= 500 or args.until % INTERVAL:
        parser.error("--until must be a multiple of 20 between 20 and 500")
    if len(set(args.seeds)) != len(args.seeds) or (args.mode != "train" and tuple(args.seeds) != SEEDS):
        parser.error("--seeds selects distinct training runs only")
    root = args.output.expanduser().resolve()
    if not root.is_relative_to(OUTPUT_ROOT.resolve()) or root == OUTPUT_ROOT.resolve():
        parser.error("use a study folder below project work/ch4")
    torch.set_num_threads(1)
    plan = study_plan()
    study_sha = digest(plan)
    if not args.execute:
        print(json.dumps(dict(mode=args.mode, until=args.until, seeds=args.seeds, output=str(root), plan=plan), indent=2))
        return
    if args.mode != "train" and not (root/"study.json").is_file():
        parser.error("study not found; train in this output directory first")
    if args.mode == "report" and not args.plot:
        if read_json(root/"study.json") != plan:
            parser.error("study identity differs")
        report(root, study_sha, args.until)
        return
    with writer_lock(root):
        publish(root/"study.json", plan)
        if args.mode == "report":
            report(root, study_sha, args.until, args.plot)
            return
        catalog = SceneCatalog()
        if args.mode == "admit":
            confirm(root, catalog, study_sha, args.until)
            return
        if (root/"admission/selection.json").exists():
            parser.error("this study has already frozen its independent admission selection")
        frozen_cohort(catalog, "validation", ZeroResidualPolicy(), root/"validation_d2", study_sha)
        for seed in args.seeds:
            train_seed(root, catalog, seed, args.until, study_sha)
            report(root, study_sha, args.until, args.plot)


if __name__ == "__main__":
    main()
