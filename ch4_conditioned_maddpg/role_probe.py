"""Explicit post-hoc role controls for an early executor collision, no training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random

import numpy as np
import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.finder_tracking import tracking_feedback
from ch4_nominal_baseline_v2.intervention_trace import observe_branch
from ch4_nominal_baseline_v2.paired_disturbance import GROUP, PROTOCOL
from ch4_nominal_baseline_v2.paired_outcomes import CONDITIONS
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter3_bser.learning.evaluate import preserved_rng
from chapter3_bser.learning.reference import ZeroResidualPolicy
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json, task_config
from chapter4_interval_robust.nominal_maddpg.train_config import SceneCatalog
from experiments.ch4_work1_recoverability import records
from experiments.ch4_work1_recoverability.plant_adapter import WaterParameters
from experiments.ch4_work1_recoverability.run import check_contract
from .ablation import read_arm, register, resume_evaluation
from .check_pilot import audit, require


HORIZON = 32
ROLES = {"both": (0, 1, 2, 3), "search": (0, 1, 2), "executor": (3,)}
BRANCHES = {"D2": ("zero",), "none": tuple(ROLES), "point": ("both",), "full": tuple(ROLES)}


class MixedPolicy:
    """Choose the frozen actor or the D2 zero residual for each hull before native gates."""
    def __init__(self, frozen, role):
        self.frozen, self.active = frozen, ROLES[role]

    def step(self, observations, explore=False):
        if explore:
            raise ValueError("No exploration in a frozen comparison")
        actions = self.frozen.step(observations, explore=False)
        return [a if h in self.active else torch.zeros_like(a) for h, a in enumerate(actions)]


@preserved_rng()
@torch.no_grad()
def trace(catalog, index, params, policy, protocol):
    rows = []
    scene = catalog.scene(GROUP, index)
    with (records.Branch(task_config(catalog.config), scene, index, protocol["task"]["approach_rule"]) as world,
          tracking_feedback(world.rt), observe_branch(world, 3, None, rows, {})):
        core, rt = world.core, world.rt
        check_contract(rt, protocol)
        world.plant.set_parameters(WaterParameters(**params))
        initial = records.stamp([world.fingerprint, world.seed, core._agent_pos, core._agent_vel,
                                 core.target_state.position, core.target_state.velocity, np.asarray(rt.observations)])
        while not rt.terminal and rt.step < HORIZON:
            world.events = []
            with preserved_rng():
                random.setstate(world.rng[0])
                np.random.set_state(world.rng[1])
                torch.set_rng_state(world.rng[2])
                rt.advance(policy, explore=False)
            world.rng = records.step_stream(world.seed, rt.step)
        require(rt.step == len(rows), "decision clock")
        outcome = rt.env.get_episode_result()
        return dict(start_sha256=initial, steps=rt.step, terminal=bool(rt.terminal),
                    reason=outcome["termination_reason"] if rt.terminal else None,
                    found_step=int(core.found_step) if core.task_found else None,
                    delivery_step=core.executor_received_target_step,
                    collision_boats=outcome["first_collision_agent_ids"] if rt.terminal else [],
                    team_return=float(rt.env.reward_accounting.team_undiscounted_return), rows=rows)


def validate_reproduction(trace, original):
    require(trace["start_sha256"] == original["start_sha256"], "unmatched initial state")
    require(trace["terminal"] and trace["steps"] <= HORIZON, "expected an early terminal control")
    for name in ("steps", "reason", "found_step", "delivery_step", "collision_boats", "team_return"):
        require(trace[name] == original[name], f"frozen control mismatch: {name}")


def run_mode(args):
    source, dest, plan, mode = args
    torch.set_num_threads(1)
    catalog, protocol = SceneCatalog(), read_json(PROTOCOL)
    seed, index, condition = plan["seed"], plan["index"], plan["condition"]
    frozen = None
    if mode != "D2":
        folder = source/f"seed_{seed}"/mode
        identity = dict(study=plan["study"], seed=seed, mode=mode)
        training, _ = read_arm(folder, identity)
        # Only inference weights from this named, sealed pilot. No optimizer or training Replay.
        frozen = resume_evaluation(folder, catalog, identity, training)
    results = {}
    for role in BRANCHES[mode]:
        policy = ZeroResidualPolicy() if frozen is None else MixedPolicy(frozen, role)
        data = trace(catalog, index, plan["parameters"], policy, protocol)
        require(data["start_sha256"] == plan["start_sha256"], "initial state changed")
        if frozen is not None:
            require(frozen.verify_frozen() == training["weights_sha256"], "network changed")
            if role == "both":
                orig = read_json(folder/f"scene_{index:03d}.json")["pair"]
                require(orig["weights_sha256"] == training["weights_sha256"], "different policy")
                validate_reproduction(data, orig["runs"][condition])
        name = f"{mode}_{role}"
        publish(dest/(name+".json"), dict(plan=digest(plan), trace=data, trace_sha256=digest(data)))
        results[name] = data
        print(f"{name}: step {data['steps']}, {data['reason'] or 'prefix'}, hulls {data['collision_boats']}",
              flush=True)
    return results


def summarize(traces):
    """First differences refer to matched physical steps, not to eventual task success."""
    reference = traces["D2_zero"]["rows"]
    summary = {}
    for name, data in traces.items():
        rows = data["rows"]
        require(len(rows) == min(data["steps"], HORIZON) and
                (data["terminal"] or len(rows) == HORIZON), "invalid control horizon")
        first = {}
        for i, (row, baseline) in enumerate(zip(rows, reference), start=1):
            require(row["step"] == baseline["step"] == i, "unaligned physical steps")
            changes = dict(search_residual=any(any(a) for a in row["applied"][:3]),
                           executor_residual=any(row["applied"][3]),
                           waypoint=row["physics_waypoint_m"] != baseline["physics_waypoint_m"],
                           standby_endpoint=row["final_waypoint_m"] != baseline["final_waypoint_m"],
                           command=row["command_mps2"] != baseline["command_mps2"],
                           position=np.linalg.norm(np.subtract(row["end_m"], baseline["end_m"])) > 1e-6)
            for k, changed in changes.items():
                if changed:
                    first.setdefault(k, i)
        summary[name] = dict(steps=len(rows), terminal=data["terminal"], reason=data["reason"],
                             collision_boats=data["collision_boats"], delivery_step=data["delivery_step"],
                             executor_open=sum(row["gates"][3] for row in rows),
                             executor_nonzero=sum(any(row["applied"][3]) for row in rows),
                             first_vs_d2=first, paired_through=min(len(rows), len(reference)),
                             min_endpoint_clearance_m=min((r["nearest_obstacle_end_m"] for r in rows
                                                          if r["nearest_obstacle_end_m"] is not None), default=None))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source, dest = args.source.resolve(), args.output.resolve()
    if dest.parent != OUTPUT_ROOT.resolve() or dest.exists() or source.is_relative_to(dest) or dest.is_relative_to(source):
        parser.error("Choose a new separate output directly under work/ch4")
    study = read_json(source/"study.json")
    audit(source)
    if (args.seed not in study["seeds"] or not 0 <= args.index < len(study["design"])
            or study != register(SceneCatalog(), study["seeds"], study["steps"], len(study["design"]))):
        parser.error("Use the same registered pilot, code and host")
    starts = set()
    for mode in ("none", "point", "full"):
        path = source/f"seed_{args.seed}"/mode/f"scene_{args.index:03d}.json"
        original = read_json(path)["pair"]["runs"][args.condition]
        if (original["outcome"] != "pre_collision" or original["steps"] > HORIZON
                or 3 not in original["collision_boats"]):
            parser.error("Expected a shared early pre-delivery executor collision")
        starts.add(original["start_sha256"])
    require(len(starts) == 1, "different resets")
    plan = dict(schema="ch4.work2.role_probe.v1", study=digest(study), seed=args.seed,
                index=args.index, condition=args.condition, start_sha256=starts.pop(),
                parameters=study["design"][args.index]["parameters"][args.condition],
                horizon=HORIZON, branches=BRANCHES, updates=0, post_hoc=True,
                code=file_sha(Path(__file__)), observer=file_sha(ROOT/"ch4_nominal_baseline_v2/intervention_trace.py"),
                distances=file_sha(ROOT/"ch4_nominal_baseline_v2/replay_metrics.py"))
    print(f"Post-hoc role probe: 8 prefixes, at most {HORIZON} decisions each, zero updates", flush=True)
    if not args.execute:
        return
    dest.mkdir(parents=True, exist_ok=False)
    publish(dest/"plan.json", plan)
    jobs = [(source, dest, plan, mode) for mode in BRANCHES]
    if args.workers == 1:
        groups = list(map(run_mode, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            groups = list(pool.map(run_mode, jobs))
    traces = {key: t for group in groups for key, t in group.items()}
    publish(dest/"summary.json", dict(plan=digest(plan), branches=summarize(traces)))


if __name__ == "__main__":
    main()
