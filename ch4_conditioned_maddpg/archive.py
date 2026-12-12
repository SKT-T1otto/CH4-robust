"""Compare online prefixes with independent batch Step 4.5 outputs on archived D2 runs."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from ch4_identification import consistency_replay as offline, consistency_context
from ch4_identification.benchmark import Evaluation
from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter4_interval_robust.nominal_maddpg.config import read_json, file_sha
from .mechanism import DEFAULT as OUTPUT, verify_inputs
from .online import DEFAULT, DOMAIN, FACTORS, OnlineIdentifier
from .rank import velocity_probe


def replay(run, plan, seed, limits):
    # Full batch is only the reference. The online estimator never receives
    # arrays, validity or measurement data from later times.
    d = Evaluation.from_run(run, plan, seed, .005, 0)
    local = offline.prepare(d.history, d.measured, d.positions, d.filtered, d.free, DOMAIN, .005, FACTORS[.005])
    inbox, peers, _ = offline.transmissions(local, "clean", 0)
    result = offline.estimate(local, inbox, peers, .005)
    probes, comparisons = [], {}
    for route in ("profile_shared", "B"):
        oracle = consistency_context.context(local, result, route)
        observer = OnlineIdentifier(run["base_drag"], .005, route)
        observer.reset(d.measured[0])
        discrepancy = 0.
        count = live = supported = fitted = eligible = 0
        for t, r in enumerate(run["records"][:32]):
            target = oracle.at(t)
            target[~observer.active] = DEFAULT
            observed = observer.context
            discrepancy = max(discrepancy, float(np.abs(target-observed).max()))
            if discrepancy > 1e-7:
                raise AssertionError(f"Prefix disagreement: {route} {seed} {t} {discrepancy}")
            count += 4
            if t >= 8:
                live += int(observer.active.sum())
                supported += int(observed[:, 8].sum())
            command = np.asarray(r["command_mps2"])[:, :2]
            if t == observer.last_fit:
                fitted += 1
                # A velocity proxy only. No hindsight contact mask or actor gates.
                if route == "profile_shared" and r["phase"] == "search":
                    for h in range(3):
                        if r["assignments"][h] != "search" or not observer.active[h]:
                            continue
                        eligible += 1
                        probe = velocity_probe(observer, d.positions[t, h], command[h], h, limits[h])
                        if probe is not None:
                            probes.append(dict(t=t, hull=h, **probe))
            active = ~np.asarray(r["flags"]["finished"])
            observer.observe(t, d.positions[t], command, d.measured[t+1], d.free[t], active,
                             terminal=t+1 == run["steps"])
        comparisons[route] = dict(max_error=discrepancy, hull_frames=count, ticks=fitted, active_from_t8=live,
                                  supported=supported, search_slots=eligible)
    return comparisons, probes


def audit(folder):
    plan = verify_inputs()
    runfile = folder/"live.json"
    evidence = read_json(runfile)
    frozen = read_json(folder/"plan.json")
    if (evidence["plan"] != file_sha(folder/"plan.json") or
            any(file_sha(Path(__file__).parent/p) != sha for p, sha in frozen["code"].items())):
        raise ValueError("Live verification differs")
    inputs = OUTPUT_ROOT/"identification_d2_v5_consistency"
    rows = []
    for item in plan["assignments"]:
        i = item["index"]
        with gzip.open(inputs/f"scene_{i:03d}.json.gz", "rt", encoding="utf-8") as f:
            runs = json.load(f)["data"]["runs"]
        for arm in plan["arms"]:
            result, probe = replay(runs[arm], plan, item["seed"], evidence["horizontal_limits"])
            rows.append(dict(scene=i, arm=arm, comparisons=result, free_motion_probes=probe))
        if (i+1) % 6 == 0:
            print(f"Verified both routes: {i+1}/24 geometries", flush=True)
    totals = {}
    for group in [*plan["arms"], "all"]:
        select = [r for r in rows if group == "all" or r["arm"] == group]
        probes = [x for r in select for x in r["free_motion_probes"]]
        totals[group] = dict(
            episodes=len(select), proxy_count=len(probes),
            search_slots=sum(r["comparisons"]["profile_shared"]["search_slots"] for r in select),
            best_changed=sum(x["best_changed"] for x in probes),
            material_pair=sum(x["material_pair"] for x in probes),
            actionable=sum(x["actionable"] for x in probes),
            max_headroom=max((x["headroom"] for x in probes), default=None),
            max_rank_margin=max((x["rank_margin"] for x in probes), default=None),
            max_context_error=max(y["max_error"] for r in select for y in r["comparisons"].values()),
            hull_frames_per_route=sum(r["comparisons"]["profile_shared"]["hull_frames"] for r in select),
            active_from_t8=sum(r["comparisons"]["profile_shared"]["active_from_t8"] for r in select),
            supported=sum(r["comparisons"]["profile_shared"]["supported"] for r in select))
    publish(folder/"prefixes.json", dict(script=file_sha(Path(__file__)), source=file_sha(runfile),
                                        archived_runs=len(rows), live_steps=0, noise=.005, replicate=0,
                                        summaries=totals, records=rows))
    print(totals["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=OUTPUT)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    folder = args.input.resolve()
    if folder.parent != OUTPUT_ROOT.resolve():
        p.error("Expected work/ch4/*")
    if args.execute:
        torch.set_num_threads(1)
        audit(folder)
