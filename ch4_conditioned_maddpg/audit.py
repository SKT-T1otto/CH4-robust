"""Independent file checks and long-prefix checks on stored motion only, no rollouts."""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ch4_identification import consistency_context, consistency_replay as batch
from ch4_identification.benchmark import Evaluation
from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json
from .mechanism import DEFAULT, verify_inputs
from .online import OnlineIdentifier, DEFAULT as NEUTRAL, DOMAIN, FACTORS


def long_prefixes(plan):
    # One full-length log and one with finished searchers after handoff.
    rows = []
    times = []
    for i in (1, 14):
        path = OUTPUT_ROOT/"identification_d2_v5_consistency"/f"scene_{i:03d}.json.gz"
        with gzip.open(path, "rt", encoding="utf8") as src:
            run = json.load(src)["data"]["runs"]["interior"]
        d = Evaluation.from_run(run, plan, plan["assignments"][i]["seed"], .005, 0)
        local = batch.prepare(d.history, d.measured, d.positions, d.filtered, d.free, DOMAIN, .005, FACTORS[.005])
        inbox, peers, _ = batch.transmissions(local, "clean", i)
        result = batch.estimate(local, inbox, peers, .005)
        for route in ("profile_shared", "B"):
            ref = consistency_context.context(local, result, route)
            est = OnlineIdentifier(run["base_drag"], .005, route)
            est.reset(d.measured[0])
            disabled = 0
            error = 0.
            for t, record in enumerate(run["records"]):
                current = est.context
                mask = est.active
                disabled += int((~mask).sum())
                if not (current[~mask] == NEUTRAL).all():
                    raise AssertionError("Finished hull retained a stale estimate")
                drift = np.abs(current[mask]-ref.at(t)[mask]).max(initial=0.)
                error = max(error, float(drift))
                if drift > 1e-7:
                    raise AssertionError(f"Prefix mismatch {i}, {route}, {t}: {drift}")
                cmd = np.asarray(record["command_mps2"])[:, :2]
                alive = ~np.asarray(record["flags"]["finished"])
                start = perf_counter()
                est.observe(t, d.positions[t], cmd, d.measured[t+1], d.free[t], alive, terminal=t+1 == run["steps"])
                if est.last_fit == t+1:
                    times.append(1000*(perf_counter()-start))
            if not (est.context == NEUTRAL).all():
                raise AssertionError("Stale context at a true terminal")
            rows.append(dict(scene=i, steps=est.t, route=route, disabled_frames=disabled, error=error))
    return dict(cases=rows, fit_calls=len(times), fit_ms_median_p95_max=np.quantile(times, [.5, .95, 1.]).tolist())


def check_table(record, matrix, margin):
    # Recompute signs, minimax regret and ties directly from the saved numbers.
    u = np.asarray(matrix)
    gap = 0.
    for i, j in combinations(range(3), 2):
        a, b = u[0, i]-u[0, j], u[1, i]-u[1, j]
        if (a > 0 > b) or (b > 0 > a):
            gap = max(gap, min(abs(a), abs(b)))
    g = [max(max(row)-row[i] for row in u) for i in range(3)]
    mu = [sum(u[:, i])/2 for i in range(3)]
    extra = min(v for v, m in zip(g, mu) if max(mu)-m <= 1e-12)-min(g)
    np.testing.assert_allclose(g, record["worst_regrets"], atol=1e-14)
    np.testing.assert_allclose([gap, extra], [record["rank_margin"], record["headroom"]], atol=1e-14)
    best = [int(np.argmax(row)) for row in u]
    if (best != record["best"] or (best[0] != best[1] and gap > 1e-9) != record["best_changed"]
            or (gap > margin) != record["material_pair"] or (gap > margin and extra > margin) != record["actionable"]):
        raise AssertionError("Decision event mismatch")
    return bool(all(u[k, best[k]]-u[k, best[1-k]] > margin for k in range(2)))


def audit(folder):
    plan = verify_inputs()
    config = read_json(folder/"plan.json")
    live = read_json(folder/"live.json")
    stored = read_json(folder/"prefixes.json")
    if (live["plan"] != file_sha(folder/"plan.json") or stored["source"] != file_sha(folder/"live.json")
            or stored["script"] != file_sha(Path(__file__).with_name("archive.py"))
            or any(file_sha(Path(__file__).with_name(n)) != sha for n, sha in config["code"].items())):
        raise ValueError("Mismatched receipts")
    if [x["digest"] for x in live["frames"]] != live["native"]:
        raise ValueError("Native control differs")
    for t, frame in enumerate(live["frames"]):
        if t and frame["context"] != live["frames"][t-1]["next_context"]:
            raise AssertionError("Misaligned current and next values")
        if t < 8 and not (np.array(frame["context"]) == NEUTRAL).all():
            raise AssertionError("Premature estimates")
    for mode, entry in live["learning"].items():
        if (len(entry["updates"]) != 4 or entry["counts"]["critic_steps"] != [4]*4
                or entry["counts"]["target_updates"] != 4 or entry["identity"]["critic_dim"]
                != {"none": 124, "point": 136, "full": 160}[mode]):
            raise AssertionError("Update or dimension mismatch")
    probe = live["task_probe"]
    if probe["windows"]:
        totals = []
        for k, b in enumerate(probe["branches"]):
            path = b["path"]
            if len(path) < 12 and not path[-1]["done"]:
                raise AssertionError("Incomplete branch")
            val = 0.
            for row in reversed(path):
                val = row["reward"]+.95*val
            totals.append(val)
            first = probe["branches"][k % 3]["path"][0]
            np.testing.assert_array_equal(first["command"], path[0]["command"])
            h = probe["receiver"]
            np.testing.assert_allclose(path[0]["actions"][h][:2], np.asarray(probe["heading"])*b["level"], atol=1e-7)
            for i in range(4):
                if i != h:
                    np.testing.assert_array_equal(path[0]["actions"][i], live["frames"][probe["step"]]["actual_residual"][i])
        matrix = np.reshape(totals, (2, 3))
        np.testing.assert_allclose(matrix, probe["utility"], rtol=0., atol=1e-12)
        check_table(probe["result"], matrix, .025)
    items = [x for row in stored["records"] for x in row["free_motion_probes"]]
    meaningful = sum(check_table(x, x["utility_mps"], .005) for x in items)
    stats = stored["summaries"]["all"]
    if len(items) != stats["proxy_count"] or any(
            sum(x[k] for x in items) != stats[k] for k in ("actionable", "best_changed", "material_pair")):
        raise AssertionError("Proxy counts differ")
    checks = dict(archived=long_prefixes(plan), verified_velocity_tables=len(items),
                  verified_task_tables=probe["windows"], best_pair_both_exceed_sigma=meaningful,
                  any_positive_headroom=sum(x["headroom"] > 1e-10 for x in items),
                  simulation_steps=live["prefix_steps"]*2+sum(x["steps"] for x in probe.get("branches", [])),
                  script=file_sha(Path(__file__)), source=file_sha(folder/"prefixes.json"))
    print(checks)
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    folder = args.input.resolve()
    if folder.parent != OUTPUT_ROOT.resolve():
        p.error("Use work/ch4/*")
    if args.execute:
        torch.set_num_threads(1)
        if (folder/"audit.json").exists():
            raise FileExistsError("Choose a fresh run for independent timing results")
        publish(folder/"audit.json", audit(folder))
