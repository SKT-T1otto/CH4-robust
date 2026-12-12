"""Read-only audit of a Step 3.1 result directory. Uses only the standard library."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(value):
    if isinstance(value, Path):
        raw = value.read_bytes()
    else:
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                         separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def require(value, label):
    if not value:
        raise ValueError(f"Pilot audit failed: {label}")


def near(a, b):
    return math.isclose(a, b, rel_tol=1.e-10, abs_tol=1.e-12)


def audit(folder, portable=False):
    """Recompute clocks, delivery labels, paired risks and action distances from raw rows."""
    study, summary = read(folder/"study.json"), read(folder/"summary.json")
    modes = ("none", "point", "full")
    conditions = ("nominal", "vehicle_only", "current_only", "combined")
    n = len(study["design"])
    key = sha(study)
    require(summary["study"] == key and n and n % 4 == 0 and
            len(set(p["source"]["scenario_id"] for p in study["design"])) == n, "study identity")
    with (folder/"cases.csv").open(encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))
    rows = {(int(r["seed"]), r["mode"], int(r["index"]), r["condition"]): r for r in cases}
    require(len(cases) == len(rows) == n*12*len(study["seeds"]), "complete panel")
    with (folder/"metrics.csv").open(encoding="utf-8", newline="") as f:
        table = {(int(r["seed"]), r["mode"], r["condition"]): r for r in csv.DictReader(f)}
    total_steps = 0
    audit_seeds = {}
    for seed in study["seeds"]:
        s = summary["by_seed"][str(seed)]
        labels, resets, probes, initial, schedules = {}, {}, {}, set(), {}
        for mode in modes:
            root = folder/f"seed_{seed}"/mode
            point = root/"trained"
            marker = read(point/"sealed.json")
            identity = dict(study=key, seed=seed, mode=mode)
            require(marker["identity"] == identity, "training point identity")
            for name in ("training.json", "probe.json", "networks.pt"):
                if name == "networks.pt" and portable and not (point/name).exists():
                    continue
                require(marker["files"][name] == sha(point/name), name)
            t, p = read(point/"training.json"), read(point/"probe.json")
            probes[mode] = p
            initial.add((t["initial_actor_sha256"], p["warmup_sha256"]))
            require(t["warmup_sha256"] == p["warmup_sha256"] and t["critic_input"] == study["modes"][mode],
                    "probe or Critic identity")
            updates = 2*sum(i >= 256 and i % 4 == 0 for i in range(1, study["steps"]+1))
            counts = t["counts"]
            require(t["steps"] == study["steps"] == sum(e["steps"] for e in t["episodes"])
                    and updates == study["rounds"] == counts["rounds"] == counts["target_updates"]
                    and counts["critic_steps"] == [updates]*4 and t["sampled_rows"] == 128*updates
                    and sum(e["diagnostics"]["rounds"] for e in t["episodes"]) == updates, "training clocks")
            for e in t["episodes"]:
                item = [e[k] for k in ("scenario", "parameters", "sensor_seed")]
                require(schedules.setdefault(e["episode"], item) == item, "training inputs")
                require(e["completed"] == (e["outcome"] is not None) and
                        (e["completed"] or e["team_steps"] == study["steps"]), "budget cutoff")
            for i, a in enumerate(study["design"]):
                receipt = read(root/f"scene_{i:03d}.json")
                pair = receipt["pair"]
                require(sha(pair) == receipt["sha256"] and receipt["key"] == sha(identity)
                        and all(pair[k] == a[k] for k in ("source", "parameters"))
                        and pair["weights_sha256"] == t["weights_sha256"] and pair["mode"] == mode
                        and pair["seed"] == seed and pair["team_steps"] == study["steps"], "paired record")
                for c in conditions:
                    r = pair["runs"][c]
                    require(resets.setdefault(i, r["start_sha256"]) == r["start_sha256"], "reset")
                    d = r["delivery_step"]
                    total_steps += r["steps"]
                    require(d is None or 1 <= d <= r["steps"], "delivery timing")
                    require(1 <= r["steps"] <= 400 and (r["reason"] != "timeout" or r["steps"] == 400)
                            and (r["reason"] != "success" or d is not None), "native terminal")
                    stage = "pre_" if d is None else "post_"
                    outcome = {"success": "success", "timeout": stage+"timeout",
                               "obstacle_collision": stage+"collision"}[r["reason"]]
                    case = rows[seed, mode, i, c]
                    require(case["outcome"] == r["outcome"] == outcome
                            and case["scene"] == a["source"]["scenario_id"]
                            and float(case["team_return"]) == r["team_return"], "raw export")
                    labels[mode, i, c] = outcome
            for c in conditions:
                cell = s["methods"][mode][c]
                csv_row = table[seed, mode, c]
                freq = Counter(labels[mode, i, c] for i in range(n))
                new = Counter(labels[mode, i, c] for i in range(n) if labels[mode, i, "nominal"] == "success")
                for name, count in cell["totals"].items():
                    require(freq[name] == count == int(csv_row[name]), "termination counts")
                    if name != "success":
                        require(new[name] == cell["new_failures"][name] == int(csv_row["new_"+name]),
                                "new failures")
                returns = [float(rows[seed, mode, i, c]["team_return"]) for i in range(n)]
                worst = sorted(range(n), key=returns.__getitem__)[:n//4]
                require(cell["low25_indices"] == worst, "tail membership")
                for attr, value in (("success_rate", freq["success"]/n), ("mean_return", fmean(returns)),
                                    ("low25_return", fmean(returns[i] for i in worst))):
                    require(near(value, cell[attr]) and near(value, float(csv_row[attr])), attr)
        require(len(initial) == 1, "pre-update trajectory identity")
        for a, b in itertools.combinations(modes, 2):
            comp = s["comparisons"][f"{b}-vs-{a}"]
            gates = probes[a]["gates"]
            require(gates == probes[b]["gates"] and len(gates) == 256, "warmup gate mask")
            for name, stat in (("residual", "residual_mae"), ("command_mps2", "command_mae_mps2")):
                errors = [abs(x-y) for t, g in enumerate(gates) for h in range(4) if g[h]
                          for x, y in zip(probes[a][name][t][h], probes[b][name][t][h])]
                recorded = comp["actions"]["all"][stat]
                require(near(fmean(errors), recorded) if errors else recorded is None, stat)
            for c in conditions:
                changes = comp["by_condition"][c]
                diffs = [int(labels[b, i, c] == "success")-int(labels[a, i, c] == "success") for i in range(n)]
                require(changes["gained_success"] == diffs.count(1)
                        and changes["lost_success"] == diffs.count(-1), "paired success changes")
        audit_seeds[str(seed)] = dict(distinct_training_scenes=len(set(x[0] for x in schedules.values())),
                                      initial_actor_sha256=next(iter(initial))[0],
                                      warmup_sha256=next(iter(initial))[1], verified_scenes=n)
    return dict(study=key, portable=portable, training_steps=study["steps"]*3*len(study["seeds"]),
                evaluation_steps=total_steps, missions=len(rows), seeds=audit_seeds, verified=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--portable", action="store_true", help="allow missing network files in a results-only copy")
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.portable), indent=2))
