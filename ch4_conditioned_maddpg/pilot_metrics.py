"""Paired development statistics only. No evaluation metric enters an optimizer."""
import csv
import io
from itertools import combinations
from statistics import fmean

import numpy as np

from ch4_nominal_baseline_v2.paired_outcomes import CONDITIONS, LABELS, OUTCOMES, compare

MODES = ("none", "point", "full")


def quarter(values):
    """Exact bottom quartile of a registered panel. Break ties by scene order."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or len(x) % 4 or not np.isfinite(x).all():
        raise ValueError("Expected a complete finite panel divisible by four")
    indices = np.argsort(x, kind="stable")[:len(x)//4]
    return dict(mean_return=float(x.mean()), low25_return=float(x[indices].mean()),
                low25_indices=indices.tolist(), low25_n=len(indices))


def metric_table(pairs):
    result = compare(pairs)
    for condition, row in result.items():
        row.update(quarter([p["runs"][condition]["team_return"] for p in pairs]))
        row["success_rate"] = row["totals"]["success"]/len(pairs)
    return result


def compare_actions(a, b):
    """Use only open gates, at identical pre-update states, without OU noise."""
    if a["warmup_sha256"] != b["warmup_sha256"] or a["gates"] != b["gates"]:
        raise ValueError("Different warmup trajectories or gates")
    gates = np.asarray(a["gates"], dtype=bool)
    if gates.ndim != 2 or gates.shape[1] != 4:
        raise ValueError("Expected four gates per decision")
    delta = {}
    for key in ("residual", "command_mps2"):
        x, y = (np.asarray(p[key], dtype=float) for p in (a, b))
        if (x.shape != gates.shape+(3,) or x.shape != y.shape or not np.isfinite([x, y]).all()
                or np.any(x[~gates] != y[~gates])):
            raise ValueError("Invalid same-state action panel")
        delta[key] = np.abs(x-y)
    def stats(mask):
        if not mask.any():
            return dict(open_boat_steps=0, residual_mae=None, residual_max=None,
                        command_mae_mps2=None, command_max_mps2=None)
        residual, physical = delta["residual"][mask], delta["command_mps2"][mask]
        return dict(open_boat_steps=int(mask.sum()), residual_mae=float(residual.mean()),
                    residual_max=float(residual.max()), command_mae_mps2=float(physical.mean()),
                    command_max_mps2=float(physical.max()))
    return {"all": stats(gates), "search": stats(gates & (np.arange(4) < 3)),
            "executor": stats(gates & (np.arange(4) == 3))}


def paired_change(left, right, condition):
    base = [p["runs"][condition] for p in left]
    other = [p["runs"][condition] for p in right]
    a, b = [np.asarray([run["team_return"] for run in r], float) for r in (base, other)]
    qa, qb = quarter(a), quarter(b)
    wins = losses = changed = 0
    for x, y in zip(base, other):
        wins += x["outcome"] != "success" and y["outcome"] == "success"
        losses += x["outcome"] == "success" and y["outcome"] != "success"
        changed += x["outcome"] != y["outcome"]
    return dict(gained_success=wins, lost_success=losses, changed_outcomes=changed,
                success_rate_delta=(wins-losses)/len(a), mean_return_delta=float((b-a).mean()),
                low25_delta=qb["low25_return"]-qa["low25_return"],
                delta_on_reference_low25=float((b-a)[qa["low25_indices"]].mean()),
                return_wins=int((b>a).sum()), return_losses=int((b<a).sum()))


def summarize_seed(data):
    """Every comparison is paired by seed, physical case, branch and reset."""
    anchor = data["none"]
    starts = [[r["start_sha256"] for r in p["runs"].values()] for p in anchor["pairs"]]
    seen = [p["source"]["scenario_id"] for p in anchor["pairs"]]
    if len(set(seen)) != len(seen) or any(len(set(hashes)) != 1 for hashes in starts):
        raise ValueError("Duplicate scenes or mismatched resets")
    training, results, comparisons = {}, {}, {}
    longest = max((arm["training"]["episodes"] for arm in data.values()), key=len)
    for mode in MODES:
        arm, ref = data[mode], anchor["training"]
        t = arm["training"]
        if (any(t[k] != ref[k] for k in ("initial_actor_sha256", "warmup_sha256", "steps", "sampled_rows"))
                or t["counts"]["rounds"] != ref["counts"]["rounds"]
                or t["warmup_sha256"] != arm["probe"]["warmup_sha256"]):
            raise ValueError("Initialization, warmup or training budget mismatch")
        for i, ep in enumerate(t["episodes"]):
            if any(ep[k] != longest[i][k] for k in ("episode", "scenario", "parameters", "sensor_seed")):
                raise ValueError("Training scene, disturbance or sensor stream mismatch")
        pairs = arm["pairs"]
        if len(pairs) != len(seen):
            raise ValueError("Incomplete matched panel")
        for i, (p, q) in enumerate(zip(pairs, anchor["pairs"])):
            if (any(p[k] != q[k] for k in ("seed", "source", "parameters"))
                    or set(p["runs"]) != set(CONDITIONS)
                    or any(p["runs"][k]["start_sha256"] != starts[i][0] for k in CONDITIONS)):
                raise ValueError("Mismatched scene, perturbation or reset across methods")
        training[mode] = {k: v for k, v in t.items() if k != "episodes"}
        training[mode].update(scenes_started=len(t["episodes"]),
                              completed=sum(e["completed"] for e in t["episodes"]))
        results[mode] = metric_table(pairs)
    for left, right in combinations(MODES, 2):
        a, b = data[left], data[right]
        comparisons[f"{right}-vs-{left}"] = dict(
            actions=compare_actions(a["probe"], b["probe"]),
            by_condition={c: paired_change(a["pairs"], b["pairs"], c) for c in CONDITIONS})
    return dict(training=training, methods=results, comparisons=comparisons,
                same_training_scene_count=len({len(d["training"]["episodes"]) for d in data.values()}) == 1)


def render_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def exports(study, runs):
    summaries, cases, metrics, episodes = {}, [], [], []
    lines = ["# 工作二 Step 3.1　参数条件化 MADDPG 小预算对照", "",
             f"每组每种子 {study['steps']} 个团队步，{study['rounds']} 轮更新。每工况 {len(study['design'])} 个配对开发场景。",
             "任务回报为未折扣团队回报。按种子、方法和工况分别排序，取最低四分之一的均值。"
             "首次实际送达当步归为交接后。训练预算截断不计为任务失败。", ""]
    for seed, data in runs.items():
        result = summaries[str(seed)] = summarize_seed(data)
        lines += [f"## 种子 {seed}", "", "各组使用相同的训练场景序列。每组开始的回合数为 " +
                  "、".join(f"{k} {v['scenes_started']}" for k, v in result["training"].items()) + "。", "",
                  "| 组别 | 工况 | 成功/场 | 交接前碰撞 | 交接后碰撞 | 交接前超时 | 交接后超时 | 平均回报 | 最低 25% |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for mode in MODES:
            for e in data[mode]["training"]["episodes"]:
                episodes.append(dict(seed=seed, mode=mode, **{k: v for k, v in e.items()
                                     if k not in ("diagnostics", "sensor_seed")}))
            for condition, row in result["methods"][mode].items():
                counts = row["totals"]
                lines.append(f"| {mode} | {LABELS[condition]} | {counts['success']}/{row['pairs']} | " +
                             " | ".join(str(counts[k]) for k in OUTCOMES[1:]) +
                             f" | {row['mean_return']:.5f} | {row['low25_return']:.5f} |")
                metrics.append(dict(seed=seed, mode=mode, condition=condition, n=row["pairs"], **counts,
                                    **{k: row[k] for k in ("success_rate", "mean_return", "low25_return", "low25_n")},
                                    **{"new_"+k: v for k, v in row["new_failures"].items()},
                                    recovered=row["recovered"]))
                for i, pair in enumerate(data[mode]["pairs"]):
                    r = pair["runs"][condition]
                    cases.append(dict(seed=seed, mode=mode, condition=condition, index=i,
                                      scene=pair["source"]["scenario_id"], **r,
                                      nominal_outcome=pair["runs"]["nominal"]["outcome"],
                                      in_low25=i in row["low25_indices"]))
        lines += ["", "下表在共同预热状态上比较训练完成后的无噪声策略。只统计动作门开放的分量。"
                  "物理指令取限幅后、推力滞后前的值。回报差为前组减后组。", "",
                  "| 对比 | 残差平均绝对差 | 指令平均绝对差 (m/s²) | 联合转成功 | 联合转失败 | 联合均值差 | 联合低尾差 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, d in result["comparisons"].items():
            s, c = d["actions"]["all"], d["by_condition"]["combined"]
            lines.append(f"| {name} | {s['residual_mae']} | {s['command_mae_mps2']} | {c['gained_success']} | "
                         f"{c['lost_success']} | {c['mean_return_delta']:.5f} | {c['low25_delta']:.5f} |")
        lines.append("")
    # Average seed-level statistics, never pool different policies into a single tail.
    macro = {m: {c: {k: fmean(s["methods"][m][c][k] for s in summaries.values())
                     for k in ("success_rate", "mean_return", "low25_return")} for c in CONDITIONS} for m in MODES}
    lines += ["开发结果只用于判断下一步研究方向。每工况仅 4 场时，最低四分之一就是最差的 1 场。"
              "单种子和小样本均无法证明稳定性或收敛。", ""]
    return dict(by_seed=summaries, macro=macro), {
        "REPORT.md": "\n".join(lines), "metrics.csv": render_csv(metrics), "cases.csv": render_csv(cases),
        "training.csv": render_csv(episodes)}
