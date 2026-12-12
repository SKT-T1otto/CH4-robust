"""Read-only paired analysis from an audited Step 3.1 study, including portable archives."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean

from .check_pilot import audit, read, require


def endpoints(runs):
    n = len(runs)
    require(n > 0 and n % 4 == 0, "use complete quartiles")
    returns = sorted(r["team_return"] for r in runs)
    counts = {k: sum(r["outcome"] == k for r in runs) for k in
              ("success", "pre_collision", "post_collision", "pre_timeout", "post_timeout")}
    require(sum(counts.values()) == n, "unrecognized outcome")
    return dict(n=n, **counts, success_rate=counts["success"]/n, mean_cost=fmean(r["cost"] for r in runs),
                mean_return=fmean(returns), low25_return=fmean(returns[:n//4]))


def contrast(left, right):
    """Directional differences. A complete physical scene is the unit removed."""
    require(set(left) == set(right) and len(left) > 1, "unpaired observations")
    gains, losses, conflicts, d = [], [], [], {}
    for i, x in left.items():
        y = right[i]
        require(x["start_sha256"] == y["start_sha256"], "unequal reset state")
        reward = y["team_return"] - x["team_return"]
        cost = y["cost"] - x["cost"]
        success = int(y["outcome"] == "success") - int(x["outcome"] == "success")
        if success > 0:
            gains.append(i)
        if success < 0:
            losses.append(i)
        if reward > 0 and cost > 0:
            conflicts.append(i)
        d[i] = dict(success_rate=success, mean_return=reward, mean_cost=cost)
    metrics = {}
    for k in ("success_rate", "mean_return", "mean_cost"):
        deltas = [r[k] for r in d.values()]
        leave_out = {i: fmean(r[k] for j, r in d.items() if j != i) for i in d}
        metrics[k] = dict(delta=fmean(deltas), without_scene=leave_out,
                          low=min(leave_out.values()), high=max(leave_out.values()))
    return dict(gained=gains, lost=losses, higher_return_but_higher_cost=conflicts, **metrics)


def analyze(folder, portable):
    receipt = audit(folder, portable)
    plan = read(folder/"study.json")
    modes, n = ("none", "point", "full"), len(plan["design"])
    partitions = {"all": range(n)}
    if n > 4:
        partitions.update(first_four=range(4), additional=range(4, n))
    seeds = {}
    for s in plan["seeds"]:
        data = {}
        for mode in modes:
            directory = folder/f"seed_{s}"/mode
            data[mode] = {i: read(directory/f"scene_{i:03d}.json")["pair"]["runs"] for i in range(n)}
        tables = {}
        for split, indices in partitions.items():
            conditions = {}
            for c in plan["conditions"]:
                groups = {m: {i: data[m][i][c] for i in indices} for m in modes}
                for rows in groups.values():
                    for r in rows.values():
                        require(r["cost"] == (r["steps"] if r["outcome"] == "success" else 500),
                                "unexpected v5 completion cost")
                conditions[c] = dict(
                    methods={m: endpoints(list(rows.values())) for m, rows in groups.items()},
                    changes={f"{b}-vs-{a}": contrast(groups[a], groups[b]) for a, b in combinations(modes, 2)},
                    common_pre_collision=[i for i in indices if all(
                        groups[m][i]["outcome"] == "pre_collision" for m in modes)])
            tables[split] = conditions
        seeds[str(s)] = tables
    return dict(study=receipt["study"], by_seed=seeds)


def report(summary):
    lines = ["# Step 3.1 配对敏感性分析", "",
             "表中比较 full 相对 none 的同场变化。成功率差按百分点计，括号为逐个移除一个场景后的最小和最大差值。"
             "它衡量结果对单个场景的依赖程度，不能作为置信区间。", "",
             "完成代价为成功步数，失败按 500 计，差值越低越好。场景编号从 000 开始。"
             "新增场景指超出 Windows 首批四场的开发场景，仍属于开发集。", ""]
    def indices(values):
        return "、".join(f"{x:03d}" for x in values) or "无"
    for s, tables in summary["by_seed"].items():
        for label, panel in tables.items():
            title = {"all": "全部", "first_four": "首批四场", "additional": "新增场景"}[label]
            lines += [f"## 种子 {s} · {title}", "",
                      "| 工况 | 场数 | 成功率差（逐一移除） | 成本差 | 低尾回报差 | 失败转成功 | 成功转失败 | 回报与成本同时增加 |",
                      "|---|---:|---:|---:|---:|---|---|---|"]
            for c, row in panel.items():
                d = row["changes"]["full-vs-none"]
                rate = d["success_rate"]
                m = row["methods"]
                tail = m["full"]["low25_return"] - m["none"]["low25_return"]
                lines.append(f"| {c} | {m['none']['n']} | {100*rate['delta']:+.1f} "
                             f"({100*rate['low']:+.1f}, {100*rate['high']:+.1f}) | "
                             f"{d['mean_cost']['delta']:+.2f} | {tail:+.4f} | {indices(d['gained'])} | "
                             f"{indices(d['lost'])} | {indices(d['higher_return_but_higher_cost'])} |")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--portable", action="store_true", help="archived results without networks.pt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true", help="write to a new work/ch4 directory")
    args = parser.parse_args()
    if args.execute and (not args.output or args.output.resolve().parent !=
                         (Path(__file__).resolve().parents[1]/"work/ch4").resolve()):
        parser.error("--execute needs a new --output directly under work/ch4")
    result = analyze(args.source, args.portable)
    print(report(result))
    if args.execute:
        args.output.mkdir(parents=True, exist_ok=False)
        with (args.output/"changes.json").open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        (args.output/"REPORT.md").write_text(report(result), encoding="utf-8")


if __name__ == "__main__":
    main()
