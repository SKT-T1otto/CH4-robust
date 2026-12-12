"""Render held-out single-hull comparisons from a finished development study."""
import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import read_json

from .benchmark import SIGMAS, Evaluation, peer_opportunity
from .collect import ARMS, DEFAULT_RUN, read_scene
from .estimators import Domain
from .study import PRIMARY, HOLDOUT


def number(value, percent=False):
    if value is None:
        return "—"
    return f"{value:.1%}" if percent else f"{value:.4g}"


def paired(rows, method, other, metric):
    diffs = [cell[method][metric] - cell[other][metric] for cell in rows
             if cell[method].get(metric) is not None and cell[other].get(metric) is not None]
    if not diffs:
        return "—"
    rng = np.random.default_rng(121204)
    draws = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return f"{np.mean(diffs):.4g} [{low:.4g}, {high:.4g}]，{sum(d < 0 for d in diffs)}/{len(diffs)} 场降低"


def opportunity_by_age(source, folder, protocol, collection):
    """Post hoc subdivision of the existing offline opportunity diagnostic."""
    plan = read_json(source / "registration.json")
    if digest(plan) != collection["registration"]:
        raise ValueError("Collection registration changed.")
    domain = Domain.from_plan(plan)
    calibration = read_json(folder / "calibration.json")
    result = {}
    for sigma in (.005, .01):
        factor = calibration[str(sigma)]["all"]
        rates = []
        for i in HOLDOUT:
            data = read_scene(source / f"scene_{i:03d}.json.gz", collection["registration"], plan["assignments"][i])
            run = data["runs"][PRIMARY]
            for repeat in range(protocol["repeats"]):
                episode = Evaluation.from_run(run, plan, i, sigma, repeat)
                t = episode.times
                row = []
                for mask in (t < 24, (t >= 24) & (t < 48), t >= 48):
                    if not mask.any():
                        row.append(np.nan)
                        continue
                    subset = replace(episode, times=t[mask], hulls=episode.hulls[mask])
                    row.append(peer_opportunity(subset, domain, sigma, None, factor)["peer_opportunity"])
                rates.append(row)
        result[sigma] = np.nanmean(rates, axis=0)
    return result


def markdown(summary, protocol, collection, cases, opportunity):
    grid = summary["holdout"]
    choices = summary["choices"]
    runs = [r for s in collection["scenes"] for r in s["runs"].values()]
    total = sum(r["steps"] for r in runs)
    free = sum(r["valid"] for r in runs)
    error = max(r["max_error_mps"] for r in runs)
    result = ["# 第四章工作一 · 多工况采集与单艇动力学辨识", "",
              f"v5 D2 在 24 个开发场景中完成 {len(runs)} 个原生回合，共 {total:,} 个物理步。"
              f"四艇共有 {free:,}/{4*total:,} 次有效水平转移。重建这些转移的最大速度误差为 {error:.3g} m/s。"
              "无策略更新。全程保留原生碰撞、超时与成功终止。", "",
              f"场景 000–007 校准区间，008–015 选参数，016–023 留出评估。每档非零噪声重复 {protocol['repeats']} 次，"
              "先在同一场景内平均，再按物理场景等权汇总。留出场景仍属于开发集。", "",
              "## 六工况采集", "",
              "| 工况 | 成功 | 碰撞 | 超时 | 有效转移占比 |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        group = [s["runs"][arm] for s in collection["scenes"]]
        counts = [sum(r["termination"] == k for r in group) for k in ("success", "obstacle_collision", "timeout")]
        if sum(counts) != len(group):
            raise ValueError("Unknown termination type.")
        fraction = sum(r["valid"] for r in group) / (4*sum(r["steps"] for r in group))
        result.append(f"| {arm} | {counts[0]} | {counts[1]} | {counts[2]} | {fraction:.1%} |")
    result += ["", "工况依次为名义、仅水流、仅水阻、仅推力、水阻与推力、三者叠加。"
               "任务成绩描述产生数据的 D2 策略。辨识器只对日志做离线计算。", "",
               "## 选参和留出评估", "",
               "在三者叠加工况下，对四档噪声等权平均。OLS、CLS、RLS 按归一化参数误差选择，"
               "SET 在每档有效估计联合覆盖率至少 95%、可用率至少 90% 的配置中选择平均宽度最小者。"
               "若无配置达标，列出最低覆盖率与最低可用率乘积最大的诊断配置。", "",
               "调优集选出 " + "、".join(f"`{p['label']}`" for p in choices.values()) + "。"
               + ("SET 达到调优目标。" if choices["SET"]["target_met"] else "SET 未达到调优目标。"), "",
               "误差按水流幅值、阻力倍率、推力倍率的先验跨度归一化后取平均，记为 NMAE。"
               "无解时使用名义参数计入误差，区间退回全先验。无效或越界率在回退前统计。"
               "速度误差为水平向量欧氏距离，单位 m/s。五步预测使用留出的实发指令序列，逐步递推预测位置与速度。", ""]
    labels = list(dict.fromkeys(["nominal", "OLS_24", "CLS_24", "RLS_0.995", "SET_24",
                                 "CLS_all", "SET_all"] + [p["label"] for p in choices.values()]))
    for sigma in SIGMAS:
        cell = grid[PRIMARY][str(sigma)]
        result += [f"### C5 速度噪声标准差 {sigma:g} m/s（{cell['scenes']} 场）", "",
                   "| 方法 | 水流 MAE | 水阻 MAE | 推力 MAE | NMAE | 1步误差 | 5步误差 | 无效或越界 |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in labels:
            m = cell["methods"][name]
            vals = [number(m[k]) for k in ("flow_mae", "drag_mae", "thrust_mae", "nmae", "v1_mps", "v5_mps")]
            result.append("| " + " | ".join([name, *vals, number(m["bad_or_unavailable"], True)]) + " |")
        result.append("")
    result += ["## C5 的区间质量与队友潜在信息", "",
               "联合覆盖率只在有效估计上统计，要求真实三参数同时满足原始联合约束。"
               "宽度包括退回全先验的样本。机会比例指本艇水流区间至少占先验一半，"
               "且至少一名上一步有有效转移的队友，其区间比本艇窄至少 20 个百分点。"
               "该比例只描述离线信息差，实际送达和决策收益尚待验证。", "",
               "| 噪声 | 方法 | 可用率 | 联合覆盖率 | 水流覆盖率 | 平均宽度 | 水流宽度 | 空集率 | 机会比例 |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for sigma in SIGMAS:
        for name in ("SET_24", "SET_all"):
            m = grid[PRIMARY][str(sigma)]["methods"][name]
            vals = [number(m["available"], True), f"{m['joint_valid']:.4%}"]
            vals += [number(m[k], True) for k in ("flow_coverage", "width", "flow_width", "empty", "peer_opportunity")]
            result.append("| " + " | ".join([str(sigma), name, *vals]) + " |")
    result += ["", "### 留出场景的累计 SET 联合覆盖率", "",
               "每格按有效估计计算。最后一列用未舍入的数值与 95% 目标比较。", "",
               "| 工况 | 无噪声 | 0.001 m/s | 0.005 m/s | 0.01 m/s | 四档均达标 |",
               "|---|---:|---:|---:|---:|---|"]
    for arm in ARMS:
        rates = [grid[arm][str(s)]["methods"]["SET_all"]["joint_valid"] for s in SIGMAS]
        passed = "是" if min(rates) >= protocol["joint_target"] else "否"
        result.append("| " + " | ".join([arm, *(f"{v:.4%}" for v in rates), passed]) + " |")
    result += ["", "### 队友能提供明显更窄水流区间的时机", "",
               "按已完成物理步对累计 SET 的机会比例作事后分组。分母为相应时段可评分的本艇决策。"
               "分组用于设计后续试验，队友区间本身也可能漏掉真值。", "",
               "| 噪声 | 8–23 步 | 24–47 步 | 48 步起 |", "|---|---:|---:|---:|"]
    for sigma, values in opportunity.items():
        result.append("| " + " | ".join([str(sigma), *(f"{v:.2%}" for v in values)]) + " |")
    methods = grid[PRIMARY]["0.005"]["methods"]
    result += ["", "## 窗口、遗忘、最低样本量与更新频率", "",
               "以下结果均取 C5 和 0.005 m/s 模拟速度噪声。带 min 或 every 后缀的试验在 CLS 24 步窗口上单独改变一个因素。"
               "其他配置默认至少 4 次有效转移，每步更新。all 表示从回合起点累计。", "",
               "| 配置 | NMAE | 水流 MAE | 5步误差 | 可用率 |", "|---|---:|---:|---:|---:|"]
    for label, item in methods.items():
        result.append(f"| {label} | {number(item['nmae'])} | {number(item['flow_mae'])} | "
                      f"{number(item['v5_mps'])} | {number(item['available'], True)} |")
    result += ["", "## 同场景配对差与运动阶段", "",
               "表中为前者减后者的 NMAE，方括号为 10,000 次按物理场景成对重采样的 95% 百分位区间。"
               "场景数较少，区间用于开发诊断。", ""]
    for name, other in (("CLS_24", "OLS_24"), ("CLS_all", "CLS_24"), ("CLS_all", "nominal"), ("SET_all", "CLS_all")):
        result.append(f"- {name} 相对 {other} 的差为 {paired(cases, name, other, 'nmae')}。")
    result += ["", "运动分组沿用 C5 与 0.005 m/s。弱信息组指近 24 步的回归矩阵条件数至少为 30 或缺少有效支持。"
               "各组可重叠，各场景内先按可评分艇次平均。", "",
               "| 分组 | 场景 | 24步 CLS 水流 MAE | 累计 CLS 水流 MAE | 24步 SET 水流宽度 | 累计 SET 水流宽度 |",
               "|---|---:|---:|---:|---:|---:|"]
    for g in sorted(methods["CLS_all"]["groups"]):
        n = sum(g in row["CLS_all"]["groups"] for row in cases)
        vals = [number(methods[k]["groups"][g]["flow_mae"]) for k in ("CLS_24", "CLS_all")]
        vals += [number(methods[k]["groups"][g]["flow_width"], True) for k in ("SET_24", "SET_all")]
        result.append("| " + " | ".join([g, str(n), *vals]) + " |")
    result += ["", "## 各工况累计约束最小二乘结果", "",
               "同样使用 0.005 m/s 速度噪声。独立运动场景数按具有可评估窗口的场景统计。", "",
               "| 工况 | 场景 | 水流 MAE | 水阻 MAE | 推力 MAE | 1步误差 | 5步误差 |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        cell = grid[arm]["0.005"]
        m = cell["methods"]["CLS_all"]
        vals = [number(m[k]) for k in ("flow_mae", "drag_mae", "thrust_mae", "v1_mps", "v5_mps")]
        result.append("| " + " | ".join([arm, str(cell["scenes"]), *vals]) + " |")
    return "\n".join(result) + "\n"


def plot(grid, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout="constrained")
    colors = ("#6b7280", "#be5b2e", "#00797a", "#2d5293")
    labels = ("nominal", "OLS_24", "CLS_24", "CLS_all")
    x = np.array(SIGMAS)
    for method, color in zip(labels, colors):
        values = [grid[str(s)]["methods"][method] for s in SIGMAS]
        for ax, key in zip(axes[0], ("flow_mae", "v5_mps")):
            ax.plot(x, [m[key] for m in values], "o-", color=color, label=method, lw=2)
    axes[0, 0].set_title("Current amplitude MAE (m/s)")
    axes[0, 1].set_title("Five-step velocity error (m/s)")
    axes[0, 0].legend(frameon=False, fontsize=9, ncol=2)
    for method, color in zip(("SET_24", "SET_all"), colors[2:]):
        vals = [grid[str(s)]["methods"][method] for s in SIGMAS]
        for ax, key in zip(axes[1], ("joint_valid", "flow_width")):
            ax.plot(x, [100*m[key] for m in vals], "o-", color=color, label=method, lw=2)
    axes[1, 0].set_title("Joint coverage on valid estimates (%)")
    axes[1, 0].axhline(95, ls="--", color="#a44e30", lw=1, label="95% target")
    axes[1, 0].legend(frameon=False, fontsize=9, loc="center right")
    axes[1, 1].set_title("Remaining current interval / prior (%)")
    for ax in axes.flat:
        ax.set_xticks(x, [str(s) for s in SIGMAS])
        ax.set_xlabel("Velocity measurement noise (m/s)")
        ax.grid(axis="y", color="#e6e7e8")
        ax.spines[["right", "top"]].set_visible(False)
    axes[1, 1].set_ylim(0, 105)
    fig.suptitle("Combined mismatch   |   D2 v5 held-out development scenes", fontsize=15)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def publish_report(folder, text, summary, with_plot):
    """Interrupted rendering leaves existing research results intact."""
    with writer_lock(folder):
        path = folder / "REPORT.md"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise ValueError("Existing report differs.")
        targets = [path]
        if with_plot:
            targets.append(folder / "single.png")
        for dest in targets:
            if dest.exists():
                continue
            with NamedTemporaryFile(dir=folder, suffix=dest.suffix, delete=False) as stream:
                temp = Path(stream.name)
            try:
                if dest == path:
                    temp.write_text(text, encoding="utf-8")
                else:
                    plot(summary["holdout"][PRIMARY], temp)
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    folder = (args.study or source.with_name(source.name + "_single")).expanduser().resolve()
    if not folder.is_relative_to(OUTPUT_ROOT.resolve()):
        parser.error("Expected a study under work/ch4.")
    summary = read_json(folder / "summary.json")
    protocol = read_json(folder / "protocol.json")
    collection = read_json(source / "collection.json")
    if digest(protocol) != summary["key"] or digest(collection) != protocol["collection_sha256"]:
        raise ValueError("Collection or study identity differs.")
    cases = []
    for i in HOLDOUT:
        receipt = read_json(folder / f"scene_{i:03d}.json")
        if receipt["key"] != summary["key"] or receipt["sha256"] != digest(receipt["cells"]) or receipt["index"] != i:
            raise ValueError("Corrupt holdout receipt.")
        cases.extend(row["methods"] for row in receipt["cells"] if row["arm"] == PRIMARY and row["sigma"] == .005)
    opportunity = opportunity_by_age(source, folder, protocol, collection)
    text = markdown(summary, protocol, collection, cases, opportunity)
    if not args.execute:
        print(text)
        return
    print(publish_report(folder / "report", text, summary, args.plot))


if __name__ == "__main__":
    main()
