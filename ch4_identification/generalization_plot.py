"""Render the frozen main contrast separately from the exploratory two-scalar comparison."""
import argparse
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter4_interval_robust.nominal_maddpg.config import read_json

from .generalization_collect import LEVELS, PRIMARY
from .generalization_study import ROUTES, OUT

INK, NOTE = "#142d42", "#48627a"
COLORS = ("#166aa2", "#007c67")


def plot(panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "font.size": 10, "text.color": INK, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(12.4, 8.3))
    fig.text(.045, .928, "换到独立场景后，队友信息还能改善预测吗？", weight="bold", fontsize=19)
    fig.text(.045, .882, "24 个新场景   /   水阻和推力同时变化   /   速度测量噪声 0.005 m/s   /   各场景等权", color=NOTE, fontsize=11)

    def get(label, r):
        return panels[label][str(PRIMARY)][r]

    def gain(label, r, pair):
        return -100.*get(label, r)["pairs"][pair]["v5_mps"]["relative"]

    def style(ax, axis):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#dde6ee")
        ax.tick_params(length=0, colors=NOTE, pad=7)
        ax.margins(y=.2)

    levels = list(LEVELS)
    x = np.array(list(LEVELS.values()))
    for j, (pair, title) in enumerate((("cooperative-vs-solo", "原区间融合"),
                                       ("profile_pool-vs-profile_solo", "探索性对照 · 汇总水流拟合信息"))):
        ax = fig.add_axes([.084+.49*j, .568, .382, .202])
        style(ax, "y")
        ax.set_title(title+"   |   五步速度误差降幅 (%)", loc="left", weight="bold", pad=12)
        ax.axhline(0, lw=1, color="#8192a0")
        for route, color, marker in zip(ROUTES, COLORS, ("o", "s")):
            values = [gain(k, route, pair) for k in levels]
            ax.plot(x, values, color=color, marker=marker, alpha=.93, markersize=5, lw=2, label=route)
        ax.set_xticks(x, [f"{v:.3f}" for v in x], fontsize=9)
        ax.set_xlabel("公共水流幅值 (m/s)", labelpad=8, color=NOTE)
        if j == 1:
            ax.legend(loc="lower right", bbox_to_anchor=(1.03, 1.26), ncol=2, frameon=False)

    left = fig.add_axes([.16, .158, .284, .213])
    right = fig.add_axes([.674, .158, .284, .213])
    fig.text(.045, .408, "中间四档   |   从收到消息到改变水流点", fontsize=12, weight="bold")
    fig.text(.545, .408, "中间四档   |   五步速度误差降幅", fontsize=12, weight="bold")
    for j, ax in enumerate((left, right)):
        labels = (["有有效队友", "通过宽度筛选", "接受区间", "水流点变化"] if not j else
                  ["原区间融合", "同条件取中点", "放开宽度筛选", "汇总拟合信息"])
        style(ax, "x")
        positions = np.arange(4)
        for i, (r, color) in enumerate(zip(ROUTES, COLORS)):
            counts = get("interior", r)["counts"]["all"]
            if j == 0:
                vals = [100*counts[k]/counts["n"] for k in ("peer", "offered", "accepted", "moved")]
            else:
                vals = [gain("interior", r, k) for k in ("cooperative-vs-solo", "same_gate_midpoint-vs-solo",
                                                       "all_fresh-vs-solo", "profile_pool-vs-profile_solo")]
            y = positions + (i-.5)*.38
            ax.barh(y, vals, height=.32, color=color)
            for v, pos in zip(vals, y):
                label = f"{v:.2f}%" if not j else f"{v:+.3f}%"
                ax.annotate(label, (v, pos), xytext=(5 if v >= 0 else -5, 0), textcoords="offset points",
                            va="center", ha="left" if v >= 0 else "right", color=color, fontsize=9)
        ax.set_yticks(positions, labels)
        ax.set_xticks([])
        ax.set_ylim(3.5, -.5)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo-.22*(hi-lo) if lo < 0 else 0., hi+.22*(hi-lo))
        ax.axvline(0, color="#aec0cf", lw=.8)
    fig.text(.045, .079, "降幅为正表示协同比对应的单艇方法误差更小。上方两图纵轴刻度不同。中间四档为 0.075、0.090、0.110、0.125 m/s。", color=NOTE)
    fig.text(.045, .044, "左下图按原始评分点计数，其他图按场景等权。汇总拟合信息使用不同的单艇对照。五步速度预测使用相同的已记录指令。", color=NOTE)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    plt.close(fig)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=OUT)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    folder = args.input.resolve()
    report = (folder/"report").resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or report.parent != folder:
        p.error("Expected a completed Step 4.4 analysis directory.")
    results = read_json(report/"results.json")
    if results["key"] != read_json(folder/"complete.json")["key"]:
        raise ValueError("Unexpected report identity.")
    if args.execute:
        chart = plot(results["panels"])
        path = report/"generalization.png"
        if not path.exists() or path.read_bytes() != chart:
            with path.open("xb") as stream:
                stream.write(chart)
        print(path)


if __name__ == "__main__":
    main()
