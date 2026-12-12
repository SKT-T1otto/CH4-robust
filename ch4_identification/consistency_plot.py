"""Scene-paired prediction errors for the registered Step 4.5 comparison."""
import argparse
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter4_interval_robust.nominal_maddpg.config import read_json

from .consistency_collect import PRIMARY, COUNT
from .consistency_study import OUT

INK, NOTE, BLUE, GREEN = "#142d42", "#48627a", "#226c9b", "#006959"
MODES = (("clean", "原始消息"), ("one_reflected", "单个来源反向"),
         ("all_reflected", "全部来源反向"), ("common_bias", "共同偏移"),
         ("burst", "短时反向"), ("missing", "无消息"))
METHODS = (("profile_solo", "单艇"), ("interval", "区间协同"),
           ("profile_pool", "信息汇总"), ("robust", "鲁棒汇总"))


def plot(panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "font.size": 11, "text.color": INK, "axes.unicode_minus": False})
    data = panels["interior"][str(PRIMARY)]
    fig = plt.figure(figsize=(13., 7.2))
    fig.text(.041, .913, "队友的水流估计出错时，五步速度预测受多大影响？", weight="bold", fontsize=20)
    fig.text(.041, .851, f"profile_shared    /    {COUNT} 个独立场景    /    中间水流幅值与艇体参数联合变化    /    速度测量噪声 {PRIMARY:.3f} m/s",
             color=NOTE, fontsize=11)
    fig.text(.041, .746, "四种方法的平均误差", weight="bold", fontsize=13)
    fig.text(.591, .746, "鲁棒汇总减信息汇总", weight="bold", fontsize=13)
    fig.text(.041, .702, "单位为 mm/s，越小越好", color=NOTE, fontsize=10)
    fig.text(.591, .702, "负值表示鲁棒汇总误差更小。横线为配对差的 95% 区间。", color=NOTE, fontsize=10)
    table = fig.add_axes([.041, .207, .515, .398])
    ax = fig.add_axes([.59, .207, .301, .398])
    for pane in [table, ax]:
        pane.set_ylim(len(MODES)-.5, -.5)
        pane.spines[:].set_visible(False)
        pane.set_yticks([])
        for j in range(0, len(MODES), 2):
            pane.axhspan(j-.5, j+.5, color="#f1f6fa", lw=0, zorder=-2)
    table.set_xlim(0., 1.)
    table.set_xticks([])
    table.text(.015, 1.045, "接收条件", transform=table.transAxes, color=NOTE, fontsize=10)
    for k, (method, title) in enumerate(METHODS):
        color = (INK, INK, BLUE, GREEN)[k]
        x = .295+.177*k
        table.text(x, 1.045, title, transform=table.transAxes, color=color, weight="bold", ha="center", fontsize=10)
        for i, (mode, _) in enumerate(MODES):
            m = data[mode]["profile_shared"]["means"][method]["v5_mps"]*1000
            table.text(x, i, f"{m:.4f}", color=color, ha="center", va="center",
                       weight="bold" if k == 3 else "normal")
    ax.axvline(0., color="#6b8192", ls="--", lw=1.1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(length=0, labelsize=9, colors=NOTE, pad=6)
    ax.grid(axis="x", color="#dae4ed", lw=.8, zorder=-1)
    ax.text(1.2, 1.045, "差值 (mm/s)", transform=ax.transAxes, color=NOTE, ha="right", fontsize=10)
    for j, (mode, title) in enumerate(MODES):
        table.text(.015, j, title, va="center", fontsize=10)
        contrast = data[mode]["profile_shared"]["pairs"]["robust-vs-profile_pool"]["v5_mps"]
        lo, value, hi = 1000*np.array([contrast["ci95"][0], contrast["mean"], contrast["ci95"][1]])
        color = GREEN if hi < 0. else "#a04629" if lo > 0. else NOTE
        ax.plot([lo, hi], [j, j], lw=3, color=color, solid_capstyle="round")
        ax.plot(value, j, "o", color=color, markeredgecolor="white", markersize=8)
        label = f"{value:+.4f}" if abs(value) >= .00005 else "0.0000"
        ax.text(1.2, j, label, transform=ax.get_yaxis_transform(), va="center", ha="right", color=color)
    ax.margins(x=.055)
    fig.text(.041, .092, "每种方法在相同航迹、指令和测量序列上回放。先在场景内平均，再对场景等权汇总。置信区间以场景为单位重采样 10,000 次。", color=NOTE, fontsize=10)
    fig.text(.041, .049, "反向指将水流估计相对名义值的偏离取反。短时反向持续 40 个物理步。无消息时各方法返回各自的单艇估计。", color=NOTE, fontsize=10)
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
        p.error("Expected a completed Step 4.5 analysis directory.")
    results = read_json(report/"results.json")
    if results["key"] != read_json(folder/"complete.json")["key"]:
        raise ValueError("Unexpected report identity.")
    if args.execute:
        chart = plot(results["panels"])
        path = report/"consistency.png"
        if not path.exists() or path.read_bytes() != chart:
            with path.open("xb") as stream:
                stream.write(chart)
        print(path)


if __name__ == "__main__":
    main()
