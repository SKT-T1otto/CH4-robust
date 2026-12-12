"""Matched scene contrasts and a two-panel plot from a frozen Step 3 replay."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import read_json

from .adaptive_study import (ARMS, DEFAULT_OUTPUT, HOLDOUT, NOISE, PRIMARY, PRIMARY_TOLERANCE,
                             RETAIN, SIGMAS, mean_by_cell, select)

DRAWS = 10000
SEED = 121204
TITLES = ("普通工况", "仅水流", "仅水阻", "仅推力", "推力和水阻", "联合扰动")


def load(folder):
    protocol = read_json(folder / "protocol.json")
    key = digest(protocol)
    selection = read_json(folder / "selection.json")
    summary = read_json(folder / "summary.json")
    if (protocol["schema"] != "ch4.adaptive_identification.v1" or protocol["holdout"] != list(HOLDOUT)
            or protocol["min_retained"] != RETAIN or protocol["primary_tolerance"] != PRIMARY_TOLERANCE
            or protocol["principal_noise"] != NOISE or selection != dict(key=key, **select(summary["tuning"]))
            or summary["key"] != key or summary["threshold"] != selection["threshold"]):
        raise ValueError("Inconsistent study or threshold.")
    scenes = []
    for i in HOLDOUT:
        row = read_json(folder / f"scene_{i:03d}.json")
        if (row["index"] != i or row["key"] != key or row["threshold"] != selection["threshold"]
                or row["sha256"] != digest(row["cells"])):
            raise ValueError(f"Invalid scene {i}.")
        scenes.append(row["cells"])
    if mean_by_cell(scenes) != summary["holdout"]:
        raise ValueError("Scene averages differ from summary.")
    panel = {(arm, s): [] for arm in ARMS for s in SIGMAS}
    for scene in scenes:
        for cell in scene:
            panel[cell["arm"], cell["sigma"]].append(cell["methods"])
    if any(len(rows) != len(HOLDOUT) for rows in panel.values()):
        raise ValueError("Unpaired scene panel.")
    return key, panel


def contrast(x, indices):
    """Intervals are descriptive percentile intervals, with physical scene as the unit."""
    draws = x[indices].mean(axis=1)
    return dict(mean=float(x.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                lower=int(np.sum(x < 0)), equal=int(np.sum(x == 0)), higher=int(np.sum(x > 0)))


def paired(panel):
    indices = np.random.default_rng(SEED).integers(len(HOLDOUT), size=(DRAWS, len(HOLDOUT)))
    results = {a: {} for a in ARMS}
    for (arm, s), rows in panel.items():
        cell = results[arm][str(s)] = {}
        for metric in ("v5_mps", "v1_mps", "nmae", "flow_mae", "drag_mae", "thrust_mae"):
            nominal, cls, simple, model = (np.array([r[name][metric] for r in rows])
                                          for name in ("nominal", "CLS_all", "deviation_only", "adaptive"))
            delta = model-cls
            item = cell[metric] = dict(vs_cls=contrast(delta, indices),
                                       vs_deviation_only=contrast(model-simple, indices),
                                       vs_nominal=contrast(model-nominal, indices))
            if s > 0:
                item["relative_to_cls"] = float(delta.mean()/cls.mean())
            if arm == PRIMARY and nominal.mean() > cls.mean():
                item["retained"] = float((nominal-model).mean()/(nominal-cls).mean())
                item["retention_margin"] = contrast(delta-(1-RETAIN)*(nominal-cls), indices)
                if s == NOISE:
                    item["relative_margin"] = contrast(delta-PRIMARY_TOLERANCE*cls, indices)
            if arm == ARMS[0] and s > 0 and cls.mean() > nominal.mean():
                item["recovered"] = float(-delta.mean()/(cls-nominal).mean())
    return results


def csv_bytes(panel):
    stream = io.StringIO(newline="")
    out = csv.writer(stream)
    metrics = ("n", "n5", "v1_mps", "v5_mps", "nmae", "flow_mae", "drag_mae", "thrust_mae",
               "cls_weight", "nominal_only", "cls_only", "available", "joint_valid", "empty", "width")
    out.writerow(("scene", "condition", "noise_mps", "method", *metrics))
    for (arm, s), rows in panel.items():
        for scene, row in zip(HOLDOUT, rows):
            for method, values in row.items():
                out.writerow((scene, arm, s, method, *(values.get(k) for k in metrics)))
    return stream.getvalue().encode("utf-8-sig")


def plot(panel, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 11, "text.color": "#19334b"})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    fig.subplots_adjust(left=.151, right=.977, bottom=.185, top=.80, wspace=.13)
    fig.text(.035, .915, "自适应辨识相对累计 CLS 的逐场误差变化", weight="bold", size=17)
    fig.text(.035, .86, "自适应误差减去累计 CLS 误差   /   负值表示改善   /   速度测量噪声 σ = 0.005 m/s", color="#50677a")
    for i, (ax, metric, scale, title) in enumerate(zip(
            axes, ("v5_mps", "nmae"), (1000, 100), ("五步水平速度误差变化 (mm/s)", "参数归一化平均绝对误差变化 (百分点)"))):
        ax.set_title(title, loc="left", pad=8, fontsize=12, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5ebef")
        ax.axvline(0., color="#738599", lw=1.2)
        for j, arm in enumerate(ARMS):
            if j % 2 == 0:
                ax.axhspan(j-.5, j+.5, color="#f3f7f9", zorder=-2)
            rows = panel[arm, NOISE]
            x = np.array([r["adaptive"][metric]-r["CLS_all"][metric] for r in rows])*scale
            ax.scatter(x, j+np.linspace(-.24, .24, len(rows)), s=20, color="#91a6b8", alpha=.8, lw=0, zorder=2)
            entry = results[arm][str(NOISE)][metric]["vs_cls"]
            color = "#007669" if entry["mean"] < 0 else "#c95718"
            ax.plot(np.array(entry["ci95"])*scale, [j, j], color=color, lw=2.7, zorder=3)
            ax.scatter(entry["mean"]*scale, j, color=color, edgecolor="white", marker="D", s=48, zorder=4)
        ax.set_yticks(range(len(ARMS)), [f"C{j}  {t}" if i == 0 else "" for j, t in enumerate(TITLES)])
        ax.set_ylim(len(ARMS)-.5, -.5)
        ax.tick_params(axis="both", length=0, pad=7, colors="#304960")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.035, .046, "灰点为 8 个留出场景，菱形为场景均值，横线为按场景配对重采样 10,000 次的 95% 区间。", color="#50677a")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=145, format="png")
    plt.close(fig)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = args.input.expanduser().resolve()
    output = (folder / "report").resolve()
    if not folder.is_relative_to(OUTPUT_ROOT.resolve()) or output.parent != folder:
        parser.error("Use the Step 3 analysis folder under work/ch4.")
    key, panel = load(folder)
    results = paired(panel)
    print("Verified 8 paired scenes per cell.")
    if args.execute:
        files = {"per_scene.csv": csv_bytes(panel), "paired.png": plot(panel, results)}
        output.mkdir(exist_ok=True)
        publish(output / "paired.json", dict(key=key, holdout=list(HOLDOUT), seed=SEED, draws=DRAWS,
                                             sign="adaptive - comparison", results=results))
        for name, data in files.items():
            target = output / name
            if target.is_file() and target.read_bytes() == data:
                continue
            with target.open("xb") as stream:
                stream.write(data)
        print(output)


if __name__ == "__main__":
    main()
