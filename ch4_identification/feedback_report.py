"""Matched, physical-scene comparisons of Step 4.3 against frozen Step 4.2 and ablations."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import read_json

from .adaptive_report import contrast, DRAWS, SEED
from .feedback_study import (OUTPUT, ROUTES, TAGGED, ENDPOINTS, STAGES, NOISE, MODES,
                             load_scene, originals, protocol, mean_by_cell)
from .fusion_report import age_row
from .split_flow_study import AGES, FIELDS
from .study import HOLDOUT, PRIMARY


RATES = ("accepted", "active", "same_beta", "drag_changed", "thrust_changed", "moved",
         "moved_same_beta", "corrected", "interval_effect", "interval_effect_same")
EXTRA = tuple(prefix + metric for prefix in ("same_delta_", "same_interval_") for metric in ENDPOINTS)
PAIRS = (("feedback", "step42"), ("feedback", "wide"), ("feedback", "point"),
         ("wide", "step42"), ("point", "step42"), ("raw_feedback", "raw_wide"),
         ("feedback", "raw_feedback"), ("feedback", "CLS_all"), ("reflected43", "reflected42"))


def check_row(row):
    expected = {base+"_"+tag for base in ROUTES for tag in TAGGED} | {"nominal", "CLS_all"}
    if set(row) != expected or len({(m["n"], m["n5"]) for m in row.values()}) != 1:
        raise ValueError("Methods or scoring masks differ.")
    for base in ROUTES:
        p = {k: row[base+"_"+k] for k in TAGGED}
        r = p["feedback"]
        for tag in MODES:
            m = p[tag]
            if (m["flow_mae"] != p["step42"]["flow_mae"] or m["active"] != r["active"]
                    or m["accepted"] != r["accepted"] or m["moved"] > m["active"]+1e-12):
                raise ValueError("Unmatched private refit.")
        if (r["active"] > r["accepted"]+1e-12 or r["interval_effect"] > r["active"]+1e-12
                or r["interval_effect_same"] > r["same_beta"]+1e-12
                or r["moved_same_beta"] > r["same_beta"]+1e-12
                or p["reflected43"]["flow_mae"] != p["reflected42"]["flow_mae"]):
            raise ValueError("Inconsistent group counts or reflected amplitude.")


def review(folder):
    result = read_json(folder / "summary.json")
    _, config = protocol()
    if read_json(folder / "protocol.json") != config or result["key"] != digest(config):
        raise ValueError("Study protocol changed.")
    panel = {}
    runs = prefixes = 0
    for stage, indices in STAGES:
        scenes = []
        for i in indices:
            reference, batches = originals(i, config)
            prefixes += sum(b.valid.size for b in batches.values())
            runs += len(batches)
            scene = load_scene(folder, i, result["key"], reference)
            scenes.append(scene)
            for cell in scene:
                methods = cell["methods"]
                ages = ("all", *AGES) if cell["sigma"] in (NOISE, .01) else ("all",)
                for age in ages:
                    if age != "all" and age not in methods["B_step42"]["ages"]:
                        continue
                    row = age_row(methods, age)
                    check_row(row)
                    if stage == "holdout":
                        panel.setdefault((cell["arm"], cell["sigma"], age), {})[i] = row
        if mean_by_cell(scenes) != result[stage]:
            raise ValueError(f"Inconsistent summary for {stage}.")
    if runs != result["runs"] or prefixes != result["prefixes"]:
        raise ValueError("Invalid archive totals.")
    if any(list(by_scene) != list(HOLDOUT) for by_scene in panel.values()):
        raise ValueError("Incomplete physical-scene pairing.")
    return result, panel


def compare(panel):
    """Keep arms, methods, ages and noise repetitions paired within a scene."""
    stats = {}
    draws = np.random.default_rng(SEED).integers(len(HOLDOUT), size=(DRAWS, len(HOLDOUT)))
    for (arm, sigma, age), by_scene in panel.items():
        rows = list(by_scene.values())
        cell = stats.setdefault(arm, {}).setdefault(str(sigma), {}).setdefault(age, {})
        for route in ROUTES:
            pairs = cell[route] = {}
            for method, control in PAIRS:
                a = route+"_"+method
                b = route+"_"+control if control != "CLS_all" else control
                pair = pairs[method+"-vs-"+control] = {}
                for metric in (*ENDPOINTS, "nmae"):
                    if any(row[k][metric] is None for row in rows for k in (a, b)):
                        continue
                    x = np.array([r[a][metric] for r in rows])
                    y = np.array([r[b][metric] for r in rows])
                    pair[metric] = contrast(x-y, draws)
    return stats


def tables(panel, grid):
    fields = (*FIELDS, *RATES, *EXTRA)
    names = ("condition", "sigma_mps", "age", "method", *fields)
    raw, pooled = io.StringIO(newline=""), io.StringIO(newline="")
    scene_csv, mean_csv = csv.writer(raw), csv.writer(pooled)
    scene_csv.writerow(("scene", *names))
    mean_csv.writerow(("scenes", *names))
    for (arm, sigma, age), by_scene in panel.items():
        for i, row in by_scene.items():
            for name, m in row.items():
                scene_csv.writerow((i, arm, sigma, age, name, *(m.get(k) for k in fields)))
        for name, m in age_row(grid[arm][str(sigma)]["methods"], age).items():
            mean_csv.writerow((len(by_scene), arm, sigma, age, name, *(m.get(k) for k in fields)))
    return {"scenes.csv": raw.getvalue().encode("utf-8-sig"),
            "holdout.csv": pooled.getvalue().encode("utf-8-sig")}


def plot(stats, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, grey = "#173146", "#48617a"
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "text.color": ink, "font.size": 11, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(12, 6))
    fig.text(.042, .898, "协同水流反馈后，哪些误差下降了？", fontsize=19, weight="bold")
    fig.text(.042, .829, "联合扰动全程    /    8 个开发留出场景    /    测量噪声 0.005 m/s    /    与同路线 Step 4.2 配对比较", color=grey)
    fig.text(.042, .751, "左侧表示误差下降，右侧表示上升。圆点和横线为场景均值差及其 95% 重采样区间，右侧数字为相对变化。", color=grey)
    scene = stats[PRIMARY][str(NOISE)]["all"]
    methods = grid[PRIMARY][str(NOISE)]["methods"]
    labels = [("B", "feedback"), ("B", "point"), ("profile_shared", "feedback"), ("profile_shared", "point")]
    y = [3.4, 2.4, 1., 0.]
    colors = {"feedback": "#b46126", "point": "#007b76"}
    for col, (metric, title, scale) in enumerate((
            ("drag_mae", "水阻倍率误差差值  (×0.001)", 1000.),
            ("thrust_mae", "推力倍率误差差值  (×0.0001)", 10000.),
            ("v5_mps", "五步速度误差差值  (mm/s)", 1000.))):
        ax = fig.add_axes([.235+.258*col, .218, .173, .413])
        ax.axvline(0., color="#7792a5", lw=1)
        ax.axhline(1.7, color="#e1e9ef", lw=1)
        ax.set_title(title, weight="bold", fontsize=11.3, pad=13)
        for h, (route, tag) in zip(y, labels):
            pair = scene[route][tag+"-vs-step42"][metric]
            rate = pair["mean"]/methods[route+"_step42"][metric]
            ax.plot(np.array(pair["ci95"])*scale, [h, h], color=colors[tag], linewidth=2.1)
            ax.scatter([pair["mean"]*scale], [h], color=colors[tag], s=62, edgecolor="white", zorder=3)
            ax.text(1.05, h, f"{rate:+.2%}", color=colors[tag], va="center",
                    transform=ax.get_yaxis_transform(), weight="bold", fontsize=10.5)
        ax.set_ylim(-.55, 3.95)
        ax.margins(x=.08)
        ax.set_yticks([])
        ax.tick_params(axis="x", length=3, colors=grey, labelsize=9)
        ax.spines["bottom"].set_color("#bbcad6")
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        if col == 0:
            for h, (route, tag) in zip(y, labels):
                ax.text(-.435, h, route, ha="right", va="center", transform=ax.get_yaxis_transform())
                ax.text(-.06, h, "区间最坏" if tag == "feedback" else "融合点", ha="right",
                        va="center", color=colors[tag], transform=ax.get_yaxis_transform())
    fig.text(.042, .065, "水阻和推力按倍率的平均绝对误差计算。速度为给定相同指令、向前预测 1 秒的水平速度向量误差。", color=grey)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=145)
    plt.close(fig)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = args.input.expanduser().resolve()
    report = (folder / "report").resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or report.parent != folder:
        parser.error("Use a feedback run inside work/ch4.")
    data, panel = review(folder)
    print(f"Checked {data['runs']} matched runs, {data['prefixes']} receiver records.")
    if args.execute:
        stats = compare(panel)
        files = tables(panel, data["holdout"])
        files["feedback.png"] = plot(stats, data["holdout"])
        report.mkdir(exist_ok=True)
        publish(report / "paired.json", dict(key=data["key"], seed=SEED, draws=DRAWS,
                                            definition="first minus second", unit="scene", results=stats))
        for name, content in files.items():
            path = report / name
            if path.is_file() and path.read_bytes() == content:
                continue
            with path.open("xb") as stream:
                stream.write(content)
        print(report)


if __name__ == "__main__":
    main()
