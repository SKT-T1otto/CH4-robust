"""Review matched Step 4.2 scene errors, intervals and fallback decisions."""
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
from .adaptive_study import PRIMARY_TOLERANCE
from .fusion_study import (ARMS, BASES, METHODS, NOISE, OUTPUT, SIGMAS, STAGES,
                           load_receipt, mean_by_cell, original, protocol)
from .split_flow_study import AGES, FIELDS
from .study import HOLDOUT


RATES = ("valid", "width", "valid_width", "covered", "joint_covered", "lost",
         "offered", "accepted", "sources", "unavailable", "outside", "conflict",
         "incompatible", "changed", "better", "worse", "new_infeasible")
PAIRS = ([(f"{base}_{method}", f"{base}_local") for base in BASES for method in METHODS[1:]] +
         [("B_intersection", "B_mean"), ("B_intersection", "B_weighted"),
          ("B_intersection", "CLS_all"), ("B_all_fresh", "B_intersection"),
          ("B_reflected", "B_intersection")])
OUTCOMES = ("flow_mae", "v5_mps", "nmae", "width", "covered", "lost")


def check_group(row):
    for base in BASES:
        own = row[base+"_local"]
        ref = row[base+"_intersection"]
        for method in METHODS[1:]:
            r = row[base+"_"+method]
            total = sum(r[x] for x in ("accepted", "unavailable", "outside", "conflict", "incompatible"))
            if (abs(total-r["offered"]) > 1e-12 or r["changed"] > r["accepted"]+1e-12
                    or r["offered"] != ref["offered"] or r["accepted"] != ref["accepted"]
                    or any(own[k] != r[k] for k in ("drag_mae", "thrust_mae", "n", "n5"))):
                raise ValueError("Different private estimates, gates or sample masks.")
        if ref["width"] > own["width"]+1e-12 or ref["new_infeasible"] != 0.:
            raise ValueError("Bad common interval or physical point.")


def age_row(row, age):
    return row if age == "all" else {name: m["ages"][age] for name, m in row.items()}


def review(folder):
    result = read_json(folder / "summary.json")
    _, config = protocol()
    if read_json(folder / "protocol.json") != config or result["key"] != digest(config):
        raise ValueError("Study or evidence changed.")
    panel = {}
    runs = prefixes = 0
    for stage, indices in STAGES:
        scenes = []
        for i in indices:
            reference, evidence = original(i, config["step41"])
            prefixes += sum(b.count.size for b in evidence.values())
            runs += len(evidence)
            scene = load_receipt(folder, i, result["key"], reference)
            scenes.append(scene)
            for cell in scene:
                methods = cell["methods"]
                ages = ("all", *AGES) if cell["sigma"] in (NOISE, .01) else ("all",)
                for age in ages:
                    if age != "all" and age not in methods["B_local"]["ages"]:
                        continue
                    row = age_row(methods, age)
                    check_group(row)
                    if stage == "holdout":
                        panel.setdefault((cell["arm"], cell["sigma"], age), {})[i] = row
        if mean_by_cell(scenes) != result[stage]:
            raise ValueError(f"Inconsistent scene summary for {stage}.")
    if runs != result["runs"] or prefixes != result["prefixes"]:
        raise ValueError("Invalid archive totals.")
    return result, panel


def compare(panel):
    """Physical scene is the resampling unit. Keep all noise repeats together."""
    stats = {}
    for (arm, sigma, age), by_scene in panel.items():
        if list(by_scene) != list(HOLDOUT):
            raise ValueError("Incomplete physical-scene pairing.")
        rows = list(by_scene.values())
        draws = np.random.default_rng(SEED).integers(len(rows), size=(DRAWS, len(rows)))
        cell = stats.setdefault(arm, {}).setdefault(str(sigma), {}).setdefault(age, {})
        for method, control in PAIRS:
            pair = cell[method+"-vs-"+control] = {}
            for metric in OUTCOMES:
                if metric not in rows[0][control]:
                    continue
                if any(r[name].get(metric) is None for r in rows for name in (method, control)):
                    continue
                x = np.array([r[method][metric] for r in rows])
                y = np.array([r[control][metric] for r in rows])
                pair[metric] = contrast(x-y, draws)
                if control == "CLS_all" and sigma == NOISE and metric in ("nmae", "v5_mps"):
                    pair[metric]["excess_over_tolerance"] = contrast(
                        x-(1.+PRIMARY_TOLERANCE)*y, draws)
    return stats


def tables(panel, grid):
    names = ("condition", "sigma_mps", "age", "method", *FIELDS, *RATES)
    raw, pooled = io.StringIO(newline=""), io.StringIO(newline="")
    scene_csv, mean_csv = csv.writer(raw), csv.writer(pooled)
    scene_csv.writerow(("scene", *names))
    mean_csv.writerow(("scenes", *names, "valid_coverage", "joint_valid_coverage", "mean_valid_width"))
    for (arm, sigma, age), by_scene in panel.items():
        for i, row in by_scene.items():
            for name, m in row.items():
                scene_csv.writerow((i, arm, sigma, age, name, *(m.get(k) for k in (*FIELDS, *RATES))))
        row = age_row(grid[arm][str(sigma)]["methods"], age)
        for name, m in row.items():
            ratios = [m[k]/m["valid"] if m.get("valid") else None
                      for k in ("covered", "joint_covered", "valid_width")]
            mean_csv.writerow((len(by_scene), arm, sigma, age, name, *(m.get(k) for k in (*FIELDS, *RATES)), *ratios))
    return {"scenes.csv": raw.getvalue().encode("utf-8-sig"),
            "holdout.csv": pooled.getvalue().encode("utf-8-sig")}


def plot(panel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "text.color": "#18324a", "font.size": 11, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(11.3, 7.1))
    fig.text(.045, .933, "联合扰动下的水流幅值辨识", weight="bold", fontsize=19)
    fig.text(.045, .878, "B 分组方案    /    8 个开发留出场景    /    速度测量噪声 0.005 m/s    /    误差越低越好", color="#466179")
    labels = ("无共享", "简单平均", "按可靠性加权", "约束融合")
    colors = ("#587a9d", "#a2b4c7", "#a2b4c7", "#007b72")
    for col, (age, title) in enumerate([("8_23", "第 8–23 步"), ("all", "全程")]):
        ax = fig.add_axes([.162+.416*col, .53, .39, .244])
        matched = panel["C5_combined", NOISE, age]
        values = [1000*np.mean([v["B_"+name]["flow_mae"] for v in matched.values()]) for name in METHODS]
        ax.barh(range(4), values, color=colors, height=.56)
        ax.set_title(title+"  ·  平均绝对误差 (mm/s)", fontsize=12, weight="bold", pad=12, loc="left")
        ax.set_yticks(range(4), labels if col == 0 else [""]*4)
        ax.set_xticks([])
        ax.tick_params(length=0, pad=9, labelcolor="#324d64")
        ax.set_xlim(0, max(values)*1.29)
        ax.set_ylim(3.5, -.5)
        for j, v in enumerate(values):
            ax.text(v+.02*max(values), j, f"{v:.3f}", va="center")
        for spine in ax.spines.values():
            spine.set_visible(False)
    rows = panel["C5_combined", NOISE, "8_23"].values()
    counts = np.array([sum(r["B_intersection"]["n"]*r["B_intersection"].get(k, 1.) for r in rows)
                       for k in ("total", "offered", "accepted", "changed")])
    fig.text(.045, .438, "早期评分点中，队友证据在哪一步起了作用？", fontsize=14, weight="bold")
    ax = fig.add_axes([.162, .119, .785, .262])
    ax.barh(range(4), counts, height=.56, color=["#ccd9e6", "#95b1cc", "#537ea1", "#007b72"])
    ax.set_yticks(range(4), ["全部评分点", "有候选区间", "通过约束检查", "改变点估计"])
    ax.set_xticks([])
    ax.tick_params(length=0, pad=9, labelcolor="#324d64")
    ax.set_xlim(0, counts[0]*1.2)
    ax.set_ylim(3.5, -.5)
    for j, x in enumerate(counts):
        ax.text(x+.018*counts[0], j, f"{x:.0f}  ({x/counts[0]:.2%})", va="center")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.045, .046, "上图按场景等权。下图为三次测量重复和各艇的原始计数，评分点之间存在相关性。", color="#466179")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=144)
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
        parser.error("Use a fusion run inside work/ch4.")
    data, panel = review(folder)
    print(f"Checked {data['runs']} matched runs, {data['prefixes']} receiver records.")
    if args.execute:
        files = tables(panel, data["holdout"])
        files["fusion.png"] = plot(panel)
        stats = compare(panel)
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
