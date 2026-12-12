"""Scene-paired contrasts and public-flow evidence diagnostics on the development holdout."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from .adaptive_report import contrast, DRAWS, SEED
from .split_flow_study import (ARMS, AGES, HOLDOUT, NOISE, OUTPUT, SIGMAS, STAGES, VARIANTS,
                               TAU, check_reference, mean_by_cell, unpack)


CONTRASTS = (("A", "CLS_all"), ("A_slice", "A"), ("profile_shared", "A_slice"),
             ("B", "profile_shared"), ("B", "A"), ("C", "A"), ("C", "B"),
             ("B", "CLS_all"), ("C", "CLS_all"))
POINTS = ("v5_mps", "v1_mps", "nmae", "flow_mae", "drag_mae", "thrust_mae")
EXTRA = ("flow_weight", "drag_weight", "thrust_weight", "slice_corrected", "extra_flow", "extra_with_peer")
PUBLIC = ("n", "available", "width", "wide", "candidate", "multiple", "prior_receiver",
          "candidate_hit", "candidate_conflict", "gap_mass", "covered_valid")


def read_study(folder):
    config = read_json(folder / "protocol.json")
    result = read_json(folder / "summary.json")
    if (config["schema"] != "ch4.split_flow.v1" or config["threshold"] != TAU or config["fusion"]
            or result["key"] != digest(config) or config["stages"] != {k: list(v) for k, v in STAGES}):
        raise ValueError("Unexpected study.")
    packets = eligible = 0
    panel = {(a, s): [] for a in ARMS for s in SIGMAS}
    for stage, indices in STAGES:
        scenes = []
        for i in indices:
            r = read_json(folder / f"scene_{i:03d}.json")
            archive = folder / f"public_{i:03d}.npz"
            fingerprint = r.pop("sha256")
            if (r["key"] != result["key"] or r["index"] != i or digest(r) != fingerprint
                    or file_sha(archive) != r["archive"]):
                raise ValueError(f"Invalid scene {i}.")
            check_reference(i, r["cells"], config)
            batches = unpack(archive)
            if len(batches) != len(r["runs"]):
                raise ValueError("Missing evidence.")
            for item in r["runs"]:
                run = digest([r["key"], i, item["arm"], item["sigma"], item["repeat"]])
                if item["run"] != run:
                    raise ValueError("Mismatched run key.")
                b = batches[run]
                if (b.count.shape != (len(b.ends), 4) or b.ends[0] != 8
                        or np.any(np.diff(b.ends) != config["stride"])
                        or np.any(b.count > b.ends[:, None]) or np.any(np.diff(b.count, axis=0) < 0)
                        or np.any(b.valid & b.empty) or np.any(b.lower > b.upper+1e-10)
                        or not np.isfinite([b.lower, b.upper]).all()):
                    raise ValueError("Inconsistent archived hull prefixes.")
                packets += b.count.size
                eligible += int((b.fresh & b.valid).sum())
            scenes.append(r["cells"])
            if stage == "holdout":
                for c in r["cells"]:
                    panel[c["arm"], c["sigma"]].append(c["methods"])
        if mean_by_cell(scenes) != result[stage]:
            raise ValueError(f"Inconsistent summary for {stage}.")
    if (packets, eligible) != (result["packets"], result["eligible"]):
        raise ValueError("Evidence totals differ.")
    return result, panel


def paired(panel):
    draws = np.random.default_rng(SEED).integers(0, len(HOLDOUT), size=(DRAWS, len(HOLDOUT)))
    result = {arm: {} for arm in ARMS}
    for (arm, s), rows in panel.items():
        if len(rows) != len(HOLDOUT):
            raise ValueError("Incomplete matched scene panel.")
        stats = result[arm][str(s)] = {}
        for candidate, reference in CONTRASTS:
            pair = stats[candidate+"-vs-"+reference] = {}
            for metric in POINTS:
                change = np.array([r[candidate][metric]-r[reference][metric] for r in rows])
                pair[metric] = contrast(change, draws)
    return result


def tables(panel):
    points, flows = io.StringIO(newline=""), io.StringIO(newline="")
    p, f = csv.writer(points), csv.writer(flows)
    columns = ("scene", "condition", "sigma_mps", "age")
    p.writerow((*columns, "method", "n", "n5", *POINTS, *EXTRA))
    f.writerow((*columns, *PUBLIC))
    for (arm, s), rows in panel.items():
        for i, row in zip(HOLDOUT, rows):
            for age in ("all", *AGES):
                key = i, arm, s, age
                for name in ("nominal", "CLS_all", *VARIANTS, "public"):
                    m = row[name] if age == "all" else row[name].get("ages", {}).get(age)
                    if m is None:
                        continue
                    if name == "public":
                        f.writerow((*key, *(m[k] for k in PUBLIC)))
                    else:
                        p.writerow((*key, name, m["n"], m["n5"], *(m.get(k) for k in (*POINTS, *EXTRA))))
    return {"points.csv": points.getvalue().encode("utf-8-sig"),
            "flow.csv": flows.getvalue().encode("utf-8-sig")}


def figure(grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "text.color": "#19334b", "font.size": 11, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(12, 7.5))
    fig.text(.04, .94, "单艇参数辨识与公共水流信息", fontsize=19, weight="bold")
    fig.text(.04, .89, "8 个开发留出场景等权平均    /    速度测量噪声 0.005 m/s    /    误差越小越好", color="#44617a")
    names = ("CLS_all", "A", "B", "C")
    labels = ("累计 CLS", "A  统一", "B  两组", "C  三组")
    colors = ("#9aabbc", "#496d91", "#007e77", "#73b7ac")
    for i, (a, field, scale, title) in enumerate([
        (ARMS[0], "v5_mps", 1000, "C0   五步速度误差 (mm/s)"),
        (ARMS[1], "flow_mae", 1000, "C1   水流幅值误差 (mm/s)"),
        (ARMS[5], "nmae", 100, "C5   参数 NMAE (%)")]):
        ax = fig.add_axes([.135+i*.285, .574, .26, .226])
        values = [grid[a][str(NOISE)]["methods"][k][field]*scale for k in names]
        ax.barh(range(4), values, height=.56, color=colors)
        for j, v in enumerate(values):
            ax.text(v+.022*max(values), j, f"{v:.3f}", va="center", fontsize=10.5)
        ax.set_yticks(range(4), labels if i == 0 else [""]*4)
        ax.set_xlim(0, max(values)*1.31)
        ax.set_ylim(3.5, -.5)
        ax.set_xticks([])
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=10)
        ax.tick_params(length=0, pad=10, labelcolor="#274359")
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.text(.04, .485, "满足队友水流区间更窄条件的评分点占比", fontsize=15, weight="bold")
    ax = fig.add_axes([.235, .113, .72, .255])
    groups = [(ARMS[1], NOISE), (ARMS[5], NOISE), (ARMS[1], .01), (ARMS[5], .01)]
    data = np.array([[grid[a][str(s)]["methods"]["public"]["ages"][k]["candidate"] for k in AGES]
                     for a, s in groups])
    cmap = LinearSegmentedColormap.from_list("width", ["#edf4f6", "#8ccfc5", "#00736d"])
    ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=.45)
    for (row, col), value in np.ndenumerate(data):
        ax.text(col, row, f"{100*value:.2f}%", ha="center", va="center",
                color="#ffffff" if value > .33 else "#173347", weight="bold")
    ax.set_xticks(range(3), ["第 8–23 步", "第 24–47 步", "第 48 步及以后"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(4), [f"{a[:2]}   σ = {s:.3f} m/s" for a, s in groups])
    ax.tick_params(length=0, pad=9, labelcolor="#274359")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.04, .035, "C0 为普通工况，C1 仅水流变化，C5 为联合扰动。下图统计可用证据，未模拟传输或融合。", color="#44617a")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=144)
    plt.close(fig)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = args.input.expanduser().resolve()
    target = (folder / "report").resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or target.parent != folder:
        parser.error("Expected a study directly below work/ch4.")
    result, panel = read_study(folder)
    print(f"Checked {result['packets']} public records, {result['eligible']} eligible.")
    if args.execute:
        files = tables(panel)
        files["results.png"] = figure(result["holdout"])
        target.mkdir(exist_ok=True)
        publish(target / "paired.json", dict(key=result["key"], seed=SEED, draws=DRAWS, unit="scene",
                                            definition="first minus second", results=paired(panel)))
        for name, data in files.items():
            path = target / name
            if path.is_file() and path.read_bytes() == data:
                continue
            with path.open("xb") as stream:
                stream.write(data)
        print(target)


if __name__ == "__main__":
    main()
