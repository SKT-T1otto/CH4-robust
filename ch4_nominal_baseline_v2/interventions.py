"""Run frozen single-boat action tests and a common-observation actor saturation panel."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import tarfile
from tempfile import mkdtemp

import torch

from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.checkpoint import read_boundary
from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json
from . import intervention_trace, saturation_panel
from .frozen_replay import read_cohort, v4_replay_registration
from .nominal_selection import SEEDS
from .retrain import SceneCatalog, boundary_identity, load_frozen_policy, read_points


EPOCHS = (20, 80, 200)
PANEL_SOURCE = (2729, 200)
CASES = ((4751, 28, 2), (3733, 8, 3), (3733, 20, 3))


def write_table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize_case(pair):
    summary = {k: pair[k] for k in ("scene", "hull", "receipt_sha256", "comparison")}
    for branch in ("original", "muted"):
        trace = pair[branch]
        rows = trace["rows"]
        result = dict(outcome=trace["outcome"], contacts=rows[-1]["contacts"])
        if pair["hull"] == 2:
            result["approach"] = [dict(step=r["step"], gate=r["gates"][2], prior_y=r["prior_mps2"][1],
                                       residual_y=r["residual_mps2"][1], command_y=r["command_mps2"][1],
                                       clearance_m=r["obstacle0_end_m"]) for r in rows if 32 <= r["step"] <= 36]
        else:
            post = [r for r in rows if r["delivered"]]
            result.update(minimum_distance_m=min(r["step_min_m"] for r in post),
                          final_distance_m=post[-1]["distance_m"], max_hold=max(r["hold"] for r in post))
        summary[branch] = result
    return summary


def plot_follow(rows, path):
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError:
        return None
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2, sharex="col")
    for column, scene in enumerate((8, 20)):
        axes[0, column].set_title(f"Scene {scene:03d}")
        for ax, field, label in zip(axes[:, column], ("distance_m", "relative_speed_mps", "hold"),
                                    ("Boat-target distance (m)", "Relative speed (m/s)", "Consecutive hold steps")):
            for branch in ("original", "muted"):
                series = [r for r in rows if r["scene"] == scene and r["branch"] == branch]
                ax.plot([r["step"]-r["delivery_step"] for r in series], [r[field] for r in series],
                        label=branch, drawstyle="steps-post" if field == "hold" else "default")
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[0, column].axhline(.8, ls="--", c="gray")
        axes[2, column].axhline(5, ls="--", c="gray")
        axes[2, column].set_xlabel("Physical steps since delivery")
    axes[0, 0].legend()
    fig.savefig(path, dpi=150)
    return path.name


def write_report(out, cases, saturation):
    lines = ["# v4 冻结单艇对照", "", "每组从相同初始状态重放。原策略通过原始整场回执核对，"
             "两支在干预前的每一步及干预步的物理起点均通过一致性核对。", "",
             "| 场景 | 分支 | 干预步 | 终止结果 / 步 | 最近目标距离（m） | 最长保持 |",
             "|---|---|---:|---|---:|---:|"]
    for case in cases:
        for key, label in (("original", "原策略"), ("muted", f"{case['hull']} 号艇残差置零")):
            row = case[key]
            outcome = row["outcome"]
            distance = f"{row['minimum_distance_m']:.3f}" if "minimum_distance_m" in row else "—"
            lines.append(f"| {case['scene']:03d} | {label} | {case['comparison']['start_step']} | "
                         f"{outcome['termination']} / {outcome['steps']} | {distance} | {row.get('max_hold', '—')} |")
    lines.extend(["", "## 场景 028 的 2 号艇", "",
                  "| 分支 | 物理步 | y 轴先验 | y 轴残差 | y 轴合成命令（m/s²） | 距原碰撞障碍（m） |",
                  "|---|---:|---:|---:|---:|---:|"])
    collision = next(c for c in cases if c["scene"] == 28)
    for branch in ("original", "muted"):
        for r in collision[branch]["approach"]:
            lines.append(f"| {branch} | {r['step']} | {r['prior_y']:.3f} | {r['residual_y']:.3f} | "
                         f"{r['command_y']:.3f} | {r['clearance_m']:.3f} |")
    lines.extend(["", "## 四艇开门动作分量的饱和比例", "",
                  "各权重使用同一批 2729 第 200 回合训练回放中的动作前观测。分母是有效分量数，"
                  "表内四个值依次对应艇号 0–3。空项表示该组没有开门观测。", "",
                  "| 种子 | 回合 | 交接前 | 交接后 |", "|---:|---:|---|---|"])
    for seed in SEEDS:
        for episode in EPOCHS:
            columns = []
            for phase in ("pre_handoff", "post_handoff"):
                group = [r for r in saturation if (r["seed"], r["episode"], r["phase"]) == (seed, episode, phase)]
                columns.append(" / ".join("—" if r["fraction"] is None else f"{100*r['fraction']:.1f}%"
                                          for r in sorted(group, key=lambda v: v["hull"])))
            lines.append(f"| {seed} | {episode} | {columns[0]} | {columns[1]} |")
    (out/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(study, execute=False):
    study = Path(study).resolve()
    if not (study/"study.json").is_file():
        raise ValueError(f"Missing study.json under {study}. Use the original Linux v4 RUN directory.")
    torch.set_num_threads(1)
    plan = read_json(study/"study.json")
    if plan != v4_replay_registration():
        raise ValueError("Original v4 nominal protocol and source identity required.")
    catalog = SceneCatalog()
    study_hash = digest(plan)
    points = read_points(study, study_hash, 200)
    keys = [(s, e) for s in SEEDS for e in EPOCHS]
    for seed, episode in keys:
        point = points.get((seed, episode))
        if point is None:
            raise ValueError(f"Missing validation point for seed {seed}, ep {episode}.")
        directory = (study/point["checkpoint"]).resolve()
        if not directory.is_relative_to(study) or not all((directory/f).is_file() for f in ("committed.json","state.pt")):
            raise ValueError(f"Missing original checkpoint for {seed}/{episode} under {directory}.")
        if file_sha(directory/"committed.json") != point["marker_sha256"]:
            raise ValueError(f"Checkpoint marker changed for {seed}/{episode}.")
    receipts = {s: read_cohort(study/f"seed_{s}/validation/ep_0200", study_hash, points[s,200]["weights_sha256"],
                               catalog) for s in {case[0] for case in CASES}}
    print("Checked 9 checkpoint markers and both v4 reference cohorts. 3 paired cases, no training.", flush=True)
    if not execute:
        return
    root = ROOT/"work/ch4/frozen_interventions"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(dir=root, prefix=study.name+"_"))
    print(f"Results directory: {out}", flush=True)
    cases, follow = [], []
    for seed in dict.fromkeys(s for s, _, _ in CASES):
        policy = load_frozen_policy(study, points[seed,200], seed, catalog, boundary_identity(plan, seed))
        for s, scene, hull in CASES:
            if s != seed:
                continue
            print(f"Pair: seed {s}, ep 200, scene {scene:03d}, hull {hull}", flush=True)
            pair = intervention_trace.run_pair(catalog, scene, policy, hull, receipts[s][scene])
            pair["weights_sha256"] = policy.verify_frozen()
            with gzip.open(out/f"scene_{scene:03d}.json.gz", "wt", encoding="utf-8") as stream:
                json.dump(pair, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            case = summarize_case(pair)
            print(f"  matched {case['comparison']['identical_prior_steps']} prefix steps; "
                  f"muted: {case['muted']['outcome']['termination']} at {case['muted']['outcome']['steps']}", flush=True)
            cases.append(case)
            if hull == 3:
                for branch in ("original", "muted"):
                    for row in pair[branch]["rows"]:
                        if row["delivered"]:
                            follow.append(dict(scene=scene, branch=branch, **{k: row[k] for k in
                                ("step", "delivery_step", "distance_m", "step_min_m", "step_max_m", "relative_speed_mps", "hold")}))
    write_table(out/"follow.csv", follow)
    figure = plot_follow(follow, out/"follow.png")
    print("Reading the common training observation panel (2729, ep 200).", flush=True)
    source = points[PANEL_SOURCE]
    state = read_boundary(study/source["checkpoint"], boundary_identity(plan, PANEL_SOURCE[0]))
    if (state["run_seed"], state["completed_episodes"]) != PANEL_SOURCE:
        raise ValueError("Wrong training observation source.")
    panel = saturation_panel.fixed_panel(state["replay"], catalog)
    del state
    saturation, by_scene = [], []
    for s, e in keys:
        print(f"Noise-free actor outputs: seed {s}, ep {e}", flush=True)
        policy = load_frozen_policy(study, points[s,e], s, catalog, boundary_identity(plan, s))
        overall, detail = saturation_panel.measure(policy, panel)
        policy.verify_frozen()
        saturation.extend(dict(seed=s, episode=e, **r) for r in overall)
        by_scene.extend(dict(seed=s, episode=e, **r) for r in detail)
    write_table(out/"saturation.csv", saturation)
    write_table(out/"saturation_by_scene.csv", by_scene)
    summary = dict(schema="ch4.nominal.single_hull_frozen_replay.v1", study_sha256=study_hash, cases=cases,
                   matched_original_receipts=len(cases), training_updates=0, saturation_abs_threshold=.99,
                   panel=dict(source_seed=PANEL_SOURCE[0], source_episode=PANEL_SOURCE[1], sha256=panel["sha256"],
                              steps=panel["steps"], scenes=len(panel["scenes"])), plot=figure,
                   weights={f"{s}_{e}": points[s,e]["weights_sha256"] for s,e in keys},
                   diagnostic_sources={p.name: file_sha(p) for p in
                       (Path(__file__), Path(intervention_trace.__file__), Path(saturation_panel.__file__))})
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    write_report(out, cases, saturation)
    packed = out.with_name(out.name+".tar.gz")
    with tarfile.open(packed, "x:gz") as archive:
        for path in sorted(out.iterdir()):
            archive.add(path, arcname=path.name)
    print(f"File to transfer: {packed}", flush=True)
    return packed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path, help="original v4 nominal training RUN with checkpoints")
    parser.add_argument("--execute", action="store_true", help="run the frozen comparisons; default verifies inputs")
    args = parser.parse_args()
    run(args.study.expanduser(), args.execute)
