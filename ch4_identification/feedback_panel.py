"""Complete the exploratory full-schedule control on the two remaining scene groups."""
import argparse
from collections import Counter
import csv
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import feedback_control as control
from .feedback_study import FIELDS, OUTPUT, STAGES, load_scene, originals, protocol
from .study import collapse_repeats, observations


def panel(folder):
    plan, config = protocol()
    domain = control.Domain.from_plan(plan)
    key = digest(config)
    fixed = read_json(folder / "report/local_control.json")
    if (fixed["key"] != key or fixed["script"] != file_sha(Path(control.__file__))
            or read_json(folder / "protocol.json") != config):
        raise ValueError("Control or main protocol changed.")
    archive = {s["index"]: s["cells"] for s in fixed["scenes"]}
    if set(archive) != set(control.HOLDOUT):
        raise ValueError("Invalid control receipts.")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(("stage", "scene", "condition", "sigma_mps", "route", "method", *FIELDS))
    runs = 0
    for stage, indices in STAGES:
        for i in indices:
            ref, batches = originals(i, config)
            earlier = load_scene(folder, i, key, ref)
            if i in archive:
                cells = archive[i]
            else:
                count, rows = Counter(), []
                for _, arm, sigma, data, truth in observations(control.DEFAULT_RUN, plan, [i], control.REPEATS):
                    batch = batches[arm, sigma, count[arm, sigma]]
                    count[arm, sigma] += 1
                    m = control.evaluate(data, truth, batch, domain, sigma, config["factor"][str(sigma)])
                    rows.append(dict(arm=arm, sigma=sigma, methods=m))
                if len(rows) != len(batches):
                    raise ValueError("Missing measurements.")
                cells = collapse_repeats(rows)
            runs += len(batches)
            current = {(c["arm"], c["sigma"]): c["methods"] for c in cells}
            if len(current) != len(earlier):
                raise ValueError("Incomplete scene.")
            for row in earlier:
                arm, sigma = row["arm"], row["sigma"]
                m = current[arm, sigma]
                for r in control.ROUTES:
                    base = r+"_point"
                    if any(not np.isclose(m[base][k], row["methods"][base][k], atol=1e-12, rtol=1e-10)
                           for k in FIELDS):
                        raise ValueError("Different point scores.")
                    methods = {t: row["methods"][r+"_"+t] for t in ("local", "step42", "feedback", "point")}
                    methods.update({t: m[r+"_"+t] for t in ("solo", "cooperative", "mirrored", "mirrored_point")})
                    for name, value in methods.items():
                        writer.writerow((stage, i, arm, sigma, r, name, *(value[k] for k in FIELDS)))
            print(f"{stage} {i:03d} controls verified.", flush=True)
    if runs != read_json(folder / "summary.json")["runs"]:
        raise ValueError("Different panel size.")
    return buf.getvalue().encode("utf-8-sig")


def gains(data):
    """Describe the full panel separately from the original holdout comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    cases = {(r["route"], r["method"], int(r["scene"])): r for r in reader
             if r["condition"] == "C5_combined" and float(r["sigma_mps"]) == .005}

    def values(route, tag, metric):
        return np.array([float(cases[route, tag, i][metric]) for i in range(24)])

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "text.color": "#173146", "font.size": 11, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(11.6, 6.15))
    fig.text(.048, .9, "联合扰动下，队友水流信息带来了多少额外改善？", weight="bold", fontsize=18)
    fig.text(.048, .829, "补充对照   /   24 个开发场景等权   /   测量噪声 0.005 m/s   /   各艇在本艇数据有效时都做单点重估", color="#466179")
    colors = ("#346e9d", "#008171")
    for j, (tag, title) in enumerate([("step42", "相对 Step 4.2 的总降幅"), ("solo", "相对单艇重估的额外降幅")]):
        ax = fig.add_axes([.18+j*.43, .225, .347, .497])
        ax.set_title(title, weight="bold", fontsize=13, loc="left", pad=13)
        for i, r in enumerate(control.ROUTES):
            ys = np.arange(3) + (i-.5)*.34
            vals = [1.-values(r, "cooperative", k).mean()/values(r, tag, k).mean() for k in control.ENDPOINTS[:3]]
            ax.barh(ys, vals, height=.28, color=colors[i], label=r)
            for y, x in zip(ys, vals):
                ax.annotate(f"{x:.2%}" if j == 0 else f"{x:.3%}", xy=(x, y), xytext=(6, 0),
                            textcoords="offset points", va="center", weight="bold", color=colors[i])
        ax.set_xlim(0., .61 if j == 0 else .0187)
        ax.set_ylim(2.47, -.47)
        ax.set_yticks(range(3), ["水阻倍率误差", "推力倍率误差", "五步速度误差"] if j == 0 else [""]*3)
        ax.tick_params(length=0, pad=12)
        xticks = [0, .15, .30, .45] if j == 0 else [0, .005, .01, .015]
        ax.set_xticks(xticks, [f"{x:.0%}" if j == 0 else f"{x:.1%}" for x in xticks],
                      color="#466179", fontsize=9.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color="#d9e3eb")
        ax.set_axisbelow(True)
        if j == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(-.04, -.345), frameon=False, ncol=2)
    fig.text(.54, .074, "两图的参照和横轴刻度不同，降幅不能直接相减。", color="#466179")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    plt.close(fig)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=OUTPUT, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = args.input.expanduser().resolve()
    report = (folder / "report").resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or report.parent != folder:
        parser.error("Use a feedback report inside work/ch4.")
    if args.execute:
        data = panel(folder)
        path = report / "all_scenes.csv"
        if not path.exists() or path.read_bytes() != data:
            with path.open("xb") as stream:
                stream.write(data)
        print(path)
        chart = report / "gains.png"
        image = gains(data)
        if not chart.exists() or chart.read_bytes() != image:
            with chart.open("xb") as stream:
                stream.write(image)
        print(chart)


if __name__ == "__main__":
    main()
