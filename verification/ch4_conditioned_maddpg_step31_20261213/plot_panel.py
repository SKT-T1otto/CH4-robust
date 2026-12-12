"""Regenerate the Windows four-case development plate from the verified CSV files."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]/"work/ch4/conditioned_step31_win_2729"
INK, GREY = "#132d43", "#51687c"
COLORS = {"success": ("#e0f4ec", "#086750"), "collision": ("#fce9e5", "#a33529"),
          "timeout": ("#fff1d7", "#875109")}
LABELS = {"success": "成功", "pre_collision": "前碰撞", "post_collision": "后碰撞",
          "pre_timeout": "前超时", "post_timeout": "后超时"}
SECTIONS = [("nominal", "普通工况"), ("vehicle_only", "推力和水阻"),
            ("current_only", "水流扰动"), ("combined", "联合扰动")]
HEADER = [("none", "无条件"), ("point", "点估计"), ("full", "完整信息")]
FONTS = [FontProperties(fname="C:/Windows/Fonts/msyh"+suffix+".ttc") for suffix in ("", "bd")]


def rows(name):
    with (RUN/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def chart():
    table = {(r["condition"], r["mode"]): r for r in rows("metrics.csv")}
    cases = {(r["condition"], r["mode"], int(r["index"])): r for r in rows("cases.csv")}
    if len(cases) != 48 or len(table) != 12:
        raise ValueError("Expected the complete four-case plate")
    fig = plt.figure(figsize=(13.4, 9.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1340), ylim=(920, 0))
    ax.axis("off")

    def text(x, y, value, size=11, color=INK, bold=False, align="center"):
        ax.text(x, y, value, fontproperties=FONTS[int(bold)], fontsize=size,
                color=color, ha=align, va="center")

    text(42, 42, "参数条件化 MADDPG 的四工况配对结果", 20, bold=True, align="left")
    text(43, 82, "种子 2729    /    每组训练 512 个团队步    /    130 轮更新    /    48 场无探索回放", 11,
         GREY, align="left")
    text(1298, 44, "第四章    工作二    STEP 3.1", 11, GREY, bold=True, align="right")
    ax.plot([42, 1298], [107, 107], lw=1, color="#c7d5dc")
    for x, name in zip((110, 259, 429, 589, 749, 909, 1055, 1160, 1260),
                       ("工况", "Critic 条件", "场景 000", "场景 001", "场景 002", "场景 003",
                        "成功", "平均回报", "最低 25%")):
        text(x, 135, name, 11, GREY, True)
    for j, (c, label) in enumerate(SECTIONS):
        y = 181+j*162
        text(110, y+47, label, 12, INK, True)
        for k, (m, name) in enumerate(HEADER):
            h = y+47*k
            text(207, h, f"{m}   {name}", 10.5, INK, align="left")
            for i in range(4):
                x = 429+i*160
                v = cases[c, m, i]
                outcome = v["outcome"]
                bg, fg = COLORS[outcome.split("_")[-1]]
                ax.add_patch(FancyBboxPatch((x-76, h-20), 152, 40,
                             boxstyle="round,pad=0,rounding_size=5", facecolor=bg, lw=0))
                text(x-66, h, LABELS[outcome], 10, fg, True, "left")
                text(x+65, h, f"{float(v['team_return']):.3f}", 10.5, fg, align="right")
            summary = table[c, m]
            text(1055, h, f"{summary['success']} / 4", 11, bold=True)
            text(1160, h, f"{float(summary['mean_return']):.3f}", 11)
            text(1260, h, f"{float(summary['low25_return']):.3f}", 11)
        ax.plot([42, 1298], [y+128, y+128], lw=.75, color="#cad8de")
    text(43, 835, "色块中的数字为整场未折扣团队回报。前、后分别表示执行艇首次收到目标消息前、收到消息当步及之后。",
         10.8, GREY, align="left")
    text(43, 872, "每工况只有 4 场，最低 25% 只包含其中回报最低的 1 场。结果用于筛查策略差异，尚不能证明泛化或收敛。",
         10.8, GREY, align="left")
    with (HERE/"paired_panel.png").open("xb") as f:
        fig.savefig(f, dpi=125, format="png", metadata={"Software": "CH4 paired pilot"})
    plt.close(fig)


if __name__ == "__main__":
    chart()
