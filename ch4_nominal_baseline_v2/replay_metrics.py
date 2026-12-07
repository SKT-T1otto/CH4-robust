"""Measurements for the two frozen v4 replay diagnostics (no policy updates)."""
import math

import numpy as np


def box_distances(positions, boxes):
    """Euclidean point-to-nearest closed collision box, in metres."""
    if not boxes:
        return [None] * len(positions)
    centers = np.array([box["center"] for box in boxes], dtype=float)
    halves = np.array([box["size"] for box in boxes], dtype=float) / 2
    offsets = np.maximum(np.abs(np.asarray(positions)[:, None, :] - centers) - halves, 0.)
    return np.linalg.norm(offsets, axis=2).min(axis=1).tolist()


def separation_events(left, right, tolerance=1e-6):
    """Compare equal physical steps until either run terminates; retain simultaneous first movers."""
    events = {}
    for a, b in zip(left, right):
        if a["step"] != b["step"]:
            raise ValueError("unaligned physical steps")
        for field, threshold in (("applied", 0.), ("end_m", tolerance)):
            if field in events:
                continue
            delta = np.linalg.norm(np.asarray(a[field]) - b[field], axis=1)
            hulls = np.flatnonzero(delta > threshold)
            if hulls.size:
                details = []
                for hull in hulls.tolist():
                    pair = [{key: row[key][hull] for key in
                             ("actor", "gate", "applied", "residual_mps2", "command_mps2",
                              "start_m", "end_m", "clearance_before_m", "clearance_after_m")}
                            for row in (a, b)]
                    details.append(dict(hull=hull, delta_norm=float(delta[hull]), left=pair[0], right=pair[1]))
                events[field] = dict(step=a["step"], hulls=details)
    return dict(common_steps=min(len(left), len(right)), position_tolerance_m=tolerance,
                first_applied_difference=events.get("applied"), first_position_difference=events.get("end_m"))


def collision_approaches(reference, learned, boxes, tolerance=1e-6):
    """Track the particular hull and obstacle named by the native first-hit record."""
    approaches = []
    for hit in learned[-1]["collision_records"]:
        hull, obstacle = hit["agent_id"], hit["obstacle_id"]
        box = boxes[obstacle]
        history = []
        first_offset = first_closer = None
        for d2, row in zip(reference, learned):
            if d2["step"] != row["step"]:
                raise ValueError("unaligned collision comparison")
            start = row["start_m"][hull]
            a, b = row["end_m"][hull], d2["end_m"][hull]
            pre, post, base = box_distances([start, a, b], [box])
            offset = float(np.linalg.norm(np.subtract(a, b)))
            sample = dict(step=row["step"], position_difference_m=offset, obstacle_before_m=pre,
                          obstacle_after_m=post, d2_obstacle_after_m=base, actor=row["actor"][hull],
                          gate=row["gate"][hull], applied=row["applied"][hull],
                          residual_mps2=row["residual_mps2"][hull])
            history.append(sample)
            if first_offset is None and offset > tolerance:
                first_offset = sample
            if first_closer is None and base - post > tolerance:
                first_closer = sample
        approaches.append(dict(native_hit=hit, first_hull_divergence=first_offset,
                               first_closer_to_hit_box_than_d2=first_closer, final_five_paired_steps=history[-5:]))
    return approaches


def same_input_actions(trace, reference, alternative):
    """Evaluate both actors on exactly the same observed inputs and gates from one rollout."""
    original, other, gates = [], [], []
    for row in trace:
        obs = np.asarray(row["observations"], dtype=np.float32)
        a, b = [np.concatenate([v.numpy() for v in p.step(obs, explore=False)])
                for p in (reference, alternative)]
        np.testing.assert_array_equal(a, row["actor"])
        original.append(a)
        other.append(b)
        gates.append(row["gate"])
    a, b, gates = np.array(original), np.array(other), np.array(gates, dtype=bool)
    results = []
    for hull in range(4):
        active = gates[:, hull]
        left, right = a[active, hull], b[active, hull]
        diff = np.abs(left - right)
        results.append(dict(hull=hull, gate_open_steps=int(active.sum()),
                            raw_max_abs_difference=float(np.abs(a[:, hull] - b[:, hull]).max()),
                            open_mean_abs_difference=float(diff.mean()) if diff.size else None,
                            open_max_abs_difference=float(diff.max()) if diff.size else None,
                            reference_open_fraction_abs_ge_099=float((np.abs(left) >= .99).mean()) if diff.size else None,
                            alternative_open_fraction_abs_ge_099=float((np.abs(right) >= .99).mean()) if diff.size else None))
    return results


def timeout_summary(rows, required_hold, radius):
    """Conservative time-budget test and directly observed contacts, exits and hold resets."""
    first, last = rows[0], rows[-1]
    if (first["step"] != first["delivery_step"] or
            [r["step"] for r in rows] != list(range(first["step"], last["step"] + 1))):
        raise ValueError("incomplete post-delivery trace")

    # If even the speed-limited reachable set cannot meet the true target for
    # H+1 successive endpoints, H whole steps inside the radius are impossible.
    # Passing this necessary test does not guarantee a feasible obstacle-free trajectory.
    feasible_run = max_feasible_run = 0
    for distance in [first["start_distance_m"], *(r["reachable_distance_lower_bound_m"] for r in rows)]:
        feasible_run = feasible_run + 1 if distance <= radius + 1e-5 else 0
        max_feasible_run = max(max_feasible_run, feasible_run)
    budget_impossible = max_feasible_run < required_hold + 1
    contacts = [r for r in rows if r["step_min_m"] <= radius]
    exits = sum(r["exits"] for r in rows)
    resets = sum(a["hold"] > 0 and b["hold"] == 0 for a, b in zip(rows, rows[1:]))
    if budget_impossible:
        diagnosis = "insufficient_time_even_at_speed_limit"
    elif not contacts:
        diagnosis = "never_reached_radius"
    elif exits >= 2:
        diagnosis = "repeated_exits"
    elif last["step"] - contacts[0]["step"] + 1 < required_hold:
        diagnosis = "first_contact_in_final_incomplete_window"
    elif exits:
        diagnosis = "contact_then_exit"
    else:
        diagnosis = "contact_without_completed_hold"
    return dict(diagnosis=diagnosis, found_step=first["found_step"], delivery_step=first["step"],
                last_step=last["step"], available_physical_steps=len(rows),
                distance_at_delivery_m=first["start_distance_m"], minimum_distance_m=min(r["step_min_m"] for r in rows),
                final_distance_m=last["end_distance_m"], first_contact_step=contacts[0]["step"] if contacts else None,
                contact_steps=len(contacts), entries=sum(r["entries"] for r in rows), exits=exits,
                max_consecutive_hold=max(r["hold"] for r in rows), hold_resets=resets,
                insufficient_time_even_at_speed_limit=budget_impossible)


def reachable_distance(start, target, elapsed_seconds, vmax_xy, vmax_z):
    """Lower bound on distance to target after t seconds from the delivery position."""
    displacement = np.asarray(target) - start
    xy = max(0., np.linalg.norm(displacement[:2]) - elapsed_seconds * vmax_xy)
    z = max(0., abs(displacement[2]) - elapsed_seconds * vmax_z)
    return math.hypot(xy, z)


def _portable_plot(traces, path, radius, required_hold):
    """A standalone vector plot for headless training environments without Matplotlib."""
    height = 65 + 195 * len(traces)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#193344">',
           '<text x="55" y="26" font-size="17">3733 / ep 200: distance to target and consecutive hold</text>',
           '<text x="55" y="48">Blue: endpoint distance (m). Green: native hold counter. Dashed: capture threshold. X: steps since delivery.</text>']
    for i, (index, rows) in enumerate(sorted(traces.items())):
        top, bottom = 92 + i * 195, 216 + i * 195
        svg.append(f'<text x="55" y="{top-12}">Scene {index:03d} / delivery step {rows[0]["step"]}</text>')
        distances = [rows[0]["start_distance_m"], *[r["end_distance_m"] for r in rows]]
        holds = [0, *[r["hold"] for r in rows]]
        for left, width, series, ymax, threshold, color, stairs in (
                (55, 625, distances, max(1, math.ceil(max(distances))), radius, "#236b8e", False),
                (758, 320, holds, required_hold, required_hold, "#176f60", True)):
            svg.append(f'<path d="M {left},{top} V {bottom} H {left+width}" fill="none" stroke="#86969e"/>')
            for v in sorted({0, ymax, threshold}):
                y = bottom - v / ymax * (bottom - top)
                svg.append(f'<text x="{left-6}" y="{y+4:.2f}" text-anchor="end">{v:g}</text>')
                if v == threshold:
                    svg.append(f'<path d="M {left},{y:.2f} h {width}" stroke="#b74b30" stroke-dasharray="5 4"/>')
            coords = []
            for t, value in enumerate(series):
                x = left + width * t / len(rows)
                y = bottom - value / ymax * (bottom - top)
                if t and stairs:
                    coords.append(f"{x:.2f},{previous_y:.2f}")
                coords.append(f"{x:.2f},{y:.2f}")
                previous_y = y
            svg.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2"/>')
            for tick in sorted({0, len(rows)//2, len(rows)}):
                x = left + width * tick / len(rows)
                svg.append(f'<text text-anchor="middle" x="{x:.2f}" y="{bottom+20}">{tick}</text>')
    path.write_text("\n".join([*svg, "</g></svg>"]), encoding="utf-8")
    return path


def plot_timeouts(traces, path, radius, required_hold):
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        return _portable_plot(traces, path.with_suffix(".svg"), radius, required_hold)
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(len(traces), 2, figsize=(12, 2.25 * len(traces)), squeeze=False,
                             constrained_layout=True, gridspec_kw={"width_ratios": [2, 1]})
    for (index, rows), (distance, counter) in zip(sorted(traces.items()), axes):
        x = np.arange(len(rows) + 1)
        start = rows[0]["start_distance_m"]
        distance.plot(x, [start] + [r["end_distance_m"] for r in rows], color="#236b8e", label="Endpoint distance")
        distance.fill_between(x[1:], [r["step_min_m"] for r in rows], [r["step_max_m"] for r in rows],
                              color="#6aa7bd", alpha=.35, label="Within-step min/max")
        distance.axhline(radius, color="#b74b30", ls="--", label=f"{radius:g} m radius")
        distance.set_title(f"Scene {index:03d}   |   delivery on step {rows[0]['step']}   |   {len(rows)} steps available",
                           loc="left", fontsize=10)
        distance.set_ylabel("Distance (m)")
        distance.set_ylim(bottom=0)
        counter.step(x, [0] + [r["hold"] for r in rows], where="post", color="#176f60")
        counter.axhline(required_hold, color="#b74b30", ls="--")
        counter.set_ylabel("Consecutive hold")
        counter.set_yticks(range(required_hold + 1))
        counter.set_ylim(-.2, required_hold + .3)
        for ax in (distance, counter):
            ax.set_xlim(0, len(rows))
            ax.grid(alpha=.2)
    axes[0, 0].legend(loc="best", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Physical steps since delivery (0 = start of delivery step)")
    fig.suptitle("Seed 3733  |  Episode 200  |  Post-handoff timeouts")
    fig.savefig(path, dpi=155)
    plt.close(fig)
    return path


def write_report(summary, path):
    lines = ["# v4 冻结回放", "", "八次回放均与原运行的逐场回执完整匹配。艇号从 0 开始，执行艇为 3。",
             "", "## 场景 028", ""]
    for name, record in summary["first_differences"].items():
        position = record["first_position_difference"]
        action = record["first_applied_difference"]
        moved = ("无大于 1 微米的位置差" if position is None else
                 f"第 {position['step']} 步发生位置分离，艇号 {[r['hull'] for r in position['hulls']]}")
        applied = "无差异" if action is None else f"第 {action['step']} 步"
        lines.append(f"- {name} 在共同的 {record['common_steps']} 步中，门控后动作首次差异为{applied}，{moved}。")
    lines += ["", "| 权重 | 碰撞艇 / 障碍 | 碰撞步 | 该艇首次偏离 D2 步 | 首次比 D2 更靠近该障碍的步 | 撞前步首到该障碍距离 |",
              "|---|---|---:|---:|---:|---:|"]
    for name, cases in summary["approaches_to_hit_box"].items():
        for case in cases:
            hit = case["native_hit"]
            last = case["final_five_paired_steps"][-1]
            first = case["first_hull_divergence"] or {}
            closer = case["first_closer_to_hit_box_than_d2"] or {}
            lines.append(f"| {name} | {hit['agent_id']} / {hit['obstacle_id']} | {last['step']} | "
                         f"{first.get('step', '—')} | {closer.get('step', '—')} | {last['obstacle_before_m']:.5f} m |")
    lines += ["", "首次偏离表示同一步末的位置出现差异。要定位与碰撞直接相关的动作，可对照 summary.json 中该艇偏离时和撞前五步的 Actor 输出、动作门及残差。",
              "", "### 同一观测下的动作差", "",
              "两套 Actor 分别读取同一条轨迹上的四艇观测。各分量归一化到 [−1, 1]，表内仅统计动作门打开的步。",
              "", "| 观测来源 | 艇号 | 开门步数 | 分量平均绝对差 | 分量最大绝对差 | 原策略分量绝对值 ≥0.99 占比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, cases in summary["same_observation_actions"].items():
        for case in cases:
            diffs = "— | — | —"
            if case["gate_open_steps"]:
                diffs = (f"{case['open_mean_abs_difference']:.6g} | {case['open_max_abs_difference']:.6g} | "
                         f"{case['reference_open_fraction_abs_ge_099']:.1%}")
            lines.append(f"| {name} | {case['hull']} | {case['gate_open_steps']} | {diffs} |")
    labels = dict(insufficient_time_even_at_speed_limit="收到目标时剩余时间已不足",
                  never_reached_radius="全程未触圈", repeated_exits="反复出圈",
                  first_contact_in_final_incomplete_window="首次触圈时剩余不足五步",
                  contact_then_exit="触圈后出圈一次", contact_without_completed_hold="触圈但未保持满五步")
    lines += ["", "## 3733，第 200 回合的交接后超时", "",
              "| 场景 | 发现步 | 收到步 | 可用步数 | 交接距离 m | 最小距离 m | 终止距离 m | 出圈次数 | 最大连续保持步数 | 诊断 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for scene, d in summary["timeout_diagnoses"].items():
        lines.append(f"| {scene:03d} | {d['found_step']} | {d['delivery_step']} | {d['available_physical_steps']} | "
                     f"{d['distance_at_delivery_m']:.3f} | {d['minimum_distance_m']:.3f} | {d['final_distance_m']:.3f} | "
                     f"{d['exits']} | {d['max_consecutive_hold']} | {labels[d['diagnosis']]} |")
    lines += ["", "交接按接收事件所在物理步的步首计，可用步数包括该步。0.8 m 半径按步内实际目标反弹路径计算。",
              "只有在忽略障碍与加速时间、允许从交接位置立即达到水平和垂向速度上限后，仍找不到连续五个整步所需的六个可达端点，才判为交接时已来不及。其余场景按实测触圈和出圈情况描述。",
              "", "距离与保持计数图见 handoff_timeouts 图件，逐步数值见 handoff_timeouts.csv。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
