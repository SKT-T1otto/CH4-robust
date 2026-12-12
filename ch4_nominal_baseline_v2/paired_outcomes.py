"""Count matched terminal outcomes against the same scene's nominal run."""
import csv
import io


CONDITIONS = ("nominal", "vehicle_only", "current_only", "combined")
LABELS = {"nominal": "普通工况", "vehicle_only": "仅推力和水阻", "current_only": "仅水流", "combined": "两者叠加"}
OUTCOMES = ("success", "pre_collision", "post_collision", "pre_timeout", "post_timeout")


def terminal_label(reason, terminal_step, delivery_step):
    if delivery_step is not None and not 1 <= delivery_step <= terminal_step:
        raise ValueError("First target delivery must fall within the physical mission.")
    if reason == "success" and delivery_step is not None:
        return "success"
    if reason not in ("obstacle_collision", "timeout"):
        raise ValueError(f"Unexpected terminal outcome or success without delivery: {reason}")
    phase = "pre" if delivery_step is None else "post"
    return phase + ("_collision" if reason == "obstacle_collision" else "_timeout")


def compare(pairs):
    result = {}
    for condition in CONDITIONS:
        matrix = {origin: dict.fromkeys(OUTCOMES, 0) for origin in OUTCOMES}
        for pair in pairs:
            runs = pair["runs"]
            matrix[runs["nominal"]["outcome"]][runs[condition]["outcome"]] += 1
        totals = {outcome: sum(row[outcome] for row in matrix.values()) for outcome in OUTCOMES}
        new = {outcome: matrix["success"][outcome] for outcome in OUTCOMES[1:]}
        recovered = sum(matrix[outcome]["success"] for outcome in OUTCOMES[1:])
        result[condition] = dict(pairs=len(pairs), totals=totals, new_failures=new, recovered=recovered,
                                 nominal_successes=sum(matrix["success"].values()), transitions=matrix)
    return result


def summary(pairs):
    keys = {(p["seed"], p["source"]["scenario_id"]) for p in pairs}
    if not pairs or len(keys) != len(pairs):
        raise ValueError("Expected distinct seed/scene pairs.")
    seeds = sorted({p["seed"] for p in pairs})
    return dict(pooled=compare(pairs), by_seed={str(s): compare([p for p in pairs if p["seed"] == s])
                                                for s in seeds})


def case_csv(pairs):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("seed", "episode", "scene", "scenario_seed", "physical_fingerprint", "condition",
                     "nominal_outcome", "outcome", "found_step", "first_delivery_step", "terminal_step",
                     "collision_boats", "beta_m_per_s", "drag_per_boat", "thrust_per_boat"))
    for pair in pairs:
        src, runs = pair["source"], pair["runs"]
        for condition in CONDITIONS:
            run, params = runs[condition], pair["parameters"][condition]
            writer.writerow((pair["seed"], pair["episode"], src["scenario_id"], src["scenario_seed"],
                             src["physical_fingerprint"], condition, runs["nominal"]["outcome"], run["outcome"],
                             run["found_step"], run["delivery_step"], run["steps"], run["collision_boats"],
                             params["beta"], params["drag"], params["thrust"]))
    return stream.getvalue()


def markdown(result, pairs):
    unique_scenes = {p["source"]["scenario_id"] for p in pairs}
    lines = ["# v5 MADDPG 同场景冻结回放", "",
             f"第 {pairs[0]['episode']} 回合。{len(unique_scenes)} 个失配开发场景，训练种子 " +
             "、".join(result["by_seed"]) + "。每个种子和场景均运行四种工况。",
             "", "普通水流幅值为 0.10 m/s，偶数和奇数场景分别使用 0.05 和 0.15 m/s 的扰动幅值。"
             "单因素组和叠加组复用同一组水流和四艇参数。", "",
             "新增失败指同一权重在同一场景由普通工况成功变为受扰失败。恢复指普通工况失败、受扰后成功。"
             "阶段按执行艇首次实际收到目标消息划分，收到消息当步的物理终止归入交接后。", ""]
    for name, table in [("跨种子汇总", result["pooled"]), *[(f"种子 {s}", r) for s, r in result["by_seed"].items()]]:
        lines.extend([f"## {name}", "", "| 工况 | 成功/回放 | 新增交接前碰撞 | 新增交接后碰撞 | 新增交接前超时 | 新增交接后超时 | 恢复成功 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for condition, counts in table.items():
            new = counts["new_failures"]
            cells = [LABELS[condition], f"{counts['totals']['success']}/{counts['pairs']}",
                     *(str(new[k]) for k in OUTCOMES[1:]), str(counts["recovered"])]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["## 新增失败的阶段", ""])
    for condition in CONDITIONS[1:]:
        new = result["pooled"][condition]["new_failures"]
        parts = []
        for kind, label in (("collision", "碰撞"), ("timeout", "超时")):
            pre, post = new["pre_" + kind], new["post_" + kind]
            stage = "交接前较多" if pre > post else "交接后较多" if post > pre else "两阶段相同"
            parts.append(f"新增{label} {pre + post} 场（交接前 {pre}、交接后 {post}，{stage}）"
                         if pre + post else f"未观察到新增{label}")
        lines.append(f"- {LABELS[condition]}，" + "，".join(parts) + "。")
    # The same physical scene can contribute a case under more than one seed or condition.
    lines.extend(["", "各工况分别与普通工况配对。同一场景在多个种子或工况下可重复出现。"
                  "完整的失败类型转换和各类终止总数见 summary.json，逐场核对见 cases.csv。", ""])
    return "\n".join(lines)
