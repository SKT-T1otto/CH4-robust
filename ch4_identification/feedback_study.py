"""Step 4.3. Frozen receiver-side hull feedback from the Step 4.2 interval."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import adaptive, differentiated, fusion_study as step42, hull_feedback
from .benchmark import PRIOR, SIGMAS, STRIDE, score
from .collect import ARMS, DEFAULT_RUN, ROOT
from .estimators import Domain, conditional_set
from .flow_fusion import TOL, combine, replay_inbox
from .hull_feedback import EPS, MODES, refit
from .split_flow_study import FIELDS, NOISE, REPEATS, STAGES, TAU, summary
from .study import collapse_repeats, mean_by_cell, observations


ROUTES = ("B", "profile_shared")
OUTPUT = DEFAULT_RUN.with_name(DEFAULT_RUN.name + "_feedback")
PARENT = ROOT / "verification/ch4_motion_identification_step42_20261212/FILES.json"
ENDPOINTS = ("drag_mae", "thrust_mae", "v5_mps", "v1_mps")
TAGGED = ("local", "step42", *MODES, "reflected42", "reflected43")


def protocol():
    plan, old = step42.protocol()
    if read_json(step42.OUTPUT / "protocol.json") != old:
        raise ValueError("Step 4.2 protocol, data or implementation changed.")
    parent = read_json(PARENT)
    for path in (step42.OUTPUT / "protocol.json", *step42.OUTPUT.glob("scene_*.json")):
        if file_sha(path) != parent["files"][path.relative_to(ROOT).as_posix()]["sha256"]:
            raise ValueError(f"Step 4.2 receipt differs from its frozen manifest at {path}.")
    info = dict(schema="ch4.hull_feedback.v1", parent=file_sha(PARENT), step42=digest(old),
                code={p.name: file_sha(p) for p in map(Path, [__file__, hull_feedback.__file__])},
                routes=list(ROUTES), methods=list(TAGGED), endpoints=list(ENDPOINTS),
                primary="feedback", comparator="step42", isolation="wide",
                primary_scope="C5_combined, full episode and steps 8-23",
                objective="minimize worst whitened loss across interval endpoints before frozen shrinkage",
                fixed_beta=True, feedback_to_controller=False, training_updates=0)
    for k in ("step41", "collection_sha256", "v5", "stages", "sigmas", "repeats", "stride", "primary_noise",
              "factor", "window", "threshold", "wide", "gap", "tolerance", "retained", "arms", "flow_range"):
        info[k] = old[k]
    return plan, info


@dataclass
class Outputs:
    points: dict
    accepted: np.ndarray
    active: np.ndarray
    corrected: dict
    reflected_active: np.ndarray


def infer(history, measured, positions, filtered, free, batch, domain, sigma, factor):
    """Only measured, causal arrays. Evaluate all hulls before consulting scoring rows."""
    if not np.array_equal(batch.ends, np.arange(8, len(history.gram), STRIDE)):
        raise ValueError("Unexpected decision schedule.")
    t, h = np.repeat(batch.ends, 4), np.tile(np.arange(4), len(batch.ends))
    fit = history.solve(t, h)
    scales = history.coefficient_scales(fit, t, h, None, domain, sigma)
    region = conditional_set(fit, domain, scales, factor)
    if (not np.array_equal(fit.count, batch.count.ravel())
            or not np.array_equal(region.empty, batch.empty.ravel())
            or not np.array_equal(free[t-1, h], batch.fresh.ravel())):
        raise ValueError("Different support or freshness than Step 4.1.")
    inbox = replay_inbox(batch, t, h, domain)
    evidence = adaptive.build_evidence(history, domain, sigma, factor)
    white = differentiated.innovations(measured, positions, filtered, free, domain, history.d0)
    white_fit = white.solve(t, h)
    local = differentiated.estimate(evidence, white, t, h, domain, sigma, factor, TAU, region)
    outputs = {}
    for route in ROUTES:
        est = local[route]
        d, r = combine(est.points, fit.d0, region, inbox, domain, controls=False)
        fused = r["intersection"]
        normal = refit(fit, white_fit, region, est.weights, fused, d.accepted, domain)
        # Same deterministic stress test as Step 4.2, never mixed into primary scores.
        bad, mirrored = combine(est.points, fit.d0, region, inbox, domain, reflect=True, controls=False)
        stress = refit(fit, white_fit, region, est.weights, mirrored["intersection"], bad.accepted,
                       domain, modes=("feedback",))
        points = dict(local=est.points, step42=fused.points, **normal.points,
                      reflected42=mirrored["intersection"].points, reflected43=stress.points["feedback"])
        for tag in (*MODES, "reflected43"):
            reverse = tag == "reflected43"
            base = points["reflected42" if reverse else "step42"]
            keep = ~(stress.active if reverse else normal.active)
            if (not np.array_equal(points[tag][:, 0], base[:, 0])
                    or not np.array_equal(points[tag][keep], base[keep])):
                raise AssertionError("Feedback changed beta or a non-receiving hull.")
        outputs[route] = Outputs(points, d.accepted, normal.active, normal.corrected, stress.active)
    return fit.supported, evidence.cls[t-1, h], outputs


def evaluate(data, truth, batch, domain, sigma, factor):
    support, cls, outputs = infer(data.history, data.measured, data.positions, data.filtered, data.free,
                                  batch, domain, sigma, factor)
    t, h = data.times, data.hulls
    ix = batch.indices(t, h)[0]*4+h
    detailed = sigma in (NOISE, .01)
    methods = {}
    for name, points, valid in (("CLS_all", cls[ix], support[ix]),
                                ("nominal", np.broadcast_to(PRIOR, truth.shape), np.ones(len(t), bool))):
        methods[name] = summary(score(data, truth, domain, points, valid), t, detailed)
    for route, out in outputs.items():
        p = {k: v[ix] for k, v in out.points.items()}
        fused = p["step42"]
        active = out.active[ix]
        unchanged = active & (np.abs(p["local"][:, 0]-fused[:, 0]) <= TOL)
        scores = {name: score(data, truth, domain, val, support[ix]) for name, val in p.items()}
        for tag, m in scores.items():
            if tag in MODES:
                changed = np.abs(p[tag][:, 1:]-fused[:, 1:]) > EPS
                m.update(accepted=out.accepted[ix], active=active, same_beta=unchanged,
                         drag_changed=changed[:, 0], thrust_changed=changed[:, 1],
                         moved=changed.any(axis=1), moved_same_beta=unchanged & changed.any(axis=1),
                         corrected=out.corrected[tag][ix])
            if tag == "feedback":
                gap = np.abs(p[tag][:, 1:]-p["wide"][:, 1:]) > EPS
                m.update(interval_effect=gap.any(axis=1), interval_effect_same=unchanged & gap.any(axis=1))
                # Unconditional masses. Retain both repeat and scene denominators.
                for metric in ENDPOINTS:
                    m["same_delta_"+metric] = unchanged*(m[metric]-scores["step42"][metric])
                    m["same_interval_"+metric] = unchanged*(m[metric]-scores["wide"][metric])
            if tag == "reflected43":
                m["active"] = out.reflected_active[ix]
            methods[f"{route}_{tag}"] = summary(m, t, detailed)
    return methods


def originals(i, config):
    prior, batches = step42.original(i, config["step41"])
    reference = step42.load_receipt(step42.OUTPUT, i, config["step42"], prior)
    return reference, batches


def check(cells, reference):
    old = {(c["arm"], c["sigma"]): c["methods"] for c in reference}
    expected = {(a, s) for a in ARMS for s in SIGMAS}
    if len(cells) != len(expected) or {(x["arm"], x["sigma"]) for x in cells} != expected:
        raise ValueError("Incomplete scene.")
    for cell in cells:
        case = cell["arm"], cell["sigma"]
        methods, ref = cell["methods"], old[case]
        controls = {"CLS_all": "CLS_all", "nominal": "nominal", "B_reflected42": "B_reflected"}
        for route in ROUTES:
            controls[route+"_local"] = route+"_local"
            controls[route+"_step42"] = route+"_intersection"
            base = methods[route+"_step42"]
            for tag in MODES:
                new = methods[route+"_"+tag]
                if (base["flow_mae"] != new["flow_mae"] or new["accepted"] != ref[route+"_intersection"]["accepted"]
                        or new["n"] != base["n"] or new["n5"] != base["n5"]):
                    raise ValueError(f"Different mask or flow point in {case}.")
        for name, label in controls.items():
            for field in FIELDS:
                if not np.isclose(methods[name][field], ref[label][field], rtol=1e-9, atol=1e-12):
                    raise ValueError(f"Step 4.2 disagreement in {case}, {name}, {field}.")


def load_scene(folder, index, key, reference):
    row = read_json(folder / f"scene_{index:03d}.json")
    sha = row.pop("sha256")
    if digest(row) != sha or row["key"] != key or row["index"] != index:
        raise ValueError("Invalid scene receipt.")
    check(row["cells"], reference)
    return row["cells"]


def run(folder, execute):
    if (folder.parent != OUTPUT_ROOT.resolve() or folder in (
            DEFAULT_RUN, step42.previous.STEP2, step42.previous.STEP3, step42.previous.OUTPUT, step42.OUTPUT)):
        raise ValueError("Choose a separate output below work/ch4.")
    plan, config = protocol()
    domain = Domain.from_plan(plan)
    key = digest(config)
    print("Checked v5 D2, frozen Step 4.2 and public archives for 144 episodes.", flush=True)
    if not execute:
        return
    with writer_lock(folder):
        marker = folder / "protocol.json"
        if not marker.exists() and any(p.name != "study.lock" for p in folder.iterdir()):
            raise ValueError("Choose an empty analysis directory.")
        publish(marker, config)
        result = dict(key=key, runs=0, prefixes=0)
        for stage, indices in STAGES:
            scenes = []
            for i in indices:
                reference, batches = originals(i, config)
                path = folder / f"scene_{i:03d}.json"
                if not path.exists():
                    counter, rows, seen = Counter(), [], set()
                    for _, arm, sigma, data, truth in observations(DEFAULT_RUN, plan, [i], REPEATS):
                        case = arm, sigma, counter[arm, sigma]
                        counter[arm, sigma] += 1
                        seen.add(case)
                        methods = evaluate(data, truth, batches[case], domain, sigma, config["factor"][str(sigma)])
                        rows.append(dict(arm=arm, sigma=sigma, methods=methods))
                    if seen != set(batches):
                        raise ValueError("Missing paired measurement.")
                    cells = collapse_repeats(rows)
                    check(cells, reference)
                    body = dict(key=key, index=i, cells=cells)
                    publish(path, dict(**body, sha256=digest(body)))
                scenes.append(load_scene(folder, i, key, reference))
                result["runs"] += len(batches)
                result["prefixes"] += sum(b.valid.size for b in batches.values())
                print(f"{stage} {i:03d}: both routes checked against Step 4.2", flush=True)
            result[stage] = mean_by_cell(scenes)
        publish(folder / "summary.json", result)
        print(folder / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    run(args.output.expanduser().resolve(), args.execute)


if __name__ == "__main__":
    main()
