"""Step 4.2. Matched one-hop replay from the immutable Step 4.1 evidence store."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import adaptive, differentiated, flow_fusion, split_flow_study as previous
from .benchmark import PRIOR, SIGMAS, STRIDE, score
from .collect import ARMS, DEFAULT_RUN, ROOT
from .estimators import Domain, conditional_set
from .flow_fusion import METHODS, TOL, combine, replay_inbox
from .split_flow_study import (FIELDS, NOISE, REPEATS, STAGES, TAU, summary, unpack)
from .study import collapse_repeats, mean_by_cell, observations


OUTPUT = DEFAULT_RUN.with_name(DEFAULT_RUN.name + "_fusion")
MANIFEST = ROOT / "verification/ch4_motion_identification_step31_41_20261212/FILES.json"
BASES = ("A", "B", "C", "profile_shared")
SENSITIVITY = ("B_all_fresh", "B_reflected")


def protocol():
    plan, old = previous.protocol()
    if read_json(previous.OUTPUT / "protocol.json") != old:
        raise ValueError("Step 4.1 input identity changed.")
    files = read_json(MANIFEST)["files"]
    for path in [previous.OUTPUT / "protocol.json", *[
            previous.OUTPUT / f"{name}_{i:03d}.{ext}" for i in range(24)
            for name, ext in (("scene", "json"), ("public", "npz"))]]:
        if file_sha(path) != files[path.relative_to(ROOT).as_posix()]["sha256"]:
            raise ValueError(f"Invalid Step 4.1 file {path}.")
    config = dict(schema="ch4.flow_fusion.v1", step41=digest(old), parent=file_sha(MANIFEST),
                  code={p.name: file_sha(p) for p in (Path(__file__), Path(flow_fusion.__file__))},
                  bases=list(BASES), methods=list(METHODS), sensitivity=list(SENSITIVITY),
                  primary="B_intersection", comparator="B_local", focus="C5_combined",
                  main_age="8_23", endpoints=["flow_mae", "v5_mps", "nmae"],
                  transmission="synchronous full delivery of eligible original packets",
                  refit=False, feedback=False, training_updates=0)
    for k in ("collection_sha256", "v5", "stages", "sigmas", "repeats", "stride", "primary_noise",
              "factor", "window", "threshold", "wide", "gap", "tolerance", "retained", "arms", "flow_range"):
        config[k] = old[k]
    return plan, config


def original(index, key):
    folder = previous.OUTPUT
    receipt = read_json(folder / f"scene_{index:03d}.json")
    archive = folder / f"public_{index:03d}.npz"
    sha = receipt.pop("sha256")
    if (digest(receipt) != sha or receipt["key"] != key or receipt["index"] != index
            or receipt["archive"] != file_sha(archive)):
        raise ValueError(f"Invalid Step 4.1 receipt for {index}.")
    batches = unpack(archive)
    lookup = {}
    for item in receipt["runs"]:
        case = item["arm"], item["sigma"], item["repeat"]
        run = digest([key, index, *case])
        if item["run"] != run or case in lookup:
            raise ValueError("Duplicate or unmatched run.")
        lookup[case] = batches[run]
    expected = {(a, s, r) for a in ARMS for s in SIGMAS for r in range(1 if s == 0 else REPEATS)}
    if set(lookup) != expected or len(batches) != len(expected):
        raise ValueError("Incomplete evidence catalog.")
    return receipt["cells"], lookup


def infer(history, measured, positions, filtered, free, batch, domain, sigma, factor):
    """Produce ALL four receiver outputs at every scheduled end before scoring."""
    if not np.array_equal(batch.ends, np.arange(8, len(history.gram), STRIDE)):
        raise ValueError("Unexpected observation schedule.")
    t = np.repeat(batch.ends, 4)
    h = np.tile(np.arange(4), len(batch.ends))
    fit = history.solve(t, h)
    radius = history.coefficient_scales(fit, t, h, None, domain, sigma)
    region = conditional_set(fit, domain, radius, factor)
    if (not np.array_equal(fit.count, batch.count.ravel())
            or not np.array_equal(region.empty, batch.empty.ravel())
            or not np.array_equal(free[t-1, h], batch.fresh.ravel())):
        raise ValueError("Packet support differs from the receiver histories.")
    inbox = replay_inbox(batch, t, h, domain)
    evidence = adaptive.build_evidence(history, domain, sigma, factor)
    white = differentiated.innovations(measured, positions, filtered, free, domain, history.d0)
    local = differentiated.estimate(evidence, white, t, h, domain, sigma, factor, TAU, region)
    decisions, outputs = {}, {}
    for base in BASES:
        d, results = combine(local[base].points, fit.d0, region, inbox, domain)
        for method, result in results.items():
            key = f"{base}_{method}"
            outputs[key] = result
            if method != "local":
                decisions[key] = d
    for key in SENSITIVITY:
        d, results = combine(local["B"].points, fit.d0, region, inbox, domain, controls=False,
                             all_fresh=key == "B_all_fresh", reflect=key == "B_reflected")
        decisions[key] = d
        outputs[key] = results["intersection"]
    return fit, region, evidence.cls[t-1, h], decisions, outputs


def evaluate(data, truth, batch, domain, sigma, factor):
    fit, region, cls, decisions, outputs = infer(
        data.history, data.measured, data.positions, data.filtered, data.free, batch, domain, sigma, factor)
    # Only the scoring pass has access to truth and to the next-step free mask.
    t, h = data.times, data.hulls
    ix = batch.indices(t, h)[0]*4+h
    support, available, d0 = fit.supported[ix], region.valid[ix], fit.d0[ix]
    beta = truth[:, 0]
    lo, hi = region.coef_lower[ix], region.coef_upper[ix]
    encoded = domain.encode(truth, d0)
    joint = available & ((encoded >= lo-TOL) & (encoded <= hi+TOL)).all(axis=1)
    own_hit = (beta >= region.lower[ix, 0]-TOL) & (beta <= region.upper[ix, 0]+TOL)
    detailed = sigma in (NOISE, .01)
    metrics = {}
    for key, point, ok in (("CLS_all", cls[ix], support),
                           ("nominal", np.broadcast_to(PRIOR, truth.shape), np.ones(len(t), bool))):
        metrics[key] = summary(score(data, truth, domain, point, ok), t, detailed)
    for key, output in outputs.items():
        base = key.rsplit("_", 1)[0] if key not in SENSITIVITY else "B"
        baseline = outputs[base+"_local"].points[ix]
        point = output.points[ix]
        if not np.array_equal(baseline[:, 1:], point[:, 1:]):
            raise AssertionError("Private hull parameters changed.")
        m = score(data, truth, domain, point, support)
        lower, upper = output.lower[ix], output.upper[ix]
        hit = (beta >= lower-TOL) & (beta <= upper+TOL)
        width = (upper-lower)/(domain.flow[1]-domain.flow[0])
        delta = m["flow_mae"]-np.abs(baseline[:, 0]-beta)
        changed = np.abs(point[:, 0]-baseline[:, 0]) > TOL
        encoded_after = domain.encode(point, d0)
        inside = ((encoded_after >= lo-TOL) & (encoded_after <= hi+TOL)).all(axis=1)
        m.update(valid=available, width=width, valid_width=available*width,
                 covered=available & hit, joint_covered=joint & hit,
                 lost=available & own_hit & ~hit, changed=changed,
                 new_infeasible=changed & available & ~inside,
                 better=delta < -TOL, worse=delta > TOL)
        if key in decisions:
            d = decisions[key]
            offered = d.sources[ix] > 0
            m.update(offered=offered, sources=d.sources[ix], accepted=d.accepted[ix],
                     unavailable=d.unavailable[ix], outside=d.outside[ix],
                     conflict=d.conflict[ix], incompatible=d.incompatible[ix])
            if np.any(changed & ~d.accepted[ix]):
                raise AssertionError("Changed point despite a rejected update.")
            if key.endswith("intersection") or key in SENSITIVITY:
                if np.any(m["new_infeasible"]) or np.any((delta > TOL) & joint & hit):
                    raise AssertionError("Inconsistent minimum-displacement update.")
        metrics[key] = summary(m, t, detailed)
    return metrics


def check(cells, reference):
    ref = {(c["arm"], c["sigma"]): c["methods"] for c in reference}
    expected = {(a, s) for a in ARMS for s in SIGMAS}
    if len(cells) != len(expected) or {(c["arm"], c["sigma"]) for c in cells} != expected:
        raise ValueError("Unpaired cells.")
    for cell in cells:
        old, methods = ref[cell["arm"], cell["sigma"]], cell["methods"]
        for name in (*BASES, "CLS_all", "nominal"):
            current = methods[name+"_local" if name in BASES else name]
            for field in FIELDS:
                if not np.isclose(current[field], old[name][field], rtol=1e-9, atol=1e-12):
                    raise ValueError(f"Changed control {name} {field}.")
        for base in BASES:
            fused = methods[base+"_intersection"]
            if not np.isclose(fused["offered"], old["public"]["candidate"], atol=1e-12, rtol=0.):
                raise ValueError("Original opportunity rate changed.")


def load_receipt(folder, index, key, reference):
    record = read_json(folder / f"scene_{index:03d}.json")
    sha = record.pop("sha256")
    if digest(record) != sha or record["key"] != key or record["index"] != index:
        raise ValueError(f"Bad result receipt for scene {index}.")
    check(record["cells"], reference)
    return record["cells"]


def run(output, execute):
    if (output.parent != OUTPUT_ROOT.resolve()
            or output in (DEFAULT_RUN, previous.STEP2, previous.STEP3, previous.OUTPUT)):
        raise ValueError("Choose a dedicated directory directly below work/ch4.")
    plan, config = protocol()
    key = digest(config)
    domain = Domain.from_plan(plan)
    print("Verified 144 D2 episodes, Step 4.1 archive, frozen single-vehicle controls.", flush=True)
    if not execute:
        return
    with writer_lock(output):
        marker = output / "protocol.json"
        if not marker.exists() and any(p.name != "study.lock" for p in output.iterdir()):
            raise ValueError("Expected an empty analysis directory.")
        publish(marker, config)
        result = dict(key=key, prefixes=0, runs=0)
        for stage, indices in STAGES:
            scenes = []
            for i in indices:
                reference, archived = original(i, config["step41"])
                path = output / f"scene_{i:03d}.json"
                if not path.exists():
                    counts, rows, used = Counter(), [], set()
                    for _, arm, sigma, data, truth in observations(DEFAULT_RUN, plan, [i], REPEATS):
                        case = arm, sigma, counts[arm, sigma]
                        counts[arm, sigma] += 1
                        used.add(case)
                        methods = evaluate(data, truth, archived[case], domain, sigma, config["factor"][str(sigma)])
                        rows.append(dict(arm=arm, sigma=sigma, methods=methods))
                    if used != set(archived):
                        raise ValueError("Incomplete replay.")
                    cells = collapse_repeats(rows)
                    check(cells, reference)
                    body = dict(key=key, index=i, cells=cells)
                    publish(path, dict(**body, sha256=digest(body)))
                scenes.append(load_receipt(output, i, key, reference))
                result["prefixes"] += sum(b.valid.size for b in archived.values())
                result["runs"] += len(archived)
                print(f"{stage} {i:03d}: {len(archived)} matched replays", flush=True)
            result[stage] = mean_by_cell(scenes)
        publish(output / "summary.json", result)
        print(output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    run(args.output.expanduser().resolve(), args.execute)


if __name__ == "__main__":
    main()
