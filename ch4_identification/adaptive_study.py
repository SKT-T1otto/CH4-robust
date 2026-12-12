"""Replay Step 3 using the registered v5 D2 logs. No environment or policy steps."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json
from tools import check_ch4_motion_identification

from . import adaptive, benchmark, collect, estimators, study
from .benchmark import PRIOR, SIGMAS, TARGET, score, slices, summarize
from .collect import ARMS, DEFAULT_RUN
from .estimators import Domain, conditional_set, constrained
from .study import (CALIBRATION, TUNING, HOLDOUT, PRIMARY, load_collection,
                    observations, collapse_repeats, mean_by_cell)


NOISE = .005
REPEATS = 3
GRID = (.2, .3, .4, .5, .6, .7, .8, 1., 1.5, 2.)
RETAIN = .95
PRIMARY_TOLERANCE = .05
MIN_GROUP_N = 100
MIN_GROUP_SCENES = 4
METRICS = ("nmae", "v5_mps")
DEFAULT_OUTPUT = DEFAULT_RUN.with_name(DEFAULT_RUN.name + "_adaptive")


def calibrate(rows, domain):
    """Check the pooled Step 2 calibration and separately calibrate two motion strata."""
    scores, scenes = defaultdict(list), defaultdict(set)
    for i, _, sigma, data, truth in rows:
        if i not in CALIBRATION:
            raise ValueError("Calibration attempted outside scenes 000-007.")
        t, h = data.times, data.hulls
        fit = data.history.solve(t, h)
        actual = domain.encode(truth, fit.d0)
        scales = data.history.coefficient_scales(fit, t, h, None, domain, sigma)
        for label, mask in (("all", fit.supported), ("weak", fit.supported & data.weak),
                            ("regular", fit.supported & ~data.weak)):
            if mask.any():
                z = np.max(np.abs(fit.coef[mask]-actual[mask])/scales[mask], axis=1)
                scores[sigma, label].extend(z)
                scenes[sigma, label].add(i)
    factors = {}
    for sigma in SIGMAS:
        values = {}
        for label in ("all", "weak", "regular"):
            z = scores[sigma, label]
            count = len(scenes[sigma, label])
            fallback = count < MIN_GROUP_SCENES or len(z) < MIN_GROUP_N
            if label == "all" and count != len(CALIBRATION):
                raise ValueError("Incomplete pooled calibration.")
            if fallback and label != "all":
                q = values["all"]["q"]
            else:
                q = max(1., float(np.quantile(z, TARGET, method="higher")))
            values[label] = dict(n=len(z), scenes=count, q=q, pooled=label == "all" or fallback)
        factors[str(sigma)] = values
    return factors


def label(tau):
    return f"adaptive_{tau:g}"


def compare(data, truth, domain, sigma, factors, selected=None):
    """Only measured sufficient statistics enter the point estimator."""
    t, h = data.times, data.hulls
    ix = (t-1, h)
    pooled = factors["all"]["q"]
    evidence = adaptive.build_evidence(data.history, domain, sigma, pooled)
    support = evidence.supported[ix]
    result = {}

    def add(name, points, supported, interval=None, weight=None):
        metrics = score(data, truth, domain, points, supported, interval)
        if weight is not None:
            metrics.update(cls_weight=weight, nominal_only=weight == 0., cls_only=weight == 1.)
        result[name] = summarize(metrics)
        if selected is not None and sigma == NOISE:
            result[name]["groups"] = slices(data, metrics)

    add("nominal", np.broadcast_to(PRIOR, (len(t), 3)), np.ones(len(t), bool))
    add("CLS_all", evidence.cls[ix], support)
    if selected is None:
        for tau in GRID:
            values, alpha = evidence.estimate(tau)
            add(label(tau), values[ix], support, weight=alpha[ix])
        return result

    for name, enabled in (("adaptive", True), ("deviation_only", False)):
        values, alpha = evidence.estimate(selected, use_predictions=enabled)
        add(name, values[ix], support, weight=alpha[ix])
    add("half", (PRIOR + evidence.cls[ix]) / 2, support)
    recent = data.history.solve(t, h, window=adaptive.RECENT)
    add("CLS_24", constrained(recent, domain), recent.supported)
    # Sets have their own feasible center. Never advertise coverage for the mixed point.
    fit = data.history.solve(t, h)
    scales = data.history.coefficient_scales(fit, t, h, None, domain, sigma)
    grouped = np.where(data.weak, factors["weak"]["q"], factors["regular"]["q"])
    for name, q in (("SET_all", pooled), ("SET_grouped", grouped[:, None])):
        region = conditional_set(fit, domain, scales, q)
        add(name, region.point, region.valid, interval=region)
    return result


def select(tuning):
    """A single threshold for every hull, condition, scene and sensor noise level."""
    scores = {}
    for tau in GRID:
        retained, primary_ratio, recovery = {}, {}, []
        for sigma in SIGMAS:
            combined = tuning[PRIMARY][str(sigma)]["methods"]
            retained[str(sigma)] = {}
            for metric in METRICS:
                fixed = combined["nominal"][metric]
                cls = combined["CLS_all"][metric]
                candidate = combined[label(tau)][metric]
                if fixed <= cls:
                    raise ValueError("No CLS advantage over the nominal model to retain.")
                retained[str(sigma)][metric] = (fixed-candidate)/(fixed-cls)
                if sigma == NOISE:
                    primary_ratio[metric] = candidate/cls
            if sigma > 0:
                case = tuning[ARMS[0]][str(sigma)]["methods"]
                cls = case["CLS_all"]["v5_mps"]
                excess = cls-case["nominal"]["v5_mps"]
                if excess <= 0:
                    raise ValueError("No nominal prediction penalty to recover.")
                recovery.append((cls-case[label(tau)]["v5_mps"])/excess)
        worst = min(min(v.values()) for v in retained.values())
        eligible = worst >= RETAIN and max(primary_ratio.values()) <= 1+PRIMARY_TOLERANCE
        scores[label(tau)] = dict(tau=tau, retained=retained, primary_ratio=primary_ratio,
                                  mean_recovered=float(np.mean(recovery)), eligible=eligible)
    choices = [v for v in scores.values() if v["eligible"]]
    if not choices:
        raise ValueError("No eligible threshold. Stop before holdout.")
    best = max(choices, key=lambda v: (v["mean_recovered"], -v["tau"]))
    return dict(threshold=best["tau"], scores=scores)


def verify_reference(cells, prior, index, prior_key):
    """Check sample counts and errors against the independent Step 2 scene receipt."""
    expected = {(c["arm"], c["sigma"]): c["methods"] for c in prior["cells"]}
    required = {(a, s) for a in ARMS for s in SIGMAS}
    if (prior["key"] != prior_key or prior["index"] != index or prior["sha256"] != digest(prior["cells"])
            or set(expected) != required or len(cells) != len(required)
            or {(c["arm"], c["sigma"]) for c in cells} != required):
        raise ValueError(f"Incomplete or incompatible matched scene {index}.")
    for cell in cells:
        reference = expected[cell["arm"], cell["sigma"]]
        for method in ("nominal", "CLS_all", "CLS_24", "SET_all"):
            if method not in cell["methods"]:
                if index in HOLDOUT or method in ("nominal", "CLS_all"):
                    raise ValueError("Missing control.")
                continue
            fields = ["n", "n5", "nmae", "v1_mps", "v5_mps", "available"]
            if method == "SET_all":
                fields.extend(("joint_valid", "width", "empty"))
            for key in fields:
                x = cell["methods"][method][key]
                y = reference[method][key]
                if x != y and not np.isclose(x, y, rtol=1e-9, atol=1e-12):
                    raise ValueError(f"Step 2 mismatch at {index}, {method}, {key}: {x} vs {y}.")


def protocol(plan, manifest, previous):
    torch.set_num_threads(1)
    if collect.registration(collect.SceneCatalog(), read_json(collect.PROTOCOL), False) != plan:
        raise ValueError("The v5 source identity or collection design has changed.")
    config = read_json(previous / "protocol.json")
    common = dict(collection_sha256=digest(manifest), calibration=list(CALIBRATION),
                  tuning=list(TUNING), holdout=list(HOLDOUT), primary=PRIMARY, seed=benchmark.SEED,
                  stride=benchmark.STRIDE, repeats=REPEATS, sigmas=list(SIGMAS), joint_target=TARGET)
    shared = (study, estimators, benchmark, check_ch4_motion_identification)
    code = {p.name: file_sha(p) for p in map(Path, (m.__file__ for m in shared))}
    if config["code"] != code or any(config[k] != v for k, v in common.items()):
        raise ValueError("Step 2 and Step 3 need identical replay inputs, splits and metrics.")
    for path in (Path(__file__), Path(adaptive.__file__)):
        code[path.name] = file_sha(path)
    return dict(schema="ch4.adaptive_identification.v1", **common, code=code,
                v5_identity=plan["v5_identity"], step2=digest(config), principal_noise=NOISE,
                grid=list(GRID), min_retained=RETAIN, primary_tolerance=PRIMARY_TOLERANCE,
                metrics=list(METRICS), window=adaptive.RECENT, min_group_n=MIN_GROUP_N,
                min_group_scenes=MIN_GROUP_SCENES, objective="mean fraction of C0 excess v5 recovered at sigma>0")


def run(source, output, execute, tune_only=False):
    previous = source.with_name(source.name + "_single")
    if (not output.is_relative_to(OUTPUT_ROOT.resolve()) or
            any(output.is_relative_to(p) or p.is_relative_to(output) for p in (source, previous.resolve()))):
        raise ValueError("Choose a separate directory below work/ch4.")
    plan, manifest = load_collection(source)
    experiment = protocol(plan, manifest, previous)
    domain = Domain.from_plan(plan)
    print(f"Checked 144 paired v5 D2 episodes, replay only. Output {output}", flush=True)
    if not execute:
        return
    with writer_lock(output):
        marker = output / "protocol.json"
        if not marker.exists() and any(p.name != "study.lock" for p in output.iterdir()):
            raise ValueError("Choose an empty output folder.")
        publish(marker, experiment)
        key = digest(experiment)
        calibration = calibrate(observations(source, plan, CALIBRATION, REPEATS), domain)
        original = read_json(previous / "calibration.json")
        for s, values in calibration.items():
            if not np.isclose(values["all"]["q"], original[s]["all"], rtol=1e-12, atol=1e-12):
                raise ValueError("Pooled calibration differs from Step 2.")
        publish(output / "calibration.json", calibration)
        print("Calibration 000-007 matched Step 2.", flush=True)
        stages, selected = {}, None
        for stage, indices in (("tuning", TUNING), ("holdout", HOLDOUT)):
            scenes = []
            for i in indices:
                path = output / f"scene_{i:03d}.json"
                if not path.exists():
                    rows = []
                    for _, arm, s, data, truth in observations(source, plan, [i], REPEATS):
                        methods = compare(data, truth, domain, s, calibration[str(s)], selected)
                        rows.append(dict(arm=arm, sigma=s, methods=methods))
                    if len(rows) != len(ARMS)*(1+(len(SIGMAS)-1)*REPEATS):
                        raise ValueError(f"Incomplete replicate set for scene {i}.")
                    cells = collapse_repeats(rows)
                    publish(path, dict(key=key, index=i, threshold=selected, cells=cells, sha256=digest(cells)))
                record = read_json(path)
                if (record["key"] != key or record["index"] != i or record["threshold"] != selected
                        or digest(record["cells"]) != record["sha256"]):
                    raise ValueError(f"Invalid receipt {path}.")
                verify_reference(record["cells"], read_json(previous / path.name), i, experiment["step2"])
                scenes.append(record["cells"])
                print(f"{stage} {i:03d} matched reference", flush=True)
            stages[stage] = mean_by_cell(scenes)
            if stage == "tuning":
                selection = select(stages[stage])
                publish(output / "selection.json", dict(key=key, **selection))
                selected = selection["threshold"]
                print(f"Frozen threshold {selected:g}", flush=True)
                if tune_only:
                    return
        publish(output / "summary.json", dict(key=key, threshold=selected, **stages))
        print(output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tune-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    run(args.source.expanduser().resolve(), args.output.expanduser().resolve(), args.execute, args.tune_only)


if __name__ == "__main__":
    main()
