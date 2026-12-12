"""Steps 3.1 and 4.1 on the frozen v5 replay, without fitting thresholds or fusing packets."""
import argparse
from collections import Counter
import io
from pathlib import Path

import numpy as np

from ch4_nominal_baseline_v2.amplitude import publish
from ch4_nominal_baseline_v2.retrain import OUTPUT_ROOT, writer_lock
from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import file_sha, read_json

from . import adaptive, adaptive_study, differentiated, flow_evidence
from .adaptive_study import NOISE, REPEATS
from .benchmark import PRIOR, SIGMAS, STRIDE, score, summarize
from .collect import ARMS, DEFAULT_RUN, ROOT
from .estimators import Domain, conditional_set
from .study import (CALIBRATION, TUNING, HOLDOUT, collapse_repeats, load_collection,
                    mean_by_cell, observations)


OUTPUT = DEFAULT_RUN.with_name(DEFAULT_RUN.name + "_split_flow")
STEP2 = DEFAULT_RUN.with_name(DEFAULT_RUN.name + "_single")
STEP3 = adaptive_study.DEFAULT_OUTPUT
PARENT = ROOT / "verification/ch4_motion_identification_step3_20261212/FILES.json"
STAGES = (("calibration", CALIBRATION), ("development", TUNING), ("holdout", HOLDOUT))
TAU = .7
AGES = ("8_23", "24_47", "48_plus")
VARIANTS = ("A", "A_slice", "profile_shared", "B", "C")
FIELDS = ("n", "n5", "flow_mae", "drag_mae", "thrust_mae", "nmae", "v1_mps", "v5_mps")


def protocol():
    plan, manifest = load_collection(DEFAULT_RUN)
    parent = read_json(PARENT)
    frozen = read_json(STEP3 / "protocol.json")
    if frozen != adaptive_study.protocol(plan, manifest, STEP2):
        raise ValueError("The previous data, source or v5 registration changed.")
    for name, item in parent["files"].items():
        path = ROOT / name
        if path.parent == STEP3 and path.suffix == ".json" and file_sha(path) != item["sha256"]:
            raise ValueError(f"Invalid frozen Step 3 input {name}.")
    choice = read_json(STEP3 / "selection.json")
    if (choice["key"] != digest(frozen) or choice["threshold"] != TAU
            or frozen["window"] != 24 or adaptive.RECENT != 24):
        raise ValueError("Expected the frozen 24-step Step 3 run, tau=0.7.")
    calibration = read_json(STEP3 / "calibration.json")
    q = {str(s): calibration[str(s)]["all"]["q"] for s in SIGMAS}
    sources = [Path(p) for p in (__file__, differentiated.__file__, flow_evidence.__file__)]
    config = dict(schema="ch4.split_flow.v1", step3=digest(frozen), parent=file_sha(PARENT),
                  step2=frozen["step2"], collection_sha256=digest(manifest), v5=frozen["v5_identity"],
                  code={p.name: file_sha(p) for p in sources}, stages={k: list(v) for k, v in STAGES},
                  sigmas=list(SIGMAS), repeats=REPEATS, stride=STRIDE, primary_noise=NOISE,
                  factor=q, window=adaptive.RECENT, threshold=TAU, variants=list(VARIANTS),
                  primary="B", parameter_ablation="C", refit=False, fusion=False,
                  retained=frozen["min_retained"], tolerance=frozen["primary_tolerance"],
                  wide=flow_evidence.WIDE, gap=flow_evidence.WIDTH_GAP,
                  arms=list(ARMS), roles=plan["roles"], flow_range=list(Domain.from_plan(plan).flow))
    return plan, config


def summary(metrics, t, detailed):
    def reduce_rows(mask):
        if "v5_mps" in metrics:
            return summarize(metrics, mask)
        return dict(n=int(mask.sum()), **{k: float(x[mask].mean()) for k, x in metrics.items()})

    result = reduce_rows(np.ones(len(t), dtype=bool))
    if detailed:
        masks = (t < 24, (t >= 24) & (t < 48), t >= 48)
        result["ages"] = {k: reduce_rows(mask) for k, mask in zip(AGES, masks) if mask.any()}
    return result


def evaluate(data, truth, domain, sigma, q, run):
    t, h = data.times, data.hulls
    hist = data.history
    local = adaptive.build_evidence(hist, domain, sigma, q)
    white = differentiated.innovations(data.measured, data.positions, data.filtered, data.free,
                                       domain, hist.d0)
    fit = hist.solve(t, h)
    scales = hist.coefficient_scales(fit, t, h, None, domain, sigma)
    region = conditional_set(fit, domain, scales, q)
    variants = differentiated.estimate(local, white, t, h, domain, sigma, q, TAU, region)
    # All four columns at every scheduled prefix, before filtering scoring rows.
    ends = np.arange(8, len(hist.gram), STRIDE)
    batch = flow_evidence.extract(hist, ends, domain, sigma, q, run)
    peers = flow_evidence.opportunities(batch, t, h, domain)
    if not (np.allclose(peers.local_lower, region.lower[:, 0], atol=1e-12, rtol=0)
            and np.allclose(peers.local_upper, region.upper[:, 0], atol=1e-12, rtol=0)
            and np.array_equal(peers.local_valid, region.valid)):
        raise ValueError("Public evidence differs from the local projection.")

    # All diagnostic scores below are computed *after* freezing estimates and evidence.
    detailed = sigma in (NOISE, .01)
    cls = score(data, truth, domain, local.cls[t-1, h], fit.supported)
    fixed = score(data, truth, domain, np.broadcast_to(PRIOR, (len(t), 3)), np.ones(len(t), bool))
    methods = {"nominal": summary(fixed, t, detailed), "CLS_all": summary(cls, t, detailed)}
    for name, item in variants.items():
        metrics = score(data, truth, domain, item.points, fit.supported)
        extra = np.maximum(0., metrics["flow_mae"] - cls["flow_mae"])
        metrics.update(flow_weight=item.weights[:, 0], drag_weight=item.weights[:, 1],
                       thrust_weight=item.weights[:, 2], slice_corrected=item.corrected,
                       extra_flow=extra, extra_with_peer=extra*peers.present)
        methods[name] = summary(metrics, t, detailed)
    beta = truth[:, 0]
    own_hit = (beta >= peers.local_lower-1e-12) & (beta <= peers.local_upper+1e-12)
    peer_hit = (beta >= peers.lower-1e-12) & (beta <= peers.upper+1e-12)
    # Use unconditional masses so a replicate with no candidate still counts.
    stats = dict(available=peers.local_valid,
                 wide=peers.local_width >= flow_evidence.WIDE, width=peers.local_width,
                 covered_valid=own_hit & peers.local_valid, candidate=peers.present,
                 prior_receiver=peers.present & ~peers.local_valid,
                 candidate_hit=peers.present & peer_hit, candidate_conflict=peers.conflict,
                 multiple=peers.count > 1, gap_mass=np.where(peers.present, peers.gap, 0.))
    methods["public"] = summary(stats, t, detailed)
    return methods, batch


def check_reference(index, cells, config):
    required = {(a, s) for a in ARMS for s in SIGMAS}
    if len(cells) != len(required) or {(x["arm"], x["sigma"]) for x in cells} != required:
        raise ValueError("Incomplete replay.")
    if index in CALIBRATION:  # step 3 used these only for calibration
        return

    def previous(folder, key):
        record = read_json(folder / f"scene_{index:03d}.json")
        if (record["index"] != index or record["key"] != key
                or digest(record["cells"]) != record["sha256"]):
            raise ValueError("Invalid reference receipt.")
        return {(c["arm"], c["sigma"]): c["methods"] for c in record["cells"]}

    base = previous(STEP2, config["step2"])
    frozen = previous(STEP3, config["step3"])
    label = "adaptive" if index in HOLDOUT else adaptive_study.label(TAU)
    for cell in cells:
        k = cell["arm"], cell["sigma"]
        ours = cell["methods"]
        for method in ("nominal", "CLS_all", "A"):
            old = frozen[k][label if method == "A" else method]
            for field in FIELDS:
                if not np.isclose(old[field], ours[method][field], atol=1e-12, rtol=1e-9):
                    raise ValueError(f"Frozen control mismatch at {index} {k} {method} {field}.")
        for a, b in (("candidate", "peer_opportunity"), ("wide", "wide_flow"), ("width", "flow_width")):
            if not np.isclose(ours["public"][a], base[k]["SET_all"][b], atol=1e-12, rtol=1e-9):
                raise ValueError(f"Public diagnostic mismatch at {index} {k} {a}.")


def pack(batches):
    """Compressed, non-pickle column store with public data only."""
    keys = list(batches[0].columns())
    offsets = np.cumsum([0]+[len(b.ends) for b in batches])
    payload = {name: np.concatenate([b.columns()[name] for b in batches]) for name in keys}
    stream = io.BytesIO()
    np.savez_compressed(stream, runs=np.asarray([b.run for b in batches]), offsets=offsets, **payload)
    return stream.getvalue()


def unpack(path):
    with np.load(path, allow_pickle=False) as source:
        runs, offsets = source["runs"], source["offsets"]
        cols = {k: source[k] for k in source.files if k not in ("runs", "offsets")}
    if (len(set(runs)) != len(runs) or len(offsets) != len(runs)+1 or offsets[0] != 0
            or not np.all(np.diff(offsets) > 0) or any(len(v) != offsets[-1] for v in cols.values())):
        raise ValueError("Invalid evidence archive.")
    return {str(run): flow_evidence.FlowBatch(str(run), **{k: v[left:right] for k, v in cols.items()})
            for run, left, right in zip(runs, offsets, offsets[1:])}


def scene(plan, config, key, i, output):
    receipt = output / f"scene_{i:03d}.json"
    archive = output / f"public_{i:03d}.npz"
    if not receipt.exists():
        domain = Domain.from_plan(plan)
        rows, batches, index = [], [], []
        counter = Counter()
        for _, arm, sigma, data, truth in observations(DEFAULT_RUN, plan, [i], REPEATS):
            repeat = counter[arm, sigma]
            counter[arm, sigma] += 1
            run = digest([key, i, arm, sigma, repeat])
            methods, batch = evaluate(data, truth, domain, sigma, config["factor"][str(sigma)], run)
            rows.append(dict(arm=arm, sigma=sigma, methods=methods))
            batches.append(batch)
            index.append(dict(run=run, arm=arm, sigma=sigma, repeat=repeat))
        if any(counter[a, s] != (1 if s == 0 else REPEATS) for a in ARMS for s in SIGMAS):
            raise ValueError("Incomplete matched measurements.")
        cells = collapse_repeats(rows)
        check_reference(i, cells, config)
        binary = pack(batches)
        if archive.exists():
            if archive.read_bytes() != binary:
                raise ValueError("Different public archive already exists.")
        else:
            with archive.open("xb") as stream:
                stream.write(binary)
        body = dict(index=i, key=key, cells=cells, runs=index, archive=file_sha(archive),
                    packets=sum(b.valid.size for b in batches),
                    eligible=sum(int((b.valid & b.fresh).sum()) for b in batches))
        publish(receipt, dict(**body, sha256=digest(body)))
    record = read_json(receipt)
    sha = record.pop("sha256")
    if (digest(record) != sha or record["key"] != key or record["index"] != i
            or record["archive"] != file_sha(archive)):
        raise ValueError(f"Invalid scene {i}.")
    stored = unpack(archive)
    if (list(stored) != [r["run"] for r in record["runs"]]
            or record["packets"] != sum(b.valid.size for b in stored.values())
            or record["eligible"] != sum(int((b.valid & b.fresh).sum()) for b in stored.values())):
        raise ValueError(f"Public packet round trip failed at {i}.")
    check_reference(i, record["cells"], config)
    return record


def run(output, execute):
    if output.parent != OUTPUT_ROOT.resolve() or output in (DEFAULT_RUN, STEP2, STEP3):
        raise ValueError("Choose a dedicated child directory of work/ch4.")
    plan, config = protocol()
    key = digest(config)
    print("Checked 144 episodes and frozen Step 3 inputs. No tuning, training or fusion.", flush=True)
    if not execute:
        return
    with writer_lock(output):
        marker = output / "protocol.json"
        if not marker.exists() and any(p.name != "study.lock" for p in output.iterdir()):
            raise ValueError("Select an empty directory.")
        publish(marker, config)
        result = dict(key=key, packets=0, eligible=0)
        for stage, indices in STAGES:
            scenes = []
            for i in indices:
                record = scene(plan, config, key, i, output)
                scenes.append(record["cells"])
                result["packets"] += record["packets"]
                result["eligible"] += record["eligible"]
                print(f"{stage} {i:03d} verified {record['packets']} packet records", flush=True)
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
