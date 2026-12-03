"""Read existing report evidence without invoking a policy or opening a new evaluation."""
import csv

from chapter3_bser.learning.checkpoint import digest
from chapter4_interval_robust.nominal_maddpg.config import DEFAULT_CONFIG, file_sha, read_json
from .nominal_selection import INTERVAL, SEEDS, admission, score


def csv_points(root, until, sealed):
    """Fill missing display points from a copied Linux CSV. Selection uses sealed receipts only."""
    result = dict(sealed)
    path = root/"curves.csv"
    if not path.is_file():
        return result
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            seed, ep = int(row["seed"]), int(row["episode"])
            if ep > until:
                continue
            key = seed, ep
            if key in seen or seed not in SEEDS or ep < INTERVAL or ep % INTERVAL:
                raise ValueError(f"Invalid or duplicate archived CSV point {key}")
            seen.add(key)
            if key not in sealed:
                result[key] = dict(
                    training=dict(success_rate=float(row["train_success_last20"]), mean_return=float(row["train_return_last20"])),
                    validation=dict(success_rate=float(row["validation_success"]), mean_return=float(row["validation_return"]),
                                    collisions=int(row["validation_collisions"]), handoffs=int(row["handoffs"]),
                                    success_given_handoff=float(row["success_given_handoff"]) if row["success_given_handoff"] else None,
                                    mean_cost=float(row["validation_cost"])))
    return result


def recompute_admission(root, plan, catalog):
    folder = root/"admission"
    if not (folder/"result.json").is_file():
        raise ValueError("A completed admission/result.json is required for offline recomputation.")
    original = read_json(folder/"result.json")
    selection = read_json(folder/"selection.json")
    study_sha = digest(plan)
    if (original["selection_sha256"] != file_sha(folder/"selection.json") or selection["study_sha256"] != study_sha
            or plan["base"]["config_sha256"] != file_sha(DEFAULT_CONFIG)):
        raise ValueError("Archived selection or admission configuration differs.")
    cfg = catalog.config["admission"]
    group = "nominal_admission"

    def completed_rows(name, weights):
        directory = folder/name
        summary = read_json(directory/"summary.json")
        key = dict(study_sha256=study_sha, group=group, episodes=cfg["scenes"], weights=weights)
        if summary["key"] != key:
            raise ValueError(f"Incompatible admission cohort at {directory}")
        rows = []
        for index in range(cfg["scenes"]):
            packet = read_json(directory/f"scene_{index:03d}.json")
            row = packet["row"]
            origin = catalog.origin(catalog.scene(group, index), index, allowed_groups=(group,))
            if packet["key"] != digest(key) or packet["sha256"] != digest(row) or row["source"] != origin.as_dict():
                raise ValueError(f"Invalid admission receipt {name}/{index}")
            rows.append(row)
        if digest(rows) != summary["rows_sha256"] or score(rows) != summary["metrics"]:
            raise ValueError(f"Inconsistent admission summary at {directory}")
        return rows

    reference = completed_rows("D2", "D2")
    rows = {s:completed_rows(f"seed_{s}", selection["policies"][str(s)]["weights_sha256"]) for s in SEEDS}
    return dict(selection_sha256=original["selection_sha256"], **admission(reference, rows, cfg))
