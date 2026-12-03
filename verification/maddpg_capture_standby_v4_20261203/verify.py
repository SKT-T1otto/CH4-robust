"""Emit repeatable evidence for the two Chapter 4 v4 feedback corrections."""
import argparse
import json
import platform
from pathlib import Path

import torch

from chapter4_interval_robust.nominal_maddpg.config import ROOT, file_sha, read_json
from ch4_nominal_baseline_v2 import retrain
from ch4_nominal_baseline_v2.tests.test_capture_standby import capture_case, standby_case


def verify():
    torch.set_num_threads(1)
    plan = retrain.study_plan()
    randomized = retrain.study_plan("randomized")
    assert plan["sources"] == randomized["sources"]
    parent = read_json(ROOT/"provenance/ch4/nominal_maddpg/source_v0011.json")["files"]
    names = ("chapter4_interval_robust/nominal_maddpg/learner.py", "core/algorithms/networks.py",
             "chapter4_interval_robust/nominal_maddpg/policy.py", "core/env/uav_env.py",
             "core/env/target_motion.py", "configs/environment.json", "configs/b2.json", "configs/ch4/nominal_maddpg.json")
    hashes = {name:file_sha(ROOT/name) for name in names}
    assert hashes == {name:parent[name] for name in names}

    catalog = retrain.SceneCatalog()
    out_and_back = capture_case(catalog, 19.18)
    inside = capture_case(catalog, 19.24)
    standby = standby_case(catalog)
    assert [r["hold"] for r in out_and_back] == [1, 2, 3, 4, 0, 1, 2, 3, 4, 5]
    assert not out_and_back[4]["terminal"] and out_and_back[-1]["success"]
    assert inside[-1]["step"] == 5 and inside[-1]["success"]
    switched, following = standby["steps"][4:6]
    assert switched["new_goal"] != switched["old_goal"] and switched["paid"]
    assert (switched["next_obs"], switched["replay_next"], following["actor_input"], following["replay_input"]) == (0.,)*4
    return dict(protocol=plan["schema"], platform=platform.platform(), torch=str(torch.__version__),
                policy=plan["learner"], source_sha256=plan["sources"], matching_v3_file_sha256=hashes,
                nominal_study_sha256=retrain.digest(plan), randomized_study_sha256=retrain.digest(randomized),
                capture_outside=out_and_back, capture_inside=inside, natural_standby=standby)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--save", action="store_true", help="Create evidence.json once instead of writing to stdout")
    options = parser.parse_args()
    data = json.dumps(verify(), ensure_ascii=False, allow_nan=False, indent=2)
    if options.save:
        with Path(__file__).with_name("evidence.json").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(data + "\n")
    else:
        print(data)
