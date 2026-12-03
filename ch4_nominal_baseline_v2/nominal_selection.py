"""Development plateau rule and the previously registered independent nominal admission."""
import numpy as np


SEEDS = (2729, 3733, 4751)
INTERVAL = 20
MIN_PER_SEED = 20
MEAN_SUCCESS = 0.70
MAX_SWING = 2
HIGH_TARGET_SEED_FLOOR = 0.60


def score(rows):
    n = len(rows)
    successes = sum(r["success"] for r in rows)
    handoffs = sum(r["handoff"] for r in rows)
    return dict(n=n, successes=successes, success_rate=successes/n, handoffs=handoffs,
                success_given_handoff=successes/handoffs if handoffs else None,
                collisions=sum(r["termination"] == "obstacle_collision" for r in rows),
                mean_cost=float(np.mean([r["cost"] for r in rows])),
                mean_return=float(np.mean([r["team_return"] for r in rows])),
                search_window_rate=sum(r["search_window"] for r in rows)/n,
                executor_window_rate=sum(r["executor_window"] for r in rows)/n)


def select(curves, d2, until):
    eligible = []
    for end in range(3*INTERVAL, until+1, INTERVAL):
        epochs = [end-2*INTERVAL, end-INTERVAL, end]
        if any((s, k) not in curves for s in SEEDS for k in epochs):
            continue
        successes = np.array([[curves[s,k]["successes"] for k in epochs] for s in SEEDS])
        if (successes.min() < MIN_PER_SEED or (successes.mean(axis=0)/32).min() < MEAN_SUCCESS
                or np.ptp(successes, axis=1).max() > MAX_SWING):
            continue
        cost = float(np.mean([curves[s,end]["mean_cost"] for s in SEEDS]))
        if cost < d2["mean_cost"]:
            eligible.append(dict(episode=end, mean_cost=cost))
    return min(eligible, key=lambda x: (x["mean_cost"], x["episode"]), default=None)


def admission(reference, policies, config):
    n = config["scenes"]
    if (len(reference) != n or set(policies) != set(SEEDS)
            or any(len(rows) != n for rows in policies.values())):
        raise ValueError("Admission requires the same 100 scenes and all three training seeds.")
    sources = [r["source"] for r in reference]
    if (any(s["group"] != "nominal_admission" or s["episode_id"] != i for i,s in enumerate(sources))
            or len({s["physical_fingerprint"] for s in sources}) != n
            or any([r["source"] for r in rows] != sources for rows in policies.values())):
        raise ValueError("Unpaired or repeated physical scenes in admission.")
    scores = {s:score(rows) for s,rows in policies.items()}
    differences = np.array([r["cost"] for r in reference]) - np.mean(
        [[r["cost"] for r in policies[s]] for s in SEEDS], axis=0)
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = rng.integers(n, size=(config["bootstrap_draws"], n))
    tail = (1-config["confidence_level"])/2
    ci_lower, ci_upper = np.quantile(differences[draws].mean(axis=1), [tail, 1-tail]).tolist()
    mean = sum(r["successes"] for r in scores.values()) / (n*len(SEEDS))
    passed = dict(mean_success=mean >= config["mean_seed_success_at_least"],
                  each_seed_success=all(r["success_rate"] >= config["each_seed_success_at_least"] for r in scores.values()),
                  paired_cost=ci_lower > config["d2_paired_cost_improvement_ci_lower_above"],
                  search_coverage=all(r["search_window_rate"] >= config["each_seed_search_window_rate_at_least"] for r in scores.values()),
                  executor_coverage=all(r["executor_window_rate"] >= config["each_seed_executor_window_rate_at_least"] for r in scores.values()))
    admitted = all(passed.values())
    high_success = admitted and mean >= MEAN_SUCCESS and all(r["success_rate"] >= HIGH_TARGET_SEED_FLOOR for r in scores.values())
    return dict(admitted=admitted, meets_high_success_target=high_success, checks=passed, by_seed={str(k):v for k,v in scores.items()},
                d2=score(reference), mean_seed_success=mean,
                mean_paired_cost_improvement=float(differences.mean()), paired_cost_ci95=[ci_lower,ci_upper],
                independent_physical_scenes=n)
