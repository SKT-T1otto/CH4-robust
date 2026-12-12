"""Offline, weight-free horizontal identification check on the archived D2 calibration.

The linear relative-water law and actuator memory coefficient are assumed known.
Each vehicle independently estimates its drag, thrust scale and water amplitude.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PHYSICS = ROOT / "experiments/ch4_work1_recoverability"
TRACE = PHYSICS / "results/step2_d2_20261124.json"
FIT_STEPS = 16
CHECK_STEPS = 16


def motion_samples(rows, dt, rho):
    """Build one-step equations from measurements, carrying actuator memory from reset."""
    filtered = np.zeros((4, 2))
    features, accelerations, valid = [], [], []
    for step, row in enumerate(rows):
        if row["t"] != step:
            raise ValueError("Expected a contiguous command history starting at reset.")
        p = np.asarray(row["position_m"])[:, :2]
        v = np.asarray(row["velocity_before_mps"])[:, :2]
        v_next = np.asarray(row["velocity_after_mps"])[:, :2]
        command = np.asarray(row["command_mps2"])[:, :2]
        filtered = rho * filtered + (1.0 - rho) * command
        field = np.column_stack((np.sin(.25 * p[:, 1]), np.cos(.22 * p[:, 0])))
        features.append(np.stack((filtered, -v, field), axis=-1))
        accelerations.append((v_next - v) / dt)
        valid.append(row["free_xy"])
    return np.asarray(features), np.asarray(accelerations), np.asarray(valid, dtype=bool)


def fit_vehicle(x, y, dt):
    """Fit (1-dt*d)*s, d, d*beta on free horizontal transitions."""
    if len(x) < 2:
        return None
    coeffs, _, rank, singular = np.linalg.lstsq(x.reshape(-1, 3), y.reshape(-1), rcond=None)
    push, drag, current_drag = coeffs
    if rank != 3 or not 0 < dt * drag < 1:
        return None
    return coeffs, dict(drag_per_s=float(drag), thrust_scale=float(push / (1 - dt * drag)),
                        beta_mps=float(current_drag / drag), condition_number=float(singular[0] / singular[-1]))


def check():
    protocol = json.loads((PHYSICS / "protocol.json").read_text(encoding="utf-8"))
    raw = TRACE.read_bytes()
    archive = json.loads(raw)
    case, = [row for row in archive["nominal"] if row["law"] == "linear"]
    dt = protocol["control"]["dt"]
    rho = protocol["nominal_references"]["relative_water"]["propulsion_lag"]
    rows = case["records"][:FIT_STEPS + CHECK_STEPS]
    if archive["noise"] != "N0" or len(rows) != FIT_STEPS + CHECK_STEPS:
        raise ValueError("Expected a complete prefix of the original noise-free calibration.")
    x, y, valid = motion_samples(rows, dt, rho)
    vehicles = []
    for i, role in enumerate(protocol["control"]["role_order"]):
        train = valid[:FIT_STEPS, i]
        test = valid[FIT_STEPS:, i]
        fit = fit_vehicle(x[:FIT_STEPS, i][train], y[:FIT_STEPS, i][train], dt)
        result = dict(role=role, fit_steps=int(train.sum()), check_steps=int(test.sum()), estimate=None)
        if fit is not None:
            coeffs, result["estimate"] = fit
            if test.any():
                error = dt * (x[FIT_STEPS:, i][test] @ coeffs - y[FIT_STEPS:, i][test])
                result["max_next_horizontal_velocity_error_mps"] = float(np.max(np.linalg.norm(error, axis=1)))
        vehicles.append(result)
    return dict(source=TRACE.relative_to(ROOT).as_posix(), source_sha256=sha256(raw).hexdigest(),
                policy="archived D2", rl_updates=0, case_index=case["index"],
                law=case["law"], noise=archive["noise"], dt_s=dt, known_actuator_memory=rho,
                fit_steps=[0, FIT_STEPS - 1], check_steps=[FIT_STEPS, FIT_STEPS + CHECK_STEPS - 1],
                measurements=["position_m", "velocity_before_mps", "velocity_after_mps", "command_mps2"],
                offline_validity_mask="free_xy", vehicles=vehicles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="read the calibration and print the results")
    if parser.parse_args().execute:
        print(json.dumps(check(), indent=2, allow_nan=False))
    else:
        parser.print_help()
