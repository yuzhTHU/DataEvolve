"""The four-period recurrence estimate and its historical, test-score comparison."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from playground.legacy.revisit._agreement import agreement_local_trend
from playground.legacy.revisit._trend_gate_uncertainty import trend_gate_jackknife


ROOT = Path(__file__).resolve().parents[4]
PREVIOUS = ROOT / "results/scripts/261129复访趋势自适应/261129-222501-709784-gate"
OLD_SCORES = ROOT / "results/scripts/261129复访外推噪声/261129-215446-425905-nugget/comparison.json"
PLAN_HASH = "3f974cf92df1aaf586c4ae52bea9dd335fe5da16a08669848d3201b84d4d9cea"
# This interval helper from the prior commit is called by the locked jackknife.
INTERVAL_HELPER_HASH = "1842764c41e4d05c12ccc2caa9c6ebd48ab9b90413d7fb97ff02c5f31a35a8cc"
# The archived driver differs from the original 036d434 script only in its
# package imports and repository paths. The mathematical modules are unchanged.
RELOCATED_DRIVER = "261129复访趋势自适应.py"
RELOCATED_DRIVER_HASH = "43704727d62fde41d41c462e42c2b1e649662776a744dbc5484604c4dbbb0bec"
DELETE_LENGTHS = (1024, 2048)


def _read(path):
    return json.loads(path.read_text())


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_frozen_rule():
    """Verify the previous experiment's archived manifest and source fingerprints."""
    plan_path = PREVIOUS / "plan.json"
    if _hash(plan_path) != PLAN_HASH:
        raise ValueError("The source experiment's plan has changed")
    expected = _read(plan_path)["code"]
    expected["_nugget_uncertainty.py"] = INTERVAL_HELPER_HASH
    for name, expected_hash in expected.items():
        folder = ROOT / "playground/legacy/revisit"
        if name == RELOCATED_DRIVER:
            folder = ROOT / "playground/legacy/scripts"
            expected_hash = RELOCATED_DRIVER_HASH
        if _hash(folder / name) != expected_hash:
            raise ValueError(f"The frozen recurrence rule has changed in {name}")
    # This identity is also stored in plans created at the original location.
    return {"source_plan_sha256": PLAN_HASH, "code_sha256": expected}


def estimate_agreement(x_train, y_train):
    """Compute the original signed R² and both full-refit training intervals."""
    verify_frozen_rule()
    x, y = np.asarray(x_train), np.asarray(y_train)
    if x.shape != (16256, 2) or y.shape != x.shape:
        raise ValueError("Expected the same 16,256 two-dimensional training origins as the original experiment")

    point = None
    intervals, deletions = {}, {}
    for frames in DELETE_LENGTHS:
        result = trend_gate_jackknife(x, y, group_frames=frames, gate_fit=agreement_local_trend)
        full = result["estimate"]
        if point is None:
            point = full
        elif point != full:
            raise ArithmeticError("Changing the deletion length changed the full-data estimate")
        key = str(frames)
        intervals[key] = dict(result["intervals"]["gated_r2"], group_count=result["group_count"],
                              confidence=result["confidence"])
        deletions[key] = [{name: row[name] for name in
                           ("start", "stop", "fraction_deleted", "n_supported", "half_support",
                            "mean_gate", "gated_noise", "gated_r2")}
                          for row in result["replicates"]]

    return {"r2": point["gated_r2"], "noise": point["gated_noise"], "variance": point["variance"],
            "mean_weight": point["mean_gate"], "supported": point["n_supported"],
            "half_support": point["half_support"], "coverage": point["support_coverage"],
            "intervals": intervals, "deletions": deletions}


def compare_score(forecast, actual):
    """Compare an archived forecast with a test score from a locked model."""
    estimate = forecast["r2"]
    difference = estimate - actual if estimate is not None else None
    intervals = forecast["intervals"]
    contained = {k: (v["low"] <= actual <= v["high"] if v["status"] == "ok" else None)
                 for k, v in intervals.items()}
    absolute = abs(difference) if difference is not None else None
    return {"r2": estimate, "pysr_test_r2": actual, "difference": difference,
            "absolute_difference": absolute,
            "within_0.01": absolute <= .01 if absolute is not None else None,
            "within_0.05": absolute <= .05 if absolute is not None else None,
            "intervals": intervals, "contained": contained}


def old_comparison():
    """Use the five original frozen forecasts and stored scores of the old PySR formulas."""
    verify_frozen_rule()
    lock = _read(PREVIOUS / "estimates_lock.json")
    if lock["plan"] != PLAN_HASH:
        raise ValueError("The historical forecast lock does not match its plan")
    # This tracked archive independently scored the same five frozen formulas on test.
    scores = _read(OLD_SCORES)
    rows = {}
    for name in _read(PREVIOUS / "plan.json")["cases"]:
        estimates = PREVIOUS / name / "estimates.json"
        if _hash(estimates) != lock["estimates"][name]:
            raise ValueError(f"Historical forecast checksum differs for {name}")
        r2 = _read(estimates)["arms"]["agreement"]["r2"]
        intervals = {}
        for key, by_rule in _read(PREVIOUS / name / "uncertainty.json").items():
            result = by_rule["agreement"]
            if not np.isclose(result["estimate"]["gated_r2"], r2, rtol=0, atol=1e-12):
                raise ValueError(f"Historical interval and point estimate disagree for {name}")
            intervals[key] = dict(result["intervals"]["gated_r2"], group_count=result["group_count"],
                                  confidence=result["confidence"])
        rows[name] = compare_score({"r2": r2, "intervals": intervals}, scores[name]["splits"]["test"]["pysr"])
    return rows
