"""Assess and then symbolically predict the two increments of the four-stage narrowband state."""
import argparse
import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.core import load_brain_neuron_data
from src.metrics import increment_r2, state_increment_r2
from src.search import build_processor
from src.utils import write_json
from src.utils.log_format import configure_logging

STEPS = [{"op": "node_mean"},
         {"op": "causal_narrowband", "period": 120, "half_life": 50, "stages": 4}]
SPLITS = {"train": (1024, 17280), "val": (17920, 23040), "test": (23680, 28800)}
AGREEMENT_TOLERANCE = .01


def equally_spaced(n, count):
    return np.rint(np.linspace(0, n - 1, count)).astype(int)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(run, data_dir):
    if (run / "config.json").exists():
        raise FileExistsError(f"Run already exists: {run}")
    rec = load_brain_neuron_data(data_dir)
    if rec.data.shape != (28801, 62130) or len(rec.segments) != 1:
        raise ValueError("This replay expects the full 28,801 by 62,130 single recording.")
    state = build_processor(STEPS, operation_timeout=None)(rec).data
    if state.shape != (28801, 2) or not np.isfinite(state).all():
        raise ValueError("Invalid narrowband state")
    np.save(run / "state.npy", state)
    x, y = state[:-1], np.diff(state, axis=0)
    development = {}
    for key in ("train", "val"):
        interval = slice(*SPLITS[key])
        development["x_" + key] = x[interval]
        development["y_" + key] = y[interval]
    np.savez(run / "development.npz", **development)
    write_json(run / "config.json", dict(
        data=str(data_dir.resolve()), input_shape=rec.data.shape, sampling_rate_hz=rec.sampling_rate,
        steps=STEPS, state_columns=["real", "imag"], label="state[t+1] - state[t]",
        origin_splits_half_open=SPLITS, warmup=1024, gaps=640, audit_size=512,
        raw_slope_multipliers=[1, 1.25, 2], prior_point="training affine fit, full validation pooled R2",
        agreement_absolute_r2=AGREEMENT_TOLERANCE, state_sha256=sha256(run / "state.npy"),
        development_sha256=sha256(run / "development.npz")))
    logging.info("Prepared %s states and chronological splits at %s", state.shape, run)


def assess(run):
    from playground.legacy.scripts.narrowband_sr.assess import preassess

    dest = run / "preassessment.json"
    if dest.exists() or (run / "selected.json").exists():
        raise FileExistsError("Pre-assessment has already been frozen or equations selected.")
    with np.load(run / "development.npz") as dev:
        report = preassess(*(dev[k] for k in ("x_train", "y_train", "x_val", "y_val")))
    report.update(agreement_absolute_r2=AGREEMENT_TOLERANCE,
                  frozen_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                  development_sha256=sha256(run / "development.npz"))
    write_json(dest, report)
    logging.info("Frozen validation R2 %.8f; preassessment SHA-256 %s",
                 report["validation_forecast_r2"], sha256(dest))


def search(run, python):
    digest = sha256(run / "preassessment.json")
    if (run / "selected.json").exists():
        raise FileExistsError("Equations have already been selected for this run.")
    logging.info("Starting PySR after pre-assessment %s", digest)
    with (run / "pysr.log").open("a") as out:
        subprocess.run([python, str(Path(__file__).parent / "narrowband_sr/search.py"), str(run)],
                       stdout=out, stderr=subprocess.STDOUT, check=True)
    if sha256(run / "preassessment.json") != digest:
        raise ValueError("Pre-assessment changed during search")
    write_json(run / "search_lock.json", dict(preassessment_sha256=digest,
               selected_sha256=sha256(run / "selected.json")))


def scores(target, pred):
    centered = target - target.mean(axis=0)
    sst = np.sum(centered**2, axis=0)
    sse = np.sum((target - pred)**2, axis=0)
    return {"n": len(target), "pooled": float(1 - sse.sum()/sst.sum()),
            "coordinates": (1 - sse/sst).tolist()}


def whole_block_upper(x, y, prior):
    """Add disjoint residual lower bounds, retaining the full block's R² denominator."""
    from playground.legacy.scripts.narrowband_sr.assess import audit_profile

    cap = prior["raw_caps"][0]
    group_count = 10
    group_sse_lower = []
    for offset in range(group_count):
        x_group, y_group = x[offset::group_count], y[offset::group_count]
        profile = audit_profile(x_group, y_group, [cap], prior["affine_matrix"],
                                prior["affine_intercept"])
        group_sst = np.sum((y_group - y_group.mean(axis=0))**2)
        group_sse_lower.append(float(group_sst * (1 - profile["profile"][0]["upper"])))
    total_sst = np.sum((y - y.mean(axis=0))**2)
    return dict(raw_cap=cap, groups=group_count, grouping="frame offset modulo 10",
                group_sse_lower=group_sse_lower, total_sst=float(total_sst),
                upper_r2=float(1 - sum(group_sse_lower)/total_sst))


def affine_diagnostics(selected):
    """For an affine PySR winner, recover its exact global slope from its Jacobian."""
    matrix = np.zeros((2, 2))
    for j, component in enumerate(selected["components"]):
        for term in component["terms"]:
            powers = tuple(term["powers"])
            if powers == (0, 0):
                continue
            if powers not in ((1, 0), (0, 1)):
                return None
            k = powers.index(1)
            matrix[j, k] = term["coefficient"] * selected["output_scale"][j] / selected["input_scale"][k]
    eigenvalues = np.linalg.eigvals(np.eye(2) + matrix)
    angle = abs(np.angle(eigenvalues[0]))
    return dict(raw_jacobian=matrix.tolist(), global_slope=float(np.linalg.norm(matrix, ord=2)),
                rotation_period_frames=float(2*np.pi/angle) if np.iscomplexobj(eigenvalues) and angle else None)


def evaluate(run):
    from playground.legacy.scripts.narrowband_sr.assess import audit_profile
    from playground.legacy.scripts.narrowband_sr.search import predict_selected

    prior = json.loads((run / "preassessment.json").read_text())
    selected = json.loads((run / "selected.json").read_text())
    lock = json.loads((run / "search_lock.json").read_text())
    if (lock["selected_sha256"] != sha256(run / "selected.json") or
            lock["preassessment_sha256"] != sha256(run / "preassessment.json")):
        raise ValueError("Frozen pre-assessment or equations have changed")
    if sha256(run / "state.npy") != json.loads((run / "config.json").read_text())["state_sha256"]:
        raise ValueError("Recording changed after preprocessing")
    state = np.load(run / "state.npy")
    x, y = state[:-1], np.diff(state, axis=0)
    pred = predict_selected(selected, x)
    affine = x @ np.asarray(prior["affine_matrix"]).T + prior["affine_intercept"]
    ref = equally_spaced(len(y), 768)
    test = np.arange(*SPLITS["test"])
    audit = test[equally_spaced(len(test), 512)]
    sets = {k: slice(*v) for k, v in SPLITS.items()}
    sets.update(test_audit=audit, historical_queries=ref)
    paired = {k: {"pysr": scores(y[idx], pred[idx]), "affine": scores(y[idx], affine[idx])}
              for k, idx in sets.items()}
    profile = audit_profile(x[audit], y[audit], prior["raw_caps"], prior["affine_matrix"],
                            prior["affine_intercept"])
    slope = float(np.max(pdist(pred[audit]) / pdist(x[audit])))
    delta = paired["test"]["pysr"]["pooled"] - prior["validation_forecast_r2"]
    historical = dict(state_increment_r2=state_increment_r2(state, score_only=True),
                      increment_r2=increment_r2(state))
    blocks = [scores(y[idx], pred[idx])["pooled"] for idx in np.array_split(test, 5)]
    full_bound = whole_block_upper(x[test], y[test], prior)
    diagnostics = affine_diagnostics(selected)
    if diagnostics and diagnostics["global_slope"] <= full_bound["raw_cap"]:
        if full_bound["upper_r2"] + 1e-9 < paired["test"]["pysr"]["pooled"]:
            raise ArithmeticError("A globally feasible formula exceeded the computed upper bound")
    result = dict(scores=paired, test_1024_frame_block_r2=blocks, historical_metrics=historical,
                  whole_test_primary_cap=full_bound, affine_pysr=diagnostics,
                  test_audit_profile=profile, test_audit_pysr_max_pair_slope_raw=slope,
                  test_audit_caps_satisfied=(slope <= np.array(prior["raw_caps"])).tolist(),
                  preforecast=prior["validation_forecast_r2"], test_minus_preforecast=delta,
                  within_preregistered_tolerance=bool(abs(delta) <= AGREEMENT_TOLERANCE),
                  preassessment_sha256=lock["preassessment_sha256"],
                  selected_sha256=lock["selected_sha256"])
    write_json(run / "evaluation.json", result)
    logging.info("Final test pooled R2 %.8f; difference from frozen forecast %+.8f",
                 paired["test"]["pysr"]["pooled"], delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "prepare", "assess", "search", "evaluate"], default="all")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--pysr-python", default=os.environ.get("PYSR_PYTHON", sys.executable))
    args = parser.parse_args()
    if args.stage not in ("prepare", "all") and not args.run_dir:
        parser.error("An existing --run-dir is required for this stage.")
    run_id = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f-fourstage")
    run = (args.run_dir or ROOT / "results/scripts" / Path(__file__).stem / run_id).resolve()
    run.mkdir(parents=True, exist_ok=True)
    configure_logging(run / "run.log", force=True)
    if args.stage in ("all", "prepare"):
        prepare(run, args.data)
    if args.stage in ("all", "assess"):
        assess(run)
    if args.stage in ("all", "search"):
        search(run, args.pysr_python)
    if args.stage in ("all", "evaluate"):
        evaluate(run)


if __name__ == "__main__":
    main()
