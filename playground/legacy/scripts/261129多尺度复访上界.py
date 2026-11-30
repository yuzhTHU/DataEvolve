"""Learn a spatial scale on past recurrences, then certify two held-out intervals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from playground.legacy.revisit import (audit_witness, calibrate_support, epsilon_ceiling,
                                 make_modulus, query_support, refine_ceiling, rms_ceiling)
from playground.legacy.scripts.narrowband_sr.search import predict_selected


CASES = ("nb32_h8", "nb32_h32", "spatial_raw", "spatial_ewma8", "shear_nb120")
VISITS = (4, 6)
SOURCE = Path("results/scripts/261129多方案符号回归/261129-204229-955559-comparison")
SPLITS = {"validation": (17920, 23040), "test": (23680, 28800)}
QUANTILES = ("0.9", "0.95", "0.99")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def record(run, *event):
    line = " ".join((now(), *(str(x) for x in event)))
    with (run / "events.log").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def calibrate(job):
    run, source, case = job
    folder = source / case
    with np.load(folder / "development.npz") as data:
        x, y = data["x_train"], data["y_train"]
    fitted = {str(k): calibrate_support(x, y, visits_per_fold=k) for k in VISITS}
    write(run / case / "calibration.json", fitted)
    record(run, case, "calibrated")


def lock(run, source):
    return {"plan": digest(run / "plan.json"),
            "calibration": {s: digest(run / s / "calibration.json") for s in CASES},
            "development": {s: digest(source / s / "development.npz") for s in CASES}}


def sst(y):
    return float(np.sum((y - y.mean(axis=0))**2))


def score(y, pred):
    return 1 - float(np.sum((y-pred)**2)) / sst(y)


def lift(cert, share):
    """Unconstrained rows fit their targets exactly in the finite-design relaxation."""
    cert["upper_full"] = 1 - (1-cert["upper"])*share
    cert["lower_full"] = 1 - (1-cert["lower"])*share


def evaluate_split(x, y, pred, x_train, y_train, calibration, visits, split):
    result = {"pysr_r2": score(y, pred), "zero_r2": score(y, np.zeros_like(y)),
              "rows": len(y), "status": calibration["status"]}
    if calibration["status"] != "ok":
        return dict(result, reason=calibration["reason"], upper_full=1.)
    mask, local, counts = query_support(x_train, y_train, x, calibration["radius_raw"],
                                        visits_per_fold=visits)
    result.update(coverage=float(mask.mean()), supported=int(mask.sum()),
                  median_blocks_by_fold=np.median(counts, axis=0).tolist(),
                  local_r2=score(y, local))
    if mask.sum() < 2 or sst(y[mask]) == 0:
        return dict(result, status="no_supported_variation", upper_full=1.)
    x_s, y_s, pred_s = x[mask], y[mask], pred[mask]
    share = sst(y_s)/sst(y)
    result.update(supported_sst_share=share, local_r2_supported=score(y_s, local[mask]),
                  pysr_r2_supported=score(y_s, pred_s))
    rms = rms_ceiling(x_s, y_s, calibration, witness=pred_s)
    lift(rms, share)
    result["rms"] = rms
    # Full p95 comparison in both periods and both support settings. Full p90/p99
    # on the primary test partition quantify sensitivity to the tail probability.
    qs = QUANTILES if visits == 4 and split == "test" else ("0.95",)
    result["envelopes"] = {}
    for q in qs:
        modulus = make_modulus(calibration, q)
        cert = epsilon_ceiling(x_s, y_s, modulus)
        if cert["solver_gap"] * share > .01:
            cert = refine_ceiling(x_s, y_s, modulus, cert)
        lift(cert, share)
        cert.update(audit_witness(x_s, pred_s, modulus))
        result["envelopes"][q] = cert
    return result


def evaluate(job):
    run, source, case = job
    folder = source / case
    config = read(folder / "config.json")
    if digest(folder / "state.npy") != config["state_sha256"]:
        raise ValueError(f"Source trajectory changed for {case}")
    model_path = folder / "selected.json"
    if digest(model_path) != read(source / "formulas_lock.json")["cases"][case]["selected.json"]:
        raise ValueError(f"Source formula hash mismatch for {case}")
    formulas = read(model_path)
    state = np.load(folder / "state.npy")
    calibrations = read(run / case / "calibration.json")
    with np.load(folder / "development.npz") as data:
        train_x, train_y = data["x_train"], data["y_train"]
        if not np.array_equal(train_x, state[1024:17280]) or not np.array_equal(
                train_y, state[1025:17281] - train_x):
            raise ValueError("Training data and saved trajectory disagree")
    records = {}
    for split, (start, stop) in SPLITS.items():
        x = state[start:stop]
        y = state[start+1:stop+1] - x
        pred = predict_selected(formulas, x)
        for visits in VISITS:
            key = f"{split}_{visits}"
            records[key] = evaluate_split(x, y, pred, train_x, train_y,
                                          calibrations[str(visits)], visits, split)
            write(run / case / f"{key}.json", records[key])
            record(run, case, key, "evaluated")
    return case, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--stage", choices=("calibrate", "evaluate", "all"), default="all")
    args = parser.parse_args()
    if not args.run_dir and args.stage == "evaluate":
        parser.error("--stage evaluate requires a frozen --run-dir")
    run = args.run_dir or (Path("results/scripts") / Path(__file__).stem /
                           datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f-revisit"))
    jobs = [(run, args.source, case) for case in CASES]
    run.mkdir(parents=True, exist_ok=True)
    record(run, run, args.stage, "jobs", args.jobs)
    if args.stage in ("calibrate", "all"):
        if (run / "plan.json").exists():
            raise FileExistsError(f"Plan already exists in {run}")
        write(run / "plan.json", dict(created=now(), source=str(args.source), cases=CASES,
              train=(1024, 17280), splits=SPLITS, primary_visits_per_fold=4,
              sensitivity_visits_per_fold=6, training_coverage=.8, anchors=512, block_length=256,
              primary_quantile=.95, sensitivity_quantiles=(.90, .99),
              bandwidth="largest admissible radius within one paired block SE on a common core",
              primary="all-pair step amplitude cap on supported endpoints",
              secondary="nested within-cell RMS caps with training grid origin and training shell amplitudes",
              target="one-frame increment; sum coordinate SSE / total centered sum of squares",
              gap_policy="unsupported test rows unconstrained; full denominator",
              solver={"max_rounds": 5, "iterations": 300, "refine_if_full_width_above": .01}))
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(calibrate, jobs))
        write(run / "calibration_lock.json", dict(frozen=now(), hashes=lock(run, args.source)))
        record(run, "froze all training calibrations")
    if args.stage in ("evaluate", "all"):
        if read(run / "calibration_lock.json")["hashes"] != lock(run, args.source):
            raise ValueError("Frozen calibration, plan or source development file changed")
        with ProcessPoolExecutor(args.jobs) as pool:
            result = dict(pool.map(evaluate, jobs))
        write(run / "comparison.json", result)


if __name__ == "__main__":
    main()
