"""Estimate a zero-distance increment semivariance and compare with frozen PySR equations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from playground.legacy.revisit import block_jackknife, fit_shells, gather_shells, shell_profile
from playground.legacy.scripts.narrowband_sr.search import predict_selected

reference = import_module("playground.legacy.scripts.261129多尺度复访上界")
CASES, SOURCE = reference.CASES, reference.SOURCE
read, write, digest, record = reference.read, reference.write, reference.digest, reference.record
TRAIN = (1024, 17280)
SPLITS = {"training": TRAIN, **reference.SPLITS}
RULES = {
    "primary": dict(power=2, width=3),
    "linear_distance": dict(power=1, width=3),
    "four_shells": dict(power=2, width=4),
    "skip_nearest": dict(power=2, width=3, skip=1),
    "six_blocks_per_fold": dict(power=2, width=3, visits_per_fold=6),
}


def variance(y):
    return float(np.mean(np.sum((y-y.mean(axis=0))**2, axis=1)))


def json_values(value):
    """Null represents an unsupported estimate in the archived JSON."""
    if isinstance(value, dict):
        return {k: json_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_values(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def summarize(shells, fit, y):
    mask = fit["support"]
    n = int(mask.sum())
    info = dict(n_supported=n, coverage=n/len(mask), n_anchors=len(mask),
                variance=variance(y), state_rms=float(shells.state_rms))
    if not n:
        return dict(info, status="unsupported", noise=None, r2=None, supported_r2=None)
    a = float(fit["noise"])
    v = info["variance"]
    vc = variance(y[shells.anchor_index[mask]])
    radius = fit["mean_distance"][mask]
    return dict(info, status="ok", noise=a, r2=1-a/v, projected_r2=float(np.clip(1-a/v, 0, 1)),
                supported_variance=vc, supported_r2=(1-a/vc if vc>0 else None),
                negative_local_fraction=float(np.mean(fit["intercept"][mask] < 0)),
                nearest_distance_p10_med_p90=np.quantile(radius[:, 0], [.1,.5,.9]),
                outer_distance_median=float(np.median(radius[:, -1])),
                inner_frames_median=float(np.median(fit["points_per_shell"][mask, 0])),
                inner_blocks_median=float(np.median(fit["blocks_per_shell"][mask, 0])))


def calibrate(job):
    run, source, case = job
    with np.load(source / case / "development.npz") as archive:
        x, y = archive["x_train"], archive["y_train"]
    shells = gather_shells(x, y)
    summaries = {}
    for name, params in RULES.items():
        fit = fit_shells(shells, **params)
        summaries[name] = summarize(shells, fit, y)
        if name == "primary":
            # Retain the local curves, original times and frame/block support of every anchor.
            mask = fit["support"]
            anchors = dict(index=shells.anchor_index, support=mask, bounds=shells.bounds,
                           start_shell=fit["start_shell"], intercept=fit["intercept"],
                           slope=fit["slope"], distance=fit["mean_distance"],
                           predictor=fit["predictor"], gamma=fit["semivariance"],
                           points=fit["points_per_shell"], blocks=fit["blocks_per_shell"])
            write(run / case / "anchors.json", json_values(anchors))
    uncertainty = {str(length): block_jackknife(shells, y, group_frames=length)
                   for length in (1024, 2048)}
    write(run / case / "forecast.json", json_values(dict(rules=summaries, fixed_radius_profile=shell_profile(shells), uncertainty=uncertainty)))
    record(run, case, "forecast saved")


def hashes(run, source):
    return dict(plan=digest(run / "plan.json"),
                cases={c: dict(forecast=digest(run / c / "forecast.json"),
                               anchors=digest(run / c / "anchors.json"),
                               development=digest(source / c / "development.npz")) for c in CASES})


def evaluate(job):
    run, source, case = job
    folder = source / case
    formula_file = folder / "selected.json"
    if digest(formula_file) != read(source / "formulas_lock.json")["cases"][case]["selected.json"]:
        raise ValueError(f"Selected equation changed for {case}")
    if digest(folder / "state.npy") != read(folder / "config.json")["state_sha256"]:
        raise ValueError(f"Source trajectory changed for {case}")
    formula = read(formula_file)
    state = np.load(folder / "state.npy")
    saved = read(run / case / "forecast.json")
    anchors = read(run / case / "anchors.json")
    forecast = saved["rules"]["primary"]
    out = dict(training_estimate=forecast, rules=saved["rules"],
               jackknife={k: u["intervals"]["r2"] for k,u in saved["uncertainty"].items()},
               splits={})
    for name, (begin, end) in SPLITS.items():
        x = state[begin:end]
        y = state[begin+1:end+1] - x
        pred = predict_selected(formula, x)
        score = reference.score(y, pred)
        v = variance(y)
        transferred = (1-forecast["noise"]/v if forecast["noise"] is not None else None)
        row = dict(variance=v, pysr=score, noise_over_current_variance_r2=transferred,
                   difference=(forecast["r2"]-score if forecast["r2"] is not None else None))
        if name == "training":
            ix = np.array(anchors["index"])[anchors["support"]]
            row["pysr_supported_anchors"] = reference.score(y[ix],pred[ix]) if len(ix)>1 else None
        if name == "test":
            # A descriptive same-period check, with fewer available distant visits.
            # Keep the same block lengths, support threshold, powers and frame weights.
            shells = gather_shells(x, y)
            fit = fit_shells(shells, **RULES["primary"])
            diag = summarize(shells, fit, y)
            ix = shells.anchor_index[fit["support"]]
            diag["pysr_supported_anchors"] = reference.score(y[ix], pred[ix]) if len(ix)>1 else None
            row["within_test"] = diag
        out["splits"][name] = row
    write(run / case / "check.json", json_values(out))
    record(run, case, "compared with frozen equation")
    return case, json_values(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--stage", choices=["calibrate","evaluate","all"], default="all")
    args = parser.parse_args()
    if args.stage=="evaluate" and not args.run_dir:
        parser.error("--run-dir is required for evaluation")
    run = args.run_dir or (Path("results/scripts") / Path(__file__).stem /
                           datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f-nugget"))
    run.mkdir(parents=True, exist_ok=True)
    jobs = [(run, args.source, c) for c in CASES]
    record(run, args.stage, run, args.jobs)
    if args.stage in ("calibrate","all"):
        if (run/"plan.json").exists():
            raise FileExistsError(run/"plan.json")
        write(run/"plan.json",dict(time=reference.now(), source=str(args.source), cases=CASES,
              splits=SPLITS, n_anchors=512, retained_block=256, gap=256,
              shells="successive sqrt(2) radii in units of training total state RMS",
              positive_distance_predictor="actual mean of d**power; equal occupied visit-block weights; both folds must supply visits",
              rules=RULES, primary_forecast="1 - mean raw supported intercept / full training trace variance",
              negative_fits="keep before averaging and scoring; projected score shown separately",
              primary_coverage_diagnostic=.80, jackknife_groups_frames=[1024,2048],
              diagnostics=["within-test same procedure", "train noise divided by held-out response variance",
                           "train and within-test PySR on the same supported anchors"],
              primary_comparison="training forecast minus previous frozen full-test PySR R2"))
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(calibrate,jobs))
        write(run/"forecast_lock.json",dict(time=reference.now(), hashes=hashes(run,args.source)))
        record(run, "froze forecasts for all five cases")
    if args.stage in ("evaluate","all"):
        if read(run/"forecast_lock.json")["hashes"] != hashes(run,args.source):
            raise ValueError("Frozen forecasts or source development files changed")
        with ProcessPoolExecutor(args.jobs) as pool:
            out=dict(pool.map(evaluate,jobs))
        write(run/"comparison.json",out)


if __name__ == "__main__":
    main()
