"""Check the frozen shell extrapolation on four bivariate laws with known noise."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np


TRUTH = {
    "noise_only": (0.5, 0.0),
    "linear_constant_noise": (0.5, 0.8),
    "linear_varying_noise": (0.5, 0.8),
    "unresolved_smooth": (0.0, 1.0),
}
SEED = 261129029
ROWS = 16256


def make_cases(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (ROWS, 2))
    error = .5 * rng.normal(size=(ROWS, 2))
    signal = np.sqrt(3) * x
    # Both fine-scale components have zero population mean, and together have energy 2.
    phase = 256 * np.pi * x[:, 0]
    y = {
        "noise_only": error,
        "linear_constant_noise": signal + error,
        "linear_varying_noise": signal + np.sqrt(1 + .8 * x[:, 0:1]) * error,
        "unresolved_smooth": np.sqrt(2) * np.column_stack((np.cos(phase), np.sin(phase))),
    }
    return x, y


def one_seed(seed):
    from playground.legacy.revisit._nugget import fit_shells, gather_shells
    from playground.legacy.revisit._nugget_uncertainty import block_jackknife

    x, cases = make_cases(seed)
    records = {}
    for case, y in cases.items():
        shells = gather_shells(x, y)
        estimate = fit_shells(shells)
        noise = float(estimate["noise"])
        variance = float(np.var(y, axis=0).sum())
        row = dict(noise=noise, total_variance=variance, r2=1-noise/variance,
                   coverage=float(estimate["coverage"]))
        selected = shells.anchor_index[estimate["support"]]
        if case == "linear_varying_noise":
            row["mean_true_anchor_noise"] = float((.5 * (1 + .8 * x[selected, 0])).mean())
        else:
            row["mean_true_anchor_noise"] = TRUTH[case][0]
        first_distance = estimate["mean_distance"][estimate["support"], 0]
        row["median_first_shell_distance_raw"] = float(np.median(first_distance) * shells.state_rms)
        if seed == SEED:
            interval = block_jackknife(shells, y)
            row["r2_interval"] = interval["intervals"]["r2"]
            row["noise_interval"] = interval["intervals"]["noise"]
        records[case] = row
    return seed, records


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--replicates", type=int, default=8)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.jobs < 1 or args.replicates < 1:
        ap.error("--jobs and --replicates must be positive")
    directory = args.output or (Path("results/scripts") / Path(__file__).stem /
                        datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-synthetic"))
    directory.mkdir(parents=True, exist_ok=False)
    config = dict(rows=ROWS, seeds=[SEED+i for i in range(args.replicates)],
                  targets="raw two-dimensional response; exact population noise trace and R²",
                  design="independent uniform coordinates on [-1,1]",
                  cases={"noise_only":"Y=E",
                         "linear_constant_noise":"Y=sqrt(3)X+E",
                         "linear_varying_noise":"Y=sqrt(3)X+sqrt(1+0.8X[0])*E",
                         "unresolved_smooth":"Y=sqrt(2)*(cos(256πX[0]),sin(256πX[0]))"},
                  error="E~N(0,0.25I) independent of X", truth=TRUTH,
                  jackknife="first seed, same primary method as the real data; group_frames=1024",
                  primary="mean raw anchor intercept / response total variance, no clipping",
                  jobs=args.jobs)
    write_json(directory / "configuration.json", config)
    start = time.monotonic()
    seeds = config["seeds"]
    with (directory / "run.log").open("w", buffering=1) as log, ProcessPoolExecutor(args.jobs) as pool:
        results = {}
        for seed, rows in pool.map(one_seed, seeds):
            results[seed] = rows
            print(f"Completed seed {seed} in {time.monotonic()-start:.1f}s", file=log)
    summary = {}
    for name, (noise_truth, r2_truth) in TRUTH.items():
        predicted = np.array([r[name]["r2"] for r in results.values()])
        noise = np.array([r[name]["noise"] for r in results.values()])
        coverage = np.array([r[name]["coverage"] for r in results.values()])
        summary[name] = dict(population_r2=r2_truth, population_noise=noise_truth,
                             mean_noise=float(noise.mean()), mean_r2=float(predicted.mean()),
                             mean_r2_error=float(predicted.mean()-r2_truth),
                             r2_min=float(predicted.min()), r2_max=float(predicted.max()),
                             mean_anchor_coverage=float(coverage.mean()),
                             mean_true_supported_noise=float(np.mean([
                                 r[name]["mean_true_anchor_noise"] for r in results.values()])),
                             mean_median_first_distance=float(np.mean([
                                 r[name]["median_first_shell_distance_raw"] for r in results.values()])),
                             first_seed_r2=results[SEED][name]["r2"],
                             first_seed_interval=results[SEED][name]["r2_interval"])
    write_json(directory / "replicates.json", results)
    write_json(directory / "summary.json", summary)
    print(directory)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
