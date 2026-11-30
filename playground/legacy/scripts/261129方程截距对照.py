"""After the forecasts are frozen, measure apparent noise on deterministic PySR outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from playground.legacy.scripts.narrowband_sr.search import predict_selected
from playground.legacy.revisit._nugget import fit_shells, gather_shells


experiment = import_module("playground.legacy.scripts.261129复访外推噪声")


def decompose(x, y, formula):
    f = predict_selected(formula, x)
    residual = y - f
    original = gather_shells(x, y)
    reference = fit_shells(original, **experiment.RULES["primary"])
    mask = reference["support"]
    out = dict(variance=original.target_variance, supported=int(mask.sum()),
               n_anchors=len(mask))
    if not mask.any() or original.target_variance <= 0:
        return dict(out, status="unsupported")
    scale = original.target_variance
    intercepts = {"observed": reference["noise"] / scale}
    for name, response in (("formula", f), ("residual", residual),
                           ("formula_minus_residual", f-residual)):
        cached = gather_shells(x, response)
        fit = fit_shells(cached, **experiment.RULES["primary"])
        if not np.array_equal(fit["start_shell"], reference["start_shell"]):
            raise ValueError("The response changed a fitted distance shell")
        intercepts[name] = fit["noise"] / scale
    cross = intercepts["observed"] - intercepts["formula"] - intercepts["residual"]
    # Polarization gives the same signed cross increment from the independently
    # measured semivariances of F+R and F-R (R=Y-F).
    other = (intercepts["observed"]-intercepts.pop("formula_minus_residual"))/2
    if not np.isclose(cross, other, rtol=1e-9, atol=1e-12):
        raise ValueError("The intercept decomposition disagrees with polarization")
    return dict(out, status="ok", ratios=dict(**intercepts, cross=cross),
                polarization_discrepancy=float(cross-other))


def one_case(job):
    source, case = job
    folder = source / case
    selected = folder / "selected.json"
    expected = experiment.read(source / "formulas_lock.json")["cases"][case]["selected.json"]
    if experiment.digest(selected) != expected:
        raise ValueError(f"Formula hash mismatch for {case}")
    formula = experiment.read(selected)
    with np.load(folder / "development.npz") as d:
        train = decompose(d["x_train"], d["y_train"], formula)
    if experiment.digest(folder / "state.npy") != experiment.read(folder / "config.json")["state_sha256"]:
        raise ValueError(f"State hash mismatch for {case}")
    state = np.load(folder / "state.npy")
    begin, end = experiment.SPLITS["test"]
    x = state[begin:end]
    test = decompose(x, state[begin+1:end+1]-x, formula)
    return case, dict(training=train, test=test, formula_sha256=expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=experiment.SOURCE)
    parser.add_argument("--forecast-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if not args.forecast_dir:
        parent = Path("results/scripts/261129复访外推噪声")
        dirs = sorted(p.parent for p in parent.glob("*/comparison.json"))
        if not dirs:
            parser.error("Provide an existing frozen forecast experiment via --forecast-dir")
        args.forecast_dir = dirs[-1]
    lock = args.forecast_dir / "forecast_lock.json"
    if experiment.read(lock)["hashes"] != experiment.hashes(args.forecast_dir, args.source):
        raise ValueError("The primary forecasts or input data changed")
    directory = args.output or (Path("results/scripts") / Path(__file__).stem /
                        datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-control"))
    directory.mkdir(parents=True, exist_ok=False)
    experiment.write(directory / "configuration.json", dict(
        role="post-forecast deterministic control; no estimator selection",
        forecast_dir=str(args.forecast_dir), primary_lock_sha256=experiment.digest(lock),
        source=str(args.source), cases=list(experiment.CASES), splits=["training", "test"],
        rules=experiment.RULES["primary"], unit="divide each raw intercept by variance of observed Y",
        jobs=args.jobs))
    with ProcessPoolExecutor(args.jobs) as pool:
        records = dict(pool.map(one_case, [(args.source, case) for case in experiment.CASES]))
    for case, summaries in records.items():
        baseline = experiment.read(args.forecast_dir / case / "check.json")
        for split in ("training", "test"):
            row = summaries[split]
            primary = (baseline["training_estimate"] if split == "training" else
                       baseline["splits"]["test"]["within_test"])
            if row["supported"] != primary["n_supported"] or (
                row["status"] == "ok" and not np.isclose(row["ratios"]["observed"],1-primary["r2"])
            ):
                raise ValueError("The recomputed observed intercept differs from the frozen score")
    experiment.write(directory / "decomposition.json", records)
    experiment.record(directory, "validated observed intercepts against five frozen forecasts and within-test scores")
    for case, splits in records.items():
        print(case, {s: splits[s].get("ratios") for s in ("training", "test")})


if __name__ == "__main__":
    main()
