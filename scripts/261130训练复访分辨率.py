"""Freeze training-only recurrence estimates, then optionally compare archived PySR scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from src.metrics.predictability.resolution import revisit_resolution_ceiling


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/scripts"
OUT = RESULTS / Path(__file__).stem
SOURCES = (
    (RESULTS / "261129多方案符号回归/261129-204229-955559-comparison",
     ("nb32_h32", "nb32_h8", "shear_nb120", "spatial_ewma8", "spatial_raw")),
    (RESULTS / "261129冻结一致性预测与符号回归/261129-223216-725004-prospective",
     ("global_delay8", "population_moments", "spatial_dipole_xy", "trailing_level_slope25")),
)
SYNTHETIC = ("noise", "one_cycle", "128_cycles")
SEEDS = tuple(range(113001, 113017))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_text())


def synthetic(name, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(16256, 2))
    noise = rng.normal(scale=np.sqrt(.125), size=(len(x), 2))
    if name == "noise":
        return x, noise, 0.
    cycles = {"one_cycle": 1, "128_cycles": 128}[name]
    angle = 2 * np.pi * cycles * x[:, 0]
    signal = np.column_stack((np.cos(angle), np.sin(angle)))
    # Sum of the two signal variances is 1, sum of noise variances is 1/4.
    return x, signal + noise, .8


def score_real(folder):
    with np.load(folder / "development.npz") as data:
        x, y = data["x_train"], data["y_train"]
    if x.shape != y.shape or x.shape != (16256, 2):
        raise ValueError(f"Unexpected training shape for {folder.name}")
    central = revisit_resolution_ceiling(x, y)
    fields = ("status", "selected_depth", "fine_depth", "radius_rms", "r2_estimate", "r2_upper")
    sensitivity = {}
    for block in (128, 512):
        variant = revisit_resolution_ceiling(x, y, block=block)
        sensitivity[str(block)] = {k: variant.get(k) for k in fields}
    return dict(case=folder.name, estimate=central, block_sensitivity=sensitivity)


def cell_oracle(name, splits, depth):
    """Integrate squared conditional mean on the frozen rectangles exactly in real arithmetic."""
    if name == "noise":
        return 0.
    cycles = {"one_cycle": 1, "128_cycles": 128}[name]
    cells = [(np.zeros(2), np.ones(2))]
    for level in splits[:depth]:
        children = []
        for (low, high), split in zip(cells, level, strict=True):
            axis = split["axis"]
            cut = np.clip(split["threshold"], low[axis], high[axis])
            left_high, right_low = high.copy(), low.copy()
            left_high[axis] = right_low[axis] = cut
            children.extend(((low, left_high), (right_low, high)))
        cells = children
    widths = np.array([high - low for low, high in cells])
    return float(.8 * np.sum(widths.prod(axis=1) * np.sinc(cycles * widths[:, 0])**2))


def score_synthetic(job):
    name, seed = job
    x, y, truth = synthetic(name, seed)
    est = revisit_resolution_ceiling(x, y)
    splits = est.pop("tree_splits")
    # Real results retain individual leaves. The seeded simulations store exact
    # integrals and level diagnostics; the full trees reproduce from the seeds.
    for level in est["pilot_profile"]:
        level.pop("leaves", None)
    exact = {"full_oracle": truth}
    if est["r2_resolved_upper"] is not None:
        fine = cell_oracle(name, splits, est["fine_depth"])
        coarse = cell_oracle(name, splits, est["coarse_depth"])
        gain, tail = fine - coarse, truth - fine
        exact.update(fine_oracle=fine, coarse_oracle=coarse, last_gain=gain, unresolved_gain=tail,
                     tail_condition_holds=bool(tail <= gain + 1e-12))
    return dict(case=name, seed=seed, estimate=est, **exact)


def median(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return float(np.median(values)) if values else None


def simulation_summary(rows):
    result = {}
    for name in SYNTHETIC:
        source = [row for row in rows if row["case"] == name]
        detail = []
        for row in source:
            est = row["estimate"]
            item = dict(est, full_oracle=row["full_oracle"], status=est["status"],
                        covers_full=est["r2_upper"] >= row["full_oracle"] - 1e-12)
            if "fine_oracle" in row:
                item.update(fine_oracle=row["fine_oracle"], last_gain=row["last_gain"],
                            unresolved_gain=row["unresolved_gain"], condition=row["tail_condition_holds"],
                            covers_fine=est["r2_resolved_upper"] >= row["fine_oracle"] - 1e-12)
            detail.append(item)
        defined = [r for r in detail if "condition" in r]
        meets_tail = [r for r in defined if r["condition"]]
        result[name] = dict(
            n=len(detail), usable=len(defined), status_counts={
                state: sum(r["status"] == state for r in detail) for state in sorted({r["status"] for r in detail})},
            counts=dict(tail_condition=sum(r["condition"] for r in defined),
                        covers_resolved=sum(r["covers_fine"] for r in defined),
                        covers_full=sum(r["covers_full"] for r in detail),
                        covers_full_when_condition_holds=sum(r["covers_full"] for r in meets_tail)),
            medians={key: median(detail, key) for key in (
                "full_oracle", "fine_oracle", "last_gain", "unresolved_gain", "r2_estimate",
                "r2_resolved_upper", "r2_upper", "selected_depth", "fine_depth", "radius_rms",
                "root_predictive_r2", "selected_predictive_r2", "fine_predictive_r2",
            )},
        )
    return result


def run_lock(folder, jobs):
    folder.mkdir(parents=True, exist_ok=False)
    paths = [base / name for base, names in SOURCES for name in names]
    meta = dict(
        cases=[p.name for p in paths],
        input="development.npz only: x_train, y_train. Paired increment origins [1024,17280).",
        synthetic=list(SYNTHETIC), seeds=list(SEEDS), synthetic_frames=16256,
        synthetic_model="IID uniform [0,1]^2; IID additive N(0,1/8) per output. "
                        "Signal (cos(2πkx1), sin(2πkx1)) for k=1 or 128, or zero.",
        synthetic_truth="Analytic integration on exactly the frozen leaves. "
                        "Report coverage separately for resolved and unrestricted truth and check "
                        "whether unresolved gain <= last gain holds for each simulated partition.",
        scale_ablation="Compare root, automatically selected and finest-supported depths on "
                       "the same held training observations using fixed pilot-learned cell means.",
        timing_sensitivity="Default block 256 throughout; compute 128 and 512 separately "
                           "in each real case and never select among them by the test score.",
        validation="Existing cases and scores were known in earlier research. "
                   "The estimate stage does not open any validation, test or PySR score arrays.",
        script_sha256=digest(Path(__file__)),
        metric_sha256=digest(ROOT / "src/metrics/predictability/resolution.py"),
        formula_bound_sha256=digest(ROOT / "src/metrics/predictability/formula_bound.py"),
    )
    save(folder / "plan.json", meta)
    with (folder / "run.log").open("w") as log, ProcessPoolExecutor(jobs) as pool:
        training = []
        for row in pool.map(score_real, paths):
            training.append(row)
            print("train", row["case"], file=log, flush=True)
        save(folder / "train_estimates.json", training)
        simulations = []
        for row in pool.map(score_synthetic, [(c, s) for c in SYNTHETIC for s in SEEDS]):
            simulations.append(row)
            print("simulation", row["case"], row["seed"], file=log, flush=True)
        save(folder / "simulations.json", simulations)
        save(folder / "simulation_summary.json", simulation_summary(simulations))
    if (meta["script_sha256"] != digest(Path(__file__)) or
            meta["metric_sha256"] != digest(ROOT / "src/metrics/predictability/resolution.py") or
            meta["formula_bound_sha256"] != digest(ROOT / "src/metrics/predictability/formula_bound.py")):
        raise RuntimeError("An experiment source changed during assessment; start a new run")
    files = ("plan.json", "train_estimates.json", "simulations.json", "simulation_summary.json")
    save(folder / "lock.json", dict(
        locked_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        sha256={name: digest(folder / name) for name in files},
    ))


def audit_formula(case, est):
    from playground.legacy.scripts.narrowband_sr.search import predict_selected
    from src.metrics.predictability.resolution import _children
    from src.metrics.predictability.formula_bound import resolution_formula_bound

    if est["formula_class"] is None:
        return None
    selected = case / "selected.json"
    expected = load(case.parent / "formulas_lock.json")["cases"][case.name]["selected.json"]
    if digest(selected) != expected:
        raise ValueError(f"Archived formula checksum changed for {case.name}")
    rows = np.concatenate([np.arange(i, i+est["block"]) for i in est["evaluation_block_starts"]])
    with np.load(case / "development.npz") as data:
        x, y = data["x_train"][rows], data["y_train"][rows]
    pred = predict_selected(load(selected), x)
    pooled = 1. - np.sum((y-pred)**2) / np.sum((y-y.mean(axis=0))**2)
    labels = [np.zeros(len(rows), dtype=int)]
    for cuts in est["tree_splits"]:
        labels.append(_children(x, labels[-1], cuts))
    bound = resolution_formula_bound(y, labels[est["coarse_depth"]], labels[est["fine_depth"]], prediction=pred)
    if bound["upper"] != est["formula_class"]["upper"]:
        raise AssertionError("Reconstructed partition does not reproduce the frozen upper")
    if bound["formula_eligible"] and pooled > bound["upper"] + 1e-12:
        raise AssertionError("An eligible formula surpassed the same-row upper")
    return dict(**bound, formula_hash=expected, held_rows=len(rows), held_formula_r2=float(pooled))


def compare_only(folder):
    lock = load(folder / "lock.json")
    for name, expected in lock["sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Locked {name} changed")
    rows = []
    estimates = {r["case"]: r for r in load(folder / "train_estimates.json")}
    for group, (base, cases) in enumerate(SOURCES):
        for case in cases:
            path = base / case / ("pysr_evaluation.json" if group else "evaluation.json")
            scores = load(path)["scores"]["test"]
            achieved = scores["pooled"] if group else scores["pysr"]["pooled"]
            est = estimates[case]["estimate"]
            rows.append(dict(case=case, pysr_test=achieved, resolved_point=est["r2_estimate"],
                             resolved_missing_cell_bracket=est["r2_fine_bracket"],
                             selected_depth=est["selected_depth"], fine_depth=est["fine_depth"],
                             radius_rms=est["radius_rms"], fine_radius_rms=est["fine_radius_rms"],
                             selected_predictive_r2=est["selected_predictive_r2"],
                             fine_predictive_r2=est["fine_predictive_r2"],
                             sensitivity_upper={b: summary["r2_upper"] for b, summary in
                                                estimates[case]["block_sensitivity"].items()},
                             upper=est["r2_upper"], upper_minus_pysr=est["r2_upper"] - achieved,
                             held_formula_audit=audit_formula(base / case, est)))
    save(folder / "archived_comparison.json", dict(
        compared_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        lock_sha256=digest(folder / "lock.json"), cases=rows,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("lock", "compare", "all"), default="all")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "compare" and args.run_dir is None:
        parser.error("--stage compare requires --run-dir")
    folder = args.run_dir or OUT / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f-revisits")
    if args.stage in ("lock", "all"):
        run_lock(folder, args.jobs)
    if args.stage in ("compare", "all"):
        compare_only(folder)
    print(folder, flush=True)


if __name__ == "__main__":
    main()
