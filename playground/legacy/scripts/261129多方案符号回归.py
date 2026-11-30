"""Compare five prespecified representations with the four-stage PySR experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib import import_module
import json
import logging
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

# The dated reference experiment defines the original splits, scoring and search protocol.
reference = import_module("playground.legacy.scripts.261129窄带符号回归")
from src.utils import write_json
from src.utils.log_format import configure_logging

VARIANTS = ("nb32_h8", "nb32_h32", "spatial_raw", "spatial_ewma8", "shear_nb120")
POWERS = [(degree-i, i) for degree in range(4) for i in range(degree+1)]


def read_json(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def prepare(run, data_dir):
    from playground.legacy.scripts.narrowband_sr.variants import build_variants

    if (run / "plan.json").exists():
        raise FileExistsError("A plan already exists in this run")
    write_json(run / "plan.json", dict(
        variants=VARIANTS, origin_splits_half_open=reference.SPLITS,
        primary_point_forecast="training affine fit, full validation pooled R2",
        primary_agreement_absolute_r2=reference.AGREEMENT_TOLERANCE,
        cap_multipliers=[1, 1.25, 2], audit_points=512,
        secondary_point_forecast="all monomials of total degree <=3, trained before search",
        selection="per-coordinate minimum full validation SSE among PySR hall of fame",
        planned_at=now().isoformat()))
    designs, metadata = build_variants(data_dir, slice(*reference.SPLITS["train"]))
    if set(designs) != set(VARIANTS):
        raise ValueError("Constructed variants do not match the plan")
    for name in VARIANTS:
        case = run / name
        case.mkdir()
        state = designs[name]
        if state.shape != (28801, 2) or not np.isfinite(state).all():
            raise ValueError(f"Invalid state for {name}")
        np.save(case / "state.npy", state)
        x, y = state[:-1], np.diff(state, axis=0)
        development = {}
        for split in ("train", "val"):
            ix = slice(*reference.SPLITS[split])
            development["x_"+split] = x[ix]
            development["y_"+split] = y[ix]
        np.savez(case / "development.npz", **development)
        write_json(case / "config.json", dict(
            variant=name, preprocessing=metadata[name], data=str(data_dir.resolve()),
            state_sha256=reference.sha256(case / "state.npy"),
            development_sha256=reference.sha256(case / "development.npz")))
    logging.info("Prepared %d two-dimensional state trajectories", len(designs))


def features(x, center, scale):
    u, v = ((x-center)/scale).T
    return np.column_stack([u**i * v**j for i, j in POWERS])


def assess_case(case):
    reference.assess(case)
    with np.load(case / "development.npz") as d:
        x, y = d["x_train"], d["y_train"]
        center, scale = x.mean(axis=0), x.std(axis=0)
        matrix = np.linalg.lstsq(features(x, center, scale), y, rcond=None)[0]
        pred = features(d["x_val"], center, scale) @ matrix
        score = reference.scores(d["y_val"], pred)["pooled"]
    write_json(case / "cubic.json", dict(center=center.tolist(), scale=scale.tolist(),
               powers=POWERS, matrix=matrix.tolist(), validation_r2=score))


def case_digests(run, filenames):
    return {name: {fn: reference.sha256(run/name/fn) for fn in filenames} for name in VARIANTS}


def assess_all(run, jobs):
    if (run / "prelock.json").exists():
        raise FileExistsError("All pre-assessments already frozen")
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(assess_case, [run / name for name in VARIANTS]))
    write_json(run / "prelock.json", dict(time=now().isoformat(), plan_sha256=reference.sha256(run/"plan.json"),
               cases=case_digests(run, ["preassessment.json", "cubic.json", "config.json", "development.npz"])))
    logging.info("Froze primary and secondary forecasts for all variants")


def check_forecasts(run):
    lock = read_json(run / "prelock.json")
    if (lock["plan_sha256"] != reference.sha256(run / "plan.json") or
        lock["cases"] != case_digests(run, ["preassessment.json", "cubic.json", "config.json", "development.npz"])):
        raise ValueError("Frozen inputs or pre-assessments changed")


def search_all(run, jobs, python):
    check_forecasts(run)
    if (run / "formulas_lock.json").exists():
        raise FileExistsError("All equations already frozen")

    def search_one(name):
        case = run / name
        if not (case / "search_lock.json").exists():
            logging.info("PySR started for %s", name)
            reference.search(case, python)
        lock = read_json(case / "search_lock.json")
        if (lock["preassessment_sha256"] != reference.sha256(case / "preassessment.json") or
            lock["selected_sha256"] != reference.sha256(case / "selected.json")):
            raise ValueError(f"Invalid search lock for {name}")
        logging.info("PySR equations locked for %s", name)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(search_one, VARIANTS))
    check_forecasts(run)
    write_json(run / "formulas_lock.json", dict(time=now().isoformat(),
               prelock_sha256=reference.sha256(run / "prelock.json"),
               cases=case_digests(run, ["selected.json"])))


def evaluate_case(case):
    from playground.legacy.scripts.narrowband_sr.compare_bounds import formula_slopes

    reference.evaluate(case)
    prior = read_json(case / "preassessment.json")
    cubic = read_json(case / "cubic.json")
    selected = read_json(case / "selected.json")
    evaluation = read_json(case / "evaluation.json")
    state = np.load(case / "state.npy")
    test = slice(*reference.SPLITS["test"])
    x, y = state[:-1][test], np.diff(state, axis=0)[test]
    polynomial = features(x, cubic["center"], cubic["scale"]) @ cubic["matrix"]
    cubic_test = reference.scores(y, polynomial)["pooled"]
    slopes = formula_slopes(selected, x)
    caps = prior["raw_caps"]
    eligible = next((i for i, cap in enumerate(caps) if slopes["max_pair_slope"] <= cap), None)
    full = evaluation["whole_test_primary_cap"]
    if eligible is not None and eligible > 0:
        full = reference.whole_block_upper(x, y, {**prior, "raw_caps": [caps[eligible]]})
    test_score = evaluation["scores"]["test"]["pysr"]["pooled"]
    test_affine = evaluation["scores"]["test"]["affine"]["pooled"]
    valid = prior["validation_forecast_r2"]
    if eligible is not None and test_score > full["upper_r2"] + 1e-8:
        raise ArithmeticError("A feasible formula exceeded the empirical oracle bound")
    write_json(case / "comparison.json", dict(
        formula_slopes=slopes, applicable_whole_test_bound=full if eligible is not None else None,
        cubic_test_r2=cubic_test))
    return dict(variant=case.name, affine_validation=valid, cubic_validation=cubic["validation_r2"],
                pysr_validation=evaluation["scores"]["val"]["pysr"]["pooled"],
                pysr_test=test_score, affine_test=test_affine, cubic_test=cubic_test,
                delta=test_score-valid, agrees=bool(abs(test_score-valid) <= reference.AGREEMENT_TOLERANCE),
                affine_period_change=test_affine-valid, formula_gain=test_score-test_affine,
                cubic_forecast_delta=test_score-cubic["validation_r2"],
                primary_cap=caps[0], primary_whole_test_upper=evaluation["whole_test_primary_cap"]["upper_r2"],
                max_pair_slope=slopes["max_pair_slope"],
                first_eligible_multiplier=prior["cap_multipliers"][eligible] if eligible is not None else None,
                eligible_whole_test_upper=full["upper_r2"] if eligible is not None else None)


def evaluate_all(run, jobs):
    check_forecasts(run)
    lock = read_json(run / "formulas_lock.json")
    if (lock["prelock_sha256"] != reference.sha256(run / "prelock.json") or
        lock["cases"] != case_digests(run, ["selected.json"])):
        raise ValueError("All equations must be locked before scoring the test segments")
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(evaluate_case, [run / name for name in VARIANTS]))
    write_json(run / "comparison.json", dict(variants=rows, agreement_absolute_r2=reference.AGREEMENT_TOLERANCE,
               formula_lock_sha256=reference.sha256(run / "formulas_lock.json")))
    for row in rows:
        logging.info("%s affine validation %.5f; PySR test %.5f; delta %+.5f",
                     row["variant"], row["affine_validation"], row["pysr_test"], row["delta"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "prepare", "assess", "search", "evaluate"], default="all")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data", type=Path, default=reference.ROOT / "data/processed")
    parser.add_argument("--pysr-python", default=os.environ.get("PYSR_PYTHON", sys.executable))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.stage not in ("prepare", "all") and args.run_dir is None:
        parser.error("This stage requires an existing --run-dir")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run_id = now().strftime("%y%m%d-%H%M%S-%f-comparison")
    run = (args.run_dir or reference.ROOT / "results/scripts" / Path(__file__).stem / run_id).resolve()
    run.mkdir(parents=True, exist_ok=True)
    configure_logging(run / "run.log", force=True)
    logging.info("Run directory: %s", run)
    if args.stage in ("prepare", "all"):
        prepare(run, args.data)
    if args.stage in ("assess", "all"):
        assess_all(run, args.jobs)
    if args.stage in ("search", "all"):
        search_all(run, args.jobs, args.pysr_python)
    if args.stage in ("evaluate", "all"):
        evaluate_all(run, args.jobs)


if __name__ == "__main__":
    main()
