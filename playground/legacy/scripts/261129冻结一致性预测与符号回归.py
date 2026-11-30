"""Prospective evaluation of frozen four-period field-agreement noise forecasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from playground.legacy.scripts.narrowband_sr.prospective_variants import CASES, SPEC, build_variants

ROOT = Path(__file__).resolve().parents[3]
SPLITS = {"train": (1024, 17280), "val": (17920, 23040), "test": (23680, 28800)}


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="microseconds")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def event(run, *fields):
    line = " ".join((now(), *map(str, fields)))
    with (run/"events.log").open("a") as log:
        log.write(line+"\n")
    print(line, flush=True)


def fit_forecast(job):
    from playground.legacy.scripts.narrowband_sr.frozen_agreement import estimate_agreement
    run, name = job
    folder = run/name
    with np.load(folder/"development.npz") as data:
        result = estimate_agreement(data["x_train"], data["y_train"])
    write(folder/"preassessment.json", result)
    event(run, name, "training point estimate and both delete-group intervals complete")


def lock_inputs(run):
    return {name: {f:digest(run/name/f) for f in
                   ("state.npy", "development.npz", "preassessment.json")} for name in CASES}


def summarize(rows):
    errors=np.array([r["difference"] for r in rows.values()])
    return dict(n=len(errors), mean_absolute_error=float(np.mean(abs(errors))),
                mean_signed_error=float(errors.mean()),
                within_0p01=int(np.sum(abs(errors)<=.01)), within_0p05=int(np.sum(abs(errors)<=.05)),
                interval_hits={k:sum(row["contained"][k] is True for row in rows.values())
                               for k in ("1024","2048")},
                intervals_available={k:sum(row["contained"][k] is not None for row in rows.values())
                                     for k in ("1024","2048")})


def prepare(run, source, jobs):
    from playground.legacy.scripts.narrowband_sr.frozen_agreement import old_comparison, verify_frozen_rule
    from playground.legacy.scripts.narrowband_sr.search import MAX_FIT_ROWS, OPTIONS, SEEDS

    run.mkdir(parents=True, exist_ok=False)
    plan = dict(created=now(), rule="2026-11-29 four-period local-field agreement",
                reference_run="261129-222501-709784-gate", frozen_hashes=verify_frozen_rule(),
                cases=list(CASES), processing=SPEC, source=str(source.resolve()), origins=SPLITS,
                target="two-dimensional raw one-frame increment, pooled trace R2 centered within each scored period",
                forecast="training-only, 1024- and 2048-frame complete refit intervals, retain signed raw estimates",
                primary="estimate minus locked PySR test R2; original absolute error tolerance <=0.01",
                secondary="absolute error <=0.05, MAE, mean signed error, descriptive containment in both intervals",
                search=dict(options=OPTIONS, seeds=SEEDS, max_fit_rows=MAX_FIT_ROWS,
                            selection="minimum validation SSE per coordinate; lower complexity breaks ties"),
                order="register all transforms, estimate all, lock all forecasts, run all searches, lock all equations, score test",
                include="all four registered cases, no replacement or hyperparameter changes after lock",
                implementation={f: digest(ROOT/f) for f in (
                    "playground/legacy/scripts/narrowband_sr/prospective_variants.py","playground/legacy/scripts/narrowband_sr/frozen_agreement.py",
                    "playground/legacy/scripts/narrowband_sr/search.py")})
    write(run/"plan.json", plan)
    event(run, "registered all four transformations and frozen analysis", run)
    old=old_comparison()
    write(run/"old_comparison.json",dict(cases=old, summary=summarize(old)))
    states,metadata=build_variants(source)
    if list(states) != list(CASES) and set(states) != set(CASES):
        raise ValueError("Built representations do not match registration")
    for name in CASES:
        folder=run/name
        folder.mkdir()
        state=states[name]
        if state.shape != (28801,2) or not np.isfinite(state).all():
            raise ValueError(f"Invalid trajectory for {name}")
        np.save(folder/"state.npy", state)
        inc=np.diff(state,axis=0)
        arrays={}
        for split in ("train","val"):
            cut=slice(*SPLITS[split])
            arrays["x_"+split]=state[cut]
            arrays["y_"+split]=inc[cut]
        np.savez(folder/"development.npz", **arrays)
        write(folder/"processing.json", metadata[name])
    event(run,"constructed all states from the original recording")
    with ProcessPoolExecutor(jobs) as pool:
        list(pool.map(fit_forecast,[(run,n) for n in CASES]))
    write(run/"forecast_lock.json",dict(time=now(), plan_sha256=digest(run/"plan.json"),cases=lock_inputs(run)))
    event(run,"sealed all point estimates and intervals",digest(run/"forecast_lock.json"))


def compare(run, jobs, python):
    from playground.legacy.scripts.narrowband_sr.frozen_agreement import compare_score, verify_frozen_rule
    from playground.legacy.scripts.narrowband_sr.prospective_search import score_all, search_all
    plan=read(run/"plan.json")
    lock=read(run/"forecast_lock.json")
    if (plan["frozen_hashes"] != verify_frozen_rule() or lock["plan_sha256"] != digest(run/"plan.json")
            or lock["cases"] != lock_inputs(run)):
        raise ValueError("Forecast lock or frozen rule mismatch")
    event(run,"starting searches after all-case forecast lock")
    search_all(run,jobs=jobs,python=python)
    results=score_all(run)
    rows={}
    for name in CASES:
        forecast=read(run/name/"preassessment.json")
        scores=results[name]["scores"]
        rows[name]=compare_score(forecast,scores["test"]["pooled"])
        rows[name].update(pysr_train_r2=scores["train"]["pooled"],pysr_validation_r2=scores["val"]["pooled"])
    write(run/"comparison.json",dict(time=now(),forecast_lock_sha256=digest(run/"forecast_lock.json"),
          formula_lock_sha256=digest(run/"formulas_lock.json"),cases=rows,summary=summarize(rows)))
    event(run,"completed test comparison for all four locked equations pairs")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("all","forecast","search"),default="all")
    parser.add_argument("--data",type=Path,default=ROOT/"data/processed")
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--pysr-python")
    args=parser.parse_args()
    if args.jobs<1 or (args.stage=="search" and args.run_dir is None):
        parser.error("Set positive --jobs; search requires an existing --run-dir")
    stamp=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f")
    run=(args.run_dir or ROOT/"results/scripts"/Path(__file__).stem/(stamp+"-prospective")).resolve()
    if args.stage in ("all","forecast"):
        prepare(run,args.data,args.jobs)
    if args.stage in ("all","search"):
        compare(run,args.jobs,args.pysr_python)


if __name__=="__main__":
    main()
