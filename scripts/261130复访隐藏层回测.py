"""Blind spatial-refinement audit, followed by separately unlocked comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from src.metrics.predictability.hidden_layer import hidden_resolution_audit
from src.metrics.predictability.resolution import revisit_resolution_ceiling


prior = import_module("scripts.261130训练复访分辨率")
ROOT = prior.ROOT
OUT = prior.RESULTS / Path(__file__).stem
PREVIOUS = prior.RESULTS / "261130训练复访分辨率/261130-120105-556865-revisits"
SEED_GROUPS = {"original": prior.SEEDS, "fresh": tuple(range(113017, 113033))}
POLICIES = ("base_upper", "guarded_upper", "point_guarded_upper", "rejection_guarded_upper")
SOURCES = [
    Path(__file__).resolve(), ROOT / "src/metrics/predictability/hidden_layer.py",
    ROOT / "src/metrics/predictability/resolution.py",
    ROOT / "src/metrics/predictability/formula_bound.py", Path(prior.__file__).resolve(),
]


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def source_hashes():
    return {str(p.relative_to(ROOT)): prior.digest(p) for p in SOURCES}


def estimate_real(folder):
    with np.load(folder / "development.npz") as dev:
        x, y = dev["x_train"], dev["y_train"]
    if x.shape != (16256, 2) or y.shape != x.shape:
        raise ValueError(f"Unexpected training inputs for {folder.name}")
    return dict(case=folder.name,
                input_sha256={s: sha256(a.tobytes()).hexdigest() for s, a in (("x_train", x), ("y_train", y))},
                audit=hidden_resolution_audit(x, y))


def estimate_simulation(job):
    group, name, seed = job
    x, y, truth = prior.synthetic(name, seed)
    audit = hidden_resolution_audit(x, y)
    # The estimator receives only x,y. Integrals use the frozen coordinate partition.
    baseline = revisit_resolution_ceiling(x, y)
    np.testing.assert_allclose(audit["base_upper"], baseline["r2_upper"], atol=2e-12, rtol=0)
    p, fine = baseline["octave_levels"], baseline["fine_depth"]
    exact = {i: prior.cell_oracle(name, baseline["tree_splits"], i)
             for i in range(fine+1)}
    contrast = {
        f: exact[f]-2*exact[f-p]+exact[f-2*p]
        for f in exact if f >= 2*p
    }
    full_excess = truth - (2*exact[fine]-exact[fine-p])
    return dict(group=group, case=name, seed=seed, audit=audit,
                truth=dict(full_oracle=truth, coarse_oracle=exact[fine-p],
                           fine_oracle=exact[fine], exact_hidden_excess=contrast,
                           full_excess=full_excess))


def median(values):
    return float(np.median(values)) if len(values) else None


def summarize_sim(rows):
    summaries = {}
    for group in SEED_GROUPS:
        summaries[group] = {}
        for name in prior.SYNTHETIC:
            data = [r for r in rows if r["case"] == name and r["group"] == group]
            truth = data[0]["truth"]["full_oracle"]
            violations = [r["truth"]["full_excess"] > 1e-12 for r in data]
            statuses = [r["audit"]["status"] for r in data]
            hidden_excess = [r["truth"]["exact_hidden_excess"][r["audit"]["hidden_depth"]] for r in data]
            conditional_miss = [r for r in data if r["truth"]["full_excess"] > 1e-12]
            policies = {}
            for key in POLICIES:
                scores = [r["audit"][key] for r in data]
                policies[key] = dict(covers=sum(u >= truth - 1e-12 for u in scores),
                                     nontrivial=sum(u < 1. for u in scores),
                                     median_upper=median(scores), mean_upper=float(np.mean(scores)))
            summaries[group][name] = dict(
                n=len(data), true_full=truth, full_shape_violations=sum(violations),
                hidden_ideal_violations=sum(v > 1e-12 for v in hidden_excess),
                median_exact_hidden_excess=median(hidden_excess),
                median_exact_full_excess=median([r["truth"]["full_excess"] for r in data]),
                statuses={s: statuses.count(s) for s in sorted(set(statuses))},
                point_misses=sum(r["audit"]["point_miss"] is True for r in data),
                nominal_hidden_misses=sum(r["audit"]["tests"][-1]["nominal_miss"] is True for r in data),
                shape_violations_passing=sum(r["audit"]["status"] == "supported" for r in conditional_miss),
                policies=policies,
            )
    return summaries


def lock(run, jobs):
    folders = [base / case for base, cases in prior.SOURCES for case in cases]
    run.mkdir(parents=True, exist_ok=False)
    plan = dict(
        started_at=now().isoformat(), cases=[p.name for p in folders],
        input="Only x_train/y_train (16256 ordered rows) for each real case. "
              "No historical score, formula, validation or test data before the lock.",
        block=256, confidence=.95, substantive_layer="p binary refinements; p nonconstant pilot coordinates",
        primary_test="Only deepest complete triple A,B,C spaced by p, with one-sided paired "
                     "delete-time-block uncertainty on D=S_C−2 S_B+S_A. Earlier triples descriptive. "
                     "The coarse extrapolation uses only A,B, then C is exposed for comparison.",
        primary_policy="Keep previous conditional U only with affirmative evidence of hidden coverage "
                       "(supported); otherwise report 1. No claim of full-state coverage follows from passing.",
        sensitivity_policies="Ungated U, fallback to 1 on point miss, fallback to 1 only on a "
                             "statistically contradicted hidden forecast, all fixed in advance.",
        simulations={g: list(s) for g, s in SEED_GROUPS.items()}, mechanisms=list(prior.SYNTHETIC),
        known_truth="Record ideal hidden D and full tail assumption separately, by direct cell integration. "
                    "Report nominal statistical statuses, coverage and tightness per mechanism/seed cohort.",
        retrospective="The nine historical benchmarks and older simulations have already been discussed. "
                      "New seeds test replication. The archived PySR settings only define attainable benchmarks.",
        sha256=source_hashes(),
    )
    prior.save(run / "plan.json", plan)
    jobs_sim = [(g, c, s) for g, seeds in SEED_GROUPS.items()
                for c in prior.SYNTHETIC for s in seeds]
    with (run / "run.log").open("w") as log, ProcessPoolExecutor(jobs) as pool:
        train = []
        for row in pool.map(estimate_real, folders):
            train.append(row)
            print("train", row["case"], file=log, flush=True)
        prior.save(run / "train_audits.json", train)
        sim = []
        for row in pool.map(estimate_simulation, jobs_sim):
            sim.append(row)
            print("simulation", row["group"], row["case"], row["seed"], file=log, flush=True)
        prior.save(run / "simulations.json", sim)
        prior.save(run / "simulation_summary.json", summarize_sim(sim))
    if source_hashes() != plan["sha256"]:
        raise RuntimeError("Experiment sources changed while producing the training lock")
    names = ("plan.json", "train_audits.json", "simulations.json", "simulation_summary.json")
    prior.save(run / "lock.json", dict(locked_at=now().isoformat(),
                                      sha256={s: prior.digest(run / s) for s in names}))


def compare(run):
    locked = prior.load(run / "lock.json")
    for path, expected in locked["sha256"].items():
        if prior.digest(run / path) != expected:
            raise ValueError(f"Training lock mismatch: {path}")
    ref_path = PREVIOUS / "archived_comparison.json"
    reference = {r["case"]: r for r in prior.load(ref_path)["cases"]}
    rows = []
    for record in prior.load(run / "train_audits.json"):
        case, audit = record["case"], record["audit"]
        ref = reference[case]
        np.testing.assert_allclose(ref["upper"], audit["base_upper"], atol=2e-12, rtol=0)
        rows.append(dict(case=case, status=audit["status"], point_miss=audit["point_miss"],
                         hidden=audit["tests"][-1] if audit["tests"] else None,
                         pysr_same_training_rows=ref["held_formula_audit"]["held_formula_r2"],
                         pysr_test=ref["pysr_test"], policies={k: audit[k] for k in POLICIES}))
    totals = {}
    for key in POLICIES:
        u = np.array([r["policies"][key] for r in rows])
        original = np.array([r["policies"]["base_upper"] for r in rows])
        other = np.array([r["case"] != "shear_nb120" for r in rows])
        summary = dict(nontrivial=int(np.sum(u < 1.)),
                       median_upper=median(u), mean_reduction_from_trivial=float(np.mean(1.-u)),
                       retained_original_other=int(np.sum(u[other] == original[other])),
                       median_increase_other=median((u-original)[other]),
                       mean_increase_other=float((u-original)[other].mean()))
        for label in ("pysr_same_training_rows", "pysr_test"):
            gap = u - np.array([r[label] for r in rows])
            summary[label] = dict(above=int((gap >= -1e-12).sum()), median_gap=median(gap),
                                  median_gap_other=median(gap[other]))
        totals[key] = summary
    prior.save(run / "comparison.json", dict(
        compared_at=now().isoformat(), lock_sha256=prior.digest(run / "lock.json"),
        benchmark_file=str(ref_path.relative_to(ROOT)), benchmark_sha256=prior.digest(ref_path),
        benchmark="Prior PySR +,-,* maxsize 15 formulas, selected using historical validation. "
                  "A realized lower witness for these outputs, not an oracle or a claim about other searches.",
        cases=rows, summary=totals,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "lock", "compare"), default="all")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "compare" and not args.run_dir:
        parser.error("--stage compare needs --run-dir")
    run = args.run_dir or OUT / now().strftime("%y%m%d-%H%M%S-%f-hidden")
    if args.stage in ("all", "lock"):
        lock(run, args.jobs)
    if args.stage in ("all", "compare"):
        compare(run)
    print(run)


if __name__ == "__main__":
    main()
