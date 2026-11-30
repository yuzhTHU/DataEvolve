"""Exploratory bounded-score diagnostic on locked audits and a new simulation cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np


original = import_module("scripts.261130复访隐藏层回测")
prior = original.prior
BLIND = original.OUT / "261130-121643-287694-hidden"
SEEDS = tuple(range(113033, 113049))


def projected(audit):
    """The feasible population resolution score and any R² ceiling lie in [0,1]."""
    if not audit["tests"] or audit["status"] == "unavailable":
        return {"forecast": None, "reveal_low": None, "miss": None, "upper": 1.}
    final = audit["tests"][-1]
    forecast = float(np.clip(final["forecast_point"], 0., 1.))
    reveal_low = float(np.clip(final["hidden_bracket"][0], 0., 1.))
    miss = reveal_low > forecast
    return dict(forecast=forecast, reveal_low=reveal_low, miss=miss,
                upper=1. if miss else audit["base_upper"])


def score_simulation(job):
    case, seed = job
    x, y, truth = prior.synthetic(case, seed)
    audit = original.hidden_resolution_audit(x, y)
    return dict(case=case, seed=seed, true_full=truth, raw_miss=audit["point_miss"],
                base=audit["base_upper"], projected=projected(audit))


def summarize(rows):
    result = {}
    for case in prior.SYNTHETIC:
        subset = [r for r in rows if r["case"] == case]
        result[case] = dict(
            n=len(subset), truth=subset[0]["true_full"],
            raw_alerts=sum(r["raw_miss"] is True for r in subset),
            projected_alerts=sum(r["projected"]["miss"] is True for r in subset),
            covers=sum(r["projected"]["upper"] >= r["true_full"] for r in subset),
            median_upper=float(np.median([r["projected"]["upper"] for r in subset])),
            median_base=float(np.median([r["base"] for r in subset])),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run = args.run_dir or prior.RESULTS / Path(__file__).stem / original.now().strftime("%y%m%d-%H%M%S-%f-range")
    run.mkdir(parents=True, exist_ok=False)
    lock = prior.load(BLIND / "lock.json")
    for path, expected in lock["sha256"].items():
        if prior.digest(BLIND / path) != expected:
            raise ValueError(f"Old training lock mismatch: {path}")
    plan = dict(
        started_at=original.now().isoformat(), old_lock_sha256=prior.digest(BLIND/"lock.json"),
        derivation="After the nine-case and first two simulation cohorts were revealed, two "
                   "negative extrapolation-vs-reveal comparisons suggested the physical range. "
                   "This new point rule is exploratory on those cohorts.",
        rule="Clip both the unadjusted forecast point and the favorable reveal lower imputation "
             "to [0,1]. Return 1 if revealed point exceeds forecast; retain base otherwise. "
             "No confidence certification is attached. Do not modify the previous primary audit.",
        prospective_simulation_seeds=list(SEEDS), mechanisms=list(prior.SYNTHETIC),
        source_sha256=prior.digest(Path(__file__)), dependencies=original.source_hashes(),
    )
    prior.save(run / "plan.json", plan)
    old = prior.load(BLIND / "train_audits.json")
    real = [dict(case=r["case"], base=r["audit"]["base_upper"],
                 raw_alert=r["audit"]["point_miss"], projected=projected(r["audit"])) for r in old]
    summaries = {}
    seeded = prior.load(BLIND / "simulations.json")
    for group in original.SEED_GROUPS:
        rows = [dict(case=r["case"], seed=r["seed"], true_full=r["truth"]["full_oracle"],
                     raw_miss=r["audit"]["point_miss"], base=r["audit"]["base_upper"],
                     projected=projected(r["audit"])) for r in seeded if r["group"] == group]
        summaries[group] = summarize(rows)
    prior.save(run / "retrospective.json", dict(cases=real, simulations=summaries))
    with ProcessPoolExecutor(args.jobs) as pool, (run/"run.log").open("w") as log:
        new = []
        for row in pool.map(score_simulation, [(c,s) for c in prior.SYNTHETIC for s in SEEDS]):
            new.append(row)
            print("new",row["case"],row["seed"],file=log,flush=True)
    if original.source_hashes() != plan["dependencies"] or prior.digest(Path(__file__)) != plan["source_sha256"]:
        raise RuntimeError("Projected-rule source changed during fresh validation")
    prior.save(run / "fresh.json", dict(rows=new, summary=summarize(new)))
    outputs = ("plan.json","retrospective.json","fresh.json")
    prior.save(run / "lock.json", dict(completed_at=original.now().isoformat(),
                                      sha256={n:prior.digest(run/n) for n in outputs}))
    print(run)


if __name__ == "__main__":
    main()
