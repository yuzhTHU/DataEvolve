"""Test the frozen recurrence gate on synthetic stable, noisy and changing trends."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

previous = import_module("playground.legacy.scripts.261129交叉拟合去趋势")
write, record = previous.write, previous.record

ROWS = 16256
SEEDS = (26112981, 26112982, 26112983, 26112984)
TRUTH = {"stable": .8, "noise": 0., "mixed": .4, "half_reversal": 0.}


def observations(seed, case):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (ROWS, 2))
    phase = 2*np.pi*x[:, 1]
    signal = 2*np.sin(3*np.pi*x[:, 0, None]) * np.column_stack((np.cos(phase), np.sin(phase)))
    noise = rng.normal(size=x.shape)*.5
    for i in range(1, ROWS):
        noise[i] = .75*noise[i-1] + np.sqrt(1-.75**2)*noise[i]
    sign = rng.choice([-1., 1.], size=(ROWS+255)//256)[np.arange(ROWS)//256]
    if case == "stable":
        y = signal + noise
    elif case == "noise":
        y = noise
    elif case == "mixed":
        y = np.where(x[:, :1] < 0, 1., sign[:, None])*signal + noise
    elif case == "half_reversal":
        y = np.where(np.arange(ROWS)[:, None] < ROWS//2, 1., -1.)*signal + noise
    else:
        raise ValueError(case)
    return x, y


def one(job):
    from playground.legacy.revisit._agreement import field_agreement
    from playground.legacy.revisit._trend_gate import gated_local_trend

    run, case, seed = job
    x, y = observations(seed, case)
    variance = previous.trace_variance(y)
    mid = ROWS//2
    halves = [(0, mid-previous.GAP_HALF), (mid+previous.GAP_HALF, ROWS)]
    data = []
    for i, (a, b) in enumerate(halves):
        c, d = halves[1-i]
        fitted = gated_local_trend(x[c:d], y[c:d], x[a:b])
        agreement, agreement_count = field_agreement(x[c:d], y[c:d], x[a:b])
        agreement *= fitted["global_weight"]
        center = y[c:d].mean(axis=0)
        predictions = {"full": fitted["raw_prediction"], "gated": fitted["gated_prediction"],
                       "agreement": center + agreement[:, None]*(fitted["raw_prediction"]-center)}
        regions = {"all": np.ones(b-a, dtype=bool), "left": x[a:b,0]<0, "right": x[a:b,0]>=0}
        gate_stats = {}
        for name, weights, count in (("gated", fitted["weight"], fitted["fold_count"]),
                                     ("agreement", agreement, agreement_count)):
            gate_stats[name] = {
                region: dict(mean=float(weights[mask].mean()), median=float(np.median(weights[mask])),
                             nonzero_share=float(np.mean(weights[mask]>0)),
                             supported_share=float(np.mean(count[mask]>=3)))
                for region,mask in regions.items()}
        estimates = {"raw": previous.shell_estimate(x[a:b], y[a:b], variance)}
        regional_skill = {}
        for name, pred in predictions.items():
            estimates[name] = previous.shell_estimate(x[a:b], y[a:b]-pred, variance)
            regional_skill[name] = {
                region: 1-float(np.mean(np.sum((y[a:b][mask]-pred[mask])**2,axis=1)))
                        /previous.trace_variance(y[a:b][mask])
                for region,mask in regions.items()}
        data.append(dict(evaluation=[a,b], pilot=[c,d], weight=gate_stats["gated"],
                         agreement_weight=gate_stats["agreement"], estimates=estimates,
                         held_response_prediction_r2={k: v["all"] for k,v in regional_skill.items()},
                         regional_prediction_r2=regional_skill))
    combined = {}
    for name in ("raw","full","gated","agreement"):
        estimates = [h["estimates"][name] for h in data]
        support = sum(e["supported"] for e in estimates)
        if support == 0:
            raise RuntimeError(f"No supported anchors in {case}, seed {seed}")
        noise = sum(e["noise"]*e["supported"] for e in estimates if e["supported"])/support
        combined[name] = float(1-noise/variance)
    weight = {region: float(np.mean([h["weight"][region]["mean"] for h in data]))
              for region in regions}
    agreement_weight = {region: float(np.mean([h["agreement_weight"][region]["mean"] for h in data]))
                        for region in regions}
    row = dict(seed=seed, case=case, mixed_time_population_r2=TRUTH[case], halves=data,
               combined_r2=combined, mean_weights=weight, mean_agreement_weights=agreement_weight)
    write(run / case / f"{seed}.json", row)
    record(run, case, seed, "complete")
    return case, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--run-dir",type=Path)
    args = p.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f")
    run = args.run_dir or Path("results/scripts") / Path(__file__).stem / (stamp+"-synthetic")
    run.mkdir(parents=True, exist_ok=False)
    plan = dict(rows=ROWS, seeds=SEEDS, truth=TRUTH, first_two_moments="E||s(X)||²=2, E[s(X)]=0 within either side of x0=0, E||error||²=.5",
                common_state="iid U([-1,1]^2)",
                common_signal="2*sin(3*pi*x0)*(cos(2*pi*x1),sin(2*pi*x1))",
                noise="stationary Gaussian AR(1), phi=.75, independent coordinates with variance=.25",
                mixed="state x0<0 has fixed positive trend, x0>=0 has an equiprobable random sign shared by all frames of each 256-frame block",
                half_reversal="trend is positive in first half and negative in second; mixture R2=0, within either half R2=.8",
                split="same 8000-row halves and omitted 256 rows between them as the neural-data experiment",
                agreement_weight="disjoint pilot-quarter fields agreement times pilot OOF global skill weight",
                normalization="full observation-window trace variance; combined intercept weighted by supported anchors per half")
    write(run/"plan.json",plan)
    record(run,"simulation plan written")
    outputs = {case: [] for case in TRUTH}
    jobs = [(run, case, seed) for case in TRUTH for seed in SEEDS]
    with ProcessPoolExecutor(args.jobs) as pool:
        for case,row in pool.map(one,jobs):
            outputs[case].append(row)
    summary = {}
    for case, rows in outputs.items():
        methods = {}
        for name in ("raw","full","gated","agreement"):
            scores = np.array([r["combined_r2"][name] for r in rows])
            methods[name] = dict(mean=float(scores.mean()), min=float(scores.min()), max=float(scores.max()),
                                 mean_abs_error=float(np.mean(np.abs(scores-TRUTH[case]))))
        weights = {region: float(np.mean([r["mean_weights"][region] for r in rows]))
                   for region in ("all","left","right")}
        agreement_weights = {region: float(np.mean([r["mean_agreement_weights"][region] for r in rows]))
                             for region in ("all","left","right")}
        skills = {name: {region: float(np.mean([h["regional_prediction_r2"][name][region]
                                               for r in rows for h in r["halves"]]))
                         for region in ("all","left","right")} for name in ("full","gated","agreement")}
        summary[case] = dict(population_r2=TRUTH[case], estimates=methods, mean_gate_weights=weights,
                             mean_agreement_weights=agreement_weights, mean_prediction_r2=skills)
    write(run/"summary.json",summary)
    record(run,"all simulations complete")
    print(run)


if __name__ == "__main__":
    main()
