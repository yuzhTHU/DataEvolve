"""Secondary training-only check of zero-distance extrapolation after local detrending."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial import cKDTree

from src.metrics.revisit._nugget import gather_shells, fit_shells

reference = import_module("scripts.261129多尺度复访上界")
CASES, SOURCE = reference.CASES, reference.SOURCE
write, digest, record = reference.write, reference.digest, reference.record
GAP_HALF = 128
ANCHORS_PER_HALF = 256
SYNTHETIC_SEED = 26112978


def trace_variance(y):
    return float(np.sum(np.var(y, axis=0)))


def local_linear(x_pilot, y_pilot, x_query):
    """Use a compactly truncated Gaussian on k neighbours, with query-centred slopes."""
    k = min(len(x_pilot), max(x_pilot.shape[1]+1, int(np.ceil(np.sqrt(len(x_pilot))))))
    tree = cKDTree(x_pilot)
    pred = np.empty((len(x_query), y_pilot.shape[1]))
    cond, radius = [], []
    rank_loss = 0
    for start in range(0, len(x_query), 256):
        rows = x_query[start:start+256]
        distance, ids = tree.query(rows, k=k)
        for j, (q, d, ix) in enumerate(zip(rows, distance, ids)):
            h = d[-1]
            radius.append(h)
            if h == 0:
                pred[start+j] = y_pilot[ix].mean(axis=0)
                rank_loss += 1
                continue
            design = np.column_stack((np.ones(k), (x_pilot[ix]-q)/h))
            # Kernel sd is h/2. Its square root weights the least-squares residuals.
            root_weight = np.exp(-(d/h)**2)
            coef, _, rank, singular = np.linalg.lstsq(design*root_weight[:,None],
                                                     y_pilot[ix]*root_weight[:,None], rcond=1e-10)
            pred[start+j] = coef[0]
            if rank < design.shape[1]:
                rank_loss += 1
            if singular[-1] > 0:
                cond.append(singular[0]/singular[-1])
    scaled = np.linalg.norm(pred-y_pilot.mean(axis=0), axis=1)/np.sqrt(trace_variance(y_pilot))
    return pred, dict(k=k, query_count=len(x_query), rank_deficient=int(rank_loss),
                      neighborhood_radius_p50_p99=np.quantile(radius,[.5,.99]).tolist(),
                      prediction_norm_in_pilot_rms_q99_max=np.quantile(scaled,[.99,1.]).tolist(),
                      finite_condition_q99_max=np.quantile(cond,[.99,1.]).tolist() if cond else None)


def shell_estimate(x, response, variance):
    stats = gather_shells(x, response, n_anchors=ANCHORS_PER_HALF, block=256)
    fit = fit_shells(stats, width=3, power=2, visits_per_fold=4)
    ok = fit["support"]
    noise = fit["noise"] if np.any(ok) else None
    return dict(anchors=len(ok), supported=int(ok.sum()), coverage=float(np.mean(ok)), noise=noise,
                r2=1-noise/variance if noise is not None else None,
                median_inner_distance_rms=float(np.median(fit["mean_distance"][ok,0])) if ok.any() else None)


def compare(x, y):
    variance = trace_variance(y)
    mid = len(x)//2
    parts = [(0,mid-GAP_HALF), (mid+GAP_HALF,len(x))]
    out = dict(rows=len(y), original_variance=variance, halves=[])
    for i,(a,b) in enumerate(parts):
        c,d = parts[1-i]
        pred, diagnostic = local_linear(x[c:d], y[c:d], x[a:b])
        held_y = y[a:b]
        row = dict(evaluation=[a,b], pilot=[c,d], pilot_diagnostics=diagnostic,
                   pilot_predictive_r2=1-float(np.mean(np.sum((held_y-pred)**2,axis=1)))/trace_variance(held_y),
                   eval_variance=trace_variance(held_y))
        for name, response in (("raw",held_y), ("detrended",held_y-pred)):
            row[name] = shell_estimate(x[a:b], response, variance)
        out["halves"].append(row)
    out["combined"] = {}
    for name in ("raw","detrended"):
        included = [row[name] for row in out["halves"] if row[name]["supported"]]
        count = sum(row["supported"] for row in included)
        noise = sum(row["noise"]*row["supported"] for row in included)/count if count else None
        out["combined"][name] = dict(noise=noise, r2=1-noise/variance if count else None,
                                     supported=count, coverage=count/(2*ANCHORS_PER_HALF))
    return out


def run_case(job):
    run, source, case = job
    with np.load(source/case/"development.npz") as archive:
        x, y = archive["x_train"], archive["y_train"]
    out = compare(x, y)
    write(run/case/"diagnostic.json", out)
    record(run, case, "training-only detrending complete")
    return case, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f")
    run = args.run_dir or Path("results/scripts")/Path(__file__).stem/(stamp+"-crossfit")
    run.mkdir(parents=True, exist_ok=False)
    write(run/"plan.json",dict(frozen=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                            design="secondary exploratory diagnostic after the primary study",
                            evaluation="within original training part only", cases=CASES,
                            source=str(args.source), gap_either_side=GAP_HALF, anchors_per_half=ANCHORS_PER_HALF,
                            kernel="Euclidean kNN truncated Gaussian, sd = kth-distance/2, local linear intercept",
                            k="ceil(sqrt(pilot rows)), minimum dimension+1", rcond=1e-10, block=256,
                            visits_per_fold=4, shells=3, power=2,
                            denominator="trace variance of all original training increments",
                            synthetic_seed=SYNTHETIC_SEED,
                            inputs={c:digest(args.source/c/"development.npz") for c in CASES}))
    record(run, "configuration saved before all five secondary calculations")
    with ProcessPoolExecutor(args.jobs) as pool:
        results = dict(pool.map(run_case, [(run,args.source,c) for c in CASES]))
    write(run/"comparison.json", results)
    rng = np.random.default_rng(SYNTHETIC_SEED)
    x = rng.normal(size=(16256,2))
    noiseless = np.column_stack((x[:,0]+.4*x[:,1]**2, .5*x[:,1]))
    y = noiseless + rng.normal(size=noiseless.shape)*[.5,.3]
    sim = compare(x,y)
    sim.update(true_noise=.34, true_variance=1.91, true_predictability=1-.34/1.91)
    write(run/"synthetic.json", sim)
    record(run, "known-noise simulation complete")
    print(run)


if __name__ == "__main__":
    main()
