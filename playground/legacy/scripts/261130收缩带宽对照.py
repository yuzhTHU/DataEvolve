"""Compare fixed-k Gaussian bandwidths with the four frozen detrending components."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib import import_module
import argparse
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial import cKDTree

from playground.legacy.scripts.narrowband_sr.frozen_agreement import PREVIOUS, verify_frozen_rule
from playground.legacy.revisit._agreement import field_agreement
from playground.legacy.revisit._trend_gate import gated_local_trend
from playground.legacy.revisit._nugget import gather_shells, fit_shells

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/scripts"
OLD = RESULTS / "261129多方案符号回归/261129-204229-955559-comparison"
NEW = RESULTS / "261129冻结一致性预测与符号回归/261129-223216-725004-prospective"
WIDTHS = (.5, 1., 2.)
ARMS = ("mean", "full", "global", "agreement")


def smoother(factor):
    def fit(x, y, query):
        k = min(len(x), max(x.shape[1]+1, int(np.ceil(np.sqrt(len(x))))))
        tree = cKDTree(x)
        predictions = []
        for start in range(0, len(query), 256):
            q = query[start:start+256]
            dist, ids = tree.query(q, k=k)
            radius = np.where(dist[:, -1:] > 0, dist[:, -1:], 1.)
            delta = (x[ids] - q[:, None, :]) / radius[:, :, None]
            design = np.concatenate((np.ones_like(delta[:, :, :1]), delta), axis=2)
            root_weights = np.exp(-(dist/radius/factor)**2)
            coef = np.linalg.pinv(design * root_weights[:, :, None], rcond=1e-10)
            predictions.append(np.einsum("bk,bkj->bj", coef[:, 0, :]*root_weights, y[ids]))
        return np.concatenate(predictions), {}
    return fit


def score_arrays(x, y, factor):
    halves = (slice(0,8000), slice(8256,16256))
    fit = smoother(factor)
    sse = dict.fromkeys(ARMS, 0.)
    intercepts = {arm: [] for arm in ARMS}
    sst = 0.
    for pilot, held in (halves, halves[::-1]):
        xp, yp, xh, yh = x[pilot], y[pilot], x[held], y[held]
        c = yp.mean(axis=0)
        gate = gated_local_trend(xp, yp, xh, local_fit=fit)
        agreement, _ = field_agreement(xp, yp, xh, local_fit=fit)
        d = gate["raw_prediction"] - c
        weights = [0., 1., gate["global_weight"], (gate["global_weight"]*agreement)[:, None]]
        sst += np.sum((yh-yh.mean(axis=0))**2)
        for arm, weight in zip(ARMS, weights):
            residual = yh - (c + weight*d)
            sse[arm] += np.sum(residual**2)
            shell = fit_shells(gather_shells(xh, residual, n_anchors=256))
            intercepts[arm].extend(shell["intercept"][shell["support"]])
    scores = {arm: dict(prediction=1-sse[arm]/sst,
                        estimate=1-np.mean(intercepts[arm])/np.var(y,axis=0).sum()) for arm in ARMS}
    return scores


def assess(job):
    path, factor = job
    with np.load(path/"development.npz") as data:
        scores = score_arrays(data["x_train"], data["y_train"], factor)
    if factor == 1:
        if path.parent == OLD:
            ref = json.loads((PREVIOUS/path.name/"estimates.json").read_text())["arms"]["agreement"]["r2"]
        else:
            ref = json.loads((path/"preassessment.json").read_text())["r2"]
        np.testing.assert_allclose(scores["agreement"]["estimate"], ref, atol=1e-9, rtol=0)
    return dict(case=path.name, factor=factor, scores=scores)


def simulate(job):
    case, seed = job
    model = import_module("playground.legacy.scripts.261129趋势复现模拟")
    x, y = model.observations(seed, case)
    return dict(case=case, seed=seed, truth=model.TRUTH[case], scores=score_arrays(x, y, 1.))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulation", action="store_true")
    args = parser.parse_args()
    verify_frozen_rule()
    cases = [p.parent for base in (OLD, NEW) for p in sorted(base.glob("*/development.npz"))]
    assert len(cases) == 9
    out = RESULTS/Path(__file__).stem/datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-comparison")
    out.mkdir(parents=True)
    if args.simulation:
        cases = list(import_module("playground.legacy.scripts.261129趋势复现模拟").TRUTH)
        seeds = list(range(26113001, 26113017))
        (out/"plan.json").write_text(json.dumps(dict(cases=cases, seeds=seeds, factor=1, arms=ARMS,
            statistic="paired absolute error versus known oracle R2 at frozen default bandwidth"), indent=2))
        with ProcessPoolExecutor(8) as pool, (out/"run.log").open("w") as log:
            rows = []
            for row in pool.map(simulate, [(c,s) for c in cases for s in seeds]):
                rows.append(row)
                print(row["case"], row["seed"], file=log, flush=True)
        (out/"scores.json").write_text(json.dumps(rows,indent=2)+"\n")
        print(out)
        return
    (out/"plan.json").write_text(json.dumps(dict(widths=WIDTHS, arms=ARMS, cases=[p.name for p in cases],
        vary="Gaussian bandwidth only at fixed k and geometric support; refit all skill weights",
        outputs="cross-half prediction R2 and shell-based estimate; per-case max-minus-min across widths"), indent=2))
    with ProcessPoolExecutor(6) as pool, (out/"run.log").open("w") as log:
        rows = []
        for row in pool.map(assess, [(p,f) for p in cases for f in WIDTHS]):
            rows.append(row)
            print(row["case"], row["factor"], file=log, flush=True)
    (out/"scores.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    main()
