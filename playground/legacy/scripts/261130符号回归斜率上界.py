"""Empirical slope ceilings versus nine locked PySR formulas on identical rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial.distance import cdist, pdist

from playground.legacy.scripts.narrowband_sr.search import predict_selected

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/scripts"
BATCHES = (
    RESULTS / "261129多方案符号回归/261129-204229-955559-comparison",
    RESULTS / "261129冻结一致性预测与符号回归/261129-223216-725004-prospective",
)
SPLITS = {"train": (1024, 17280), "test": (23680, 28800)}
PROFILE = (.25, .5, 1., 2., 4., 8.)
NEIGHBORS = 16
ITERATIONS = 80


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def load_arrays(folder, split):
    state = np.load(folder/"state.npy")
    with np.load(folder/"development.npz") as dev:
        train_x = dev["x_train"]
        train_y = dev["y_train"]
    centers = (train_x.mean(axis=0), train_y.mean(axis=0))
    scales = (np.linalg.norm(train_x - centers[0])/np.sqrt(len(train_x)),
              np.linalg.norm(train_y - centers[1])/np.sqrt(len(train_y)))
    start, stop = SPLITS[split]
    raw_x = state[start:stop]
    raw_y = state[start+1:stop+1] - raw_x
    if split == "train":
        np.testing.assert_array_equal(train_x, raw_x)
        np.testing.assert_array_equal(train_y, raw_y)
    x = (raw_x-centers[0])/scales[0]
    y = (raw_y-centers[1])/scales[1]
    return x, y, raw_x, centers, scales


def empirical_slope(x, pred):
    # Tiling visits every unordered pair, not just the neighbors used for the bound.
    chunk = 512
    largest = 0.
    for i in range(0,len(x),chunk):
        xs, ys = x[i:i+chunk], pred[i:i+chunk]
        for j in range(0, i+1, chunk):
            if i == j:
                dx, dy = pdist(xs, "sqeuclidean"), pdist(ys, "sqeuclidean")
            else:
                dx = cdist(xs, x[j:j+chunk], "sqeuclidean")
                dy = cdist(ys, pred[j:j+chunk], "sqeuclidean")
            duplicates = dx == 0
            if np.any(dy[duplicates] != 0):
                raise ValueError("Identical inputs have different formula predictions")
            dx[duplicates] = 1.
            np.divide(dy, dx, out=dy)
            largest = max(largest, dy.max(initial=0.))
    return float(np.sqrt(largest))


def formula_audit(task):
    folder, split = task
    x,y,raw_x, centers, scales = load_arrays(folder,split)
    formula = (folder/"selected.json").read_bytes()
    digest = sha256(formula).hexdigest()
    expected = read(folder.parent/"formulas_lock.json")["cases"][folder.name]["selected.json"]
    if digest != expected:
        raise ValueError(f"Formula checksum differs for {folder}")
    pred = (predict_selected(json.loads(formula),raw_x)-centers[1])/scales[1]
    r2 = 1 - np.sum((y-pred)**2)/np.sum((y-y.mean(axis=0))**2)
    if folder.parent == BATCHES[0]:
        archived = read(folder/"evaluation.json")["scores"][split]["pysr"]["pooled"]
    else:
        archived = read(folder/"pysr_evaluation.json")["scores"][split]["pooled"]
    np.testing.assert_allclose(r2, archived, atol=2e-12, rtol=0)
    L = empirical_slope(x,pred)
    return dict(case=folder.name,split=split, rows=len(x), pairs=len(x)*(len(x)-1)//2,
                formula_sha256=digest, r2=float(r2), formula_sample_slope=L,
                audit_L=float(np.nextafter(L*(1+1e-12),np.inf)),
                x_train_rms=scales[0], y_train_rms=scales[1])


def score(task):
    from playground.legacy.revisit._lipschitz_ceiling import LipschitzDesign
    folder, split, audit = task
    x, y, *_ = load_arrays(folder, split)
    design = LipschitzDesign(x,y,neighbors=NEIGHBORS)
    rows = []
    for source, L in [("fixed",l) for l in PROFILE] + [("posthoc_formula",audit["audit_L"])]:
        result = design.ceiling(L, iterations=ITERATIONS)
        upper, matched = float(result["upper"]), float(result["matching_upper"])
        eligible = L >= audit["formula_sample_slope"]
        if eligible and upper + 2e-10 < audit["r2"]:
            raise AssertionError((folder.name,split,L,upper,audit["r2"]))
        if upper > matched + 2e-10 or matched > 1+2e-10:
            raise AssertionError((upper,matched))
        rows.append(dict(source=source,L=L,upper=upper,matching_upper=matched,
                         edges=int(result["edge_count"]),iterations=int(result["iterations"]),
                         formula_eligible=eligible,
                         gap_to_locked_formula=upper-audit["r2"] if eligible else None))
    return dict(case=folder.name,split=split,fixed_and_audit=rows)


def summarize(bounds, audits):
    audit = {(a["case"],a["split"]):a for a in audits}
    summary = {}
    for split in SPLITS:
        selected = [row for row in bounds if row["split"] == split]
        by_budget = {}
        for idx, label in enumerate([str(L) for L in PROFILE] + ["posthoc_formula"]):
            values = [row["fixed_and_audit"][idx] for row in selected]
            matches = sum(v["formula_eligible"] for v in values)
            gaps = [v["gap_to_locked_formula"] for v in values if v["formula_eligible"]]
            upper = np.array([v["upper"] for v in values])
            matching = np.array([v["matching_upper"] for v in values])
            by_budget[label] = dict(cases=len(values), formula_eligible=matches,
                median_upper=float(np.median(upper)),
                median_reduction_from_one=float(np.median(1.-upper)),
                median_reduction_from_matching=float(np.median(matching-upper)),
                median_eligible_gap=float(np.median(gaps)) if gaps else None)
        for row in selected:
            assert (row["case"], split) in audit
        summary[split] = by_budget
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["audit","bound","all"],default="all")
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    folders = [p.parent for base in BATCHES for p in sorted(base.glob("*/development.npz"))]
    assert len(folders)==9
    jobs = [(p,s) for p in folders for s in SPLITS]
    stamp=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f")
    run=args.run_dir or RESULTS/Path(__file__).stem/(stamp+"-lipschitz")
    if args.stage in ("all","audit"):
        run.mkdir(parents=True,exist_ok=False)
        write(run/"plan.json",dict(cases=[p.name for p in folders],
            sources=[str(p.relative_to(ROOT)) for p in folders],
            splits=SPLITS, sample="all rows", fixed_profile=PROFILE, unbounded_reference=1.,
            neighbors=NEIGHBORS,iterations=ITERATIONS, units="one common centered train RMS per vector",
            posthoc="all-pair slope of locked formula on this split plus floating rounding margin",
            comparisons="unconstrained baseline U=1; disjoint matching; joint multipliers on same graph",
            interpretation="train and test are each in-sample upper bounds using their own labels"))
        with ProcessPoolExecutor(args.jobs) as pool:
            audited=list(pool.map(formula_audit,jobs))
        write(run/"formula_audit.json",audited)
    if args.stage in ("all","bound"):
        audited=read(run/"formula_audit.json")
        with ProcessPoolExecutor(args.jobs) as pool, (run/"run.log").open("w") as log:
            rows=[]
            for row in pool.map(score,[(p,s,a) for (p,s),a in zip(jobs,audited,strict=True)]):
                rows.append(row)
                print(row["case"],row["split"],file=log,flush=True)
        write(run/"bounds.json",rows)
        write(run/"summary.json",summarize(rows,audited))
    print(run,flush=True)


if __name__=="__main__":
    main()
