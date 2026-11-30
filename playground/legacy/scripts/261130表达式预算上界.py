"""Evaluate the frozen two-input polynomial grammar before comparing with archived PySR."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from playground.legacy.scripts.narrowband_sr.search import OPTIONS, predict_selected
from playground.legacy.revisit._grammar_ceiling import grammar_ceiling

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT/"results/scripts"
SOURCES = [RESULTS/"261129多方案符号回归/261129-204229-955559-comparison",
           RESULTS/"261129冻结一致性预测与符号回归/261129-223216-725004-prospective"]


def evaluate(job):
    folder, split = job
    with np.load(folder/"development.npz") as data:
        train = data["x_train"]
        center, scale = train.mean(axis=0), train.std(axis=0)
        if split == "train":
            x, y = train, data["y_train"]
    if split == "test":
        state = np.load(folder/"state.npy")
        x, y = state[23680:28800], np.diff(state,axis=0)[23680:28800]
    opts = json.loads((folder/"pysr_config.json").read_text())["parameters"]
    assert opts["binary_operators"] == ["+","-","*"] and not opts["unary_operators"]
    assert opts["maxsize"] == OPTIONS["maxsize"] == 15
    bound = grammar_ceiling((x-center)/scale, y, maxsize=opts["maxsize"],
                            degree_ablation=True, constructive_lower=True)
    prediction = predict_selected(json.loads((folder/"selected.json").read_text()), x)
    achieved = 1 - np.sum((y-prediction)**2)/np.sum((y-y.mean(axis=0))**2)
    assert achieved <= bound["upper"] + 1e-10
    return dict(case=folder.name, split=split, n=len(y), pysr=float(achieved), **bound)


def main():
    folder = RESULTS/Path(__file__).stem/datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-grammar")
    folder.mkdir(parents=True)
    cases = [f.parent for source in SOURCES for f in sorted(source.glob("*/development.npz"))]
    assert len(cases) == 9
    jobs = [(p,s) for s in ("test","train") for p in cases]
    (folder/"plan.json").write_text(json.dumps(dict(cases=[c.name for c in cases], maxsize=15,
        splits=["test","train"], ablation=["trivial","degree_only","coordinate_leaf_allocations"],
        inputs="PySR standardized binary64 inputs using training data only", lower="budget-feasible Horner polynomials",
        arithmetic="exact dyadic data and rational normal equations; output rounded upward"), indent=2))
    rows = []
    with ProcessPoolExecutor(4) as pool, (folder/"run.log").open("w") as log:
        for row in pool.map(evaluate,jobs):
            print(row["split"],row["case"],file=log,flush=True)
            rows.append(row)
    (folder/"scores.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(folder)


if __name__ == "__main__":
    main()
