"""Check a pilot-selected predictor against the tail budget on held training blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from src.metrics.revisit._prediction_witness import revisit_witness_audit

base = import_module("scripts.261130训练复访分辨率")
SCRIPT = Path(__file__).resolve()
SEEDS = tuple(range(113001, 113033))


def run_real(job):
    case, path = job
    with np.load(path / "development.npz") as data:
        return dict(case=case, **revisit_witness_audit(data["x_train"], data["y_train"]))


def run_synthetic(job):
    kind, seed = job
    if kind == "diagonal_128":
        x, noise, _ = base.synthetic("noise", seed)
        phase = 2*np.pi*128*x.sum(axis=1)
        y = noise + np.column_stack((np.cos(phase), np.sin(phase)))
        truth = .8
    else:
        x, y, truth = base.synthetic(kind, seed)
    return dict(case=kind, seed=seed, truth=truth, **revisit_witness_audit(x, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f")
    run = args.run_dir or base.RESULTS / SCRIPT.stem / (stamp+"-witness")
    run.mkdir(parents=True, exist_ok=False)
    sources = [SCRIPT, base.ROOT/"src/metrics/revisit/_prediction_witness.py",
               base.ROOT/"src/metrics/revisit/_resolution_audit.py",
               base.ROOT/"src/metrics/revisit/_resolution_ceiling.py", Path(base.__file__)]
    plan = dict(selection="Leave one separated pilot block out, choose smallest mean squared error. "
                "Use the constant, or a local mean/affine prediction from one nearest row per block "
                "on each single coordinate and the full state; use 4,8,... distinct blocks.",
                rule="On same held blocks as the original ceiling compute "
                "(2*Wfine_low - Wcoarse_high - witness_MSE)/V. Use the paired "
                "one-sided 95% block jackknife lower endpoint > 0 to flag and return 1. "
                "Otherwise retain original conditional U; one primary witness per case.",
                synthetic="Paired earlier seeds and 16 new seeds for noise, one_cycle, 128_cycles "
                          "and an oblique high-frequency stress control cos/sin(2π128(x1+x2)).",
                block=256, confidence=.95, seeds=SEEDS,
                practical_comparison="No PySR artifact or external scores used here.",
                hashes={str(p.relative_to(base.ROOT)):base.digest(p) for p in sources})
    base.save(run/"plan.json", plan)
    jobs = [(name, folder/name) for folder, names in base.SOURCES for name in names]
    kinds = (*base.SYNTHETIC, "diagonal_128")
    with ProcessPoolExecutor(args.jobs) as pool, (run/"run.log").open("w") as log:
        for file, worker, items in (("real.json", run_real, jobs),
                                    ("simulation.json", run_synthetic, [(k,s) for k in kinds for s in SEEDS])):
            records = []
            for row in pool.map(worker, items):
                records.append(row)
                print(row["case"], row.get("seed", ""), file=log, flush=True)
            base.save(run/file, records)
    if any(base.digest(base.ROOT / p) != v for p, v in plan["hashes"].items()):
        raise ValueError("Source changed during the run")
    base.save(run/"lock.json", {p:base.digest(run/p) for p in ("plan.json","real.json","simulation.json")})
    print(run, flush=True)


if __name__ == "__main__":
    main()
