"""Measure selected preprocessing steps on every recorded frame and node."""

import argparse
import logging
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.core import load_brain_neuron_data
from src.operations import OPERATIONS, OperationTimeout, run_operation
from src.utils import write_json

CASES = {
    "zscore": {},
    "detrend": {},
    "causal_narrowband": {"period": 32, "half_life": 16, "stages": 2},
    "pca": {"n_components": 500, "seed": 42},
    "spatial_bins": {"bins": [180, 180]},
    "smooth": {"sigma": 32},
    "interpolate": {"time": None},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operations", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = load_brain_neuron_data(ROOT / "data/processed")
    for name in args.operations:
        params = CASES[name].copy()
        if name == "interpolate":
            params["new_time"] = np.arange(0, data.time_num - 0.5, 0.5)
        start = perf_counter()
        try:
            result = run_operation(OPERATIONS[name], data, timeout=60, **params)
            details = {"status": "ok", "shape": result.shape, "dtype": str(result.data.dtype)}
            del result
        except OperationTimeout as exc:
            details = {"status": "timeout", "error": str(exc)}
        if name == "interpolate":
            details["target_frames"] = len(params["new_time"])
        details.update(seconds=perf_counter() - start, parameters=CASES[name], input_shape=data.shape)
        write_json(args.output / f"{name}.json", details)


if __name__ == "__main__":
    main()
