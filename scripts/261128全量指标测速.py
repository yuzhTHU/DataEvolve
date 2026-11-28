"""Benchmark exact K-G on the full processed recording, including native transfers."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics._kaplan_glass import numpy_bounds, wide_score


def native_bounds(library):
    lib = ctypes.CDLL(str(library.resolve()))
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.bounds.argtypes = [ptr, ctypes.c_size_t, ctypes.c_size_t, ptr, ptr]
    lib.bounds.restype = ctypes.c_int

    def bounds(x):
        low, high = (np.empty(x.shape[1], dtype=np.float32) for _ in range(2))
        status = lib.bounds(x, *x.shape, low, high)
        if status:
            raise RuntimeError(f"bounds returned error {status}")
        return low.astype(float), high.astype(float)
    return bounds


def benchmark_objectives(x, output):
    from src.metrics import MetricTimeout, run_metric
    from src.metrics.utils import scalar_input
    from src.search.report import scoring_metrics

    results = {}
    for name, metric in scoring_metrics(4).items():
        start = perf_counter()
        try:
            score = run_metric(scalar_input, metric, x, name=name, timeout=10)
            result = {"status": "ok" if np.isfinite(score) else "undefined",
                      "score": float(score) if np.isfinite(score) else None}
        except MetricTimeout as exc:
            result = {"status": "timeout", "reason": str(exc)}
        result["seconds"] = perf_counter() - start
        results[name] = result
        print(name, result, flush=True)
    (output / "objectives.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["numpy", "cuda", "aot", "rust", "objectives", "revisits"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = ROOT / "data/processed/data.npy"
    if args.backend == "revisits":
        from src.metrics import kaplan_glass, run_metric
        # Introduce three repeated full frames in a private copy-on-write mapping.
        x = np.load(path, mmap_mode="c")
        x[50:53] = x[5000:5003]
        start = perf_counter()
        score = run_metric(kaplan_glass, x, bins=4, timeout=10)
        result = {"shape": list(x.shape), "score": score, "seconds": perf_counter() - start}
        assert np.isfinite(score)
        print("revisits", result, flush=True)
        (args.output / "revisits.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    x = np.load(path, mmap_mode="r")
    if args.backend == "objectives":
        return benchmark_objectives(x, args.output)
    fn = numpy_bounds if args.backend == "numpy" else native_bounds(args.output / (args.backend + ".so"))
    rng = np.random.default_rng(17)
    sample = rng.normal(size=(257, 257)).astype(np.float32)
    for data in (sample, sample[:1], sample[-1:]):
        expected = numpy_bounds(data)
        for a, b in zip(fn(data), expected):
            np.testing.assert_array_equal(a, b)
    for value in (np.nan, -np.inf, np.inf):
        bad = sample.copy()
        bad[0, 4] = value
        assert not np.isfinite(fn(bad)).all()
    # A periodic trajectory has genuine repeated visits and a finite reference score.
    from src.metrics import kaplan_glass
    cycle = np.tile(sample[:12], (8, 1))
    np.testing.assert_allclose(wide_score(cycle, 4, 2, fn), kaplan_glass(cycle, bins=4), rtol=1e-12)

    times = []
    for _ in range(3):
        start = perf_counter()
        score = wide_score(x, 4, 2, fn)
        times.append(perf_counter() - start)
        print(args.backend, score, times[-1], flush=True)
    result = {"shape": list(x.shape), "bins": 4, "min_visits": 2,
              "score": None if np.isnan(score) else score, "seconds": times}
    (args.output / (args.backend + ".json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
