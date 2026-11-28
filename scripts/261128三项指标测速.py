"""Verify scores against the pre-optimization commit and time full search calls."""
import argparse
from datetime import datetime
from importlib import import_module
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import metrics
from src.metrics.utils import scalar_input

NAMES = ("spectral_entropy", "increment_r2", "wayland")
REFERENCE = "edff344"


def reference_metrics():
    with TemporaryDirectory() as tmp:
        archive = subprocess.check_output(["git", "archive", f"{REFERENCE}:src", "metrics", "utils"], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
            tree.extractall(Path(tmp) / "_metric_reference", filter="data")
        sys.path.insert(0, tmp)
        try:
            return import_module("_metric_reference.metrics")
        finally:
            sys.path.pop(0)


def datasets(recording):
    rng = np.random.default_rng(390)
    yield "real-wide", np.array(recording[1000:2537, 10:2058:2]), {}
    yield "real-strided", recording[::43, ::59], {
        "wayland": {"lag": 4, "theiler": 11}, "increment_r2": {"theiler": 12, "spacing": 7}}
    yield "noise-f64", rng.normal(size=(1025, 1024)), {}
    yield "dc-offset", 1e12 + rng.normal(size=(1024, 1024)) * 0.02, {}
    states = rng.integers(-2, 3, size=(21, 1024), dtype=np.int16)
    yield "tied-states-changing-successors", states[rng.integers(21, size=1024)], {}
    yield "constant", np.full((1024, 1024), 3, dtype=np.float32), {}
    t = np.arange(4100)
    yield "periodic-nyquist", np.broadcast_to(np.cos(2*np.pi*t/41) + 0.25*(-1.)**t, (2048, len(t))).T, {
        "increment_r2": {"neighbors": 3, "theiler": 12, "spacing": 7, "max_points": 32, "library_size": 128},
        "wayland": {"lag": 3, "max_points": 32}}
    yield "odd-real-gpu", np.array(recording[3000:5049, :4096]), {
        "increment_r2": {"max_points": 32, "library_size": 128}, "wayland": {"max_points": 32}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["compare", "timings", "full-reference"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/scripts" / Path(__file__).stem /
                        datetime.now().strftime("%y%m%d-%H%M%S"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    recording = np.load(ROOT / "data/processed/data.npy", mmap_mode="r")
    results = []
    def save(**row):
        results.append(row)
        print(row, flush=True)
        (args.output / f"{args.mode}.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")

    if args.mode == "compare":
        old = reference_metrics()
        for label, x, options in datasets(recording):
            for name in NAMES:
                kwargs = options.get(name, {})
                a = getattr(old, name)(x, **kwargs)
                b = getattr(metrics, name)(x, **kwargs)
                np.testing.assert_allclose(b, a, rtol=1e-11, atol=1e-12, err_msg=f"{label}: {name}")
                # Exercise the production GPU ranker even on manageable reference datasets.
                if name != "spectral_entropy" and label in ("noise-f64", "tied-states-changing-successors", "dc-offset"):
                    with patch("src.metrics._analogues.GPU_MIN_PRODUCTS", 0):
                        gpu = getattr(metrics, name)(x, **kwargs)
                    np.testing.assert_allclose(gpu, a, rtol=1e-11, atol=1e-12, err_msg=f"{label}: GPU {name}")
                save(dataset=label, shape=list(x.shape), metric=name, kwargs=kwargs,
                     before=float(a) if np.isfinite(a) else str(a), after=float(b) if np.isfinite(b) else str(b))
        return
    baseline = args.mode == "full-reference"
    module = reference_metrics() if baseline else metrics
    for _ in range(1 if baseline else args.repeats):
        for name in NAMES:
            start = perf_counter()
            try:
                score = metrics.run_metric(scalar_input, getattr(module, name), recording,
                                           name=name, timeout=3600 if baseline else 10)
                save(metric=name, seconds=perf_counter()-start, score=score)
            except metrics.MetricTimeout:
                save(metric=name, seconds=perf_counter()-start, status="timeout")
    if baseline and any("score" not in row for row in results):
        raise SystemExit("A full reference score is missing.")
    if not baseline and any("score" not in row or row["seconds"] >= 10 for row in results):
        raise SystemExit("At least one full metric missed the 10-second target.")
    timings, reference = (args.output / name for name in ("timings.json", "full-reference.json"))
    if timings.exists() and reference.exists():
        scores = {r["metric"]: r["score"] for r in json.loads(reference.read_text()) if "score" in r}
        for row in json.loads(timings.read_text()):
            if row["metric"] in scores and "score" in row:
                np.testing.assert_allclose(row["score"], scores[row["metric"]], rtol=1e-11, atol=1e-12)


if __name__ == "__main__":
    main()
