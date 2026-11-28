"""Benchmark activity_group_mean and compare partitions with scikit-learn."""

import argparse
import json
import logging
from pathlib import Path
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score

from src.core import load_brain_neuron_data
from src.operations import activity_group_mean, group_mean, run_operation, zscore
from src.operations._clustering import greedy_centers, standardized_traces
from src.operations._timeout import allocate_output
from src.operations.spatial import activity_groups
from src.operations.temporal import _zscore_cpu
from src.utils.cuda import try_cuda


def copy_traces(cp, x):
    traces = standardized_traces(cp, x)
    host = allocate_output(traces.shape, x.dtype)
    rows = max(1, 16_000_000 // x.shape[0])
    for first in range(0, len(host), rows):
        traces[first:first + rows].get(out=host[first:first + rows])
    return host


def previous_traces(x):
    return try_cuda(copy_traces, x)


def cpu_reference(data, groups, seed, output, previous):
    start = perf_counter()
    traces = None
    if previous:
        traces = run_operation(previous_traces, data.data, timeout=120)
    if traces is None:
        traces = _zscore_cpu(data.data).T
    init = greedy_centers if previous else "k-means++"
    model = MiniBatchKMeans(n_clusters=groups, init=init, n_init=3, random_state=seed, verbose=1)
    model.fit(traces)
    logging.info("CPU fit finished after %.3fs, %d minibatches", perf_counter() - start, model.n_steps_)
    result = group_mean(data, model.labels_)
    seconds = perf_counter() - start
    np.savez(output, labels=model.labels_, means=result.data, group_ids=result.node_info["group"],
             samples=model.n_steps_, inertia=model.inertia_)
    return seconds


def compare(cpu, gpu):
    a, b = cpu["labels"], gpu["labels"]
    a_groups, a_index = np.unique(a, return_inverse=True)
    b_groups, b_index = np.unique(b, return_inverse=True)
    counts = np.zeros((len(a_groups), len(b_groups)), dtype=np.int64)
    np.add.at(counts, (a_index, b_index), 1)
    i, j = linear_sum_assignment(counts, maximize=True)
    a_means = cpu["means"][:, i].astype(np.float64)
    b_means = gpu["means"][:, j].astype(np.float64)
    return {"adjusted_rand_index": adjusted_rand_score(a, b),
            "aligned_node_fraction": float(counts[i, j].sum() / len(a)),
            "group_mean_max_abs_error": float(np.max(np.abs(a_means - b_means))),
            "group_mean_relative_error": float(np.linalg.norm(a_means - b_means) / max(np.linalg.norm(a_means), np.finfo(float).tiny)),
            "cpu_occupied": len(a_groups), "gpu_occupied": len(b_groups),
            "cpu_minibatches": int(cpu["samples"]),
            "cpu_inertia": float(cpu["inertia"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cpu", "gpu", "compare"])
    parser.add_argument("--groups", type=int, choices=[500, 1000], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Read the CPU outputs from this directory when comparing")
    parser.add_argument("--previous", action="store_true",
                        help="Compare with the previous release's GPU seeding and sklearn CPU training")
    parser.add_argument("--input", choices=["raw", "zscore"], default="zscore")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.output / str(args.groups)
    cpu_file = ((args.reference or args.output) / str(args.groups)).with_suffix(".cpu.npz")
    gpu_file = prefix.with_suffix(".gpu.npz")
    if args.mode == "compare":
        for path in (cpu_file, gpu_file):
            info = json.loads(path.with_suffix(".json").read_text())
            if (info["groups"], info["seed"], info["input"]) != (args.groups, args.seed, args.input):
                parser.error(f"input, seed or group count differs from {path}")
        with np.load(cpu_file) as cpu, np.load(gpu_file) as gpu:
            result = compare(cpu, gpu)
    else:
        data = load_brain_neuron_data(ROOT / "data/processed")
        if args.input == "zscore":
            data = run_operation(zscore, data, timeout=60)
        logging.info("Input %s, %d groups, seed %d", data.shape, args.groups, args.seed)
        if args.mode == "cpu":
            result = {"seconds": cpu_reference(data, args.groups, args.seed, cpu_file, args.previous),
                      "previous_backend": args.previous}
        else:
            with TemporaryDirectory() as temp:
                label_file = Path(temp) / "labels.npy"

                def capture_labels(x, groups, *, seed):
                    labels = activity_groups(x, groups, seed=seed)
                    np.save(label_file, labels)
                    return labels

                def capture_operation(x):
                    with patch("src.operations.spatial.activity_groups", capture_labels):
                        return activity_group_mean(x, args.groups, seed=args.seed)

                start = perf_counter()
                means = run_operation(capture_operation, data, name="activity_group_mean", timeout=60)
                seconds = perf_counter() - start
                labels = np.load(label_file)
            np.testing.assert_array_equal(np.unique(labels), means.node_info["group"])
            np.savez(gpu_file, labels=labels, means=means.data, group_ids=means.node_info["group"])
            result = {"seconds": seconds, "shape": list(means.shape)}
    result.update(groups=args.groups, seed=args.seed, input=args.input)
    prefix.with_suffix(f".{args.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
