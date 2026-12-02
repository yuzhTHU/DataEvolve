"""Screen held-out raw brain activity increments using fixed spatial groups and past frames."""

import argparse
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import load_brain_neuron_data
from src.utils import write_json

HISTORY = (0, 1, 2, 4, 8, 16, 32)
STATES = ("all", "Awake", "NREM")
AREA_PREFIXES = ("VIS", "SS", "MO", "RSP", "AUD", "TEa")
RAW_HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)
WINDOWS = (4, 8, 16, 32, 64)
MIN_ROWS = 250
RIDGE = 0.001


@dataclass(frozen=True)
class Design:
    window: int
    horizon: int
    reference_offset: int
    state: str


def obtain_traces(recording, seed):
    names = recording.node_info["acs"].to_numpy(dtype=str)
    regions, region_id = np.unique(names, return_inverse=True)
    rng = np.random.default_rng(seed)
    half = np.empty(len(names), dtype=np.intp)
    for group in range(len(regions)):
        indices = rng.permutation(np.flatnonzero(region_id == group))
        half[indices[::2]] = 0
        half[indices[1::2]] = 1
    labels = 2 * region_id + half
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    sums = np.empty((recording.time_num, len(regions), 2))
    for start in range(0, recording.time_num, 128):
        stop = min(start + 128, recording.time_num)
        block = recording.data[start:stop, :][:, order]
        sums[start:stop] = np.add.reduceat(block, starts, axis=1, dtype=np.float64).reshape(-1, len(regions), 2)
        if start % 4096 == 0:
            logging.info("Aggregating original frames %d/%d", stop, recording.time_num)

    def aggregate(mask):
        return sums[:, mask].sum(axis=1) / counts.reshape(-1, 2)[mask].sum(axis=0)

    raw_regions = sums / counts.reshape(len(regions), 2)
    family_traces = [aggregate(np.char.startswith(regions, prefix)) for prefix in AREA_PREFIXES]
    whole_brain = aggregate(np.ones(len(regions), dtype=bool))
    traces = np.concatenate([raw_regions, np.stack([*family_traces, whole_brain], axis=1)], axis=1)
    target_names = [*regions.tolist(), *AREA_PREFIXES, "whole_brain"]
    return traces, target_names, counts.reshape(-1, 2)


def trailing_means(values, window):
    if window == 1:
        return values
    cumsum = np.vstack([np.zeros((1, values.shape[1])), values.cumsum(axis=0)])
    return np.vstack([np.full((window - 1, values.shape[1]), np.nan),
                      (cumsum[window:] - cumsum[:-window]) / window])


def make_pairs(trace, labels, episode, design, interval):
    start, stop = interval
    first = start + max(HISTORY) + design.window - 1
    origin = np.arange(first, stop - design.horizon)
    if design.state != "all":
        same_state = (labels[origin] == design.state) & (
            episode[origin - max(HISTORY) - design.window + 1] == episode[origin + design.horizon])
        origin = origin[same_state]
    past = trace[origin[:, None] - np.asarray(HISTORY)]
    reference = trace[origin + design.reference_offset]
    future = trace[origin + design.horizon]
    network = past[:, :, -(len(AREA_PREFIXES) + 1):].reshape(len(origin), len(HISTORY) * (len(AREA_PREFIXES) + 1))
    return network, past, reference, future


def fit_network(features, target):
    center, scale = features.mean(axis=0), features.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    normalized = (features - center) / scale
    target_mean = target.mean(axis=0)
    gram = normalized.T @ normalized + np.eye(normalized.shape[1]) * RIDGE * len(features)
    coefficients = np.linalg.solve(gram, normalized.T @ (target - target_mean)) / scale[:, None]
    return target_mean - center @ coefficients, coefficients


def fit_self_history(features, target):
    """One ridge model per trace, using only that trace's own observed history."""
    columns = features.transpose(2, 0, 1)
    center, scale = columns.mean(axis=1), columns.std(axis=1)
    scale = np.where(scale > 0, scale, 1.0)
    normalized = (columns - center[:, None, :]) / scale[:, None, :]
    target_mean = target.mean(axis=0)
    gram = normalized.transpose(0, 2, 1) @ normalized + np.eye(normalized.shape[-1]) * RIDGE * len(target)
    product = normalized.transpose(0, 2, 1) @ (target - target_mean).T[:, :, None]
    weights = np.linalg.solve(gram, product)[:, :, 0] / scale
    return target_mean - np.einsum("di,di->d", center, weights), weights


def squared_score(target, prediction):
    sst = np.square(target - target.mean(axis=0)).sum(axis=0)
    sse = np.square(target - prediction).sum(axis=0)
    return np.divide(sst - sse, sst, out=np.full_like(sse, np.nan), where=sst > 0)


def fit_models(pairs, *, include_level):
    network, history, reference, future = pairs
    delta = future - reference
    models = {"network_delta": fit_network(network, delta),
              "own_history": fit_self_history(history, delta),
              "own_current": fit_self_history(history[:, :1], delta)}
    if include_level:
        # Converting a predicted level to a change requires an already observed reference.
        models["network_level"] = fit_network(network, future)
    return models


def predict_models(models, pairs):
    network, history, reference, _ = pairs
    bias, weights = models["network_delta"]
    predictions = {"network_delta": bias + network @ weights}
    if "network_level" in models:
        bias, weights = models["network_level"]
        predictions["network_level"] = bias + network @ weights - reference
    for name, length in (("own_history", len(HISTORY)), ("own_current", 1)):
        bias, weights = models[name]
        predictions[name] = bias + np.einsum("nld,dl->nd", history[:, :length], weights)
    return predictions


def validation_records(pairs, models, design, names):
    _, _, reference, future = pairs
    delta = future - reference
    predictions = predict_models(models, pairs)
    scores = {name: squared_score(delta, pred) for name, pred in predictions.items()}
    for i, name in enumerate(names):
        for method in ("network_delta", "network_level", "own_history"):
            if method not in scores:
                continue
            r2 = scores[method][i]
            baseline_r2 = scores["own_current"][i]
            if np.isfinite(r2):
                yield dict(design=asdict(design), target=name, index=i, model=method, validation_r2=float(r2),
                           own_current_r2=float(baseline_r2), own_history_r2=float(scores["own_history"][i]),
                           validation_rows=len(delta))


def report_score(pairs, models, method, index, reference_offset):
    _, _, reference, future = pairs
    predictions = predict_models(models, pairs)
    pred = predictions[method][:, index]
    delta = future[:, index] - reference[:, index]
    self_history = predictions["own_history"][:, index]
    sse_history = np.square(delta - self_history).sum()
    report = dict(n=len(delta), delta_r2=float(squared_score(delta, pred)),
                  own_current_delta_r2=float(squared_score(delta, predictions["own_current"][:, index])),
                  own_history_delta_r2=float(squared_score(delta, self_history)),
                  gain_over_own_history=float(1 - np.square(delta - pred).sum() / sse_history))
    if reference_offset == 0:
        report.update(level_r2=float(squared_score(future[:, index], reference[:, index] + pred)),
                      persistence_level_r2=float(squared_score(future[:, index], reference[:, index])))
    return report


def permute_episodes(values, episode, interval, rng):
    start, stop = interval
    sub = episode[start:stop]
    cuts = np.r_[start, start + np.flatnonzero(sub[1:] != sub[:-1]) + 1, stop]
    order = np.arange(len(values))
    for a, b in zip(cuts, cuts[1:]):
        rng.shuffle(order[a:b])
    return values[order]


def score_finalists(finalists, traces, labels, episode, train, tests, rng):
    for candidate in finalists:
        design = Design(**candidate["design"])
        index, method = candidate["index"], candidate["model"]
        a = traces[:, :, 0]
        training = make_pairs(trailing_means(a, design.window), labels, episode, design, train)
        model = fit_models(training, include_level=design.reference_offset == 0)
        tests_result = {}
        for fold, interval in enumerate(tests, 1):
            for half, split_label in enumerate(("same_nodes", "new_nodes")):
                raw = traces[:, :, half]
                pairs = make_pairs(trailing_means(raw, design.window), labels, episode, design, interval)
                if len(pairs[0]) < MIN_ROWS:
                    tests_result[f"test{fold}_{split_label}"] = {"n": len(pairs[0]), "status": "insufficient_rows"}
                    continue
                score = report_score(pairs, model, method, index, design.reference_offset)
                if split_label == "new_nodes":
                    shuffle_scores = []
                    for _ in range(8):
                        shuffled = permute_episodes(raw, episode, interval, rng)
                        pair = make_pairs(trailing_means(shuffled, design.window), labels, episode, design, interval)
                        shuffle_scores.append(report_score(pair, model, method, index, design.reference_offset))
                    score["shuffled_delta_r2"] = [row["delta_r2"] for row in shuffle_scores]
                    if design.reference_offset == 0:
                        score["shuffled_level_r2"] = [row["level_r2"] for row in shuffle_scores]
                tests_result[f"test{fold}_{split_label}"] = score
        yield {**candidate, "tests": tests_result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/scripts" / Path(__file__).stem)
    parser.add_argument("--seed", type=int, default=261201)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    out = args.output_root / datetime.now().strftime("%y%m%d-%H%M%S-%f-search")
    out.mkdir(parents=True)
    logging.info("Output %s", out)
    recording = load_brain_neuron_data(args.data_dir)
    cuts = [int(recording.time_num * fraction) for fraction in (.5, 2/3, 5/6)]
    train = (0, cuts[0])
    validation = (cuts[0] + 128, cuts[1])
    tests = [(cuts[1] + 128, cuts[2]), (cuts[2] + 128, recording.time_num)]
    shape = recording.shape
    labels = recording.time_info["stimuli"].to_numpy()
    episode = np.r_[0, np.cumsum(labels[1:] != labels[:-1])]
    designs = [Design(1, h, 0, state) for state in STATES for h in RAW_HORIZONS]
    designs.extend(Design(w, w, 0, state) for state in STATES for w in WINDOWS)
    designs.extend(Design(1, h, 1, state) for state in STATES for h in RAW_HORIZONS[1:])
    write_json(out / "config.json", dict(data_dir=str(args.data_dir.resolve()), shape=shape, seed=args.seed, train=train,
               validation=validation, tests=tests, designs=[asdict(d) for d in designs], history=HISTORY,
               ridge=RIDGE, min_rows=MIN_ROWS, sampling_rate_hz=recording.sampling_rate))
    traces, names, counts = obtain_traces(recording, args.seed)
    np.savez(out / "traces.npz", traces=traces, names=names, atlas_half_counts=counts)
    windows = {w: trailing_means(traces[:, :, 0], w) for w in {1, *WINDOWS}}
    rows = []
    for design in designs:
        z = windows[design.window]
        training = make_pairs(z, labels, episode, design, train)
        valid = make_pairs(z, labels, episode, design, validation)
        if min(len(training[0]), len(valid[0])) < MIN_ROWS:
            continue
        models = fit_models(training, include_level=design.reference_offset == 0)
        rows.extend(validation_records(valid, models, design, names))
    ranking = sorted(rows, key=lambda row: row["validation_r2"], reverse=True)
    write_json(out / "validation_ranking.json", ranking)

    finalists = []
    families = (("raw_increment", lambda d: d["window"] == 1 and d["reference_offset"] == 0),
                ("nonoverlap_window_increment", lambda d: d["window"] > 1),
                ("entirely_future_increment", lambda d: d["reference_offset"] > 0))
    for family, allowed in families:
        winner = next((row for row in ranking if allowed(row["design"])), None)
        if winner is not None:
            finalists.append({"family": family, **winner})
    write_json(out / "finalists.json", finalists)
    logging.info("Locked %d finalists from %d validation scores", len(finalists), len(ranking))
    for candidate in finalists:
        logging.info("%s: %s %s R2 %.6f", candidate["family"], candidate["target"], candidate["design"],
                     candidate["validation_r2"])
    result = list(score_finalists(finalists, traces, labels, episode, train, tests, np.random.default_rng(args.seed)))
    write_json(out / "test_results.json", result)
    for row in result:
        logging.info("%s: %s", row["family"], {fold: v.get("delta_r2") for fold, v in row["tests"].items()})
    logging.info("Completed %s", out)


if __name__ == "__main__":
    main()
