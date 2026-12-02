"""Compare forecastable spatial modes and synchronous changes between anatomical areas."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

base = import_module("261201原始活动预测")

DEVELOPMENT_MIN_ROWS = 120
LAGS = (0, 1, 2, 4, 8, 16)
REGULARIZATION = 0.05


def fit_modes(pairs, areas):
    _, past, reference, future = pairs
    features = past[:, :, :areas].reshape(len(past), -1)
    delta = future[:, :areas] - reference[:, :areas]
    scale = delta.std(axis=0)
    normalized = (delta - delta.mean(axis=0)) / scale
    bias, matrix = base.fit_network(features, normalized)
    residual = normalized - (bias + features @ matrix)
    total = normalized.T @ normalized / len(delta)
    explained = total - residual.T @ residual / len(delta)
    _, vectors = eigh(explained, total + REGULARIZATION * np.eye(areas),
                      subset_by_index=[areas - 3, areas - 1])
    vectors = vectors[:, ::-1]
    modes = []
    for vector in vectors.T:
        weights = vector / scale
        largest = np.argmax(np.abs(weights))
        if weights[largest] < 0:
            weights = -weights
            vector = -vector
        history = (past[:, :, :areas] @ weights)[:, :, None]
        target = (delta @ weights)[:, None]
        own = base.fit_self_history(history, target)
        current = base.fit_self_history(history[:, :1], target)
        modes.append(dict(weights=weights, network=(float((bias + delta.mean(axis=0) / scale) @ vector), matrix @ vector),
                          own=own, current=current))
    return modes


def mode_results(pairs, mode, areas):
    _, past, reference, future = pairs
    features = past[:, :, :areas].reshape(len(past), -1)
    weights = mode["weights"]
    actual = (future[:, :areas] - reference[:, :areas]) @ weights
    bias, coef = mode["network"]
    net = bias + features @ coef
    history = past[:, :, :areas] @ weights
    b, c = mode["own"]
    own = b[0] + history @ c[0]
    b, c = mode["current"]
    current = b[0] + history[:, :1] @ c[0]
    return {name: float(base.squared_score(actual, pred)) for name, pred in (("network", net), ("own", own), ("current", current))}


def scan_modes(traces, names, labels, episode, cfg, out):
    rng = np.random.default_rng(cfg["seed"] + 1)
    areas = len(names) - len(base.AREA_PREFIXES) - 1
    train = cfg["train"]
    validation = cfg["validation"]
    middle = sum(validation) // 2
    blocks = [(validation[0], middle), (middle + 64, validation[1])]
    trained = traces[:, :, 0]
    windows = {w: base.trailing_means(trained, w) for w in {1, *base.WINDOWS}}
    rows = []
    for spec in cfg["designs"]:
        design = base.Design(**spec)
        z = windows[design.window]
        train_pairs = base.make_pairs(z, labels, episode, design, train)
        dev_pairs = [base.make_pairs(z, labels, episode, design, block) for block in blocks]
        if min([len(train_pairs[0]), *[len(pair[0]) for pair in dev_pairs]]) < DEVELOPMENT_MIN_ROWS:
            continue
        for rank, mode in enumerate(fit_modes(train_pairs, areas), 1):
            scores = [mode_results(pair, mode, areas) for pair in dev_pairs]
            family = ("future" if design.reference_offset else "raw" if design.window == 1 else "nonoverlap")
            for method in ("network", "own"):
                rows.append((dict(design=asdict(design), family=family, mode_rank=rank, method=method,
                                  worst_development_r2=min(row[method] for row in scores),
                                  development_r2=[row[method] for row in scores]),
                             mode))
    rows.sort(key=lambda row: row[0]["worst_development_r2"], reverse=True)
    base.write_json(out / "mode_ranking.json", [row[0] for row in rows])
    selections = [next((row for row in rows if row[0]["family"] == family), None)
                  for family in ("raw", "nonoverlap", "future")]
    selections = [row for row in selections if row is not None]
    base.write_json(out / "mode_finalists.json", [row[0] for row in selections])
    results = []
    for row, mode in selections:
        design = base.Design(**row["design"])
        family = row["family"]
        method = row["method"]
        report = {}
        for i, block in enumerate(cfg["tests"], 1):
            for half, name in enumerate(("same_nodes", "new_nodes")):
                raw = traces[:, :, half]
                pairs = base.make_pairs(base.trailing_means(raw, design.window), labels, episode, design, block)
                key = f"test{i}_{name}"
                report[key] = {"rows": len(pairs[0])}
                if len(pairs[0]) < DEVELOPMENT_MIN_ROWS:
                    continue
                report[key].update(mode_results(pairs, mode, areas))
                if half:
                    scores = []
                    for _ in range(8):
                        raw_shuffled = base.permute_episodes(raw, episode, block, rng)
                        p = base.make_pairs(base.trailing_means(raw_shuffled, design.window), labels, episode, design, block)
                        scores.append(mode_results(p, mode, areas)[method])
                    report[key]["shuffled"] = scores
        result = {**row, "test": report, "mode_weights": dict(zip(names[:areas], mode["weights"].tolist()))}
        if method == "network":
            bias, weights = mode[method]
            result["predictor"] = {"intercept": bias, "lag_frames": base.HISTORY, "areas": names[:areas],
                                   "coefficients": weights.reshape(len(base.HISTORY), areas).tolist()}
        else:
            bias, weights = mode[method]
            result["predictor"] = {"intercept": float(bias[0]), "lag_frames": base.HISTORY,
                                   "coefficients": weights[0].tolist()}
        results.append(result)
        print("Forecast mode", family, row["design"], row["worst_development_r2"],
              {key: v.get(method) for key, v in report.items()}, flush=True)
    base.write_json(out / "mode_test_results.json", results)


def aligned_pairs(change, source_cols, target_col, lag, interval):
    start, stop = interval
    origin = np.arange(start + max(LAGS), stop - lag - 1)
    history = change[origin[:, None] - np.asarray(LAGS)][:, :, source_cols]
    return history.reshape(len(origin), -1), change[origin + lag, target_col]


def learn_sparse(x, y, limit):
    residual = y - y.mean()
    centered = x - x.mean(axis=0)
    denominator = np.linalg.norm(centered, axis=0)
    selected, candidates = [], []
    for _ in range(limit):
        correlation = np.divide(np.abs(centered.T @ residual), denominator,
                                out=np.zeros_like(denominator), where=denominator > 0)
        correlation[selected] = -1
        selected.append(int(np.argmax(correlation)))
        bias, coefficient = base.fit_network(x[:, selected], y[:, None])
        residual = y - (bias + x[:, selected] @ coefficient[:, 0])
        candidates.append((selected.copy(), float(bias[0]), coefficient[:, 0].copy()))
    return candidates


def scan_cross_area(traces, names, episode, cfg, out):
    names = names[:len(names) - len(base.AREA_PREFIXES) - 1]
    regions = len(names)
    change = np.diff(traces[:, :regions], axis=0)
    train, dev = cfg["train"], cfg["validation"]
    middle = sum(dev) // 2
    units = [(dev[0], middle), (middle + 64, dev[1])]
    rows = []
    for lead in (0, 1):
        for target, name in enumerate(names):
            cols = [j for j in range(regions) if j != target]
            x, y = aligned_pairs(change[:, :, 0], cols, target, lead, train)
            if lead == 0:
                x = x[:, :len(cols)]
            for selected, bias, slopes in learn_sparse(x, y, limit=5):
                test_r2 = []
                for interval in units:
                    xx, yy = aligned_pairs(change[:, :, 0], cols, target, lead, interval)
                    test_r2.append(float(base.squared_score(yy, bias + xx[:, selected] @ slopes)))
                formula = [{"area": names[cols[j % len(cols)]], "lag_frames": LAGS[j // len(cols)], "coefficient": float(c)}
                           for j, c in zip(selected, slopes)]
                row = dict(target=name, output_lead_frames=lead, terms=formula, intercept=bias,
                           development_r2=test_r2, worst_development_r2=min(test_r2))
                rows.append((row, target, cols, selected, slopes))
    rows.sort(key=lambda entry: entry[0]["worst_development_r2"], reverse=True)
    base.write_json(out / "cross_area_ranking.json", [row[0] for row in rows])
    winners = [next(row for row in rows if row[0]["output_lead_frames"] == lead) for lead in (0, 1)]
    base.write_json(out / "cross_area_finalists.json", [row[0] for row in winners])
    rng = np.random.default_rng(cfg["seed"] + 2)
    reports = []
    for row, target, cols, selected, slopes in winners:
        lead = row["output_lead_frames"]
        x, y = aligned_pairs(change[:, :, 0], cols, target, lead, train)
        baseline = base.fit_network(x[:, :len(cols)].mean(axis=1, keepdims=True), y[:, None])
        results = {}
        for i, interval in enumerate(cfg["tests"], 1):
            for half, partition in enumerate(("same_nodes", "new_nodes")):
                x, y = aligned_pairs(change[:, :, half], cols, target, lead, interval)
                bias, coefficients = baseline
                result = dict(n=len(y), r2=float(base.squared_score(y, row["intercept"] + x[:, selected] @ slopes)),
                              equal_source_mean_r2=float(base.squared_score(y, bias[0] + x[:, :len(cols)].mean(axis=1) * coefficients[0,0])))
                if half == 1:
                    shuffled = []
                    for _ in range(16):
                        source = base.permute_episodes(change[:, :, half], episode[:-1], interval, rng)
                        shuffled_x, _ = aligned_pairs(source, cols, target, lead, interval)
                        shuffled.append(float(base.squared_score(y, row["intercept"] + shuffled_x[:, selected] @ slopes)))
                    result["shuffled_source_r2"] = shuffled
                results[f"test{i}_{partition}"] = result
        reports.append({**row, "test": results})
        print("Cross-area", row, {k: v["r2"] for k, v in results.items()}, flush=True)
    base.write_json(out / "cross_area_test_results.json", reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_run", type=Path)
    args = parser.parse_args()
    run = args.trace_run.resolve()
    cfg = json.loads((run / "config.json").read_text())
    labels = pd.read_csv(Path(cfg["data_dir"]) / "time_info.csv")["stimuli"].to_numpy()
    episode = np.r_[0, np.cumsum(labels[1:] != labels[:-1])]
    with np.load(run / "traces.npz") as archive:
        traces, names = archive["traces"], archive["names"].tolist()
    out = base.ROOT / "results/scripts" / Path(__file__).stem / datetime.now().strftime("%y%m%d-%H%M%S-%f-search")
    out.mkdir(parents=True)
    base.write_json(out / "config.json", {"trace_run": str(run), "source_config": cfg, "mode_regularization": REGULARIZATION,
                                         "cross_area_lags": LAGS, "development_min_rows": DEVELOPMENT_MIN_ROWS})
    print("Output", out, flush=True)
    scan_modes(traces, names, labels, episode, cfg, out)
    scan_cross_area(traces, names, episode, cfg, out)


if __name__ == "__main__":
    main()
