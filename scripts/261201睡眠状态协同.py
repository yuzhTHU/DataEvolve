"""Test EEG state differences in raw regional activity with held-out episodes and nodes."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import write_json

WINDOW = 48
GUARD = 8
SPLITS = ((0, 14400), (14528, 21600), (21728, 28801))
FAMILIES = ("VIS", "SS", "MO", "RSP", "AUD", "TEa")
MOTION_EPSILON = 1e-4


def episode_windows(labels, window):
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    rows = []
    for start, stop in zip(edges[:-1], edges[1:]):
        if labels[start] not in ("Awake", "NREM") or stop - start < window + 1 + 2 * GUARD:
            continue
        left = (start + stop - window - 1) // 2
        right = left + window
        fold = next((i for i, (a, b) in enumerate(SPLITS) if start >= a and stop <= b), None)
        if fold is not None:
            rows.append(dict(state=labels[start], fold=fold, episode_start=int(start), episode_stop=int(stop),
                             left=int(left), right=int(right), time=(left + right) / 2))
    return rows


def remove_face_motion(signals, motion):
    x = signals - signals.mean(axis=0)
    if motion is None:
        return x
    m = motion - motion.mean(axis=0)
    scale = m.std(axis=0)
    m /= np.where(scale > 0, scale, 1.0)
    penalty = np.eye(m.shape[1]) * 0.01 * len(m)
    return x - m @ np.linalg.solve(m.T @ m + penalty, m.T @ x)


def correlations(x):
    scale = np.sqrt(np.square(x).sum(axis=0))
    y = x / np.maximum(scale, 1e-12)
    return y.T @ y


def independent_common_mode_partial(c, pairs):
    # Each pair has its own external covariate, the mean of all other standardized areas.
    i, j = pairs
    others = len(c) - 2
    rows = c.sum(axis=0)
    diag = np.diag(c)
    rij = c[i, j]
    rg_i = (rows[i] - diag[i] - rij) / others
    rg_j = (rows[j] - diag[j] - rij) / others
    vg = (c.sum() - 2 * (rows[i] + rows[j]) + diag[i] + diag[j] + 2 * rij) / others**2
    vg = np.maximum(vg, 1e-12)
    residual_i = diag[i] - rg_i**2 / vg
    residual_j = diag[j] - rg_j**2 / vg
    partial = (rij - rg_i * rg_j / vg) / np.sqrt(np.maximum(residual_i * residual_j, 1e-12))
    return np.arctanh(np.clip(partial, -.9999, .9999))


def feature_recipe(names):
    i, j = pairs = np.triu_indices(len(names), k=1)
    group_masks = {prefix: np.array([name.startswith(prefix) for name in names]) for prefix in FAMILIES}
    combinations = {}
    for ix, a in enumerate(FAMILIES):
        for b in FAMILIES[ix:]:
            mask = (group_masks[a][i] & group_masks[b][j]) | (group_masks[b][i] & group_masks[a][j])
            if mask.any():
                combinations[f"coupling_{a}_{b}"] = mask
    return pairs, combinations


def features(raw_change, motion, names, recipe):
    pairs, groups = recipe
    x = remove_face_motion(raw_change, motion)
    centered = raw_change - raw_change.mean(axis=0)
    c = correlations(x)
    raw_c = correlations(centered)
    signal = np.maximum(np.mean(x**2, axis=0), 1e-16)
    log_sd = .5 * np.log(signal)
    spectrum = np.maximum(np.linalg.eigvalsh(c), 0)
    z = independent_common_mode_partial(c, pairs)
    mean_raw_z = np.arctanh(np.clip(raw_c[pairs], -.9999, .9999)).mean()
    mean_z = np.arctanh(np.clip(c[pairs], -.9999, .9999)).mean()
    row = {"global_raw_log_sd": float(np.log(np.maximum(centered.mean(axis=1).std(), 1e-8))),
           "global_adjusted_log_sd": float(np.log(np.maximum(x.mean(axis=1).std(), 1e-8))),
           "mean_raw_correlation": float(mean_raw_z),
           "mean_motion_adjusted_correlation": float(mean_z),
           "first_component_fraction": float(spectrum[-1] / spectrum.sum()),
           "effective_rank": float(spectrum.sum()**2 / np.square(spectrum).sum())}
    row.update({key: float(z[mask].mean()) for key, mask in groups.items()})
    row.update({f"amplitude_{name}": float(a - log_sd.mean()) for name, a in zip(names, log_sd)})
    row.update({f"edge_{names[i]}_{names[j]}": float(v) for (i, j), v in zip(zip(*pairs), z)})
    return row


def attach_features(traces, names, windows, motion):
    recipe = feature_recipe(names)
    brain = [[], []]
    motion_rows = []
    for item in windows:
        left, right = item["left"], item["right"]
        aligned_motion = None
        if motion is not None:
            relevant = (motion[left:right] + motion[left+1:right+1]) / 2
            aligned_motion = relevant
            motion_rows.append(np.log(np.quantile(relevant, [.5, .9], axis=0).ravel() + MOTION_EPSILON))
        for half in (0, 1):
            delta = np.diff(traces[left:right+1, :, half], axis=0)
            brain[half].append(features(delta, aligned_motion, names, recipe))
    return [pd.DataFrame(rows) for rows in brain], np.asarray(motion_rows)


def select_features(frame, labels, time, train):
    halves = (train & (time < 7200), train & (time >= 7200))
    families = {
        "global": ["mean_motion_adjusted_correlation", "first_component_fraction", "effective_rank",
                   "global_adjusted_log_sd"],
        "family_coupling": [c for c in frame if c.startswith("coupling_")],
        "regional_amplitude": [c for c in frame if c.startswith("amplitude_")],
        "pair_coupling": [c for c in frame if c.startswith("edge_")],
    }
    chosen = []
    for family, columns in families.items():
        candidates = []
        for name in columns:
            train_auc = roc_auc_score(labels[train], frame.loc[train, name])
            sign = 1 if train_auc >= .5 else -1
            aucs = [roc_auc_score(labels[h], sign * frame.loc[h, name]) for h in halves]
            candidates.append(dict(feature=name, family=family, direction=sign, worst_train_half_auc=min(aucs),
                                   train_half_auc=aucs))
        chosen.append(max(candidates, key=lambda c: c["worst_train_half_auc"]))
    return chosen


def matched_indices(meta, fold, motion):
    awake = np.flatnonzero((meta["fold"] == fold) & (meta["state"] == "Awake"))
    nrem = np.flatnonzero((meta["fold"] == fold) & (meta["state"] == "NREM"))
    times = meta["time"].to_numpy()
    dt = np.abs(times[awake, None] - times[nrem])
    distance = dt / 600
    permitted = dt <= 600
    if motion.size:
        dm = np.abs(motion[awake, None, 4] - motion[nrem, 4])
        permitted &= dm <= np.log(1.8)
        distance += dm / np.log(1.8)
    i, j = linear_sum_assignment(np.where(permitted, distance, 1e6))
    keep = permitted[i, j]
    return awake[i[keep]], nrem[j[keep]]


def evaluate(meta, brain, motion, selected):
    test = []
    labels = (meta["state"].to_numpy() == "NREM").astype(int)
    for fold in (1, 2):
        use = meta["fold"].to_numpy() == fold
        a, b = matched_indices(meta, fold, motion)
        contrasts = []
        for feature in selected:
            f, sign = feature["feature"], feature["direction"]
            values = brain[1][f].to_numpy()
            diff = values[b] - values[a]
            awake = values[use & (labels == 0)]
            nrem = values[use & (labels == 1)]
            contrasts.append(dict(feature=f, nrem_median=float(np.median(nrem)), awake_median=float(np.median(awake)),
                                  test_auc=float(roc_auc_score(labels[use], sign * values[use])),
                                  same_nodes_auc=float(roc_auc_score(labels[use], sign * brain[0].loc[use, f])),
                                  matched_nrem_minus_awake=diff.tolist(),
                                  matched_median=float(np.median(diff)) if len(diff) else None,
                                  matched_in_train_direction=int((sign * diff > 0).sum())))
        test.append(dict(fold=fold, awake=int((use & (labels == 0)).sum()), nrem=int((use & (labels == 1)).sum()),
                         matched_pairs=len(a), matched_episode_midpoints=list(zip(meta.loc[a, "time"], meta.loc[b, "time"])),
                         contrasts=contrasts))
    return test


def test_decoding(meta, brain, motion, selected):
    labels = (meta["state"].to_numpy() == "NREM").astype(int)
    fold = meta["fold"].to_numpy()
    columns = [row["feature"] for row in selected]
    duplicate = brain[0].loc[fold == 0, columns].T.duplicated()
    columns = duplicate.index[~duplicate].tolist()
    groups = {"brain": (brain[0][columns], brain[1][columns])}
    if motion.size:
        groups["face"] = (motion, motion)
        groups["brain_and_face"] = tuple(np.column_stack((frame[columns], motion)) for frame in brain)
    results = {}
    for name, (x_train, x_test) in groups.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
        model.fit(x_train[fold == 0], labels[fold == 0])
        results[name] = [float(roc_auc_score(labels[fold == i], model.decision_function(x_test[fold == i]))) for i in (1, 2)]
    return results


def transition_checks(labels, traces, names, motion, selected, window):
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    windows, groups = [], {}
    for episode in range(1, len(edges) - 1):
        previous, anchor, following = edges[episode-1:episode+2]
        transition = labels[previous], labels[anchor]
        if set(transition) != {"Awake", "NREM"}:
            continue
        fold = next((i for i, (a, b) in enumerate(SPLITS) if i and previous >= a and following <= b), None)
        before = anchor - GUARD - window - 1
        after = anchor + GUARD
        if fold is None or before < previous or after + window >= following:
            continue
        first = len(windows)
        windows.extend([dict(left=int(before), right=int(before + window)), dict(left=int(after), right=int(after + window))])
        groups.setdefault((fold, "→".join(transition)), []).append((first, first + 1, int(anchor)))
    if not windows:
        return []
    brain, nuisance = attach_features(traces, names, windows, motion)
    results = []
    for (fold, direction), pairs in groups.items():
        indices = np.array(pairs)
        left, right, anchor = indices.T
        awake, nrem = (left, right) if direction.startswith("Awake") else (right, left)
        matched = np.ones(len(pairs), dtype=bool)
        if nuisance.size:
            matched = np.abs(nuisance[awake, 4] - nuisance[nrem, 4]) <= np.log(1.8)
        contrast = []
        for item in selected:
            f, sign = item["feature"], item["direction"]
            values = brain[1][f].to_numpy()
            diff = values[nrem] - values[awake]
            contrast.append(dict(feature=f, median_nrem_minus_awake=float(np.median(diff)),
                                 in_train_direction=int((sign * diff > 0).sum()),
                                 motion_matched_in_train_direction=int((sign * diff[matched] > 0).sum()),
                                 motion_matched_median=float(np.median(diff[matched])) if matched.any() else None))
        results.append(dict(fold=fold, direction=direction, n=len(pairs), motion_matched=int(matched.sum()),
                            raw_anchors=anchor.tolist(), contrasts=contrast))
    return results



def choose_quiet_windows(windows, motion, window):
    if motion is None:
        raise ValueError("Quiet-window selection needs a motion file")
    for row in windows:
        starts = np.arange(row["episode_start"] + GUARD, row["episode_stop"] - GUARD - window, 8)
        means = np.mean(motion[starts[:, None] + np.arange(window + 1), 0], axis=1)
        start = int(starts[np.argmin(means)])
        row.update(left=start, right=start + window, time=start + window / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_run", type=Path)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--motion-key", default="motion")
    parser.add_argument("--locked-features", type=Path)
    parser.add_argument("--quiet-windows", action="store_true")
    parser.add_argument("--window", type=int, default=WINDOW)
    args = parser.parse_args()
    run = args.source_run.resolve()
    cfg = json.loads((run / "config.json").read_text())
    states = pd.read_csv(Path(cfg["data_dir"]) / "time_info.csv")["stimuli"].to_numpy()
    with np.load(run / "traces.npz") as archive:
        names = archive["names"][:-7].tolist()
        traces = archive["traces"][:, :len(names)]
    motion_values = None
    if args.motion:
        with np.load(args.motion) as archive:
            motion_values = archive[args.motion_key]
    out = ROOT / "results/scripts" / Path(__file__).stem / datetime.now().strftime("%y%m%d-%H%M%S-%f-state")
    out.mkdir(parents=True)
    write_json(out / "config.json", dict(source_run=str(run), motion=str(args.motion.resolve()) if args.motion else None,
                                         window=args.window, guard=GUARD, splits=SPLITS, motion_key=args.motion_key,
                                         locked_features=str(args.locked_features.resolve()) if args.locked_features else None,
                                         quiet_windows=args.quiet_windows))
    windows = episode_windows(states, args.window)
    if args.quiet_windows:
        choose_quiet_windows(windows, motion_values, args.window)
    meta = pd.DataFrame(windows)
    brain, motion = attach_features(traces, names, windows, motion_values)
    labels = (meta["state"].to_numpy() == "NREM").astype(int)
    train = meta["fold"].to_numpy() == 0
    chosen = (json.loads(args.locked_features.read_text()) if args.locked_features else
              select_features(brain[0], labels, meta["time"].to_numpy(), train))
    write_json(out / "locked_features.json", chosen)
    test = evaluate(meta, brain, motion, chosen)
    auroc = test_decoding(meta, brain, motion, chosen)
    transitions = transition_checks(states, traces, names, motion_values, chosen, args.window)
    outdata = dict(features=chosen, test=test, classifiers=auroc, transitions=transitions)
    write_json(out / "results.json", outdata)
    meta.to_csv(out / "episodes.csv", index=False)
    for name, frame in zip(("train_half", "heldout_half"), brain):
        frame.to_csv(out / f"{name}_metrics.csv", index=False)
    print(out, "Classifier AUROC", auroc, flush=True)
    for row in test:
        print("Test", row["fold"], row["awake"], row["nrem"], "paired", row["matched_pairs"], row["contrasts"], flush=True)


if __name__ == "__main__":
    main()
