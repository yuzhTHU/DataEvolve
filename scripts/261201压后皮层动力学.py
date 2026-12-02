"""Fit state-conditioned short-time equations for two retrosplenial areas with the original launcher."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import write_json

AREAS = ("RSPagl1", "RSPd1")
STATES = ("Awake", "NREM")
TRAIN_STOP = 14400
SEARCH_FRAMES = 19200
TEST_FOLDS = ((19328, 24000), (24128, 28801))
PYTHON = ROOT.parents[1] / "45-MechanismDiscoveryBench/MechanismDiscoveryBench/venv/bin/python"


def prepare(traces, names, motion, labels):
    i = [names.index(area) for area in AREAS]
    if any(i0 >= len(names) - 7 for i0 in i):
        raise ValueError("Expected two atlas area columns")
    external = [j for j in range(len(names) - 7) if j not in i]
    train_origins = np.flatnonzero(np.isin(labels[:TRAIN_STOP-1], STATES) &
                                   (labels[:TRAIN_STOP-1] == labels[1:TRAIN_STOP]))
    train = traces[:TRAIN_STOP, :, 0]
    delta = train[train_origins + 1] - train[train_origins]
    center = train.mean(axis=0)
    scale = delta.std(axis=0)
    normalized = (traces - center[None, :, None]) / scale[None, :, None]
    outside = normalized[:, external].mean(axis=1)
    raw_motion = np.log1p(motion)
    motion_center = raw_motion[:TRAIN_STOP].mean(axis=0)
    motion_scale = raw_motion[:TRAIN_STOP].std(axis=0)
    video = (raw_motion - motion_center) / motion_scale
    nuisance = np.stack([np.column_stack((outside[:, half], video)) for half in (0, 1)], axis=2)
    xn = nuisance[train_origins+1, :, 0] - nuisance[train_origins, :, 0]
    yn = normalized[train_origins+1, :, 0][:, i] - normalized[train_origins, :, 0][:, i]
    gram = xn.T @ xn + np.eye(xn.shape[1]) * 0.001 * len(xn)
    coefficients = np.linalg.solve(gram, xn.T @ yn)
    residual = normalized[:, i, :] - np.einsum("tkh,ki->tih", nuisance, coefficients)
    coordinates = np.stack(((residual[:, 0] + residual[:, 1]) / 2, (residual[:, 0] - residual[:, 1]) / 2), axis=1)
    return coordinates, dict(areas=AREAS, outside_areas=[names[j] for j in external],
                              trace_center=center.tolist(), increment_scale=scale.tolist(),
                              motion_center=motion_center.tolist(), motion_scale=motion_scale.tolist(),
                              nuisance_coefficients=coefficients.tolist(), coordinates=["common","contrast"])


def save_dataset(location, values, labels, stride):
    location.mkdir(parents=True)
    np.save(location / "data.npy", values[::stride], allow_pickle=False)
    pd.DataFrame(dict(variable=["common", "contrast"])).to_csv(location / "node_info.csv")
    pd.DataFrame(dict(stimuli=labels[::stride])).to_csv(location / "time_info.csv")


def launch(out, directory, rate, state, stride):
    target = out / f"{state}_stride{stride}"
    target.mkdir()
    options = dict(binary_operators=["+","-","*"], unary_operators=[], maxsize=17, niterations=160, populations=12)
    command = ["bash", str(ROOT / "scripts/261128搜索.sh"), "--data-dir", str(directory),
               "--frames", str(SEARCH_FRAMES//stride), "--nodes", "all", "--rounds", "0",
               "--operations", "state_slices", "--start", json.dumps([dict(op="state_slices", state=state)]),
               "--sampling-rate", str(rate/stride), "--revisit-block", str(64//stride),
               "--pysr-seconds", "25", "--pysr-options", json.dumps(options), "--output-root", str(target)]
    if PYTHON.is_file():
        command.extend(["--pysr-python", str(PYTHON)])
    write_json(target / "launch.json", command)
    with (target / "launch.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    print(state, "stride", stride, "exit", result.returncode, flush=True)
    return result.returncode


def evaluate_formula(expression, x):
    from ast import Add, BinOp, Constant, Div, Mult, Name, Pow, Sub, UAdd, USub, UnaryOp, parse
    import operator

    binary = {Add:operator.add, Sub:operator.sub, Mult:operator.mul, Div:operator.truediv, Pow:operator.pow}
    unary = {UAdd:operator.pos, USub:operator.neg}
    variables = {f"x{i}":values for i, values in enumerate(x.T)}

    def evaluate(node):
        if isinstance(node, Constant):
            return float(node.value)
        if isinstance(node, Name):
            return variables[node.id]
        if isinstance(node, BinOp):
            return binary[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, UnaryOp):
            return unary[type(node.op)](evaluate(node.operand))
        raise ValueError(f"Unsupported symbolic expression: {node!r}")

    return np.broadcast_to(evaluate(parse(expression, mode="eval").body), (len(x),))


def pairs(x, labels, episodes, span, stride, lags):
    start, stop = span
    first = ((start + stride - 1) // stride + max(lags)) * stride
    origin = np.arange(first, stop-stride, stride)
    good = np.isin(labels[origin], STATES) & (episodes[origin-stride*max(lags)] == episodes[origin+stride])
    origin = origin[good]
    features = x[origin[:,None] - stride * np.asarray(lags)].reshape(len(origin), 2*len(lags))
    return pd.DataFrame({"origin":origin,"state":labels[origin],"episode":episodes[origin]}), features, x[origin], x[origin+stride]


def fit_affine(x, y, ridge=0.001):
    center, scale = x.mean(axis=0), x.std(axis=0)
    normalized = (x - center) / scale
    gram = normalized.T @ normalized + np.eye(x.shape[1]) * len(x) * ridge
    coef = np.linalg.solve(gram, normalized.T @ (y - y.mean(axis=0))) / scale[:,None]
    return y.mean(axis=0) - center @ coef, coef


def assess_fit(y, pred, level):
    residual = y - pred
    sse = np.square(residual).sum(axis=0)
    sst_change = np.square(y - y.mean(axis=0)).sum(axis=0)
    raw = level + y
    sst_level = np.square(raw - raw.mean(axis=0)).sum(axis=0)
    return dict(change_r2=float(1-sse.sum()/sst_change.sum()),
                coordinate_change_r2=(1-sse/sst_change).tolist(),
                coordinate_level_r2=(1-sse/sst_level).tolist(),
                persistence_error_reduction=(1-sse/np.square(y).sum(axis=0)).tolist())


def noise_summary(residual):
    moment = residual.T @ residual / len(residual)
    return dict(covariance=moment.tolist(), contrast_common_variance_ratio=float(moment[1,1]/moment[0,0]),
                rms=np.sqrt(np.diag(moment)).tolist())


def log_score(residual, moment):
    inverse = np.linalg.inv(moment)
    return -.5 * (np.linalg.slogdet(moment)[1] + np.einsum("ni,ij,nj->n",residual,inverse,residual))


def block_mean_interval(values, episode, rng):
    ids = np.unique(episode)
    summary = np.array([values[episode == group].mean() for group in ids])
    replicas = summary[rng.integers(len(summary), size=(4000, len(summary)))].mean(axis=1)
    return dict(episode_equal_mean=float(summary.mean()), n_episodes=len(summary),
                episode_bootstrap_interval=np.quantile(replicas,[.025,.975]).tolist())


def evaluate_audit(out):
    cfg = json.loads((out/"config.json").read_text())
    motion_results = ROOT / "results/scripts/261201睡眠状态协同/261201-200003-703021-state/results.json"
    matched = json.loads(motion_results.read_text())["test"] if motion_results.is_file() else []
    with np.load(out/"coordinates.npz") as archive:
        values, labels = archive["x"], archive["states"]
    episodes = np.r_[0,np.cumsum(labels[1:] != labels[:-1])]
    results = []
    rng = np.random.default_rng(261201)
    for stride in (1,4):
        saved = {}
        for state in STATES:
            paths = sorted((out/f"{state}_stride{stride}").glob("*/best_metrics.json"))
            if not paths:
                raise ValueError(f"Missing original launcher result for {state}, stride {stride}")
            report = json.loads(paths[-1].read_text())
            if report["pysr"]["status"] != "ok":
                raise ValueError(f"Symbolic regression has not completed: {paths[-1]}")
            saved[state] = report["pysr"]
        expression = {s:[row["expression"] for row in saved[s]["equations"]] for s in STATES}
        result = dict(stride=stride, seconds_per_step=stride/cfg["sampling_rate_hz"], formulas=expression,
                      original_launcher_r2={s:saved[s]["test_r2"] for s in STATES},
                      original_launcher_heldout_affine={s:saved[s]["baselines"]["affine_r2"] for s in STATES})

        def symbolic(coordinates, state):
            return np.column_stack([evaluate_formula(text, coordinates) for text in expression[state]])

        lags = (0,1,2,4,8)
        meta, train_features, train_x, train_future = pairs(values[:,:,0], labels, episodes, (0,TRAIN_STOP),stride,lags)
        train_state = meta["state"].to_numpy()
        train_delta = train_future-train_x
        a, b = fit_affine(train_features, train_delta)
        ca, cb = fit_affine(train_x, train_delta)
        gated = {s:fit_affine(train_features[train_state==s],train_delta[train_state==s]) for s in STATES}
        errors = train_delta-(a+train_features@b)
        q0 = errors.T@errors/len(errors)
        precision = np.linalg.inv(q0)
        state_noise, scale_noise = {}, {}
        for s in STATES:
            e = errors[train_state==s]
            state_noise[s] = e.T@e/len(e)
            factor = np.einsum("ni,ij,nj->n",e,precision,e).mean()/2
            scale_noise[s] = factor*q0
        result["state_noise_fit"] = {s:noise_summary(errors[train_state==s]) for s in STATES}
        train_symbolic_errors = np.empty_like(train_delta)
        center_by_state = {}
        for state_name in STATES:
            subset = train_state == state_name
            train_symbolic_errors[subset] = train_delta[subset] - symbolic(train_x[subset], state_name)
            center_by_state[state_name] = train_future[subset].mean(axis=0)
        result["symbolic_state_noise_fit"] = {s:noise_summary(train_symbolic_errors[train_state==s]) for s in STATES}
        result["common_lag_model"] = dict(lags=lags, intercept=a.tolist(), coefficients=b.tolist())
        result["shared_current_model"] = dict(intercept=ca.tolist(), coefficients=cb.tolist())
        result["test_folds"] = []

        for i, span in enumerate(cfg["test_intervals"],1):
            table, features, current, future = pairs(values[:,:,1], labels, episodes, span,stride,lags)
            state = table["state"].to_numpy()
            y = future-current
            err = y - (a + features@b)
            advantage, advantage_scale = np.empty(len(y)), np.empty(len(y))
            runs = dict(fold=i, states={}, matched_effect=[])
            for s in STATES:
                prime = state == s
                alt = STATES[1-STATES.index(s)]
                pred = symbolic(current[prime], s)
                other = symbolic(current[prime], alt)
                ga, gb = gated[s]
                data = dict(rows=int(prime.sum()),
                            symbolic_in_state=assess_fit(y[prime],pred,current[prime]),
                            symbolic_other_state=assess_fit(y[prime],other,current[prime]),
                            pooled_current_affine=assess_fit(y[prime],ca+current[prime]@cb,current[prime]),
                            pooled_history_affine=assess_fit(y[prime],a+features[prime]@b,current[prime]),
                            gated_history_affine=assess_fit(y[prime],ga+features[prime]@gb,current[prime]),
                            raw_increment_noise=noise_summary(y[prime]),
                            symbolic_residual=noise_summary(y[prime]-pred),
                            pooled_history_residual=noise_summary(err[prime]))
                if stride == 1:
                    level_targets = future[prime,0]
                    zero = center_by_state[s][0]
                    real_loss = np.square(level_targets-current[prime,0]-pred[:,0]).mean()
                    reference_loss = np.square(level_targets-zero).mean()
                    ratio = []
                    rows = np.flatnonzero(prime)
                    fold_episodes = table["episode"].to_numpy()[prime]
                    for _ in range(12):
                        order = np.arange(len(rows))
                        for group in np.unique(fold_episodes):
                            group_rows = np.flatnonzero(fold_episodes==group)
                            # Separate the paired levels while retaining the target values and
                            # state, episode and within-episode source autocorrelation.
                            shift = int(rng.integers(1,len(group_rows))) if len(group_rows)>1 else 0
                            order[group_rows] = np.roll(group_rows,shift)
                        shuffled_loss = np.square(level_targets-current[prime,0][order]-pred[:,0][order]).mean()
                        ratio.append(float(1-shuffled_loss/reference_loss))
                    data["common_level_vs_state_mean"] = dict(observed=float(1-real_loss/reference_loss),
                                                                offset_within_episode=ratio)
                log_cond = log_score(err[prime],state_noise[s])
                advantage[prime] = log_cond-log_score(err[prime],q0)
                advantage_scale[prime] = log_cond-log_score(err[prime],scale_noise[s])
                runs["states"][s] = data
            ep = table["episode"].to_numpy()
            runs["state_covariance_minus_shared"] = block_mean_interval(advantage,ep,rng)
            runs["state_covariance_minus_scale_only"] = block_mean_interval(advantage_scale,ep,rng)
            if stride==1 and i<=len(matched):
                origins = table["origin"].to_numpy()
                for wake, sleep in matched[i-1]["matched_episode_midpoints"]:
                    values_by_state = []
                    for center in (wake,sleep):
                        rows = (origins>=center-24)&(origins<center+24)
                        if rows.sum()<24:
                            break
                        values_by_state.append(noise_summary(err[rows])["contrast_common_variance_ratio"])
                    if len(values_by_state)==2:
                        runs["matched_effect"].append(dict(awake=values_by_state[0],nrem=values_by_state[1]))
            result["test_folds"].append(runs)
        results.append(result)
    write_json(out/"dynamical_evaluation.json",results)
    for case in results:
        print("stride",case["stride"],"original launcher R²",case["original_launcher_r2"],flush=True)
        print("formulas", case["formulas"], flush=True)
        for fold in case["test_folds"]:
            print("test",fold["fold"],"symbols R²",{s:d["symbolic_in_state"]["change_r2"] for s,d in fold["states"].items()},
                  "residual ratio",{s:d["pooled_history_residual"]["contrast_common_variance_ratio"] for s,d in fold["states"].items()},
                  "score gain",fold["state_covariance_minus_scale_only"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_run", type=Path, nargs="?")
    parser.add_argument("motion_file", type=Path, nargs="?")
    parser.add_argument("--audit-run", type=Path)
    args = parser.parse_args()
    if args.audit_run:
        evaluate_audit(args.audit_run.resolve())
        return
    if args.trace_run is None or args.motion_file is None:
        parser.error("trace_run and motion_file are required for a new experiment")
    run = args.trace_run.resolve()
    source = json.loads((run / "config.json").read_text())
    labels = pd.read_csv(Path(source["data_dir"]) / "time_info.csv")["stimuli"].to_numpy()
    with np.load(run / "traces.npz") as archive:
        traces, names = archive["traces"], archive["names"].tolist()
    with np.load(args.motion_file) as archive:
        motion = archive["motion"]
    values, transform = prepare(traces, names, motion, labels)
    stamp = datetime.now().strftime("%y%m%d-%H%M%S-%f")
    out = ROOT / "results/scripts" / Path(__file__).stem / f"{stamp}-dynamics"
    derived = ROOT / "data" / f"{stamp}-retrosplenial-dynamics"
    out.mkdir(parents=True)
    write_json(out / "config.json", dict(trace_run=str(run), motion=str(args.motion_file.resolve()), derived_dir=str(derived),
                                        sampling_rate_hz=source["sampling_rate_hz"], train_stop=TRAIN_STOP,
                                        search_frames=SEARCH_FRAMES,test_intervals=TEST_FOLDS, transform=transform))
    np.savez(out / "coordinates.npz", x=values, states=labels.astype(str))
    for stride in (1, 4):
        save_dataset(derived / f"stride{stride}", values[:, :, 0], labels, stride)
    print(out, flush=True)
    with ThreadPoolExecutor(max_workers=4) as worker:
        jobs = [worker.submit(launch, out, derived/f"stride{stride}", source["sampling_rate_hz"], state, stride)
                for stride in (1,4) for state in STATES]
        if any(code for code in [job.result() for job in jobs]):
            raise SystemExit(1)
    evaluate_audit(out)


if __name__ == "__main__":
    main()
