"""Prospective EEG transition prediction from regional activity and aligned face motion."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import write_json

FOLDS = ((0, 14400), (14528, 21600), (21728, 28801))
WINDOW = 32
HORIZON = 32
STEP = 4
REGION_FAMILIES = ("VIS", "SS", "MO", "RSP", "AUD")


def pairs(labels):
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    rows = []
    for episode, (a, b) in enumerate(zip(edges[:-2], edges[1:-1])):
        state, next_state = labels[a], labels[b]
        if state not in ("Awake", "NREM"):
            continue
        fold = next((i for i, (lo, hi) in enumerate(FOLDS) if a >= lo and b < hi), None)
        if fold is None:
            continue
        for t in range(a + WINDOW, b, STEP):
            expected = "NREM" if state == "Awake" else "Awake"
            rows.append(dict(origin=t, episode=episode, state=state, fold=fold, age=t-a,
                             remaining=b-t, target=int(next_state==expected and b-t<=HORIZON)))
    return pd.DataFrame(rows)


def center(values):
    return values - values.mean(axis=0)


def local_features(x, names, groups):
    x = center(x)
    sd = np.maximum(x.std(axis=0), 1e-8)
    normalized = x / sd
    correlation = normalized.T @ normalized / len(x)
    global_trace = x.mean(axis=1)
    eigen = np.maximum(np.linalg.eigvalsh(correlation), 0)
    edge = [names.index("RSPagl1"), names.index("RSPd1")]
    external = normalized[:, [i for i in range(len(names)) if i not in edge]].mean(axis=1)
    residual = normalized[:, edge] - external[:,None] * ((external @ normalized[:,edge]) / max(external@external,1e-10))
    n1 = names.index("SSp-n1")
    pair_correlation = np.clip(np.corrcoef(residual.T)[0,1],-.9999,.9999)
    values = dict(rsp_partial_correlation=float(np.arctanh(pair_correlation)),
                  effective_rank=float(eigen.sum()**2/np.square(eigen).sum()),
                  global_increment_amplitude=float(np.log(global_trace.std() + 1e-8)),
                  nose_relative_amplitude=float(np.log(sd[n1])-np.log(sd).mean()),
                  raw_regional_amplitude=float(np.log(sd).mean()))
    values.update({f"{name}_relative_amplitude":float(np.log(sd[indices]).mean()-np.log(sd).mean())
                   for name, indices in groups.items()})
    return values


def features(raw, names, motion, rows, span):
    train_stop = span[1]
    leading_motion = np.vstack([motion[:1], motion[:-1]])
    video_log = np.log1p(leading_motion)
    delta = np.diff(raw,axis=0)
    groups = {family:np.flatnonzero([name.startswith(family) for name in names]) for family in REGION_FAMILIES}
    sd = delta[:train_stop-1, :, 0].std(axis=0)
    delta = delta / sd[None,:,None]
    motion_at_end = video_log[1:]
    covariates = np.column_stack((motion_at_end, motion_at_end**2))
    mean, scale = covariates[:train_stop-1].mean(axis=0), covariates[:train_stop-1].std(axis=0)
    z = (covariates-mean) / np.where(scale>0,scale,1)
    train_x = z[:train_stop-1]
    train_y = center(delta[:train_stop-1,:,0])
    fit = np.linalg.solve(train_x.T@train_x+np.eye(z.shape[1])*len(train_x)*.01,train_x.T@train_y)
    residual = delta - (z@fit)[:,:,None]

    baseline = []
    brain = [[], []]
    for row in rows.itertuples():
        t = row.origin
        m = video_log[t-WINDOW+1:t+1]
        age = np.log1p(row.age)
        baseline.append(np.r_[age, age**2, m.mean(axis=0), np.quantile(m,.9,axis=0), m[-8:].mean(axis=0)-m[:8].mean(axis=0)])
        for half in (0,1):
            region = residual[t-WINDOW:t,:,half]
            full = local_features(region,names,groups)
            previous = local_features(region[:WINDOW//2],names,groups)
            current = local_features(region[WINDOW//2:],names,groups)
            full.update({f"recent_change_{key}":current[key]-previous[key] for key in previous})
            brain[half].append(full)
    return np.asarray(baseline), [pd.DataFrame(row) for row in brain]


def weights(meta):
    counts = meta.episode.value_counts()
    value = 1/meta.episode.map(counts).to_numpy()
    return value/value.mean()


def fit(x, y, w):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.12,max_iter=1000))
    model.fit(x,y,logisticregression__sample_weight=w)
    return model


def score_terms(y,p):
    p = np.clip(p,1e-7,1-1e-7)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))


def mean_by_episode(value,meta):
    return pd.Series(np.asarray(value),index=meta.episode.to_numpy()).groupby(level=0).mean().to_numpy()


def probabilities(model,features):
    return model.predict_proba(features)[:,1]


def evaluate(y,p,meta):
    return dict(auroc=float(roc_auc_score(y,p,sample_weight=weights(meta))),
                equal_episode_logloss=float(mean_by_episode(score_terms(y,p),meta).mean()),
                equal_episode_brier=float(mean_by_episode((p-y)**2,meta).mean()))


def bootstrap_difference(base,full,meta,y,rng):
    differences = mean_by_episode(score_terms(y,base)-score_terms(y,full),meta)
    samples = differences[rng.integers(len(differences),size=(2000,len(differences)))].mean(axis=1)
    return [float(v) for v in np.quantile(samples,[.025,.975])]


def lock_brain_feature(meta,y,baseline,brain):
    first = meta.origin.to_numpy()<7200
    examples = []
    for group in (first,~first):
        x_train,x_val=baseline[group],baseline[~group]
        model = fit(x_train,y[group],weights(meta[group]))
        base_loss = evaluate(y[~group],probabilities(model,x_val),meta[~group])["equal_episode_logloss"]
        examples.append((group,base_loss))
    candidates = []
    for column in brain:
        x = np.column_stack((baseline,brain[column]))
        gains = []
        for group, base_loss in examples:
            model=fit(x[group],y[group],weights(meta[group]))
            loss=evaluate(y[~group],probabilities(model,x[~group]),meta[~group])["equal_episode_logloss"]
            gains.append(base_loss-loss)
        candidates.append({"feature":column,"development_gains":gains,"worst_gain":min(gains)})
    return sorted(candidates,key=lambda row:row["worst_gain"],reverse=True)


def report_state(meta,baseline,brain,state,out,rng):
    chosen = meta.state.to_numpy()==state
    train = chosen & (meta.fold.to_numpy()==0)
    target = meta.target.to_numpy()
    ranking = lock_brain_feature(meta[train],target[train],baseline[train],brain[0].loc[train])
    selected = ranking[0]["feature"]
    write_json(out/f"{state}_training_ranking.json",ranking)
    baseline_model = fit(baseline[train],target[train],weights(meta[train]))
    signal_train = np.column_stack((baseline[train],brain[0].loc[train,selected]))
    full = fit(signal_train,target[train],weights(meta[train]))
    standard,logistic = full.steps[0][1],full.steps[1][1]
    coeff=logistic.coef_[0]/standard.scale_
    intercept=float(logistic.intercept_[0]-standard.mean_@coeff)
    result=dict(state=state,selected_brain_feature=selected,development_gains=ranking[0]["development_gains"],
                log_odds_intercept=intercept,log_odds_coefficients=coeff.tolist(),test=[])
    for fold in (1,2):
        test=chosen&(meta.fold.to_numpy()==fold)
        y,rows=target[test],meta[test]
        signal=brain[1].loc[test,selected].to_numpy()
        p=probabilities(baseline_model,baseline[test])
        q=probabilities(full,np.column_stack((baseline[test],signal)))
        lead=rows.remaining.to_numpy()>=8
        report=dict(fold=fold, episodes=rows.episode.nunique(),positive_episodes=rows.loc[y==1,"episode"].nunique(),
                    n_rows=len(rows), motion_age=evaluate(y,p,rows), with_brain=evaluate(y,q,rows),
                    gain_logloss_episode_bootstrap=bootstrap_difference(p,q,rows,y,rng),
                    lead_at_least_1_93_seconds={"motion_age":evaluate(y[lead],p[lead],rows[lead]),
                                               "with_brain":evaluate(y[lead],q[lead],rows[lead])})
        shifted=[]
        actual=report["with_brain"]["equal_episode_logloss"]
        for _ in range(64):
            shuffled = signal.copy()
            for episode in rows.episode.unique():
                location=np.flatnonzero(rows.episode.to_numpy()==episode)
                if len(location)>1:
                    shuffled[location]=np.roll(signal[location],rng.integers(1,len(location)))
            prob=probabilities(full,np.column_stack((baseline[test],shuffled)))
            shifted.append(evaluate(y,prob,rows)["equal_episode_logloss"])
        report["within_episode_shift_logloss_quantiles"]=np.quantile(shifted,[.05,.5,.95]).tolist()
        report["shifts_better_than_true"]=int(np.sum(np.asarray(shifted)<=actual))
        result["test"].append(report)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_run",type=Path)
    parser.add_argument("motion",type=Path)
    args=parser.parse_args()
    source=json.loads((args.trace_run/"config.json").read_text())
    labels=pd.read_csv(Path(source["data_dir"])/"time_info.csv")["stimuli"].to_numpy()
    with np.load(args.trace_run/"traces.npz") as f:
        names=f["names"][:-7].tolist()
        traces=f["traces"][:,:len(names)]
    with np.load(args.motion) as f:
        motion=f["motion"]
    out=ROOT/"results/scripts"/Path(__file__).stem/datetime.now().strftime("%y%m%d-%H%M%S-%f-transition")
    out.mkdir(parents=True)
    write_json(out/"config.json",dict(folds=FOLDS,horizon=HORIZON,window=WINDOW,stride=STEP,sampling_rate=source["sampling_rate_hz"],
                                       trace_run=str(args.trace_run.resolve()),motion=str(args.motion.resolve())))
    meta=pairs(labels)
    print(out, "origins",len(meta),flush=True)
    baseline,brain=features(traces,names,motion,meta,FOLDS[0])
    rng=np.random.default_rng(261201)
    results=[report_state(meta,baseline,brain,state,out,rng) for state in ("Awake","NREM")]
    write_json(out/"results.json",results)
    meta.to_csv(out/"origins.csv",index=False)
    np.savez(out/"features.npz",baseline=baseline,brain_A=brain[0].to_numpy(),brain_B=brain[1].to_numpy(),
             columns=brain[0].columns.to_numpy(dtype=str))
    for row in results:
        print(row["state"],row["selected_brain_feature"],row["development_gains"],row["test"],flush=True)


if __name__=="__main__":
    main()
