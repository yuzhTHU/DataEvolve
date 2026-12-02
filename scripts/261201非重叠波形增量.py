"""Screen disjoint-window cortical waveform states for genuine across-window predictability."""

import argparse
from datetime import datetime
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import lfilter

base=import_module("261201空间增量筛选")

from src.utils import write_json

WINDOWS=(4,6,8,12,16,24)
CYCLES=(0.5,0.75,1.25,1.5,2.25)
LAGS=(0,1,2)
MIN_ROWS=45


def coefficients(width, cycles):
    phase=2*np.pi*cycles*np.arange(width)/width
    q=np.column_stack((np.cos(phase),np.sin(phase)))
    return np.linalg.qr(q-q.mean(axis=0))[0]


def wave_blocks(x,width,cycles):
    q=coefficients(width,cycles)
    values=[lfilter(q[::-1,j],[1.],x,axis=0) for j in range(q.shape[1])]
    return np.concatenate(values,axis=1)


def origins(labels,episodes,interval,width,state,all_phases=False):
    a,b=interval
    margin=(max(LAGS)+1)*width-1
    first=a+margin if all_phases else ((a+margin+width-1)//width)*width
    idx=np.arange(first,b-width,1 if all_phases else width)
    if state!="all":
        idx=idx[(labels[idx]==state)&(episodes[idx-margin]==episodes[idx+width])]
    return idx


def samples(z,idx,half,width,center,scale):
    v=z[:,:,half]
    now=(v[idx]-center)/scale
    future=(v[idx+width]-center)/scale
    past=(v[idx[:,None]-width*np.asarray(LAGS)]-center)/scale
    return dict(x=past.reshape(len(now),len(LAGS)*now.shape[1]),current=now,future=future,delta=future-now)


def replications(data, idx, width):
    current=np.concatenate([data[idx,:,half] for half in (0,1)])
    future=np.concatenate([data[idx+width,:,half] for half in (0,1)])
    return current.mean(axis=0),(future-current).std(axis=0)


def train_mode(train,idx,fit_results,penalty,fit,selector):
    if selector=="refit":
        return base.mode_directions(train,base.predict(train,fit_results,fit))
    times=np.tile(idx,2)
    observed,predicted=[],[]
    for a,b in ((0,4800),(4800,9600),(9600,14400)):
        select=(times>=a)&(times<b)
        other=(times<a-128)|(times>=b+128)
        if min(select.sum(),other.sum())<MIN_ROWS:
            continue
        records={k:v[select] for k,v in train.items()}
        alternative=base.training_maps({k:v[other] for k,v in train.items()},penalty)
        observed.append(records["delta"])
        predicted.append(base.predict(records,alternative,fit))
    if len(observed)<2:
        return None
    return base.mode_directions({"delta":np.concatenate(observed)},np.concatenate(predicted))


def scan(raw,labels,episodes,out,all_phases):
    ranking=[]
    for space in ("atlas","grid8","spread_atlas"):
        if space not in raw:
            continue
        signal=raw[space]
        for width in ((6,8,10,12) if all_phases else WINDOWS):
            for cycles in ((.5,.75,1.25) if all_phases else CYCLES):
                if cycles>width/2-0.25:
                    continue
                data=wave_blocks(signal[:base.DEVELOPMENT[-1][1]],width,cycles)
                for state in (("Awake",) if all_phases else base.STATES):
                    train_idx=origins(labels,episodes,base.TRAIN,width,state,all_phases)
                    dev_idx=[origins(labels,episodes,interval,width,state,all_phases) for interval in base.DEVELOPMENT]
                    if min(len(train_idx),*(len(idx) for idx in dev_idx))<MIN_ROWS:
                        continue
                    center,scale=replications(data,train_idx,width)
                    train=base.stack([samples(data,train_idx,j,width,center,scale) for j in (0,1)])
                    dev=[samples(data,index,2,width,center,scale) for index in dev_idx]
                    for penalty in (.01,.08):
                        model=base.training_maps(train,penalty)
                        for fit in ("delta","future"):
                            predicted=[base.predict(v,model,fit) for v in dev]
                            for selector in ("refit","crossfit"):
                                directions=train_mode(train,train_idx,model,penalty,fit,selector)
                                if directions is None:
                                    continue
                                score=[base.scores(v["delta"]@directions,p@directions) for v,p in zip(dev,predicted)]
                                for mode in range(directions.shape[1]):
                                    values=[float(s[mode]) for s in score]
                                    ranking.append(dict(space=space,width=width,cycles=cycles,state=state,penalty=penalty,
                                                        fit=fit,selector=selector,mode=mode,floor=min(values),dev_r2=values,
                                                        dev_rows=[len(v) for v in dev_idx],all_phases=all_phases))
        ranking.sort(key=lambda row:row["floor"],reverse=True)
        write_json(out/"development.json",ranking)
        print(space,"best",next(v for v in ranking if v["space"]==space),flush=True)
    return ranking


def white_replay(raw,labels,episodes,locked,out,reference):
    """Refit the fixed search recipe on temporally independent, covariance-matched input."""
    rng=np.random.default_rng(961202)
    space,width,cycles,state=(locked[key] for key in ("space","width","cycles","state"))
    empirical=raw[space][:base.TRAIN[1],:,:2]
    columns=empirical.shape[1]
    paired=np.concatenate((empirical[:,:,0],empirical[:,:,1]),axis=1).astype(np.float64)
    mean=paired.mean(axis=0)
    values,directions=np.linalg.eigh(np.cov(paired,rowvar=False))
    root=directions*np.sqrt(np.maximum(values,0))
    idx=origins(labels,episodes,base.TRAIN,width,state,locked.get("all_phases",False))
    tests=[origins(labels,episodes,interval,width,state,locked.get("all_phases",False)) for interval in base.HOLDOUT]
    fit=locked["fit"]
    results=[]
    for seed in range(12):
        v=mean+rng.standard_normal((len(labels),2*columns))@root.T
        dataset=wave_blocks(np.stack((v[:,:columns],v[:,columns:]),axis=2),width,cycles)
        center,scale=replications(dataset,idx,width)
        train=base.stack([samples(dataset,idx,j,width,center,scale) for j in (0,1)])
        linear=base.training_maps(train,locked["penalty"])
        candidate=train_mode(train,idx,linear,locked["penalty"],fit,locked["selector"])[:,locked["mode"]]
        folds=[]
        features=[]
        for t in tests:
            if len(t)<MIN_ROWS:
                continue
            r=samples(dataset,t,1,width,center,scale)
            pred=base.predict(r,linear,fit)@candidate
            y=r["delta"]@candidate
            recurrence=-r["current"]@candidate
            fixed=samples(dataset,t,1,width,reference["center"],reference["scale"])
            ref_q=reference["mode"]
            fixed_fit=base.predict(fixed,reference["linear"],fit)@ref_q
            folds.append(dict(refit_linear_r2=float(base.pooled_r2(y,pred)),
                              optimal_independent_frame_update_r2=float(base.pooled_r2(y,recurrence)),
                              frozen_real_linear_r2=float(base.pooled_r2(fixed["delta"]@ref_q,fixed_fit))))
            features.append((np.column_stack((pred,r["current"]@candidate)),y))
        results.append(dict(seed=seed,folds=folds))
        if seed==0 and len(features)==len(tests):
            training=base.predict(train,linear,fit)@candidate
            np.savez(out/"white_symbolic_pairs.npz",x_train=np.column_stack((training,train["current"]@candidate)),
                     y_train=train["delta"]@candidate,x_test=np.concatenate([x for x,y in features]),
                     y_test=np.concatenate([y for x,y in features]))
    write_json(out/"white_replay.json",dict(description="Covariance matched across two spatial node replicas, independent in raw time",
                                           simulations=results))
    print("White ranges",[{k:[min(v["folds"][j][k] for v in results),max(v["folds"][j][k] for v in results)]
                           for k in results[0]["folds"][j]} for j in range(len(results[0]["folds"]))],flush=True)


def evaluate(raw,labels,episodes,locked,out):
    space,width,cycles,state=(locked[k] for k in ("space","width","cycles","state"))
    data=wave_blocks(raw[space],width,cycles)
    train_idx=origins(labels,episodes,base.TRAIN,width,state,locked.get("all_phases",False))
    center,scale=replications(data,train_idx,width)
    train=base.stack([samples(data,train_idx,j,width,center,scale) for j in (0,1)])
    model=base.training_maps(train,locked["penalty"])
    fit=locked["fit"]
    q=train_mode(train,train_idx,model,locked["penalty"],fit,locked["selector"])[:,locked["mode"]]
    train_score=base.predict(train,model,fit)@q
    train_x=np.column_stack((train_score,train["current"]@q))
    rng=np.random.default_rng(261202)
    fold_results=[]
    pair_responses=[]
    lengths=[]
    for fold,interval in enumerate(base.HOLDOUT,1):
        idx=origins(labels,episodes,interval,width,state,locked.get("all_phases",False))
        if len(idx)<MIN_ROWS:
            fold_results.append(dict(fold=fold,n_rows=len(idx),status="too_small"))
            continue
        r=samples(data,idx,3,width,center,scale)
        actual=r["delta"]@q
        forecast=base.predict(r,model,fit)@q
        pair_responses.append((np.column_stack((forecast,r["current"]@q)),actual))
        lengths.extend(np.diff(np.r_[0,np.flatnonzero(np.diff(idx)>width)+1,len(idx)]))
        null=[]
        a,b=interval
        for _ in range(12):
            replay=raw[space][:,:,3:4].copy()
            boundaries=np.r_[a,a+np.flatnonzero(episodes[a+1:b]!=episodes[a:b-1])+1,b]
            for low,high in zip(boundaries[:-1],boundaries[1:]):
                rng.shuffle(replay[low:high])
            z=wave_blocks(replay,width,cycles)
            ds=samples(z,idx,0,width,center,scale)
            null.append(float(base.pooled_r2(ds["delta"]@q,base.predict(ds,model,fit)@q)))
        fold_results.append(dict(fold=fold,n_rows=len(idx),n_episodes=len(np.unique(episodes[idx])),linear_r2=float(base.pooled_r2(actual,forecast)),shuffle_r2=null))
    write_json(out/"holdout.json",dict(selection=locked,folds=fold_results))
    if len(pair_responses)==len(base.HOLDOUT):
        np.savez(out/"symbolic_pairs.npz",x_train=train_x,y_train=train["delta"]@q,
                 x_test=np.concatenate([u for u,y in pair_responses]),y_test=np.concatenate([y for u,y in pair_responses]),
                 test_run_lengths=lengths,fold_lengths=[len(y) for x,y in pair_responses])
    a,b=model[fit]
    names=raw["names_"+space.removeprefix("spread_")]
    np.savez(out/"frozen_model.npz",basis=coefficients(width,cycles),mode=q,center=center,
             scale=scale,intercept=a,coef=b,lags=LAGS,names=names)
    print("Holdout",fold_results,flush=True)
    white_replay(raw,labels,episodes,locked,out,dict(center=center,scale=scale,mode=q,linear=model))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid_run",type=Path)
    parser.add_argument("--evaluate-locked",type=Path)
    parser.add_argument("--all-phases",action="store_true",help="Train and validate all window alignments")
    args=parser.parse_args()
    cfg=json.loads((args.grid_run/"config.json").read_text())
    labels=pd.read_csv(Path(cfg["data_dir"])/"time_info.csv")["stimuli"].to_numpy()
    episodes=np.r_[0,np.cumsum(labels[1:]!=labels[:-1])]
    with np.load(args.grid_run/"replicates.npz") as npz:
        raw={k:npz[k] for k in ("atlas","grid8","spread_atlas","names_atlas","names_grid8") if k in npz}
    if args.evaluate_locked:
        evaluate(raw,labels,episodes,json.loads(args.evaluate_locked.read_text()),args.evaluate_locked.parent)
    else:
        out=base.ROOT/"results/scripts"/Path(__file__).stem/datetime.now().strftime("%y%m%d-%H%M%S-%f-block")
        out.mkdir(parents=True)
        write_json(out/"config.json",dict(grid_run=str(args.grid_run.resolve()),windows=WINDOWS,cycles=CYCLES,train=base.TRAIN,
                                         development=base.DEVELOPMENT,holdout=base.HOLDOUT,lags=LAGS,all_phases=args.all_phases))
        print(out,flush=True)
        values=scan(raw,labels,episodes,out,args.all_phases)
        write_json(out/"locked.json",values[0])


if __name__=="__main__":
    main()
