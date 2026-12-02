"""Audit an already locked waveform state with earlier rolling fits and video controls."""

import argparse
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd

wave=import_module("261201非重叠波形增量")
base=wave.base

from src.utils import write_json

ROLLING=(((0,9440),(9700,11700)),((0,11844),(12100,14400)))


def fit_case(z,labels,episodes,case,interval):
    width=case["width"]
    rows=wave.origins(labels,episodes,interval,width,case["state"],True)
    center,scale=wave.replications(z,rows,width)
    train=base.stack([wave.samples(z,rows,half,width,center,scale) for half in (0,1)])
    model=base.training_maps(train,case["penalty"])
    directions=wave.train_mode(train,rows,model,case["penalty"],case["fit"],case["selector"])
    if directions is None:
        raise ValueError("Too few training subdivision blocks")
    return center,scale,model,directions[:,case["mode"]]


def score(z,labels,episodes,case,interval,fit):
    center,scale,model,q=fit
    idx=wave.origins(labels,episodes,interval,case["width"],case["state"],True)
    rows=wave.samples(z,idx,3,case["width"],center,scale)
    prediction=base.predict(rows,model,case["fit"])@q
    y=rows["delta"]@q
    return dict(r2=float(base.pooled_r2(y,prediction)),n_rows=len(idx),
                n_episodes=len(np.unique(episodes[idx])))


def video_terms(motion,width,cycles):
    m=np.log1p(motion)
    n=len(m)
    lagged=np.concatenate([m[np.maximum(np.arange(n)-lag,0)] for lag in (1,2,4,8)],axis=1)
    summary=np.column_stack((lagged,lagged**2))
    return wave.wave_blocks(summary[:,:,None],width,cycles)[:,:,0]


def remove_motion(z,labels,terms):
    train=np.flatnonzero((np.arange(len(z))>32)&(np.arange(len(z))<base.TRAIN[1])&(labels=="Awake"))
    center=terms[train].mean(axis=0)
    scale=terms[train].std(axis=0)
    x=(terms-center)/np.where(scale>0,scale,1.)
    y=z[train,:,:2].mean(axis=2)
    a=x[train]
    gram=a.T@a+np.eye(a.shape[1])*.03*len(train)
    gain=np.linalg.solve(gram,a.T@(y-y.mean(axis=0)))
    return z-(x@gain)[:,:,None]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave_run",type=Path)
    parser.add_argument("motion",type=Path)
    args=parser.parse_args()
    run=args.wave_run.resolve()
    grid=Path(json.loads((run/"config.json").read_text())["grid_run"])
    config=json.loads((grid/"config.json").read_text())
    labels=pd.read_csv(Path(config["data_dir"])/"time_info.csv")["stimuli"].to_numpy()
    episodes=np.r_[0,np.cumsum(labels[1:]!=labels[:-1])]
    case=json.loads((run/"locked.json").read_text())
    write_json(run/"robustness_protocol.json",dict(fixed_recipe=case,rolling_origin=ROLLING,
        already_examined_later_intervals=base.HOLDOUT,
        motion=str(args.motion.resolve()),test_nodes=3))
    with np.load(grid/"replicates.npz") as f:
        z=wave.wave_blocks(f[case["space"]],case["width"],case["cycles"])
    rolling=[]
    for train,test in ROLLING:
        model=fit_case(z,labels,episodes,case,train)
        outcome=score(z,labels,episodes,case,test,model)
        rolling.append(dict(train=train,holdout=test,**outcome))
    with np.load(run/"frozen_model.npz") as frozen:
        model=(frozen["center"],frozen["scale"],{case["fit"]:(frozen["intercept"],frozen["coef"])},frozen["mode"])
    with np.load(args.motion) as f:
        terms=video_terms(f["motion"],case["width"],case["cycles"])
    residual=remove_motion(z,labels,terms)
    controlled=[score(residual,labels,episodes,case,interval,model) for interval in base.HOLDOUT]
    out=dict(rolling_origin=rolling,frozen_motion_adjusted=controlled)
    write_json(run/"robustness.json",out)
    print(out,flush=True)


if __name__=="__main__":
    main()
