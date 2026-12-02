"""Search low-order dynamical equations on a single disjoint-window cortical mode."""

import argparse
from datetime import datetime
from importlib import import_module
import json
from pathlib import Path
import numpy as np
import pandas as pd

wave=import_module("261201非重叠波形增量")
base=wave.base

from src.utils import write_json

AR1=tuple((a,0.) for a in (-.8,-.6,-.4,-.2,0.,.2))
AR2=tuple((float(2*r*np.cos(w)),-r*r)
          for r in (.35,.55,.75,.9) for w in (np.pi/3,np.pi/2,2*np.pi/3,3*np.pi/4))
DESIGNS=tuple((w,c) for w in (4,6,8,10,12,16) for c in (.5,.75,1.25))
MIN_ROWS=60


def operators(data,inds,rep,width,center,scale):
    state=[(data[inds-width*k,:,rep]-center)/scale for k in (0,1,2)]
    y=(data[inds+width,:,rep]-data[inds,:,rep])/scale
    return np.stack(state,axis=1),y


def current_models(candidates,labels,episode,key,z,width,cycles,state,archive):
    train=wave.origins(labels,episode,base.TRAIN,width,state,True)
    validation=[wave.origins(labels,episode,interval,width,state,True) for interval in base.DEVELOPMENT]
    if min(len(train),*map(len,validation))<MIN_ROWS:
        return
    center,scale=wave.replications(z,train,width)
    sampled=[operators(z,train,k,width,center,scale) for k in (0,1)]
    raw=np.concatenate([x for x,y in sampled])
    responses=np.concatenate([y for x,y in sampled])
    delta_mean=responses.mean(axis=0)
    current_mean=raw[:,0].mean(axis=0)
    lag_mean=raw[:,1].mean(axis=0)
    y=responses-delta_mean
    now=raw[:,0]-current_mean
    past=raw[:,1]-lag_mean
    cv=[operators(z,idx,2,width,center,scale) for idx in validation]
    n=len(train)
    noise=responses[:n]-responses[n:]
    yt=y.T@y/(2*n)
    xx=now.T@now/(2*n)
    hh=past.T@past/(2*n)
    tx=y.T@now/(2*n)
    th=y.T@past/(2*n)
    xh=now.T@past/(2*n)
    noise=noise.T@noise/(2*n)
    penalty=yt+np.eye(len(yt))*.025+noise*.4
    for a,b in AR1+AR2:
        c=1-a
        mse = yt+c*c*xx+b*b*hh+c*(tx+tx.T)-b*(th+th.T)-c*b*(xh+xh.T)
        _,q=base.eigh(yt-mse,penalty,subset_by_index=(len(yt)-3,len(yt)-1))
        q=q[:,::-1]
        q*=np.where(q[np.argmax(np.abs(q),axis=0),np.arange(3)]<0,-1,1)
        intercept=delta_mean+c*current_mean-b*lag_mean
        score=[base.scores(y0@q,(-c*x0[:,0]+b*x0[:,1]+intercept)@q) for x0,y0 in cv]
        for j in range(q.shape[1]):
            candidates.append(dict(space=key,width=width,cycles=cycles,state=state,
                                   a=a,b=b,mode_rank=j,develop=[float(v[j]) for v in score],
                                   min_dev=min(float(v[j]) for v in score),
                                   intercept=float(intercept@q[:,j]), q=q[:,j].tolist(),
                                   center=center.tolist(),scale=scale.tolist()))


def search(archive,labels,episode,out):
    candidates=[]
    for key in ("atlas","grid8"):
        for width,cycles in DESIGNS:
            signal=wave.wave_blocks(archive[key][:base.DEVELOPMENT[-1][1]],width,cycles)
            for state in ("Awake","NREM","all"):
                current_models(candidates,labels,episode,key,signal,width,cycles,state,archive)
        limit=sorted(candidates,key=lambda v:v["min_dev"],reverse=True)
        write_json(out/"development.json",[{k:v for k,v in row.items() if k not in ("q","center","scale")} for row in limit])
        print(key,{k:v for k,v in next(v for v in limit if v["space"]==key).items()
                   if k not in ("q","center","scale")},flush=True)
    write_json(out/"locked.json",limit[0])


def test(archive,labels,episode,locked,out):
    space,width,cycles,state=(locked[k] for k in ("space","width","cycles","state"))
    z=wave.wave_blocks(archive[space],width,cycles)
    center,scale,q=(np.array(locked[k]) for k in ("center","scale","q"))
    a,b,k0=(locked[k] for k in ("a","b","intercept"))
    train=wave.origins(labels,episode,base.TRAIN,width,state,True)
    samples=[operators(z,train,k,width,center,scale) for k in (0,1)]
    train_x=np.concatenate([x@q for x,y in samples])
    train_y=np.concatenate([y@q for x,y in samples])
    reports=[]
    fold_lengths=[]
    test_x=[];test_y=[]
    for fold,interval in enumerate(base.HOLDOUT,1):
        idx=wave.origins(labels,episode,interval,width,state,True)
        x,y=operators(z,idx,3,width,center,scale)
        x=x@q
        y=y@q
        prediction=k0+(a-1)*x[:,0]+b*x[:,1]
        reports.append(dict(fold=fold,n_rows=len(y),r2=float(base.pooled_r2(y,prediction)),
                            n_episodes=len(np.unique(episode[idx]))))
        test_x.append(x)
        test_y.append(y)
        fold_lengths.append(len(y))
    print("Holdouts",reports,flush=True)
    write_json(out/"holdout.json",reports)
    np.savez(out/"symbolic_pairs.npz",x_train=train_x,y_train=train_y,
             x_test=np.concatenate(test_x),y_test=np.concatenate(test_y),fold_lengths=fold_lengths)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid_run",type=Path)
    p.add_argument("--evaluate-locked",type=Path)
    args=p.parse_args()
    cfg=json.loads((args.grid_run/"config.json").read_text())
    labels=pd.read_csv(Path(cfg["data_dir"])/"time_info.csv")["stimuli"].to_numpy()
    episode=np.r_[0,np.cumsum(labels[1:]!=labels[:-1])]
    with np.load(args.grid_run/"replicates.npz") as f:
        archive={key:f[key] for key in ("atlas","grid8")}
    if args.evaluate_locked:
        test(archive,labels,episode,json.loads(args.evaluate_locked.read_text()),args.evaluate_locked.parent)
    else:
        out=base.ROOT/"results/scripts"/Path(__file__).stem/datetime.now().strftime("%y%m%d-%H%M%S-%f-ar")
        out.mkdir(parents=True)
        write_json(out/"config.json",dict(grid_run=str(args.grid_run.resolve()),designs=DESIGNS,ar1=AR1,ar2=AR2))
        print(out,flush=True)
        search(archive,labels,episode,out)


if __name__=="__main__":
    main()
