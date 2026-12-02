"""Select unfiltered one-step increment models on independent node groups before opening holdout data."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics.predictability.explicit import pooled_r2
from src.utils import write_json

TRAIN = (0, 14400)
DEVELOPMENT = ((14528,16800),(16928,19200))
HOLDOUT = ((19328,24000),(24128,28801))
STATES = ("all","Awake","NREM")
DESIGNS = ((1,1),(1,2),(1,4),(1,8),(2,2),(4,4),(8,8),(16,16))
VELOCITY_AGES = (0,1,2,3,4,6)
N_COMPONENTS = 24
MIN_ROWS = 72


@dataclass(frozen=True)
class Candidate:
    space: str
    width: int
    horizon: int
    state: str
    fit: str
    penalty: float
    mode_rank: int
    selection: str = "train"
    noise_penalty: float = 0.0
    inputs: str = "linear"


def causal_levels(data, width):
    if width == 1:
        return data.astype(np.float64)
    total = np.concatenate((np.zeros((1,*data.shape[1:])), data.cumsum(axis=0,dtype=np.float64)),axis=0)
    return np.concatenate((np.zeros((width-1,*data.shape[1:])),(total[width:] - total[:-width])/width),axis=0)


def origins(interval, labels, episode, width, horizon, state):
    start,stop=interval
    history=(max(VELOCITY_AGES)+1)*horizon+width-1
    first=((start+history+horizon-1)//horizon)*horizon
    rows=np.arange(first,stop-horizon,horizon)
    if state!="all":
        keep=(labels[rows]==state)&(episode[rows-history]==episode[rows+horizon])
        rows=rows[keep]
    return rows


def velocity_inputs(levels, rows, horizon):
    times=rows[:,None]-horizon*np.asarray(VELOCITY_AGES)
    return levels[times]-levels[times-horizon]


def learn_coordinates(levels, rows, horizon):
    current=np.concatenate([levels[rows,:,i] for i in (0,1)])
    future=np.concatenate([levels[rows+horizon,:,i] for i in (0,1)])
    center=current.mean(axis=0)
    Δ=future-current
    scale=Δ.std(axis=0)
    v=Δ/scale
    sample=v-v.mean(axis=0)
    values,vec=eigh(sample.T@sample/len(sample),
                    subset_by_index=(max(0,len(scale)-N_COMPONENTS),len(scale)-1))
    return center,scale,vec[:,::-1],values[::-1]


def representation(levels, indices, half, horizon, center, scale, basis, inputs="linear"):
    z=levels[:,:,half]
    current=(z[indices]-center)/scale
    future=(z[indices+horizon]-center)/scale
    velocity=(velocity_inputs(z,indices,horizon)/scale)@basis
    x=np.column_stack((current,velocity.reshape(len(indices),len(VELOCITY_AGES)*basis.shape[1])))
    if inputs == "nonlinear":
        vs=velocity[:,:3,:10]
        wave=vs[:,0]
        i,j=np.triu_indices(wave.shape[1])
        extra=np.column_stack((wave[:,i]*wave[:,j],(wave*vs[:,1]),(wave*vs[:,2])))
        x=np.column_stack((x,extra))
    return dict(x=x, current=current, future=future, delta=future-current)


def stack(pairs):
    return {key:np.concatenate([row[key] for row in pairs]) for key in pairs[0]}


def training_maps(data, penalty):
    x=data["x"]
    center,scale=x.mean(axis=0),x.std(axis=0)
    standardized=(x-center)/scale
    y=np.column_stack((data["delta"],data["future"]))
    mean=y.mean(axis=0)
    gram=standardized.T@standardized
    p=data["delta"].shape[1]
    # Standardized features receive a common ridge penalty.
    gram.flat[::len(gram)+1]+=penalty*len(x)
    weights=solve(gram,standardized.T@(y-mean),assume_a="pos")/scale[:,None]
    intercept=mean-center@weights
    return {"delta":(intercept[:p],weights[:,:p]),"future":(intercept[p:],weights[:,p:])}


def predict(observations, linear, fit):
    intercept,weight=linear[fit]
    value=intercept+observations["x"]@weight
    return value-observations["current"] if fit=="future" else value


def mode_directions(train, estimated, noise=0.):
    delta=train["delta"]
    z=delta-delta.mean(axis=0)
    error=delta-estimated
    covariance=z.T@z/len(z)
    loss=error.T@error/len(error)
    # A small variance penalty keeps the generalized eigenvectors away from
    # extremely low-energy differences between neighboring spatial bins.
    count=min(5,len(covariance))
    _, directions=eigh(covariance-loss,covariance+noise+np.eye(len(covariance))*.025,
                      subset_by_index=(len(covariance)-count,len(covariance)-1))
    candidates=np.column_stack((directions[:,::-1],np.ones(len(covariance))/len(covariance)))
    sign=np.where(candidates[np.argmax(np.abs(candidates),axis=0),np.arange(candidates.shape[1])]<0,-1,1)
    return candidates*sign


def scores(y,p):
    sst=np.square(y-y.mean(axis=0)).sum(axis=0)
    return 1 - np.square(y-p).sum(axis=0)/sst


def scan(archive,labels,epis,out):
    records=[]
    for key in ("atlas","grid4","grid8","grid16"):
        raw=archive[key]
        windows={w:causal_levels(raw,w) for w in {width for width,_ in DESIGNS}}
        for width,horizon in DESIGNS:
            levels=windows[width]
            for state in STATES:
                train_ids=origins(TRAIN,labels,epis,width,horizon,state)
                developmental=[origins(fold,labels,epis,width,horizon,state) for fold in DEVELOPMENT]
                if min(len(train_ids),*(len(u) for u in developmental))<MIN_ROWS:
                    continue
                center,scale,basis,_=learn_coordinates(levels,train_ids,horizon)
                rep=lambda ids,half:representation(levels,ids,half,horizon,center,scale,basis)
                train=stack([rep(train_ids,half) for half in (0,1)])
                val=[rep(ids,2) for ids in developmental]
                for penalty in (.002,.03):
                    model=training_maps(train,penalty)
                    for fit in ("delta","future"):
                        direction=mode_directions(train,predict(train,model,fit))
                        measurements=[scores(r["delta"]@direction,predict(r,model,fit)@direction) for r in val]
                        for rank in range(direction.shape[1]):
                            config=Candidate(key,width,horizon,state,fit,penalty,rank)
                            dev=[float(r[rank]) for r in measurements]
                            records.append(dict(candidate=asdict(config),development_r2=dev,
                                                floor=min(dev),train_rows=len(train["x"]),
                                                development_rows=[len(ids) for ids in developmental]))
        records.sort(key=lambda row:row["floor"],reverse=True)
        write_json(out/"development.json",records)
        print(key, "best development",next(r for r in records if r["candidate"]["space"]==key),flush=True)
    return records


def out_of_fold_risk(train, train_ids, penalty):
    times=np.tile(train_ids,2)
    truth=[]
    prediction={"delta":[],"future":[]}
    for start,stop in ((0,4800),(4800,9600),(9600,14400)):
        validation=(times>=start)&(times<stop)
        fitting=(times<start-128)|(times>=stop+128)
        if min(validation.sum(),fitting.sum())<MIN_ROWS:
            continue
        fit=training_maps({key:row[fitting] for key,row in train.items()},penalty)
        check={key:row[validation] for key,row in train.items()}
        truth.append(check["delta"])
        for name in prediction:
            prediction[name].append(predict(check,fit,name))
    if len(truth)<2:
        return None
    return {"delta":np.concatenate(truth)}, {key:np.concatenate(values) for key,values in prediction.items()}


def refine_scan(archive,labels,epis,out):
    records=[]
    for key in ("atlas","grid8","grid16","spread_atlas","spread_grid8","spread_grid16"):
        if key not in archive:
            continue
        raw=archive[key]
        windows={w:causal_levels(raw,w) for w in (1,2,4,8)}
        for width,horizon in ((1,1),(2,2),(4,4),(8,8)):
            levels=windows[width]
            for state in ("NREM","all","Awake"):
                train_ids=origins(TRAIN,labels,epis,width,horizon,state)
                ids=[origins(fold,labels,epis,width,horizon,state) for fold in DEVELOPMENT]
                if min(len(train_ids),*(len(u) for u in ids))<MIN_ROWS:
                    continue
                center,scale,basis,_=learn_coordinates(levels,train_ids,horizon)
                for inputs in ("linear","nonlinear"):
                    rep=lambda rows,half:representation(levels,rows,half,horizon,center,scale,basis,inputs)
                    train=stack([rep(train_ids,half) for half in (0,1)])
                    val=[rep(indices,2) for indices in ids]
                    n=len(train_ids)
                    difference=train["delta"][:n]-train["delta"][n:]
                    noise=difference.T@difference/(2*n)
                    for penalty in (.02,.08):
                        cross=out_of_fold_risk(train,train_ids,penalty)
                        if cross is None:
                            continue
                        y,p=cross
                        model=training_maps(train,penalty)
                        for fit in ("delta","future"):
                            val_predictions=[predict(r,model,fit) for r in val]
                            for noise_penalty in (0.,2.):
                                direction=mode_directions(y,p[fit],noise_penalty*noise)
                                measurements=[scores(r["delta"]@direction,z@direction)
                                              for r,z in zip(val,val_predictions)]
                                for rank in range(direction.shape[1]):
                                    dev=[float(r[rank]) for r in measurements]
                                    case=Candidate(key,width,horizon,state,fit,penalty,rank,
                                                   "crossfit",noise_penalty,inputs)
                                    records.append(dict(candidate=asdict(case),development_r2=dev,floor=min(dev),
                                                        train_rows=len(train["x"]),development_rows=[len(u) for u in ids]))
        records.sort(key=lambda row:row["floor"],reverse=True)
        write_json(out/"development.json",records)
        print(key, "best development",next(r for r in records if r["candidate"]["space"]==key),flush=True)
    return records


def extract_model(archive,labels,epis,case):
    levels=causal_levels(archive[case.space],case.width)
    train_ids=origins(TRAIN,labels,epis,case.width,case.horizon,case.state)
    center,scale,basis,_=learn_coordinates(levels,train_ids,case.horizon)
    train=stack([representation(levels,train_ids,half,case.horizon,center,scale,basis,case.inputs) for half in (0,1)])
    map_=training_maps(train,case.penalty)
    if case.selection=="crossfit":
        y,p=out_of_fold_risk(train,train_ids,case.penalty)
        n=len(train_ids)
        d=train["delta"][:n]-train["delta"][n:]
        mode=mode_directions(y,p[case.fit],case.noise_penalty*(d.T@d)/(2*n))[:,case.mode_rank]
    else:
        mode=mode_directions(train,predict(train,map_,case.fit))[:,case.mode_rank]
    return levels,center,scale,basis,train_ids,train,map_,mode


def symbolic_variables(r, linear, fit, mode):
    current=r["current"]@mode
    amplitudes=(r["x"][:,r["current"].shape[1]:]**2).mean(axis=1)**.5
    prediction=predict(r,linear,fit)@mode
    return np.column_stack((prediction,current,amplitudes))


def check_final(archive,labels,epis,locked,out):
    case=Candidate(**locked["candidate"])
    levels,center,scale,basis,train_ids,train,linear,mode=extract_model(archive,labels,epis,case)
    report={"locked":locked,"test":[]}
    # The biological state is an instantaneous spatial projection of the mean
    # activity in one block, with no shared frames across adjoining values.
    names=archive["names_"+case.space.removeprefix("spread_")].tolist()
    report["state_weights_original_scale"]=dict(zip(names,(mode/scale).tolist()))
    report["state_offset"]=float(-(center/scale)@mode)
    rng=np.random.default_rng(261202)
    test=[]
    lengths=[]
    for fold,interval in enumerate(HOLDOUT,1):
        ids=origins(interval,labels,epis,case.width,case.horizon,case.state)
        if len(ids)<MIN_ROWS:
            report["test"].append(dict(fold=fold,n_rows=len(ids),status="too_few_samples"))
            continue
        r=representation(levels,ids,3,case.horizon,center,scale,basis,case.inputs)
        y=r["delta"]@mode
        prediction=predict(r,linear,case.fit)@mode
        r2=float(pooled_r2(y,prediction))
        x=symbolic_variables(r,linear,case.fit,mode)
        test.append((x,y))
        lengths.extend(np.diff(np.r_[0,np.flatnonzero(np.diff(ids)>case.horizon)+1,len(ids)]))
        control_reports=[]
        # Independently permute raw whole frames within each episode. Spatial
        # covariance survives. Windows and state projection are then rebuilt.
        for _ in range(12):
            indices=np.arange(len(labels))
            g=epis[interval[0]:interval[1]]
            bounds=np.r_[interval[0],interval[0]+np.flatnonzero(g[1:]!=g[:-1])+1,interval[1]]
            for a,b in zip(bounds[:-1],bounds[1:]):
                rng.shuffle(indices[a:b])
            shuffled=causal_levels(archive[case.space][indices,:,3:4],case.width)
            rs=representation(shuffled,ids,0,case.horizon,center,scale,basis,case.inputs)
            yt=rs["delta"]@mode
            control_reports.append(float(pooled_r2(yt,predict(rs,linear,case.fit)@mode)))
        report["test"].append(dict(fold=fold,n_rows=len(ids),linear_r2=r2,shuffled_r2=control_reports))
    if len(test)==len(HOLDOUT):
        train_x=symbolic_variables(train,linear,case.fit,mode)
        train_y=train["delta"]@mode
        np.savez(out/"symbolic_pairs.npz",x_train=train_x,y_train=train_y,
                 x_test=np.concatenate([x for x,y in test]),y_test=np.concatenate([y for x,y in test]),
                 test_run_lengths=np.asarray(lengths))
        bias,coef=linear[case.fit]
        np.savez(out/"frozen_model.npz",center=center,scale=scale,basis=basis,mode=mode,
                 intercept=bias,coefficients=coef,velocity_ages=VELOCITY_AGES)
    write_json(out/"holdout.json",report)
    print("HOLDOUT",report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid_run",type=Path)
    parser.add_argument("--evaluate-locked",type=Path,help="Evaluate a previously frozen configuration")
    parser.add_argument("--refine",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((args.grid_run/"config.json").read_text())
    labels=pd.read_csv(Path(cfg["data_dir"])/"time_info.csv")["stimuli"].to_numpy()
    episodes=np.r_[0,np.cumsum(labels[1:]!=labels[:-1])]
    with np.load(args.grid_run/"replicates.npz") as z:
        # Cache archive arrays once instead of decompressing or reloading them per fit.
        arrays={name:z[name] for name in z.files if not name.startswith("counts_")}
    if args.evaluate_locked:
        check_final(arrays,labels,episodes,json.loads(args.evaluate_locked.read_text()),
                    args.evaluate_locked.resolve().parent)
        return
    out=ROOT/"results/scripts"/Path(__file__).stem/datetime.now().strftime("%y%m%d-%H%M%S-%f-screen")
    out.mkdir(parents=True)
    write_json(out/"config.json",dict(grid_run=str(args.grid_run.resolve()),train=TRAIN,development=DEVELOPMENT,
                                     holdout=HOLDOUT,designs=DESIGNS,train_nodes=[0,1],validation_nodes=2,holdout_nodes=3,
                                     velocity_ages=VELOCITY_AGES,refine=args.refine))
    print(out,flush=True)
    search=refine_scan if args.refine else scan
    results=search(arrays,labels,episodes,out)
    write_json(out/"locked.json",results[0])
    print("Best",results[:5],flush=True)


if __name__=="__main__":
    main()
