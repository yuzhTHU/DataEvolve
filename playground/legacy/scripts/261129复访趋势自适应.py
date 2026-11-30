"""Estimate trend shrinkage and increment noise from the training window alone."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from playground.legacy.revisit import fit_shells, gather_shells
from playground.legacy.revisit._agreement import agreement_local_trend, field_agreement
from playground.legacy.revisit._nugget_uncertainty import _interval
from playground.legacy.revisit._trend_gate import gated_local_trend
from playground.legacy.revisit._trend_gate_uncertainty import trend_gate_jackknife

CASES = ("nb32_h8", "nb32_h32", "spatial_raw", "spatial_ewma8", "shear_nb120")
SOURCE = Path("results/scripts/261129多方案符号回归/261129-204229-955559-comparison")
BLOCK = 256
ARMS = ("none", "full", "adaptive", "agreement")
ROOT = Path(__file__).resolve().parents[3]


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    temp.replace(path)


def event(run, *parts):
    line = " ".join([now().isoformat(timespec="seconds"), *map(str,parts)])
    with (run / "events.log").open("a") as f:
        f.write(line+"\n")
    print(line, flush=True)


def hash_file(file):
    return sha256(file.read_bytes()).hexdigest()


def training(source, name):
    with np.load(source / name / "development.npz") as archive:
        x, y = archive["x_train"], archive["y_train"]
    if x.shape != (16256,2) or y.shape != x.shape:
        raise ValueError("Expected the original training window of two-dimensional increments")
    return x, y


def array_hash(a):
    h = sha256(str((a.dtype.str, a.shape)).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def spread(y):
    return float(np.sum((y - y.mean(axis=0))**2))


def analyze(job):
    run, source, name = job
    x, y = training(source, name)
    inputs=json.loads((run/"plan.json").read_text())["training"][name]
    if inputs != [array_hash(x), array_hash(y)]:
        raise ValueError("Training arrays changed since the plan was frozen")
    v = spread(y)/len(y)
    mid = len(x)//2
    halves = ((0,mid-128),(mid+128,len(x)))
    diagnostics = []
    all_intercepts = {m: [] for m in ARMS}
    all_sse = {m: [] for m in ARMS}
    trend_energies = {m: [] for m in ("full","adaptive","agreement")}
    arrays = {}
    for f, (a,b) in enumerate(halves):
        c,d = halves[1-f]
        xp, yp, xq, yq = x[c:d], y[c:d], x[a:b], y[a:b]
        center = yp.mean(axis=0)
        gate = gated_local_trend(xp, yp, xq)
        agreement, available = field_agreement(xp, yp, xq)
        agreement *= gate["global_weight"]
        fields = {"none": np.broadcast_to(center, yq.shape), "full": gate["raw_prediction"],
                  "adaptive": gate["gated_prediction"],
                  "agreement": center + agreement[:,None]*(gate["raw_prediction"]-center)}
        row = dict(origin=[a,b], pilot=[c,d], diagnostics=gate["diagnostics"],
                   global_weight=gate["global_weight"], agreement_mean=float(agreement.mean()),
                   agreement_supported_fraction=float(np.mean(available>=3)), arms={})
        starts = None
        for m,pred in fields.items():
            residual = yq-pred
            fit = fit_shells(gather_shells(xq, residual, n_anchors=256))
            if starts is not None and not np.array_equal(fit["start_shell"], starts):
                raise ValueError("All arms must use identical anchors and recurrence shells")
            starts = fit["start_shell"]
            intercept = fit["intercept"][fit["support"]]
            sse=float(np.sum(residual**2))
            all_intercepts[m].append(intercept)
            all_sse[m].append(sse)
            if m in trend_energies:
                trend_energies[m].append(float(np.sum((pred-center)**2)))
            row["arms"][m] = dict(supported=len(intercept), coverage=len(intercept)/256,
                noise=float(intercept.mean()), r2=float(1-intercept.mean()/v),
                predictive_r2=float(1-sse/spread(yq)))
        for k in ("weight","fold_count","overlap","without_se_weight"):
            arrays[f"h{f}_{k}"]=gate[k]
        arrays[f"h{f}_agreement_weight"]=agreement
        diagnostics.append(row)
    np.savez_compressed(run / name / "weights.npz", **arrays)
    total_sst = sum(spread(y[a:b]) for a,b in halves)
    original_energy=sum(trend_energies["full"])
    arms={}
    for m in ARMS:
        intercepts=np.concatenate(all_intercepts[m])
        a=float(intercepts.mean())
        arms[m]=dict(noise=a, r2=1-a/v, supported=len(intercepts),
                     predictive_r2=1-sum(all_sse[m])/total_sst,
                     retained_energy=(sum(trend_energies[m])/original_energy if m in trend_energies and original_energy else 0.))
    weights=np.r_[arrays["h0_weight"],arrays["h1_weight"]]
    summary=dict(variance=v, arms=arms, halves=diagnostics, weight_mean=float(weights.mean()),
                 weight_zero_fraction=float((weights==0).mean()), weight_q10_med_q90=np.quantile(weights,[.1,.5,.9]).tolist(),
                 agreement_mean=float((arrays["h0_agreement_weight"].mean()+arrays["h1_agreement_weight"].mean())/2))
    write(run/name/"estimates.json",summary)
    event(run, name, "training estimates saved")
    return name, summary


def uncertainty(job):
    run,source,name = job
    x,y=training(source,name)
    u={}
    points=json.loads((run/name/"estimates.json").read_text())["arms"]
    intervals = {}
    for frames in (1024,2048):
        by_rule, summary = {}, {}
        for rule, fitter in (("adaptive", gated_local_trend), ("agreement", agreement_local_trend)):
            j=trend_gate_jackknife(x, y, group_frames=frames, gate_fit=fitter)
            if not all(np.isclose(j["estimate"][jk], points[arm]["r2"], rtol=1e-9, atol=1e-10)
                       for jk,arm in (("raw_r2","none"),("full_r2","full"),("gated_r2",rule))):
                raise ValueError("Independent jackknife driver and point estimates disagree")
            # Estimate the paired margin above 80% retention directly. Ratios would
            # be unstable if a deletion brought the full and raw estimates together.
            def retention_margin(v):
                if v["gated_minus_raw"] is None:
                    return None
                return v["gated_minus_raw"] - .8*(v["full_r2"]-v["raw_r2"])
            replicates = j["replicates"]
            j["intervals"]["margin_above_80pct"] = _interval(
                retention_margin(j["estimate"]), [retention_margin(v) for v in replicates],
                [v["fraction_deleted"] for v in replicates], j["confidence"])
            by_rule[rule] = j
            summary[rule] = j["intervals"]
        u[str(frames)] = by_rule
        intervals[str(frames)] = summary
    write(run/name/"uncertainty.json",u)
    event(run,name,"both rules and both temporal delete-group analyses complete")
    return name, intervals


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--run-dir",type=Path)
    p.add_argument("--jobs",type=int,default=5)
    args=p.parse_args()
    stamp=now().strftime("%y%m%d-%H%M%S-%f")
    run=args.run_dir or Path("results/scripts")/Path(__file__).stem/(stamp+"-gate")
    run.mkdir(parents=True,exist_ok=False)
    jobs=[(run,args.source,n) for n in CASES]
    for name in CASES:
        (run/name).mkdir()
    files=[Path(__file__),*[ROOT/"playground"/"legacy"/"revisit"/f for f in
          ("_local_linear.py","_trend_gate.py","_agreement.py","_trend_gate_uncertainty.py","_nugget.py")]]
    plan=dict(time=now().isoformat(),cases=CASES, source=str(args.source),
              training={n:list(map(array_hash, training(args.source,n))) for n in CASES},
              code={f.name:hash_file(f) for f in files},
              data_access="only x_train and y_train, no PySR or other split for any stage",
              raw_origin=[1024,17280], halves=[[0,8000],[8256,16256]], k="ceil(sqrt(pilot rows))",
              primary="4-fold out-of-time predictions with 256-frame guards; local skill vs fold-excluded mean",
              shrinkage="block-equal moments, at least 2 blocks in each of >=3 inner folds; taper distance/radius from 1 to 2; subtract one fold SE",
              secondary="global OOF skill times cross-products of 4 independently learned local fields, >=3 geometrically supported fields (nearest <= 0.5*kth distance), 256-frame separation",
              controls=["pilot mean (no subtraction of trends)","full pilot field"],
              outcome="raw signed 1-mean supported three-shell intercept/original training pooled variance",
              skill="one minus pooled held-out SSE divided by sum of within-evaluation-half SST",
              interpretation="report fraction of full upward shift retained for shear, distance to no-subtraction for EWMA, and held-out skill; no outcome-driven rule selection",
              descriptive_targets={"shear_fraction_at_least":.8,"ewma_absolute_change_at_most":.02},
              delete_group_frames=[1024,2048])
    write(run/"plan.json",plan)
    event(run,"fixed rules and input hashes",run)
    with ProcessPoolExecutor(args.jobs) as pool:
        estimates=dict(pool.map(analyze,jobs))
        write(run/"estimates_lock.json",dict(time=now().isoformat(), plan=hash_file(run/"plan.json"),
              estimates={n:hash_file(run/n/"estimates.json") for n in CASES},
              weights={n:hash_file(run/n/"weights.npz") for n in CASES}))
        ci=dict(pool.map(uncertainty,jobs))
    write(run/"comparison.json", {n:dict(estimates=estimates[n], intervals=ci[n]) for n in CASES})
    event(run,"completed all five training-only comparisons")


if __name__ == "__main__":
    main()
