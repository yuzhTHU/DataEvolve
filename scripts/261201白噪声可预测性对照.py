"""Compare the four reference pipelines or a saved search winner against Gaussian white noise."""

import argparse
import json
from collections import Counter
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from src.core.data import load_brain_neuron_data
from src.evaluator.revisit_ceiling_evaluator import one_step_pairs
from src.metrics import assess_revisit_ceiling, state_increment_r2
from src.metrics.predictability.explicit import pooled_r2, simple_formula_witnesses
from src.metrics.predictability.polynomial import predict_chebyshev
from src.search.pipeline import build_processor
from src.utils.write_json import write_json


ROOT = Path(__file__).resolve().parents[1]
NODES = [16761, 31756, 39573, 52846]
TRAIN, TEST = (0, 12288), (12544, 16384)
PIPELINES = {
    "raw": [],
    "node_mean": [{"op": "node_mean"}],
    "narrowband4": [{"op": "spatial_bins", "bins": [4, 4]}, {"op": "node_mean"},
                    {"op": "causal_narrowband", "period": 26, "half_life": 8, "stages": 4}],
    "narrowband11": [{"op": "group_mean", "labels": "acs"}, {"op": "node_mean"},
                     {"op": "causal_narrowband", "period": 13, "half_life": 25, "stages": 11}],
}


def score_pipeline(process, train, test, real_formulas=None, *, block=256, formula_degree=3):
    transformed, heldout = process(train), process(test)
    if not transformed.node_info.equals(heldout.node_info):
        raise ValueError("Training and test output coordinates differ")
    x, y = one_step_pairs(transformed)
    query, target = one_step_pairs(heldout)
    audit = assess_revisit_ceiling(x, y, block=block, confidence=.95)
    metrics = {key: audit[key] for key in ("conditional_upper", "screened_upper", "conservative_upper")}
    metrics["revisit_witness_r2"] = audit["witness"].get("witness_r2")
    unavailable = {}
    try:
        metrics["state_increment_r2"] = state_increment_r2(transformed, score_only=True)
    except ValueError as exc:
        metrics["state_increment_r2"] = None
        unavailable["state_increment_r2"] = str(exc)
    witnesses = simple_formula_witnesses(x, y, query, formula_degree=formula_degree)
    for name, (_, prediction) in witnesses.items():
        metrics[f"delta_{name}"] = pooled_r2(target, prediction)
    metrics["delta_formula_floor"] = max(metrics[f"delta_{name}"] for name in witnesses)
    # For an affine model of delta, adding x gives precisely the least-squares
    # affine model of the next state. The two targets have different SSTs.
    metrics["next_state_affine"] = pooled_r2(query + target, query + witnesses["affine"][1])
    formulas = {name: formula for name, (formula, _) in witnesses.items()}
    for name, form in (formulas if real_formulas is None else real_formulas).items():
        if name == "constant":
            prediction = np.broadcast_to(form["value"], target.shape)
        elif name == "affine":
            prediction = (query - form["origin"]) @ form["coefficients"] + form["offset"]
        else:
            prediction = predict_chebyshev(form, query)
        metrics[f"frozen_real_delta_{name}"] = pooled_r2(target, prediction)
    return {"metrics": metrics, "unavailable": unavailable, "revisit_status": audit["status"],
            "witness_status": audit["witness"]["status"], "train_pairs": len(y), "test_pairs": len(target)}, formulas


def compare(real, controls):
    summary = {}
    for key, observed in real["metrics"].items():
        values = [r["metrics"][key] for r in controls if r["metrics"].get(key) is not None]
        center = float(np.median(values)) if values else None
        summary[key] = dict(real=observed, white_median=center, n_defined=len(values),
                            white_min=min(values, default=None), white_max=max(values, default=None),
                            real_minus_white_median=observed-center if None not in (observed, center) else None)
    return {"metrics": summary, "real_revisit_status": real["revisit_status"],
            "white_revisit_status_counts": dict(Counter(r["revisit_status"] for r in controls))}


def replay_config(search_run, data_dir):
    if search_run is None:
        return dict(data_dir=str((data_dir or ROOT / "data/processed").resolve()), nodes=NODES,
                    train_frames=TRAIN, test_frames=TEST, pipelines=PIPELINES, block=256, formula_degree=3,
                    sampling_rate=None, data_description=None, operation_timeout=60.)
    folder = search_run.resolve()
    config = json.loads((folder / "config.json").read_text())
    if config["evaluator"] != "RevisitCeilingEvaluator":
        raise ValueError("Expected a revisit search with a time-separated holdout")
    selected, split = config["input"], config["split"]
    steps = json.loads((folder / "best.json").read_text())
    allowed = {*import_module("scripts.261128搜索").REVISIT_OPERATIONS, "state_slices"}
    for step in steps:
        if step["op"] not in allowed or (step["op"] == "sample_nodes" and step.get("seed", 0) is None):
            raise ValueError(f"No fixed-coordinate causal replay for {step!r}")
    return dict(search_run=str(folder), data_dir=str(Path(selected["file"]).parent), nodes=selected["node_indices"],
                train_frames=split["train_frames"], test_frames=split["test_frames"], source_shape=selected["source_shape"],
                pipelines={"winner": steps}, block=config["revisit_block"], formula_degree=config.get("formula_degree", 1),
                formula_degree_source="config" if "formula_degree" in config else "no recorded degree; affine baseline used",
                sampling_rate=selected["sampling_rate_hz"], data_description=selected["data_description"],
                operation_timeout=config["operation_timeout"])


def white_recording(recording, rng, mean, sd):
    samples = rng.standard_normal(recording.shape)
    samples *= sd
    samples += mean
    return recording.with_data(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, help="Data directory for the four reference pipelines")
    source.add_argument("--search-run", type=Path, help="Replay best.json with the input, split and settings in config.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(120101, 120117)))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("seeds must be distinct non-negative integers")
    config = replay_config(args.search_run, args.data_dir)
    config.update(seeds=args.seeds, confidence=.95,
                  state_increment_r2="training output, library=3072, queries=768, lag=1, k=8, Theiler=96, spacing=40",
                  null="independent Gaussian node/time samples, scaled with real raw training node means and "
                       "population standard deviations, shared raw surrogate across all pipelines within seed",
                  scope="Fixed pipelines only. Each train/test pair processed separately with matching metadata, "
                        "filter restarted at each segment, all within-segment adjacent increments retained. "
                        "Delta formulas fit separately for each source. Frozen-real transfer always uses "
                        "real training coefficients and scaling. White range is descriptive across seeds.")
    recording = load_brain_neuron_data(config["data_dir"], sampling_rate=config["sampling_rate"],
                                       data_description=config["data_description"])
    if "source_shape" in config and list(recording.shape) != config["source_shape"]:
        raise ValueError("Current recording shape differs from the archived search")
    train_frames, test_frames = config["train_frames"], config["test_frames"]
    if not (0 <= train_frames[0] < train_frames[1] <= test_frames[0] < test_frames[1] <= recording.time_num):
        raise ValueError("Expected time-ordered training and test intervals inside the recording")
    train, test = (recording.select_frames(slice(*frames)) for frames in (train_frames, test_frames))
    if config["nodes"] != "all":
        train, test = (part.select_nodes(config["nodes"]) for part in (train, test))
    config.update(input_file=str(Path(config["data_dir"]) / "data.npy"), source_shape=list(recording.shape),
                  sampling_rate=train.sampling_rate, data_description=train.data_description,
                  train_shape=list(train.shape), test_shape=list(test.shape))
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f-white")
    out = ROOT / "results/scripts" / Path(__file__).stem / stamp
    out.mkdir(parents=True)
    write_json(out / "config.json", config)
    mean = np.mean(train.data, axis=0, dtype=float)
    sd = np.std(train.data, axis=0, dtype=float)
    processes = {name: build_processor(steps, operation_timeout=config["operation_timeout"])
                 for name, steps in config["pipelines"].items()}
    scoring = dict(block=config["block"], formula_degree=config["formula_degree"])
    real, formulas = {}, {}
    for name, process in processes.items():
        real[name], formulas[name] = score_pipeline(process, train, test, **scoring)
    write_json(out / "real.json", {"statistics": real, "frozen_formulas": formulas,
                                  "train_node_mean": mean.tolist(), "train_node_sd": sd.tolist()})
    controls = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        noise_train, noise_test = (white_recording(a, rng, mean, sd) for a in (train, test))
        draws = {name: score_pipeline(process, noise_train, noise_test, formulas[name], **scoring)[0]
                 for name, process in processes.items()}
        controls.append({"seed": seed, "pipelines": draws})
        print(f"Completed seed {seed} ({len(controls)}/{len(args.seeds)})", flush=True)
    write_json(out / "white.json", controls)
    summaries = {name: compare(real[name], [row["pipelines"][name] for row in controls]) for name in processes}
    write_json(out / "comparison.json", summaries)
    print(f"同流程白噪声对照（{len(controls)} 份，区间为实测最小值至最大值）")
    for name, summary in summaries.items():
        scores = summary["metrics"]["delta_formula_floor"]
        print(f"{name}  留出增量公式 R²  真实 {scores['real']:.6f}  "
              f"白噪声中位 {scores['white_median']:.6f} [{scores['white_min']:.6f}, {scores['white_max']:.6f}]  "
              f"真实减中位 {scores['real_minus_white_median']:+.6f}")
    print("真实值落在对照范围内或更低时，这个分数本身不足以把可预测性归因于原始时序。")
    print(out)


if __name__ == "__main__":
    main()
