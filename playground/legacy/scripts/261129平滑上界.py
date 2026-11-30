"""Reproduce the narrowband increment scores and bound smooth fits on the 768 query states."""
import argparse
from datetime import datetime
import logging
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.core import load_brain_neuron_data
from src.metrics import increment_r2, state_increment_r2
from playground.legacy.revisit.lipschitz import lipschitz_slope_interval
from src.search import build_processor
from src.utils import write_json
from src.utils.log_format import configure_logging

STEPS = [
    {"op": "sample_nodes", "count": 3000, "seed": 42},
    {"op": "smooth", "sigma": 3},
    {"op": "pca", "n_components": 500, "seed": 1},
    {"op": "zscore"},
    {"op": "causal_narrowband", "period": 32, "half_life": 16, "stages": 1},
]
NEIGHBORS = dict(neighbors=8, theiler=96, spacing=40, library_size=3072, max_points=768)
SLOPES = [0, .25, .33, .40, .50, .75, 1., 1.22]
TARGET = .55


def inner(x, y):
    return float(np.einsum("ij,ij->", x, y))


def fit_formula(states, target, train):
    real, imag = np.hsplit(states[train], 2)
    delta_real = np.hsplit(target[train], 2)[0]
    cross = inner(real, imag)
    gram = [[inner(real, real), cross], [cross, inner(imag, imag)]]
    fitted = np.linalg.solve(gram, [inner(real, delta_real), inner(imag, delta_real)])
    narrowband = STEPS[-1]
    pole = 2**(-1 / narrowband["half_life"]) * np.exp(2j * np.pi / narrowband["period"])
    return np.array([fitted, [pole.imag, pole.real - 1]])


def formula_scores(states, target, matrix, indices):
    real, imag = np.hsplit(states[indices], 2)
    y = target[indices]
    delta_real, delta_imag = np.hsplit(y, 2)
    centered = y - y.mean(axis=0)
    sst = inner(centered, centered)
    err_real = delta_real - matrix[0, 0]*real - matrix[0, 1]*imag
    err_imag = delta_imag - matrix[1, 0]*real - matrix[1, 1]*imag
    squared_imag = inner(err_imag, err_imag)
    return dict(count=len(y), r2=1-(inner(err_real, err_real)+squared_imag)/sst,
                fixed_imaginary_equation_only_r2=1-(inner(delta_real, delta_real)+squared_imag)/sst,
                max_imaginary_equation_error=float(np.max(np.abs(err_imag))))


def normalize(values):
    centered = values - values.mean(axis=0)
    radius = np.sqrt(inner(centered, centered) / len(values))
    return centered / radius, float(radius)


def pair_distances(values, i, j):
    gram = values @ values.T
    squared = gram.diagonal()[i] + gram.diagonal()[j] - 2*gram[i, j]
    return np.sqrt(np.maximum(squared, 0.))


def slope_bounds(states, target, matrix):
    x, rx = normalize(states)
    y, ry = normalize(target)
    normalized_formula_slope = float(np.linalg.norm(matrix, ord=2) * rx / ry)
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    rank_tol = singular[0] * max(x.shape) * np.finfo(singular.dtype).eps
    keep = singular > rank_tol
    rank = int(keep.sum())
    if rank != len(x)-1:
        raise ValueError("Expected affinely independent query states for the affine interpolation calculation")
    inverse_solution = (u[:, keep].T @ y) / singular[keep, None]
    affine_slope = float(np.linalg.norm(inverse_solution, ord=2))
    i, j = np.triu_indices(len(y), 1)
    dx, dy = pair_distances(x, i, j), pair_distances(y, i, j)
    if np.any(dx <= 0):
        raise ValueError("The narrowband queries must be distinct")
    exact_slope = float(np.max(dy / dx))
    normalizer = len(y) * inner(y, y)

    def upper(slope):
        # Pairwise residual scatter is at most n times the sum of squared residuals.
        excess = np.maximum(dy - slope*dx, 0.)
        return max(0., 1 - float(excess @ excess)/normalizer)

    rows = []
    for slope in SLOPES:
        fraction = min(1., slope/exact_slope)
        formula_fraction = min(1., slope/normalized_formula_slope)
        formula = formula_scores(states, target, formula_fraction*matrix, slice(None))
        rows.append(dict(slope=slope, scaled_labels_lower=1-(1-fraction)**2,
                         explicit_formula_r2=formula["r2"], all_pairs_upper=upper(slope)))
    inverse = lipschitz_slope_interval(states, target, TARGET)
    analytic_lower = brentq(lambda s: upper(s)-TARGET, 0, exact_slope)
    analytic_upper = exact_slope*(1-np.sqrt(1-TARGET))
    if inverse["lower"] > analytic_upper + 1.e-7 or inverse["upper"] < analytic_lower - 1.e-7:
        raise ArithmeticError("The slope intervals from the two independent methods do not overlap")
    return dict(query_input_rms_radius=rx, query_increment_rms_radius=ry,
                normalized_formula_slope=normalized_formula_slope, coordinate_dimension=x.shape[1],
                rank=rank, rank_tolerance=float(rank_tol), pair_count=len(dx),
                exact_interpolation_slope=exact_slope, minimum_affine_interpolation_slope=affine_slope,
                target_r2=TARGET, required_slope_lower=analytic_lower,
                sufficient_slope_scaled_labels=analytic_upper, inverse_slope_certificate=inverse, profile=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    run_id = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f-narrowband")
    output = ROOT / "results/scripts" / Path(__file__).stem / run_id
    output.mkdir(parents=True)
    configure_logging(output / "run.log", force=True)
    logging.info("Writing experiment to %s", output)
    config = dict(input=str(args.data.resolve()), steps=STEPS, lag=1, neighbors=NEIGHBORS,
                  train_fraction=.5, split_gap_frames=128, slopes=SLOPES, target_r2=TARGET,
                  preprocessing_scope="full recording, including centered Gaussian smoothing and PCA")
    write_json(output / "config.json", config)
    recording = build_processor(STEPS, operation_timeout=300)(load_brain_neuron_data(args.data))
    if len(recording.segments) != 1:
        raise ValueError("This experiment uses one continuous recording")
    states = recording.data[:-1]
    target = np.diff(recording.data, axis=0)
    end = len(target) // 2
    test_start = end + config["split_gap_frames"]
    queries = np.rint(np.linspace(0, len(target)-1, NEIGHBORS["max_points"])).astype(int)
    train = slice(0, end)
    matrix = fit_formula(states, target, train)
    scores = {key: formula_scores(states, target, matrix, idx) for key, idx in
              [("queries", queries), ("all", slice(None)), ("later_block", slice(test_start, None))]}
    old_scores = dict(state_increment_r2=state_increment_r2(recording, **NEIGHBORS, score_only=True),
                      increment_r2=increment_r2(recording.data, **NEIGHBORS))
    bounds = slope_bounds(states[queries], target[queries], matrix)
    report = dict(train_range=[0, end], later_range=[test_start, len(target)], ranges="half-open",
                  formula_matrix=matrix.tolist(), formula_scores=scores,
                  neighborhood_scores=old_scores, query_slope_bounds=bounds)
    write_json(output / "result.json", report)
    for key, score in scores.items():
        logging.info("%s formula R2 = %.9f", key, score["r2"])
    logging.info("Neighborhood metrics %s", old_scores)
    logging.info("Query slopes for R2 %.2f: necessary >= %.6f, sufficient <= %.6f", TARGET,
                 bounds["required_slope_lower"], bounds["sufficient_slope_scaled_labels"])
    inverse = bounds["inverse_slope_certificate"]
    logging.info("Certified minimum slope interval for R2 %.2f = [%.7f, %.7f] (%d rounds)",
                 TARGET, inverse["lower"], inverse["upper"], inverse["rounds"])
    logging.info("Query interpolation slopes: Lipschitz %.6f, affine %.6f",
                 bounds["exact_interpolation_slope"], bounds["minimum_affine_interpolation_slope"])


if __name__ == "__main__":
    main()
