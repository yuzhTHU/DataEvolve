"""Search preprocessing candidates with cross-block prediction on training data."""

import math

import numpy as np

from ..core import BrainNeuronData
from ..metrics import assess_revisit_ceiling
from ..metrics.predictability.explicit import empirical_formula_floor, polynomial_degrees
from ..metrics.predictability.resolution import _retain
from ..metrics.runtime import DEFAULT_METRIC_TIMEOUT, MetricTimeout, MetricWorkerError, metric_error, run_metric
from ..metrics.utils import integer, series
from .base_evaluator import BaseEvaluator


def chronological_holdout(data, *, train_fraction=0.75, gap=256):
    """Split raw frames before preprocessing: train [0,cut), test [cut+gap,n)."""
    n = data.shape[0] if isinstance(data, BrainNeuronData) else len(data)
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between zero and one")
    cut = int(n * train_fraction)
    start = cut + integer(gap, "gap", 0)
    if cut < 2 or start + 2 > n:
        raise ValueError("train and test must each retain at least two frames after the time gap")
    if isinstance(data, BrainNeuronData):
        return data.select_frames(slice(0, cut)), data.select_frames(slice(start, n))
    return data[:cut], data[start:]


def one_step_pairs(output):
    """Retain (state, next-frame increment) in acquisition order, skipping every break."""
    recording = isinstance(output, BrainNeuronData)
    z = series(output.data if recording else output)
    if len(z) < 2:
        raise ValueError("a one-step increment requires two adjacent frames")
    if not recording or not output.breaks:
        return z[:-1], np.diff(z, axis=0)
    runs = [z[segment] for segment in output.segments if segment.stop - segment.start >= 2]
    if not runs:
        raise ValueError("no continuous run contains two adjacent frames")
    return np.concatenate([run[:-1] for run in runs]), np.concatenate([np.diff(run, axis=0) for run in runs])


def _assess_output(output, block, confidence, formula_degree=3):
    # One octave in p varying coordinates needs 2**p leaves, each visited by
    # at least four pilot blocks. Check a necessary condition before allocating
    # float64 states and increments for whole-brain recordings.
    recording = isinstance(output, BrainNeuronData)
    values = output.data if recording else output
    runs = len(output.segments) if recording else 1
    n_pairs = len(values) - runs
    minimum = 16 * block - 1  # Four separated blocks in each half, with a central gap.
    if n_pairs < minimum:
        return dict(status="unavailable", conditional_upper=1., screened_upper=1., conservative_upper=1.,
                    witness=dict(witness=None, status=f"insufficient_time_blocks: {n_pairs} increments, "
                                                      f"need at least {minimum} with block={block}"))
    starts = range(0, n_pairs // 2 - block + 1, 2 * block)
    max_depth = (len(starts) * block // 4).bit_length() - 1
    if values.shape[1] > max_depth:
        first, last = 0, starts[-1] + block - 1
        if runs > 1:
            valid = np.ones(len(values) - 1, dtype=bool)
            valid[np.asarray(output.breaks) - 1] = False
            rows = np.flatnonzero(valid)
            first, last = rows[[first, last]]
        first_state, last_state = np.asarray(values[[first, last]], dtype=float)
        varying = np.count_nonzero(np.isfinite(first_state) & np.isfinite(last_state) & (first_state != last_state))
        if varying > max_depth:
            reason = (f"no_full_refinement: at least {varying} pilot coordinates vary, "
                      f"but four visits per cell permit at most {max_depth} binary levels")
            return dict(status="unavailable", conditional_upper=1., screened_upper=1., conservative_upper=1.,
                        witness=dict(witness=None, status=reason))
    x, y = one_step_pairs(output)
    report = assess_revisit_ceiling(x, y, block=block, confidence=confidence)
    if report["witness"].get("witness_r2") is not None:
        # Use exactly the pilot and audit rows seen by the revisit predictor.
        # These audit scores enter the search feedback, so only an empirical
        # floor on those rows is reported for each round.
        mid = len(x) // 2
        pilot, _, _ = _retain(0, mid, block)
        audit, _, _ = _retain(mid + block, len(x), block)
        try:
            floor = empirical_formula_floor(x[pilot], y[pilot], x[audit], y[audit], formula_degree=formula_degree)
            name = floor["empirical_witness"]
            if name is not None:
                report["training_formula_floor"] = dict(empirical_lower=floor["empirical_lower"],
                                                        empirical_witness=name, scores=floor["scores"], audit_rows=len(audit))
                report["training_witness_formula"] = floor["formula"]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            report["training_formula_floor"] = {"reason": str(exc)}
    return report


class RevisitCeilingEvaluator(BaseEvaluator):
    """Report the conditional R² ceiling and rank by its held-block prediction witness."""

    def __init__(self, data, *, block=256, confidence=.95, metric_timeout=DEFAULT_METRIC_TIMEOUT, formula_degree=3):
        super().__init__(data, metric_timeout=metric_timeout)
        self.block = integer(block, "block")
        polynomial_degrees(formula_degree)
        self.formula_degree = int(formula_degree)
        if not .5 < confidence < 1:
            raise ValueError("confidence must be strictly between 0.5 and 1")
        self.confidence = float(confidence)

    def evaluate(self, data_processor):
        output = self.process(data_processor, validate=False)
        runs = len(output.segments) if isinstance(output, BrainNeuronData) else 1
        details = dict(metric="revisit_witness_r2", shape=list(output.shape), continuous_runs=runs,
                       n_pairs=output.shape[0] - runs, block=self.block, confidence=self.confidence,
                       ceiling=None, witness=None, witness_r2=None)
        try:
            report = run_metric(_assess_output, output, self.block, self.confidence, self.formula_degree,
                                name="assess_revisit_ceiling", timeout=self.metric_timeout)
        except (MetricTimeout, MetricWorkerError, ValueError) as exc:
            return self.result(math.nan, **details, reason=str(exc), errors={"revisit_witness_r2": metric_error(exc)})
        details["ceiling"] = {k: report[k] for k in
                              ("status", "conditional_upper", "screened_upper", "conservative_upper")}
        witness = report["witness"]
        details["witness"] = witness["witness"]
        for key in ("training_formula_floor", "training_witness_formula"):
            if key in report:
                details[key] = report[key]
        score = witness.get("witness_r2")
        if score is None or not math.isfinite(score):
            return self.result(math.nan, **details, reason=f"No held-block prediction score: {witness['status']}.")
        details["witness_r2"] = score
        return self.result(score, **details)
