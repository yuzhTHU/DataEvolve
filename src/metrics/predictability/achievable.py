"""Held-out R² attained by a frozen formula and an approximate population lower limit."""

import numpy as np
from scipy.stats import t

from .resolution import _matrix


def _block_starts(lengths, block):
    # Positions refer to the concatenated valid target rows. Crossing a run
    # boundary always ends a block, but does not remove its required time gap.
    starts = []
    offset = next_allowed = 0
    for length in lengths:
        stop = offset + length
        local = range(max(offset, next_allowed), stop - block + 1, 2 * block)
        if local:
            starts.extend(local)
            next_allowed = local[-1] + 2 * block
        offset = stop
    return starts


def formula_r2_bound(y_true, y_pred, *, block=256, confidence=.95, run_lengths=None):
    """Evaluate one formula chosen without any of these target rows.

    `empirical_r2` uses all rows, centering each response separately and
    pooling squared errors in their original units. The best formula in any
    class containing this one scores at least this high on the same rows.

    For a population claim we retain equal blocks with at least one block of
    omitted rows between them. `run_lengths` counts valid one-step pairs per
    continuous run; blocks cannot straddle boundaries. A paired delete-block
    jackknife reestimates both risk and centered total variance, then a
    one-sided Student critical value is applied to the retained-block score.
    At least four retained blocks and observable jackknife variation are required.
    This is an approximate lower limit under representative, effectively
    independent blocks, stable dynamics, finite fourth moments and positive
    target variance. Selection on the audit invalidates nominal coverage.
    """
    y, pred = _matrix(y_true), _matrix(y_pred)
    if y.shape != pred.shape:
        raise ValueError("Expected aligned target and prediction dimensions")
    if isinstance(block, bool) or not isinstance(block, (int, np.integer)) or block < 1:
        raise ValueError("Expected a positive integer block length")
    if not .5 < confidence < 1:
        raise ValueError("Expected a one-sided confidence level strictly between .5 and 1")
    lengths = np.asarray([len(y)] if run_lengths is None else run_lengths)
    if (lengths.ndim != 1 or lengths.dtype.kind not in "iu" or np.any(lengths < 0)
            or sum(map(int, lengths)) != len(y)):
        raise ValueError("run_lengths must count all valid target rows exactly once")

    starts = _block_starts(lengths.tolist(), int(block))
    n = len(starts)
    result = dict(empirical_r2=None, population_lower=None, audit_r2=None, jackknife_se=None,
                  block=int(block), confidence=float(confidence), test_rows=len(y), n_blocks=n,
                  audit_rows=n * int(block), block_starts=starts)
    # Subtract an observed origin first to keep the variance shift-invariant
    # even when coordinates have large offsets.
    centered = y - y[0]
    total_ss = np.square(centered - centered.mean(axis=0)).sum()
    errors = np.square(y - pred).sum(axis=1)
    if not np.isfinite(total_ss) or not np.isfinite(errors).all():
        raise ValueError("Squared deviations overflow; rescale targets and predictions together")
    if total_ss == 0:
        return dict(result, status="zero_target_variance")
    empirical = 1 - errors.sum() / total_ss
    if not np.isfinite(empirical):
        raise ValueError("Nonfinite empirical R²")
    result["empirical_r2"] = float(empirical)
    if n < 4:
        return dict(result, status="insufficient_blocks")

    rows = np.array(starts)[:, None] + np.arange(block)
    targets = centered[rows]
    means = targets.mean(axis=1)
    within = np.square(targets - means[:, None, :]).sum(axis=(1, 2))
    between = block * np.square(means - means.mean(axis=0)).sum(axis=1)
    ss = within.sum() + between.sum()
    if ss == 0:
        return dict(result, status="zero_audit_variance")
    loss = errors[rows].sum(axis=1)
    score = 1 - loss.sum() / ss
    result["audit_r2"] = float(score)
    # Removing block i shifts the grand mean. For equal block sizes, the
    # between-block sum of squares decreases by n/(n-1) times its contribution.
    delete_ss = ss - within - (n / (n - 1)) * between
    if np.any(delete_ss <= np.finfo(float).eps * ss * 8):
        return dict(result, status="singular_delete_block_variance")
    delete_score = 1 - (loss.sum() - loss) / delete_ss
    se = np.sqrt((n - 1) / n * np.square(delete_score - delete_score.mean()).sum())
    result["jackknife_se"] = float(se)
    if se == 0:
        return dict(result, status="no_observed_block_variation")
    lower = score - t.ppf(confidence, n - 1) * se
    if not np.isfinite(lower):
        raise ValueError("Nonfinite block-jackknife lower limit")
    return dict(result, status="ok", population_lower=float(lower))
