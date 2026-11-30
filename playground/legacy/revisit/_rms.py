"""Conditional R² ceiling for training-calibrated multiscale within-cell RMS.

Each level bounds the RMS around cell means, pooled across the entire design.
Nested cell partitions supply orthogonal detail spaces. The target and
candidate use the same total (trace) variance for vector-valued observations.
"""

import numpy as np
from scipy.optimize import minimize


def _rows(x):
    values = np.asarray(x, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty array of finite observations")
    return values


def _cell_means(values, labels, counts):
    sums = np.zeros((len(counts), values.shape[1]))
    np.add.at(sums, labels, values)
    return (sums / counts[:, None])[labels]


def _ms(values):
    return np.einsum("ij,ij->", values, values) / len(values)


def _fit_details(energy, budget_sq):
    """Return certified dual/primal loss bounds in fractions of target variance."""
    forced = np.count_nonzero(budget_sq == 0)
    fixed = float(energy[:forced].sum())
    energy, budget_sq = energy[forced:], budget_sq[forced:]
    if not len(energy) or np.all(np.cumsum(energy) <= budget_sq):
        return fixed, fixed, True

    def objective(multipliers):
        q = np.cumsum(multipliers[::-1])[::-1]
        t = 1 / (1 + q)
        dual = energy @ (q * t) - multipliers @ budget_sq
        gradient = np.cumsum(energy * t**2) - budget_sq
        return -dual, -gradient

    opt = minimize(objective, np.zeros_like(energy), jac=True,
                   method="L-BFGS-B", bounds=[(0., None)] * len(energy),
                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000})
    multipliers = np.maximum(opt.x, 0)
    dual = -objective(multipliers)[0]
    # Every prefix also gives a closed-form lower bound on the total loss.
    one_level = np.maximum(np.sqrt(np.cumsum(energy)) - np.sqrt(budget_sq), 0)**2
    dual = max(dual, one_level.max())
    t = 1 / (1 + np.cumsum(multipliers[::-1])[::-1])
    for j, limit in enumerate(budget_sq):
        prefix = slice(None, j + 1)
        spent = energy[prefix] @ t[prefix]**2
        if spent > limit:
            t[prefix] *= np.sqrt(limit / spent) * (1 - 8 * np.finfo(float).eps)
    primal = energy @ (1 - t)**2
    return float(fixed + dual), float(fixed + primal), bool(opt.success)


def rms_ceiling(x, y, calibration, witness=None):
    """Bound the design optimum under frozen within-cell RMS budgets.

    The lower endpoint is attained up to rounding by predictions constant on
    duplicate inputs. Their symbolic complexity is unrestricted. An optional
    witness supplies precomputed predictions for exactly the same rows.
    """
    result = dict(status="unsupported", upper=None, lower=None,
                  witness_applicable=None, max_ratio=None, per_scale=[])
    if calibration.get("status") != "ok":
        result["reason"] = calibration.get("reason", "No supported training scale")
        return result
    shells = []
    for row in calibration["shell_profile"]:
        if "fold_contrast_rms_over_sqrt2_raw" not in row:
            break
        shells.append(row)
    if not shells:
        result["reason"] = "No contiguous supported shell from the selected radius"
        return result

    x, y = _rows(x), _rows(y)
    origin = np.asarray(calibration["state_mean_raw"], dtype=float)
    if len(x) != len(y) or origin.shape != (x.shape[1],):
        raise ValueError("Input, target and calibration dimensions must match")
    w = None if witness is None else _rows(witness)
    if w is not None and w.shape != y.shape:
        raise ValueError("Witness and target must have the same shape")
    h = float(calibration["radius_raw"])
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Calibration radius must be positive and finite")
    y = y - y.mean(axis=0)
    variance = _ms(y)
    if variance == 0:
        result["reason"] = "R² is undefined for a constant target"
        return result
    _, exact, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    current = _cell_means(y, exact, counts)
    duplicate_loss = _ms(y - current)
    if w is not None:
        w = w - w.mean(axis=0)
        witness_epsilon = 128 * np.finfo(float).eps * max(np.max(np.abs(w)), np.sqrt(variance))
        duplicate_ok = bool(np.max(np.abs(w - _cell_means(w, exact, counts))) <= witness_epsilon)
    # Integer division preserves nesting for negative coordinates and boundary points.
    indices = np.floor((x - origin) / (h / np.sqrt(x.shape[1]))).astype(np.int64)
    energies, budgets = [], []
    cap = 0.
    applicable, ratios = True, []
    for j, row in enumerate(shells):
        diameter = h * 2**j
        observed_diameter = float(row["inner_rms"]) * calibration["state_rms"]
        if not np.isclose(diameter, observed_diameter, rtol=1e-9, atol=0):
            raise ValueError("Expected consecutive dyadic training shells")
        shell_budget = float(row["fold_contrast_rms_over_sqrt2_raw"])
        if not np.isfinite(shell_budget) or shell_budget < 0:
            raise ValueError("Calibration contains an invalid shell RMS")
        cap = max(cap, shell_budget)
        _, groups, counts = np.unique(indices, axis=0, return_inverse=True, return_counts=True)
        # Project original values to avoid carrying roundoff from finer cells.
        projected = _cell_means(y, groups, counts)
        energies.append(_ms(current - projected))
        budgets.append(cap**2)
        target_detail = np.sqrt(sum(energies))
        single_loss = duplicate_loss + max(target_detail - cap, 0.)**2
        info = dict(diameter_raw=float(diameter), cell_count=int(len(counts)),
                    singleton_cells=int(np.sum(counts == 1)), shell_budget_raw=shell_budget,
                    budget_raw=cap, target_rms_raw=float(np.sqrt(_ms(y - projected))),
                    single_scale_upper=float(np.clip(1 - single_loss / variance, 0, 1)),
                    witness_rms_raw=None, witness_ratio=None, witness_pass=None)
        if w is not None:
            wrms = float(np.sqrt(_ms(w - _cell_means(w, groups, counts))))
            passed = wrms <= cap + witness_epsilon
            ratio = wrms / cap if cap > 0 else (0. if passed else None)
            info.update(witness_rms_raw=wrms, witness_ratio=ratio, witness_pass=bool(passed))
            applicable = applicable and passed
            ratios.append(ratio)
        result["per_scale"].append(info)
        current = projected
        indices //= 2

    dual, primal, success = _fit_details(np.asarray(energies) / variance,
                                         np.asarray(budgets) / variance)
    loss0 = duplicate_loss / variance
    # Round outward. A constant predictor attains R²=0 for all budgets.
    lower = float(np.clip(1 - loss0 - primal - 2e-12, 0, 1))
    upper = float(np.clip(1 - loss0 - dual + 2e-12, 0, 1))
    if lower > upper:
        raise ArithmeticError("Primal/dual loss bounds are inconsistent")
    result.update(status="ok", upper=upper, lower=lower, gap=upper-lower,
                  solver_success=success, n=int(len(x)), unique_states=int(len(np.unique(exact))),
                  variance_raw=float(variance), duplicate_loss_raw=float(duplicate_loss))
    if w is not None:
        result.update(witness_applicable=bool(applicable and duplicate_ok),
                      witness_consistent_at_duplicate_states=duplicate_ok,
                      max_ratio=None if None in ratios else float(max(ratios)))
    return result
