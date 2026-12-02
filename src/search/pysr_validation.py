"""Fit one PySR equation per output on training rows and score the frozen equations."""
import json
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def _runtime(python):
    env = os.environ.copy()
    workspace = Path(__file__).resolve().parents[4]
    shared_python = workspace / "45-MechanismDiscoveryBench/MechanismDiscoveryBench/venv/bin/python"
    selected = python or env.get("PYSR_PYTHON")
    if selected is None:
        selected = sys.executable if find_spec("pysr") or not shared_python.is_file() else shared_python
    selected = shutil.which(str(selected)) or str(selected)
    prefix = Path(selected).absolute().parent.parent
    project = prefix / "julia_env"
    if (project / "Project.toml").is_file():
        metadata = project / "pyjuliapkg/meta.json"
        julia = json.loads(metadata.read_text()).get("executable") if metadata.is_file() else None
        julia = julia if julia and Path(julia).is_file() else shutil.which("julia")
        if julia:
            env.setdefault("PYTHON_JULIACALL_PROJECT", str(project))
            env.setdefault("PYTHON_JULIACALL_EXE", julia)
    env.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
    return str(selected), env


def _matrix(values):
    a = np.asarray(values, dtype=float)
    return a[:, None] if a.ndim == 1 else a


def heldout_baselines(x_train, y_train, x_test, y_test):
    """Score training-mean and affine predictions on the same test pairs as PySR."""
    from ..metrics.predictability.explicit import constant_affine_witnesses, pooled_r2

    predictions = constant_affine_witnesses(x_train, y_train, x_test)
    return {"train_mean_r2": pooled_r2(y_test, predictions["constant"][1]),
            "affine_r2": pooled_r2(y_test, predictions["affine"][1])}


def _write_control_inputs(work, controls, state_dim, response_dim):
    """Share control states with the worker, keeping all responses in this process."""
    queries, targets = {}, []
    for i, (states, response) in enumerate(controls):
        states, response = _matrix(states), _matrix(response)
        if (states.ndim != 2 or not len(states) or states.shape[1] != state_dim
                or response.shape != (len(states), response_dim)
                or not np.isfinite(states).all() or not np.isfinite(response).all()):
            raise ValueError("Control pairs require finite states and responses in the winner's coordinates")
        queries[f"control{i}"] = states
        targets.append(response)
    if queries:
        np.savez(work / "control_inputs.npz", **queries)
    return targets


def run_pysr_validation(x_train, y_train, x_test, y_test, *, output_dir, seconds=30,
                        options=None, seed=0, python=None, controls=(), block=256, confidence=.95, run_lengths=None,
                        formula_degree=3, link="identity"):
    """Run the installed PySR interpreter. Only this parent process receives test targets."""
    from ..metrics.predictability.explicit import simple_formula_witnesses, pooled_r2, score_formula_floor

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "pysr.log"
    result = {"status": "failed", "test_r2": None, "log": str(log_path)}
    target = None
    witnesses = {}
    try:
        arrays = []
        for values in (x_train, y_train, x_test, y_test):
            a = _matrix(values)
            if a.ndim != 2 or not a.size or not np.isfinite(a).all():
                raise ValueError("PySR requires nonempty finite state and increment matrices")
            arrays.append(a)
        x, y, query, target = arrays
        if (len(x) != len(y) or len(query) != len(target) or x.shape[1] != query.shape[1]
                or y.shape[1] != target.shape[1]):
            raise ValueError("Incompatible train/test state or response shapes")
        if link not in ("identity", "logit"):
            raise ValueError(f"Unknown prediction link {link!r}")
        if link == "logit" and (not np.isin(y, (0., 1.)).all() or not np.isin(target, (0., 1.)).all()):
            raise ValueError("A logit response must contain only 0 and 1")
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be positive and finite")
        try:
            witnesses = simple_formula_witnesses(x, y, query, formula_degree=formula_degree)
            result["baselines"] = {"train_mean_r2": pooled_r2(target, witnesses["constant"][1]),
                                   "affine_r2": pooled_r2(target, witnesses["affine"][1])}
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            result["baseline_error"] = str(exc)
        python, env = _runtime(python)
        config = dict(binary_operators=["+", "-", "*", "/"],
                      unary_operators=["sin", "cos", "exp", "log", "sqrt"],
                      model_selection="best", precision=64, batching=True,
                      parallelism="serial", progress=False, verbosity=0)
        config.update(options or {})
        if link == "logit":
            config["elementwise_loss"] = (
                "logloss(score, y) = max(score, zero(score)) - score*y + log1p(exp(-abs(score)))")
        config.setdefault("deterministic", config["parallelism"] == "serial")
        config["timeout_in_seconds"] = seconds
        result.update(python=python, options=config, train_rows=len(x), test_rows=len(query), seed=seed)
        if link != "identity":
            result["link"] = link
        with tempfile.TemporaryDirectory(dir=output_dir) as temp:
            work = Path(temp)
            np.savez(work / "inputs.npz", x=x, y=y, query=query)
            (work / "config.json").write_text(json.dumps(dict(options=config, seed=seed, link=link)))
            try:
                control_targets = _write_control_inputs(work, controls, x.shape[1], y.shape[1])
            except Exception as exc:
                control_targets = []
                result["time_shuffle_control"] = {"status": "failed", "reason": str(exc)}
            with log_path.open("w") as log:
                proc = subprocess.run([python, __file__, str(work)], env=env,
                                      stdout=log, stderr=subprocess.STDOUT)
            selected = work / "equations.json"
            if selected.exists():
                result.update(json.loads(selected.read_text()))
                selected.replace(output_dir / "selected.json")
            if proc.returncode and not (control_targets and (work / "prediction.npy").exists()):
                lines = log_path.read_text(errors="replace").strip().splitlines()
                reason = lines[-1] if lines else f"worker exited with status {proc.returncode}"
                raise RuntimeError(reason)
            prediction = np.load(work / "prediction.npy")
            result["test_r2"] = pooled_r2(target, prediction)
            if result.get("equations"):
                witnesses["pysr"] = (result["equations"], prediction)
            if control_targets:
                try:
                    if (work / "control_error.txt").exists():
                        raise ValueError((work / "control_error.txt").read_text())
                    with np.load(work / "control_predictions.npz") as predictions:
                        scores = [pooled_r2(response, predictions[f"control{i}"])
                                  for i, response in enumerate(control_targets)]
                    result["time_shuffle_control"] = {
                        "status": "ok", "n": len(scores), "r2": scores, "median_r2": float(np.median(scores)),
                        "min_r2": min(scores), "max_r2": max(scores)}
                except Exception as exc:
                    result["time_shuffle_control"] = {"status": "failed", "reason": str(exc)}
        result["status"] = "ok"
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        result["reason"] = str(exc)
    if target is not None and witnesses:
        try:
            result["formula_floor"] = score_formula_floor(target, witnesses, include_pysr=True, block=block,
                                                         confidence=confidence, run_lengths=run_lengths,
                                                         formula_degree=formula_degree)
        except (ValueError, ArithmeticError) as exc:
            result["formula_floor_error"] = str(exc)
    return result


def _predict(models, query, link="identity"):
    predictions = []
    for center, scale, model in models:
        prediction = np.full(len(query), center) if model is None else center + scale * model.predict(query)
        if model is not None and link == "logit":
            prediction = np.exp(-np.logaddexp(0., -prediction))
        predictions.append(prediction)
    return np.column_stack(predictions)


def _worker(work):
    import pysr
    from pysr.julia_import import jl

    settings = json.loads((work / "config.json").read_text())
    options = settings["options"]
    link = settings.get("link", "identity")
    effective = {}
    equations = []
    with np.load(work / "inputs.npz") as data:
        x, y = data["x"], data["y"]
        names = [f"x{i}" for i in range(x.shape[1])]
        models = []
        for j, col in enumerate(y.T):
            model = None
            if np.ptp(col) == 0:
                center, scale = float(col[0]), 0.
                equation = {"expression": str(center), "complexity": 1}
            else:
                center, scale = (0., 1.) if link == "logit" else (float(col.mean()), float(col.std()))
                model = pysr.PySRRegressor(**dict(options, random_state=settings["seed"] + j,
                                                  output_directory=str(work.parent / "hall"), run_id=f"output{j}"))
                if not effective:
                    params = model.get_params()
                    effective = {key: params[key] for key in
                                 ("maxsize", "niterations", "populations", "population_size", "model_selection")}
                model.fit(x, (col-center)/scale, variable_names=names)
                best = model.get_best()
                expression = str(center + scale * model.sympy())
                equation = {"expression": expression,
                            "standardized_expression": str(best["equation"]), "complexity": int(best["complexity"])}
                if link == "logit":
                    equation.update(logit_expression=expression, expression=f"1 / (1 + exp(-({expression})))")
            models.append((center, scale, model))
            equations.append(dict(equation, output=j, target_center=center, target_scale=scale))
        (work / "equations.json").write_text(json.dumps(dict(
            equations=equations, effective_search=effective, pysr_version=pysr.__version__, julia_version=str(jl.VERSION),
            symbolic_regression_version=str(jl.seval("pkgversion(SymbolicRegression)")))))
        # Materialize held-out inputs only after all equations are frozen.
        np.save(work / "prediction.npy", _predict(models, data["query"], link))
    if (work / "control_inputs.npz").is_file():
        try:
            with np.load(work / "control_inputs.npz") as queries:
                predictions = {name: _predict(models, queries[name], link) for name in queries.files}
            np.savez(work / "control_predictions.npz", **predictions)
        except Exception as exc:
            (work / "control_error.txt").write_text(str(exc))


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
