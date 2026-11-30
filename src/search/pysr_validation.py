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


def _r2(target, prediction):
    """Center each test output separately, then pool its SSE and SST in original units."""
    if target.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("Frozen formula produced invalid predictions on the test segment")
    denominator = np.square(target - target.mean(axis=0)).sum()
    if denominator <= 0:
        raise ValueError("Test increments have zero total variance")
    score = float(1 - np.square(target - prediction).sum() / denominator)
    if not np.isfinite(score):
        raise ValueError("Test R² is nonfinite")
    return score


def run_pysr_validation(x_train, y_train, x_test, y_test, *, output_dir, seconds=30,
                        options=None, seed=0, python=None):
    """Run the installed PySR interpreter. Only this parent process receives test targets."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "pysr.log"
    result = {"status": "failed", "test_r2": None, "log": str(log_path)}
    try:
        arrays = []
        for values in (x_train, y_train, x_test, y_test):
            a = np.asarray(values, dtype=float)
            a = a[:, None] if a.ndim == 1 else a
            if a.ndim != 2 or not a.size or not np.isfinite(a).all():
                raise ValueError("PySR requires nonempty finite state and increment matrices")
            arrays.append(a)
        x, y, query, target = arrays
        if (len(x) != len(y) or len(query) != len(target) or x.shape[1] != query.shape[1]
                or y.shape[1] != target.shape[1]):
            raise ValueError("Incompatible train/test state or response shapes")
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be positive and finite")
        python, env = _runtime(python)
        config = dict(binary_operators=["+", "-", "*", "/"],
                      unary_operators=["sin", "cos", "exp", "log", "sqrt"],
                      model_selection="best", precision=64, batching=True,
                      parallelism="serial", progress=False, verbosity=0)
        config.update(options or {})
        config.setdefault("deterministic", config["parallelism"] == "serial")
        config["timeout_in_seconds"] = seconds
        result.update(python=python, options=config, train_rows=len(x), test_rows=len(query), seed=seed)
        with tempfile.TemporaryDirectory(dir=output_dir) as temp:
            work = Path(temp)
            np.savez(work / "inputs.npz", x=x, y=y, query=query)
            (work / "config.json").write_text(json.dumps(dict(options=config, seed=seed)))
            with log_path.open("w") as log:
                proc = subprocess.run([python, __file__, str(work)], env=env,
                                      stdout=log, stderr=subprocess.STDOUT)
            selected = work / "equations.json"
            if selected.exists():
                result.update(json.loads(selected.read_text()))
                selected.replace(output_dir / "selected.json")
            if proc.returncode:
                lines = log_path.read_text(errors="replace").strip().splitlines()
                reason = lines[-1] if lines else f"worker exited with status {proc.returncode}"
                raise RuntimeError(reason)
            result["test_r2"] = _r2(target, np.load(work / "prediction.npy"))
        result["status"] = "ok"
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        result["reason"] = str(exc)
    return result


def _worker(work):
    import pysr
    from pysr.julia_import import jl

    settings = json.loads((work / "config.json").read_text())
    options = settings["options"]
    effective = {}
    equations = []
    predictions = []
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
                center, scale = float(col.mean()), float(col.std())
                model = pysr.PySRRegressor(**dict(options, random_state=settings["seed"] + j,
                                                  output_directory=str(work.parent / "hall"), run_id=f"output{j}"))
                if not effective:
                    params = model.get_params()
                    effective = {key: params[key] for key in
                                 ("maxsize", "niterations", "populations", "population_size", "model_selection")}
                model.fit(x, (col-center)/scale, variable_names=names)
                best = model.get_best()
                equation = {"expression": str(center + scale * model.sympy()), "complexity": int(best["complexity"])}
            models.append((center, scale, model))
            equations.append(dict(equation, output=j, target_center=center, target_scale=scale))
        (work / "equations.json").write_text(json.dumps(dict(
            equations=equations, effective_search=effective, pysr_version=pysr.__version__, julia_version=str(jl.VERSION),
            symbolic_regression_version=str(jl.seval("pkgversion(SymbolicRegression)")))))
        # Materialize held-out inputs only after all equations are frozen.
        query = data["query"]
        for center, scale, model in models:
            prediction = np.full(len(query), center) if model is None else center + scale * model.predict(query)
            predictions.append(prediction)
    np.save(work / "prediction.npy", np.column_stack(predictions))


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
