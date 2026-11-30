"""Run the archived PySR budget only after every prospective forecast is locked."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from .search import predict_selected

reference = import_module("playground.legacy.scripts.261129窄带符号回归")
ROOT = Path(__file__).resolve().parents[4]
SEARCH = Path(__file__).with_name("search.py")
REFERENCE_VERSIONS = {"pysr": "2.5.0", "julia": "1.13.0", "symbolic_regression": "2.4.1"}
FROZEN_INPUTS = ("preassessment.json", "development.npz", "state.npy")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_text())


def _write(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _forecasts(run):
    path = run / "forecast_lock.json"
    manifest = _read(path)
    plan = run / "plan.json"
    names = _read(plan)["cases"]
    if (not names or len(names) != len(set(names)) or set(names) != set(manifest["cases"])
            or manifest["plan_sha256"] != _digest(plan)):
        raise ValueError("Forecast lock does not match the complete prospective plan")
    for name in names:
        for filename in FROZEN_INPUTS:
            if _digest(run/name/filename) != manifest["cases"][name][filename]:
                raise ValueError(f"Frozen input changed: {name}/{filename}")
    return names, _digest(path)


def _runtime(python):
    shared = ROOT.parent.parent / "45-MechanismDiscoveryBench/MechanismDiscoveryBench/venv"
    sibling_python = shared / "bin/python"
    env = os.environ.copy()
    python = python or env.get("PYSR_PYTHON") or (sibling_python if sibling_python.is_file() else sys.executable)
    if os.path.abspath(python) == os.path.abspath(sibling_python):
        env.setdefault("PYTHON_JULIACALL_PROJECT", str(shared / "julia_env"))
        # The machine's Juliaup default can change independently of this experiment.
        juliaup = Path.home() / ".julia" / "juliaup"
        versions = sorted(juliaup.glob("julia-" + REFERENCE_VERSIONS["julia"] + "+*/bin/julia"))
        julia = str(versions[0]) if versions else shutil.which("julia")
        if julia:
            env.setdefault("PYTHON_JULIACALL_EXE", julia)
    env.update(PYTHON_JULIACALL_HANDLE_SIGNALS="yes", JULIA_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return str(python), env


def _check_versions(folder):
    versions = _read(folder / "pysr_config.json")["versions"]
    if versions != REFERENCE_VERSIONS:
        raise ValueError(f"Search runtime differs from the previous experiment in {folder}: {versions}")


def _search_case(case, forecast_hash, python, env):
    lock_path = case / "search_lock.json"
    prior = _digest(case / "preassessment.json")
    if not lock_path.is_file():
        # A retry has a fresh working directory even if a Julia process stopped
        # after exporting the first coordinate of its hall of fame.
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=case))
        for name in ("development.npz", "preassessment.json"):
            (attempt / name).symlink_to(case / name)
        with (case / "pysr.log").open("a") as log:
            log.write(f"{_utc()} {attempt.name} forecast SHA-256 {forecast_hash}\n")
            log.flush()
            subprocess.run([python, str(SEARCH), str(attempt)], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        _check_versions(attempt)
        for name in ("pysr_config.json", "pysr_hall_real.json", "pysr_hall_imag.json", "selected.json"):
            (attempt / name).replace(case / name)
        if prior != _digest(case / "preassessment.json") or _read(case / "selected.json")["preassessment_sha256"] != prior:
            raise ValueError(f"PySR selected equations against a different forecast in {case.name}")
        _write(lock_path, dict(forecast_lock_sha256=forecast_hash, preassessment_sha256=prior,
                               selected_sha256=_digest(case / "selected.json"), finished_utc=_utc(),
                               search_attempt=attempt.name))
    lock = _read(lock_path)
    if (lock["forecast_lock_sha256"] != forecast_hash or lock["preassessment_sha256"] != prior
            or lock["selected_sha256"] != _digest(case / "selected.json")):
        raise ValueError(f"Invalid per-case equation lock in {case.name}")
    return lock["selected_sha256"]


def _formula_lock(run, names, forecast_hash):
    lock = _read(run / "formulas_lock.json")
    if (lock["forecast_lock_sha256"] != forecast_hash or set(lock["cases"]) != set(names)):
        raise ValueError("Incomplete formula lock or mismatched forecast")
    for name in names:
        case = run/name
        _check_versions(case)
        record = _read(case / "search_lock.json")
        selected_hash = _digest(case / "selected.json")
        if (lock["cases"][name]["selected.json"] != selected_hash or record["selected_sha256"] != selected_hash
                or record["forecast_lock_sha256"] != forecast_hash
                or record["preassessment_sha256"] != _digest(case / "preassessment.json")):
            raise ValueError(f"Frozen equations changed for {name}")
    return lock


def search_all(run, *, jobs=2, python=None):
    """Verify the entire forecast lock, run the same two searches per case, and lock all winners."""
    run = Path(run).resolve()
    with (run / ".pysr-search.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        names, forecast_hash = _forecasts(run)
        if not (run / "formulas_lock.json").is_file():
            python, env = _runtime(python)
            with ThreadPoolExecutor(jobs) as pool:
                futures = {name: pool.submit(_search_case, run/name, forecast_hash, python, env) for name in names}
                selected = {name: {"selected.json": f.result()} for name, f in futures.items()}
            if (names, forecast_hash) != _forecasts(run):
                raise ValueError("Global forecast changed during PySR searches")
            _write(run / "formulas_lock.json", dict(time=_utc(), forecast_lock_sha256=forecast_hash, cases=selected))
        return _formula_lock(run, names, forecast_hash)


def score_all(run):
    """Score the whole test block after validating the forecast and all selected equations."""
    run = Path(run).resolve()
    names, forecast_hash = _forecasts(run)
    _formula_lock(run, names, forecast_hash)
    result = {}
    for name in names:
        case = run / name
        state = np.load(case / "state.npy")
        selected = _read(case / "selected.json")
        if state.shape != (28801, 2) or not np.isfinite(state).all():
            raise ValueError(f"Invalid state matrix in {name}")
        x, y = state[:-1], np.diff(state, axis=0)
        scores, blocks = {}, []
        with np.load(case / "development.npz") as development:
            for split, (start, stop) in reference.SPLITS.items():
                design, target = x[start:stop], y[start:stop]
                if split != "test":
                    if (not np.array_equal(design, development["x_"+split]) or
                            not np.array_equal(target, development["y_"+split])):
                        raise ValueError(f"Frozen {split} split does not match the trajectory in {name}")
                prediction = predict_selected(selected, design)
                scores[split] = reference.scores(target, prediction)
                if split == "test":
                    for i in range(0, len(target), 1024):
                        sl = slice(i, i+1024)
                        blocks.append(reference.scores(target[sl], prediction[sl])["pooled"])
        output = dict(scores=scores, blocks=blocks, selected_sha256=_digest(case / "selected.json"),
                      forecast_lock_sha256=forecast_hash, formulas_lock_sha256=_digest(run / "formulas_lock.json"),
                      equations=[r["raw_expression"] for r in selected["components"]])
        _write(case / "pysr_evaluation.json", output)
        result[name] = output
    return result
