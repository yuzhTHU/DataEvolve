"""Run two scalar PySR searches and select each equation on the validation block."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


OPTIONS = {
    "binary_operators": ["+", "-", "*"],
    "unary_operators": [],
    "maxsize": 15,
    "populations": 8,
    "population_size": 42,
    "niterations": 80,
    "ncycles_per_iteration": 160,
    "batching": True,
    "batch_size": 128,
    "precision": 64,
    "parallelism": "serial",
    "deterministic": True,
    "progress": False,
    "verbosity": 0,
    "model_selection": "accuracy",
}
SEEDS = (261129, 261130)
MAX_FIT_ROWS = 3072


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _polynomial(terms, normalized):
    u, v = normalized.T
    return sum(t["coefficient"] * u ** t["powers"][0] * v ** t["powers"][1] for t in terms)


def predict_selected(selected, x):
    """Evaluate the two frozen PySR equations in original units with NumPy."""
    normalized = (np.asarray(x) - selected["input_center"]) / selected["input_scale"]
    values = [_polynomial(c["terms"], normalized) for c in selected["components"]]
    return selected["output_center"] + np.column_stack(values) * selected["output_scale"]


def _score(y, pred):
    residual = y - pred
    centered = y - y.mean()
    sse = float(residual @ residual)
    return {"sse": sse, "r2": 1.0 - sse / float(centered @ centered)}


def run(run_dir):
    marker = run_dir / "preassessment.json"
    marker_hash = sha256(marker.read_bytes()).hexdigest()
    with np.load(run_dir / "development.npz") as data:
        x_train, x_val = data["x_train"], data["x_val"]
        y_train, y_val = data["y_train"], data["y_val"]
    input_center, input_scale = x_train.mean(axis=0), x_train.std(axis=0)
    output_center, output_scale = y_train.mean(axis=0), y_train.std(axis=0)
    if np.any(input_scale <= 0) or np.any(output_scale <= 0):
        raise ValueError("Each coordinate must have positive training variance")
    train = (x_train - input_center) / input_scale
    validation = (x_val - input_center) / input_scale
    y_normalized = (y_train - output_center) / output_scale
    fit_rows = np.rint(np.linspace(0, len(train) - 1, min(MAX_FIT_ROWS, len(train)))).astype(int)

    import pysr
    from pysr import PySRRegressor
    from pysr.julia_import import jl
    import sympy as sp

    settings = {
        "preassessment_sha256": marker_hash,
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"pysr": pysr.__version__, "julia": str(jl.VERSION),
                     "symbolic_regression": str(jl.seval("pkgversion(SymbolicRegression)"))},
        "parameters": OPTIONS, "seeds": SEEDS,
        "training_rows": len(train), "fit_rows": len(fit_rows),
        "fit_row_rule": "round(linspace(0, len(x_train)-1, min(3072, len(x_train))))",
        "validation_rows": len(validation),
        "selection": "minimum full validation SSE per coordinate, ties by lower complexity",
    }
    _write(run_dir / "pysr_config.json", settings)
    selected = {
        "preassessment_sha256": marker_hash,
        "input_center": input_center.tolist(), "input_scale": input_scale.tolist(),
        "output_center": output_center.tolist(), "output_scale": output_scale.tolist(),
        "components": [],
    }
    u, v = sp.symbols("u v")
    r, s = sp.symbols("r s")
    substitution = {u: (r-input_center[0]) / input_scale[0],
                    v: (s-input_center[1]) / input_scale[1]}
    for j, name in enumerate(("real", "imag")):
        print(f"Starting PySR for {name}: {len(fit_rows)} fit samples", flush=True)
        model = PySRRegressor(**OPTIONS, random_state=SEEDS[j],
                              output_directory=str(run_dir / "pysr_outputs"), run_id=name)
        model.fit(train[fit_rows], y_normalized[fit_rows, j], variable_names=["u", "v"])
        hall = []
        for row_number, (_, row) in enumerate(model.equations_.iterrows()):
            train_pred = output_center[j] + output_scale[j] * model.predict(train, index=row_number)
            val_pred = output_center[j] + output_scale[j] * model.predict(validation, index=row_number)
            hall.append({
                "index": row_number, "complexity": int(row["complexity"]),
                "search_loss": float(row["loss"]), "expression": str(row["sympy_format"]),
                "train": _score(y_train[:, j], train_pred), "validation": _score(y_val[:, j], val_pred),
            })
        _write(run_dir / f"pysr_hall_{name}.json", hall)
        winner = min(hall, key=lambda h: (h["validation"]["sse"], h["complexity"]))
        expr = model.equations_.iloc[winner["index"]]["sympy_format"]
        terms = [{"powers": list(p), "coefficient": float(c)} for p, c in sp.Poly(expr, u, v).terms()]
        raw_expr = output_center[j] + output_scale[j] * expr.subs(substitution)
        selected["components"].append({
            **winner, "coordinate": name, "terms": terms, "raw_expression": str(sp.expand(raw_expr)),
        })
        # The portable polynomial must agree with PySR's own callable before export.
        for design in (train, validation):
            np.testing.assert_allclose(_polynomial(terms, design),
                                       model.predict(design, index=winner["index"]), rtol=2e-9, atol=2e-9)
        print(f"{name}: validation R2={winner['validation']['r2']:.8f}; "
              f"selected {winner['expression']}", flush=True)
    _write(run_dir / "selected.json", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    run(parser.parse_args().run_directory.resolve())
