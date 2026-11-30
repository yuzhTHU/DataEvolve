import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.metrics.predictability.explicit import empirical_formula_floor, explicit_formula_floor
from src.search.pysr_validation import heldout_baselines, run_pysr_validation


class PySRValidationTests(unittest.TestCase):
    def test_exported_empirical_winner_reproduces_multivariate_predictions(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(96, 2))
        y = x @ np.array([[2., -1.], [.5, 3.]]) + [1., -4.]
        floor = empirical_formula_floor(x[:64], y[:64], x[64:], y[64:])
        self.assertEqual(floor["empirical_witness"], "affine")
        form = floor["formula"]
        predicted = (x[64:] - form["origin"]) @ form["coefficients"] + form["offset"]
        np.testing.assert_allclose(predicted, y[64:])
        self.assertAlmostEqual(floor["empirical_lower"], 1.)

    def test_family_error_is_allocated_before_comparing_frozen_formulas(self):
        rng = np.random.default_rng(43)
        x = rng.normal(size=(500, 1))
        y = x*x + rng.normal(scale=.2, size=x.shape)
        args = (x[:200], y[:200], x[200:], y[200:])
        floor = explicit_formula_floor(*args, block=10, confidence=.95, run_lengths=[140, 160],
                                       formula_degree=1, include_pysr=True,
                                       pysr_prediction=x[200:]**2, pysr_equations=["x0**2"])
        self.assertEqual(floor["family_size"], 3)
        self.assertEqual(floor["empirical_witness"], "pysr")
        self.assertEqual(floor["population_witness"], "pysr")
        self.assertLess(floor["population_lower"], 1.)
        self.assertGreater(floor["population_lower"], .8)
        for row in floor["witnesses"].values():
            self.assertAlmostEqual(row["confidence"], 1-.05/3)
        missing = explicit_formula_floor(*args, block=10, confidence=.95, include_pysr=True)
        self.assertEqual(missing["family_size"], 5)
        self.assertEqual(missing["witnesses"]["pysr"]["status"], "no_frozen_formula")
        self.assertAlmostEqual(missing["witnesses"]["affine"]["confidence"], 1-.05/5)

    def test_formulas_expose_heldout_nonlinearity_and_keep_unavailable_slots(self):
        rng = np.random.default_rng(97)
        x = rng.uniform(-1, 1, size=(600, 2))
        y = (4 * x[:, 0]**3 - 3 * x[:, 0]) * .3 + x[:, 0] * x[:, 1]
        args = (x[:300], y[:300], x[300:], y[300:])
        cubic = explicit_formula_floor(*args, block=8)
        self.assertEqual(cubic["family_size"], 4)
        self.assertEqual(cubic["empirical_witness"], "chebyshev3")
        self.assertAlmostEqual(cubic["empirical_lower"], 1.)
        quadratic = explicit_formula_floor(*args, formula_degree=2, block=8)
        self.assertLess(quadratic["empirical_lower"], .95)
        self.assertEqual(quadratic["family_size"], 3)
        tiny = explicit_formula_floor(x[:5], y[:5], x[5:], y[5:], block=8)
        self.assertEqual(tiny["witnesses"]["chebyshev2"]["status"], "no_frozen_formula")
        self.assertEqual(tiny["family_size"], 4)
        with self.assertRaisesRegex(ValueError, "formula_degree"):
            explicit_formula_floor(*args, formula_degree=True)

    def test_both_reference_predictions_are_fitted_on_training_only(self):
        x = np.arange(3.)[:, None]
        query = np.array([[3.], [4.]])
        result = heldout_baselines(x, 1 + 2*x, query, 1 + 2*query)
        self.assertEqual(result["train_mean_r2"], -25.)
        self.assertAlmostEqual(result["affine_r2"], 1.)

    def test_worker_never_receives_test_responses_and_score_pools_original_units(self):
        x = np.arange(3.)
        y = np.column_stack((x, 10*x))
        prediction = np.column_stack((x+1., 10*x))

        def worker(argv, **kwargs):
            work = Path(argv[-1])
            with np.load(work / "inputs.npz") as arrays:
                self.assertEqual(set(arrays.files), {"x", "y", "query"})
                np.testing.assert_array_equal(arrays["y"], y)
                np.testing.assert_array_equal(arrays["query"][:, 0], x+4)
            (work / "equations.json").write_text(json.dumps({"equations": ["x0-3", "10*(x0-4)"]}))
            np.save(work / "prediction.npy", prediction)
            return SimpleNamespace(returncode=0)

        with TemporaryDirectory() as out, patch("src.search.pysr_validation.subprocess.run", worker):
            result = run_pysr_validation(x, y, x+4, y, output_dir=out)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["test_r2"], 1 - 3 / 202)
        self.assertAlmostEqual(result["baselines"]["train_mean_r2"], 0.)
        floor = result["formula_floor"]
        self.assertEqual(floor["empirical_witness"], "pysr")
        self.assertAlmostEqual(floor["empirical_lower"], result["test_r2"])
        self.assertIsNone(floor["population_lower"])
        self.assertEqual(floor["witnesses"]["pysr"]["formula"], ["x0-3", "10*(x0-4)"])

    def test_score_frozen_formula_on_each_control_without_sharing_control_targets(self):
        x = np.arange(4.)
        controls = [(x, x), (x, -x)]

        def worker(argv, **kwargs):
            work = Path(argv[-1])
            self.assertEqual({p.name for p in work.iterdir()}, {"inputs.npz", "config.json", "control_inputs.npz"})
            with np.load(work / "inputs.npz") as data:
                np.save(work / "prediction.npy", data["query"])
            with np.load(work / "control_inputs.npz") as states:
                self.assertEqual(states.files, ["control0", "control1"])
                for name in states.files:
                    np.testing.assert_array_equal(states[name][:, 0], x)
                np.savez(work / "control_predictions.npz", **{name: states[name] for name in states.files})
            return SimpleNamespace(returncode=0)

        with TemporaryDirectory() as out, patch("src.search.pysr_validation.subprocess.run", worker):
            result = run_pysr_validation(x, x, x, x, output_dir=out, controls=controls)
        self.assertEqual(result["test_r2"], 1.)
        control = result["time_shuffle_control"]
        self.assertEqual(control["status"], "ok")
        self.assertEqual(control["n"], 2)
        np.testing.assert_allclose(control["r2"], [1., 1. - 56./5.])
        self.assertEqual(control["median_r2"], np.mean(control["r2"]))

    def test_failed_control_keeps_real_test_score(self):
        x = np.arange(4.)

        def worker(argv, **kwargs):
            work = Path(argv[-1])
            np.save(work / "prediction.npy", x[:, None])
            (work / "control_error.txt").write_text("formula undefined on control")
            return SimpleNamespace(returncode=0)

        with TemporaryDirectory() as out, patch("src.search.pysr_validation.subprocess.run", worker):
            result = run_pysr_validation(x, x, x, x, output_dir=out, controls=[(x, x)])
        self.assertEqual(result["test_r2"], 1.)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["time_shuffle_control"]["status"], "failed")

    def test_unavailable_interpreter_is_reported(self):
        x = np.arange(12.)
        with TemporaryDirectory() as out:
            result = run_pysr_validation(x, x, x, x, output_dir=out, python="/missing/pysr/python")
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["test_r2"])
        self.assertIn("/missing/pysr/python", result["reason"])
        self.assertEqual(result["formula_floor"]["empirical_witness"], "affine")
        self.assertEqual(result["formula_floor"]["family_size"], 5)
