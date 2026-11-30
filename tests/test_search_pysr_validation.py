import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.search.pysr_validation import heldout_baselines, run_pysr_validation


class PySRValidationTests(unittest.TestCase):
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
            (work / "equations.json").write_text(json.dumps({"equations": []}))
            np.save(work / "prediction.npy", prediction)
            return SimpleNamespace(returncode=0)

        with TemporaryDirectory() as out, patch("src.search.pysr_validation.subprocess.run", worker):
            result = run_pysr_validation(x, y, x+4, y, output_dir=out)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["test_r2"], 1 - 3 / 202)
        self.assertAlmostEqual(result["baselines"]["train_mean_r2"], 0.)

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
