import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.search.pysr_validation import run_pysr_validation


class PySRValidationTests(unittest.TestCase):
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

    def test_unavailable_interpreter_is_reported(self):
        x = np.arange(12.)
        with TemporaryDirectory() as out:
            result = run_pysr_validation(x, x, x, x, output_dir=out, python="/missing/pysr/python")
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["test_r2"])
        self.assertIn("/missing/pysr/python", result["reason"])
