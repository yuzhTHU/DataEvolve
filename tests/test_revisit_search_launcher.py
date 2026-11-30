"""The normal search entry freezes its training report before PySR sees the holdout."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/261128搜索.py"
spec = spec_from_file_location("revisit_search_script", SCRIPT)
launcher = module_from_spec(spec)
spec.loader.exec_module(launcher)


class RevisitSearchLauncherTest(unittest.TestCase):
    def test_validation_receives_only_within_split_pairs_after_the_audit_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            run_dir = directory / "run"
            run_dir.mkdir()
            z = np.random.default_rng(17).normal(size=(1024, 1))
            z[776:] += 100
            np.save(directory / "data.npy", z)
            args = launcher.get_parser().parse_args(["--rounds", "0", "--data-dir", tmp, "--revisit-block", "8"])

            def validate(x_train, y_train, x_test, y_test, **runtime):
                frozen = json.loads((run_dir / "best_metrics.json").read_text())
                self.assertEqual(frozen["pysr"]["status"], "pending")
                self.assertIn("conservative_upper", frozen["training"]["ceiling"])
                np.testing.assert_array_equal(x_train, z[:767])
                np.testing.assert_array_equal(y_train, np.diff(z[:768], axis=0))
                np.testing.assert_array_equal(x_test, z[776:-1])
                np.testing.assert_array_equal(y_test, np.diff(z[776:], axis=0))
                return {"status": "ok", "test_r2": .25}

            with patch("src.search.pysr_validation.run_pysr_validation", side_effect=validate) as worker:
                self.assertEqual(launcher.run_search(args, run_dir, lambda message: None), 0)
            worker.assert_called_once()
            report = json.loads((run_dir / "best_metrics.json").read_text())
            self.assertAlmostEqual(report["comparison"]["screened_upper_minus_test_r2"],
                                   report["training"]["ceiling"]["screened_upper"] - .25)
