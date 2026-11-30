"""The normal search entry freezes its training report before PySR sees the holdout."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.core import BrainNeuronData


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
            args = launcher.get_parser().parse_args(["--rounds", "0", "--start", "[]", "--data-dir", tmp, "--revisit-block", "8"])

            def validate(x_train, y_train, x_test, y_test, **runtime):
                frozen = json.loads((run_dir / "best_metrics.json").read_text())
                self.assertEqual(frozen["pysr"]["status"], "pending")
                self.assertEqual(json.loads((run_dir / "result.json").read_text())["status"], "reporting")
                self.assertIn("conservative_upper", frozen["training"]["ceiling"])
                np.testing.assert_array_equal(x_train, z[:767])
                np.testing.assert_array_equal(y_train, np.diff(z[:768], axis=0))
                np.testing.assert_array_equal(x_test, z[776:-1])
                np.testing.assert_array_equal(y_test, np.diff(z[776:], axis=0))
                self.assertEqual(runtime["block"], 8)
                self.assertEqual(runtime["run_lengths"], [len(x_test)])
                return {"status": "ok", "test_r2": .25}

            with patch("src.search.pysr_validation.run_pysr_validation", side_effect=validate) as worker:
                self.assertEqual(launcher.run_search(args, run_dir, lambda message: None), 0)
            worker.assert_called_once()
            report = json.loads((run_dir / "best_metrics.json").read_text())
            self.assertAlmostEqual(report["comparison"]["screened_upper_minus_test_r2"],
                                   report["training"]["ceiling"]["screened_upper"] - .25)
            self.assertEqual((run_dir / "summary.txt").read_text().strip(), report["summary"])

    def test_search_failure_or_interrupt_keeps_starts_without_opening_the_holdout(self):
        for error, status, code in ((RuntimeError("API unavailable"), "failed", 1),
                                    (KeyboardInterrupt(), "interrupted", 130)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp)
                np.save(run_dir / "data.npy", np.random.default_rng(2).normal(size=(1024, 1)))
                args = launcher.get_parser().parse_args(["--data-dir", tmp, "--start", "[]",
                                                         "--rounds", "1", "--revisit-block", "8"])
                with patch.object(launcher, "load_api") as load, patch.object(launcher, "report_revisit_winner") as test:
                    load.return_value.return_value.ask_json.side_effect = error
                    with self.assertLogs(level="WARNING"):
                        self.assertEqual(launcher.run_search(args, run_dir, lambda _: None), code)
                saved = json.loads((run_dir / "result.json").read_text())
                self.assertEqual(saved["status"], status)
                self.assertEqual(len(saved["history"]), 1)
                self.assertEqual(json.loads((run_dir / "best.json").read_text()), [])
                test.assert_not_called()

    def test_failed_holdout_marks_run_failed_and_keeps_training_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            np.save(run_dir / "data.npy", np.random.default_rng(2).normal(size=(1024, 1)))
            args = launcher.get_parser().parse_args(["--data-dir", tmp, "--start", "[]",
                                                     "--rounds", "0", "--revisit-block", "8"])
            failure = {"status": "failed", "reason": "PySR unavailable"}
            with patch("src.search.pysr_validation.run_pysr_validation", return_value=failure), \
                 patch.object(launcher, "load_api") as api, self.assertLogs(level="ERROR"):
                self.assertEqual(launcher.run_search(args, run_dir, lambda _: None), 1)
            api.assert_not_called()
            self.assertEqual(json.loads((run_dir / "result.json").read_text())["status"], "failed")
            self.assertEqual(json.loads((run_dir / "best_metrics.json").read_text())["pysr"], failure)
            self.assertIn("PySR unavailable", (run_dir / "summary.txt").read_text())

    def test_ctrl_c_during_candidate_or_final_status_save_returns_interrupted(self):
        for phase in ("reporting", "completed"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp)
                np.save(run_dir / "data.npy", np.random.default_rng(2).normal(size=(1024, 1)))
                args = launcher.get_parser().parse_args(["--data-dir", tmp, "--start", "[]", "--rounds", "0",
                                                         "--revisit-block", "8", "--no-pysr"])
                write = launcher.write_json

                def interrupt_at_phase(path, value):
                    if path.name == "result.json" and value["status"] == phase:
                        raise KeyboardInterrupt
                    write(path, value)

                with patch.object(launcher, "write_json", side_effect=interrupt_at_phase), self.assertLogs(level="WARNING"):
                    self.assertEqual(launcher.run_search(args, run_dir, lambda _: None), 130)
                result = json.loads((run_dir / "result.json").read_text())
                self.assertEqual(result["status"], "interrupted")
                self.assertEqual(result["best"], result["history"][0])
                self.assertEqual(json.loads((run_dir / "best.json").read_text()), result["best"]["steps"])

    def test_interrupted_or_failed_result_write_preserves_last_complete_snapshot(self):
        write_text = Path.write_text
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            saved = {"status": "reporting", "history": [{"round": 0, "score": 0.5}]}
            launcher.write_json(path, saved)
            for error in (KeyboardInterrupt(), OSError("disk full")):
                def partial_write(staged, *args, **kwargs):
                    write_text(staged, "{", encoding="utf-8")
                    raise error

                with self.subTest(error=error), patch.object(Path, "write_text", partial_write):
                    with self.assertRaises(type(error)):
                        launcher.write_json(path, {**saved, "status": "completed"})
                    self.assertEqual(json.loads(path.read_text()), saved)
                    self.assertEqual(list(path.parent.iterdir()), [path])

    def test_control_shuffles_whole_frames_within_states_and_recording_breaks_before_processing(self):
        t = np.arange(40)
        values = np.column_stack((t, -t))
        source = BrainNeuronData.from_array(values)
        source.time_info["state"] = np.repeat(["A", "B"], 20)
        source = source.with_data(values, breaks=(10,))
        orders = []

        def processor(shuffled):
            orders.append(shuffled.data[:, 0].copy())
            np.testing.assert_array_equal(shuffled.data[:, 0], -shuffled.data[:, 1])
            return shuffled

        pairs = list(launcher.shuffled_test_pairs(source, processor, seed=5, state_columns=["state"], count=2))
        self.assertEqual(len(pairs), 2)
        self.assertFalse(np.array_equal(orders[0], orders[1]))
        for order, (x, _) in zip(orders, pairs):
            self.assertEqual(len(x), 38)
            for start, stop in [(0, 10), (10, 20), (20, 40)]:
                np.testing.assert_array_equal(np.sort(order[start:stop]), t[start:stop])
        np.testing.assert_array_equal(source.data, values)
