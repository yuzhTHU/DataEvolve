"""CLI defaults, overrides, help and early argument errors for the search launcher."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
get_parser = runpy.run_path(str(ROOT / "scripts/261128搜索.py"))["get_parser"]


class SearchCliTest(unittest.TestCase):
    def test_search_defaults_and_explicit_local_run(self):
        parser = get_parser()
        args = parser.parse_args([])
        self.assertIsNone(args.frames)
        self.assertEqual((args.nodes, args.rounds, args.candidates_per_round), (512, 50, 3))
        self.assertEqual(args.evaluator, "RevisitCeilingEvaluator")

        local = parser.parse_args(["--frames", "8192", "--nodes", "all", "--rounds", "0", "--no-pysr",
                                   "--data_dir", "recording", "--log-level", "debug"])
        self.assertEqual((local.frames, local.nodes, local.rounds, local.pysr), (8192, None, 0, False))
        self.assertEqual((local.data_dir, local.console_log_level), (Path("recording"), "DEBUG"))

    def test_shell_help_from_outside_project(self):
        with TemporaryDirectory() as outside:
            help_result = subprocess.run([str(ROOT / "scripts/261128搜索.sh"), "--help"], cwd=outside,
                                         capture_output=True, text=True, check=True)
        for item in ("--frames", "默认 all", "默认 512", "--rounds 0 --no-pysr", "INTERN_API_KEY"):
            self.assertIn(item, help_result.stdout)
        self.assertNotIn("default: None", help_result.stdout)

    def test_rejects_invalid_ranges_and_incompatible_evaluators_before_startup(self):
        parser = get_parser()
        for options, flag in ((["--rounds", "-1"], "--rounds"), (["--nodes", "0"], "--nodes"),
                              (["--candidates-per-round", "0"], "--candidates-per-round"),
                              (["--evaluator", "KaplanGlassEvaluator", "--pysr"], "--pysr"),
                              (["--weights", '{"kaplan_glass":1}'], "--weights"),
                              (["--evaluator", "LLMEvaluator", "--review-weight", "1.1"], "--review-weight"),
                              (["--pysr-options", "[]"], "--pysr-options")):
            with self.subTest(options=options), redirect_stderr(StringIO()) as error:
                with self.assertRaises(SystemExit) as stopped:
                    parser.parse_args(options)
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(flag, error.getvalue())
