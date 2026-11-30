"""Require complete locks before searching or computing a prospective test score."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from playground.legacy.scripts.narrowband_sr import prospective_search as protocol


class ProspectiveSearchTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.names = ["left", "right"]
        protocol._write(self.run / "plan.json", {"cases": self.names})
        state = np.resize(np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]), (28801, 2))
        cases = {}
        for name in self.names:
            case = self.run/name
            case.mkdir()
            np.save(case / "state.npy", state)
            arrays = {}
            for split in ("train", "val"):
                start, stop = protocol.reference.SPLITS[split]
                arrays["x_"+split] = state[start:stop]
                arrays["y_"+split] = state[start+1:stop+1]-state[start:stop]
            np.savez(case / "development.npz", **arrays)
            protocol._write(case / "preassessment.json", {"r2": 1, "interval": [1, 1]})
            cases[name] = {f: protocol._digest(case/f) for f in protocol.FROZEN_INPUTS}
        protocol._write(self.run / "forecast_lock.json", {
            "plan_sha256": protocol._digest(self.run / "plan.json"), "cases": cases})

    def test_change_to_second_forecast_blocks_all_searches(self):
        protocol._write(self.run / "right" / "preassessment.json", {"r2": 0})
        with patch.object(protocol.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "right/preassessment"):
                protocol.search_all(self.run)
            launch.assert_not_called()

    def test_different_julia_version_cannot_lock_winners(self):
        def wrong_version(command, **kwargs):
            versions = dict(protocol.REFERENCE_VERSIONS, julia="1.12.6")
            protocol._write(Path(command[-1]) / "pysr_config.json", {"versions": versions})

        with patch.object(protocol.subprocess, "run", side_effect=wrong_version):
            with self.assertRaisesRegex(ValueError, "Search runtime differs"):
                protocol.search_all(self.run, jobs=1)
        self.assertFalse((self.run / "formulas_lock.json").exists())
        self.assertFalse(list(self.run.glob("*/search_lock.json")))

    def test_score_requires_all_frozen_equations(self):
        with self.assertRaises(FileNotFoundError):
            protocol.score_all(self.run)

        def stub(command, **kwargs):
            folder = Path(command[-1])
            selected = dict(input_center=[0,0], input_scale=[1,1], output_center=[0,0], output_scale=[1,1],
                            preassessment_sha256=protocol._digest(folder / "preassessment.json"), components=[])
            for a in (-1,1):
                selected["components"].append({"raw_expression": f"{a}*x-y", "terms": [
                    {"coefficient": a, "powers": [1,0]}, {"coefficient": -1, "powers": [0,1]}]})
            for f in ("pysr_config.json", "pysr_hall_real.json", "pysr_hall_imag.json"):
                protocol._write(folder / f, {"versions": protocol.REFERENCE_VERSIONS} if f == "pysr_config.json" else {})
            protocol._write(folder / "selected.json", selected)

        with patch.object(protocol.subprocess, "run", side_effect=stub) as launch:
            protocol.search_all(self.run, jobs=1)
            self.assertEqual(launch.call_count, 2)
            protocol.search_all(self.run, jobs=1)
            self.assertEqual(launch.call_count, 2)
        results = protocol.score_all(self.run)
        self.assertEqual(results["left"]["scores"]["test"]["pooled"], 1.)
        self.assertEqual(results["right"]["blocks"], [1.]*5)
        changed = self.run / "right" / "selected.json"
        changed.write_text(json.dumps({"components": []}))
        with patch.object(protocol.np, "load") as load:
            with self.assertRaisesRegex(ValueError, "right"):
                protocol.score_all(self.run)
            load.assert_not_called()
