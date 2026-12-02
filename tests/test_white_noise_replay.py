import json
import sys
import unittest
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd


experiment = import_module("scripts.261201白噪声可预测性对照")


class WhiteNoiseReplayTest(unittest.TestCase):
    def test_saved_all_node_run_preserves_state_breaks_and_settings(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "data.npy"
            x = np.random.default_rng(17).normal(size=(1500, 3))
            np.save(path, x)
            states = np.where(np.arange(len(x)) % 32 < 16, "keep", "drop")
            pd.DataFrame({"state": states}).to_csv(folder / "time_info.csv", index=False)
            config = {"evaluator": "RevisitCeilingEvaluator", "revisit_block": 8, "formula_degree": 1,
                      "operation_timeout": None, "input": {"file": str(path), "node_indices": "all",
                      "source_shape": list(x.shape), "sampling_rate_hz": 7.5, "data_description": "test"},
                      "split": {"train_frames": [8, 200], "test_frames": [232, 424]}}
            (folder / "config.json").write_text(json.dumps(config))
            best = folder / "best.json"
            best.write_text(json.dumps([{"op": "state_slices", "column": "state", "state": "keep"}]))
            with patch.object(experiment, "ROOT", folder), redirect_stdout(StringIO()), \
                    patch.object(sys, "argv", ["experiment", "--search-run", str(folder), "--seeds", "7"]):
                experiment.main()
            out, = (folder / "results/scripts/261201白噪声可预测性对照").iterdir()
            settings = json.loads((out / "config.json").read_text())
            real = json.loads((out / "real.json").read_text())["statistics"]["winner"]
            white = json.loads((out / "white.json").read_text())[0]["pipelines"]["winner"]
            self.assertEqual((settings["nodes"], settings["block"], settings["formula_degree"]), ("all", 8, 1))
            self.assertEqual((settings["sampling_rate"], settings["data_description"]), (7.5, "test"))
            self.assertEqual(settings["train_shape"], [192, 3])
            for row in (real, white):
                self.assertNotIn("delta_chebyshev2", row["metrics"])
                self.assertIsNone(row["metrics"]["state_increment_r2"])
                self.assertTrue(row["unavailable"]["state_increment_r2"])
                self.assertIsInstance(row["metrics"]["delta_formula_floor"], float)
                for interval, key in (([8, 200], "train_pairs"), ([232, 424], "test_pairs")):
                    kept = states[slice(*interval)] == "keep"
                    self.assertEqual(row[key], np.count_nonzero(kept[1:] & kept[:-1]))
            for step in ({"op": "smooth"}, {"op": "sample_nodes", "count": 2, "seed": None}):
                best.write_text(json.dumps([step]))
                with self.assertRaisesRegex(ValueError, "causal replay"):
                    experiment.replay_config(folder, None)
