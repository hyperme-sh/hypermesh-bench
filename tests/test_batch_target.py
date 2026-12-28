"""Batch and single-model CLI target selection."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

import batch_runner
import run_one


class TargetTest(unittest.TestCase):
    def test_metal_target_replaces_agx_defaults(self):
        for command, extra in ((batch_runner.main, ["--first-only"]), (run_one.main, ["--stub"])):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(command([
                    "--out", tmp, "--class-id", "apple-silicon", "--backend", "metal",
                    "--loader", "gguf", *extra,
                ]), 0)
                if extra == ["--first-only"]:
                    summary = json.loads((Path(tmp) / "batch-summary.json").read_text())
                    self.assertEqual(summary["class_id"], "apple-silicon")
                    self.assertEqual(summary["backend"], "metal")
                    self.assertIsNone(summary["nvpmodel_id"])
                    self.assertIsNone(summary["power_profile"])
                card = json.loads((Path(tmp) / "llama-3.1-8b-q4/scorecard.json").read_text())
                host = card["host"]
                self.assertEqual(host["class_id"], "apple-silicon")
                self.assertEqual(host["backend"], "metal")
                self.assertEqual(host["loader"], "gguf")
                self.assertIsNone(host["nvpmodel_id"])
                self.assertIsNone(host["power_mode"])
                self.assertTrue(card["harness"]["stub"])
