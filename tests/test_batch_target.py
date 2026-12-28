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

    def test_j4012_manifest_selects_nx_without_agx_power_defaults(self):
        from phase1_soak import main as soak
        from unittest.mock import patch

        manifest = ROOT / "models" / "j4012.yaml"
        model = run_one.load_yaml(manifest)["models"][0]
        agx = run_one.load_yaml(ROOT / "models" / "agx64-batch12.yaml")["models"][0]
        for key in ("sha256", "file", "revision", "size_bytes", "url"):
            self.assertEqual(model[key], agx[key])
        for command in (batch_runner.main, run_one.main, soak):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as tmp, patch.dict(
                "os.environ", {"HM_CATALOG_ID": "", "HM_CLASS_ID": ""}
            ):
                args = ["--out", tmp, "--manifest", str(manifest)]
                if command != batch_runner.main:
                    args.append("--stub")
                self.assertEqual(command(args), 0)
                card = json.loads((Path(tmp) / "llama-3.1-8b-q4-nx/scorecard.json").read_text())
                self.assertEqual(card["run"]["catalog_id"], "llama-3.1-8b-q4-nx")
                self.assertEqual(card["host"]["class_id"], "nx-volume")
                self.assertIsNone(card["host"]["power_mode"])
                self.assertIsNone(card["host"]["nvpmodel_id"])
                self.assertTrue(card["harness"]["stub"])

    def test_nx_job_selects_manifest_before_model_defaults(self):
        from phase1_soak import main as soak
        from unittest.mock import patch

        nx = "llama-3.1-8b-q4-nx"
        for model, target in [(nx, ""), ("", "nx-volume"), (nx, "seeed-j4012")]:
            with tempfile.TemporaryDirectory() as tmp, patch.dict(
                "os.environ", {"HM_CATALOG_ID": model, "HM_CLASS_ID": target}
            ):
                self.assertEqual(soak(["--stub", "--out", tmp]), 0)
                card = json.loads((Path(tmp) / nx / "scorecard.json").read_text())
                self.assertEqual(card["run"]["catalog_id"], nx)
                self.assertEqual(card["host"]["class_id"], target or "nx-volume")
                self.assertIsNone(card["host"]["nvpmodel_id"])

    def test_explicit_agx_manifest_is_not_replaced(self):
        from phase1_soak import main as soak, EXIT_SETUP

        with tempfile.TemporaryDirectory() as tmp:
            code = soak(["--stub", "--out", tmp, "--model-id", "llama-3.1-8b-q4-nx",
                         "--manifest", str(ROOT / "models" / "agx64-batch12.yaml")])
            self.assertEqual(code, EXIT_SETUP)

    def test_nx_batch_selects_each_models_manifest(self):
        nx = "llama-3.1-8b-q4-nx"
        shared = "llama-3.2-3b-q4"
        for args, expected in [
            (["--class-id", "seeed-j4012", "--first-only"], [nx]),
            (["--only", nx], [nx]),
            (["--class-id", "nx-volume", "--only", f"{nx},{shared}"], [nx, shared]),
        ]:
            with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(batch_runner.main(["--out", tmp, *args]), 0)
                summary = json.loads((Path(tmp) / "batch-summary.json").read_text())
                self.assertEqual([row["id"] for row in summary["results"]], expected)
                self.assertIsNone(summary["nvpmodel_id"])
                for model in expected:
                    card = json.loads((Path(tmp) / model / "scorecard.json").read_text())
                    self.assertEqual(card["host"]["class_id"], summary["class_id"])
                    self.assertIsNone(card["host"]["power_mode"])
                    self.assertTrue(card["harness"]["stub"])

    def test_single_cli_nx_model_and_explicit_manifest(self):
        nx = "llama-3.1-8b-q4-nx"
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--out", tmp, "--stub", "--model-id", nx]
            self.assertEqual(run_one.main(args), 0)
            card = json.loads((Path(tmp) / nx / "scorecard.json").read_text())
            self.assertEqual(card["host"]["class_id"], "nx-volume")
            with self.assertRaisesRegex(SystemExit, "model id not in manifest"):
                run_one.main(args + ["--manifest", str(ROOT / "models" / "agx64-batch12.yaml")])
