import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from check_scorecard import matrix_diagnostics, validate_path_b
from map_llama_bench import empty_scorecard


class MatrixScorecardTest(unittest.TestCase):
    def test_diagnoses_cross_class_and_stub(self):
        card = empty_scorecard(device_id="device", catalog_id="model")
        card["host"]["class_id"] = "nx-volume"
        card["harness"]["stub"] = True
        errors = matrix_diagnostics(card)
        self.assertNotIn("run and host must agree on class_id", validate_path_b(card))
        self.assertIn("run and host must agree on class_id", errors)
        self.assertIn("skipped or stub run cannot qualify", errors)

    def test_native_and_oci_identities_are_distinct(self):
        from emit_job_result import from_scorecard

        card = empty_scorecard(loader="gguf")
        card["identity"].update(artifact_hash="a" * 64, executable_sha256="b" * 64)
        card["inference_sustained"].update(ttft_ms_p50_after_throttle=32,
                                             decode_tok_s_p50_after_throttle=12)
        self.assertEqual(validate_path_b(card), [])
        result = from_scorecard(card)
        self.assertEqual(result["executable_sha256"], "b" * 64)
        self.assertIsNone(result["image_hash"])
        card["host"]["loader"] = "oci"
        self.assertTrue(any("image_hash" in e for e in validate_path_b(card)))
        card["identity"]["image_hash"] = "example.org/runtime@sha256:" + "c" * 64
        self.assertEqual(validate_path_b(card), [])
        card["host"]["loader"] = "gguf"
        card["identity"]["executable_sha256"] = "TBD"
        self.assertTrue(any("executable_sha256" in e for e in validate_path_b(card)))

    def test_jetson_mode_does_not_apply_to_metal(self):
        card = empty_scorecard(nvpmodel_id=None)
        card["host"]["backend"] = "metal"
        self.assertFalse(any("nvpmodel" in e for e in validate_path_b(card)))

    def test_unmeasured_catalog_row_cannot_become_sellable(self):
        from unittest.mock import patch
        from check_catalog import check_catalog, load_yaml

        path = Path(__file__).resolve().parents[1] / "catalog/agx64.yaml"
        catalog = load_yaml(path)
        catalog["rows"][0].update(status="certified", certified=True, visibility="listed")
        with patch("check_catalog.load_yaml", return_value=catalog):
            errors = check_catalog(path)
        self.assertTrue(any("requires a clean physical pass" in error for error in errors))
        self.assertTrue(any("missing measurement usable_ram_gib" in error for error in errors))

    def test_certified_envelope_requires_the_same_device_class_and_artifact(self):
        from check_catalog import certified_errors
        row = {"class_id": "nx-volume", "catalog_id": "model", "backend": "cuda-jetson",
               "loader": "gguf", "artifact": {"sha256": "a" * 64}, "advertised_context": 4096}
        card = dict(row, class_id="agx-large", artifact_hash="b" * 64, stub=True)
        errors = certified_errors(row, card)
        self.assertIn("mismatched class_id", errors)
        self.assertIn("model hash mismatch", errors)
        self.assertIn("requires a clean physical pass", errors)
        self.assertIn("insufficient hot_window_s", errors)

    def test_power_profile_and_measurement_source(self):
        from check_catalog import certified_errors
        row = {"power_profile": {"name": "30W", "watts": 30, "nvpmodel_id": 2}}
        card = {"power_profile": {"name": "MAXN", "nvpmodel_id": 0},
                "thermal_method": "sensor", "power_method": "tegrastats_proxy"}
        errors = certified_errors(row, card)
        self.assertIn("mismatched power profile", errors)
        self.assertIn("missing measurement method", errors)
        card.update(power_profile=row["power_profile"], power_method="wall_meter")
        errors = certified_errors(row, card)
        self.assertNotIn("mismatched power profile", errors)
        self.assertNotIn("missing measurement method", errors)
