#!/usr/bin/env python3
"""phase1_soak --stub dry-run + validation skip. No GPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "harness"
sys.path.insert(0, str(HARNESS))

from check_scorecard import check_file, load_json  # noqa: E402
from phase1_soak import EXIT_SETUP, EXIT_SKIP, main as phase1_main, pull_gguf, resolve_model_file  # noqa: E402


class Phase1SoakTest(unittest.TestCase):
    def test_device_report_must_match_each_accelerated_cell(self):
        from run_llama_bench import accelerator_failure

        for backend, device in [("metal", "MTL0"), ("cuda-jetson", "CUDA0"),
                                ("hip-rocm", "ROCm0"), ("llama-cpp-vulkan", "Vulkan0")]:
            row = {"devices": device, "n_gpu_layers": 99}
            self.assertIsNone(accelerator_failure(backend, {"results": [row]}))
            self.assertEqual(accelerator_failure(backend, [row, dict(row, devices="none")]),
                             "accelerator_device_mismatch")
            self.assertEqual(accelerator_failure(backend, [dict(row, n_gpu_layers=0)]),
                             "accelerator_offload_missing")
            self.assertEqual(accelerator_failure(backend, []), "accelerator_measurement_missing")

    def test_cpu_requires_measured_cpu_cells(self):
        from run_llama_bench import accelerator_failure

        cpu = "llama-cpp-cpu"
        row = {"devices": "none", "n_gpu_layers": 0}
        self.assertIsNone(accelerator_failure(cpu, [row]))
        self.assertEqual(accelerator_failure(cpu, {"status": "not_run", "results": []}),
                         "cpu_measurement_missing")
        self.assertEqual(accelerator_failure(cpu, [row, dict(row, devices="CUDA0")]),
                         "cpu_device_mismatch")
        self.assertEqual(accelerator_failure(cpu, [dict(row, n_gpu_layers=1)]),
                         "cpu_offload_mismatch")

    def test_missing_oci_image_never_starts_native_runner(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HM_IMAGE_DIGEST": ""}), patch(
            "phase1_soak.assert_ready_for_soak", return_value={"device_id": "fixture"}
        ), patch("phase1_soak.run_one") as run:
            code = phase1_main(["--out", tmp, "--loader", "oci"])
            self.assertEqual(code, 2)
            run.assert_not_called()
            result = json.loads((Path(tmp) / "llama-3.1-8b-q4/job_result.json").read_text())
            self.assertEqual(result["unbenchable_reason"], "oci_image_missing")
            self.assertFalse(result["passed"])
            self.assertNotIn("sell_state", result)

    def test_vendor_job_does_not_run_llama_bench(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "phase1_soak.assert_ready_for_soak", return_value={"device_id": "fixture"}
        ), patch("phase1_soak.run_one") as run:
            code = phase1_main(["--out", tmp, "--backend", "rknn", "--class-id", "radxa-rock-5-itx-plus"])
            self.assertEqual(code, 2)
            run.assert_not_called()
            result = json.loads((Path(tmp) / "llama-3.1-8b-q4/job_result.json").read_text())
            self.assertFalse(result["passed"])
            self.assertEqual(result["unbenchable_reason"], "unsupported_benchmark_runner")
            self.assertNotIn("sell_state", result)

    def test_pull_refuses_a_model_id_that_is_not_a_slug(self) -> None:
        with patch("phase1_soak.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "Invalid model ID"):
                pull_gguf("-unexpected", Path("models"), Path("manifest.yaml"))
            run.assert_not_called()

    def test_model_filename_must_be_a_single_component(self) -> None:
        with self.assertRaisesRegex(ValueError, "single path component"):
            resolve_model_file({"file": "sub/model.gguf"}, Path("models"))

    def test_stub_writes_schema_valid_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            code = phase1_main(
                [
                    "--stub",
                    "--model-id",
                    "llama-3.1-8b-q4",
                    "--pack",
                    str(ROOT / "packs" / "thin-v1"),
                    "--out",
                    str(out),
                    "--models-dir",
                    str(Path(tmp) / "models"),
                    "--device-id",
                    "f6124d28-772c-4f1f-8e03-1a7a17724381",
                    "--loader",
                    "gguf",
                ]
            )
            self.assertEqual(code, 0)
            dest = out / "llama-3.1-8b-q4"
            scorecard_path = dest / "scorecard.json"
            job_path = dest / "job_result.json"
            self.assertTrue(scorecard_path.is_file())
            self.assertTrue(job_path.is_file())
            for name in (
                "host_probe.json",
                "llama-bench.json",
                "ttft_hot.json",
                "identity.json",
                "mem_after_load.json",
                "power.json",
                "reliability.json",
                "check_path_b.txt",
            ):
                self.assertTrue((dest / name).is_file(), name)

            schema = load_json(ROOT / "schemas" / "scorecard.schema.json")
            errors = check_file(scorecard_path, schema, path_b=False)
            self.assertEqual(errors, [])

            card = json.loads(scorecard_path.read_text(encoding="utf-8"))
            self.assertTrue(card["harness"]["stub"])
            inf = card["inference_sustained"]
            self.assertIsNone(inf["ttft_ms_p50_after_throttle"])
            self.assertIsNone(inf["decode_tok_s_p50_after_throttle"])
            self.assertIsNone(inf["prefill_tok_s_p50"])
            self.assertIsNone(card["identity"]["image_hash"])
            self.assertIsNone(card["identity"]["artifact_hash"])
            self.assertIsNot(card["run"]["passed"], True)
            self.assertEqual(card["run"]["device_id"], "f6124d28-772c-4f1f-8e03-1a7a17724381")

            job = json.loads(job_path.read_text(encoding="utf-8"))
            self.assertIs(job["passed"], False)
            self.assertIsNone(job["image_hash"])
            self.assertIn("passed", job)
            self.assertIn("image_hash", job)

            power = json.loads((dest / "power.json").read_text(encoding="utf-8"))
            self.assertIsNone(power["idle_w"])
            self.assertIsNone(power["load_w"])

            ttft = json.loads((dest / "ttft_hot.json").read_text(encoding="utf-8"))
            self.assertIsNone(ttft["ttft_ms_p50"])

    def test_failed_native_measurement_keeps_only_current_hashes(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "phase1_soak.assert_ready_for_soak",
            return_value={"device_id": "fixture", "facts": {"system": "apple-silicon"}, "preflight": {}},
        ), patch("phase1_soak.collect_host", return_value={}), patch(
            "phase1_soak.disk_gate", return_value=(True, "fixture")
        ), patch("phase1_soak.run_one") as run:
            dest = Path(tmp) / "llama-3.1-8b-q4"
            dest.mkdir()
            card = dest / "scorecard.json"
            identity = {"image_hash": None, "artifact_hash": "a" * 64, "executable_sha256": "b" * 64}
            card.write_text(json.dumps({"identity": identity}))
            run.return_value = card
            args = ["--class-id", "apple-silicon", "--backend", "metal", "--loader", "gguf",
                    "--skip-pull", "--out", tmp, "--models-dir", tmp]
            model = Path(tmp) / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
            model.write_bytes(b"fixture")
            with patch("phase1_soak.find_model", return_value={"file": model.name, "sha256": "a" * 64}):
                with patch("phase1_soak.sha256_file", return_value="a" * 64):
                    self.assertEqual(phase1_main(args), 2)
            job = json.loads((dest / "job_result.json").read_text())
            self.assertEqual(job["executable_sha256"], "b" * 64)
            self.assertEqual(job["unbenchable_reason"], "accelerator_device_mismatch")
            self.assertNotIn("image_hash", job)

            self.assertEqual(phase1_main(args), 2)
            job = json.loads((dest / "job_result.json").read_text())
            self.assertEqual(job["unbenchable_reason"], "model_identity_mismatch")
            self.assertNotIn("executable_sha256", job)
            run.assert_called_once()

    def test_validation_denied_exits_4(self) -> None:
        env = os.environ.copy()
        env["HM_VALIDATION_WINDOW"] = "denied"
        proc = subprocess.run(
            [
                sys.executable,
                str(HARNESS / "phase1_soak.py"),
                "--stub",
                "--out",
                "/tmp/hm-skip-should-not-write",
            ],
            check=False,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, EXIT_SKIP)

    def test_lease_stop_is_rejected(self) -> None:
        code = phase1_main(["--stub", "--job-kind", "lease_stop", "--out", "/tmp/x"])
        self.assertEqual(code, EXIT_SETUP)

    def test_real_soak_fails_closed_before_bench(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            code = phase1_main(
                [
                    "--out",
                    str(out),
                    "--models-dir",
                    str(Path(tmp) / "models"),
                    "--device-id",
                    "f6124d28-772c-4f1f-8e03-1a7a17724381",
                ]
            )
            self.assertEqual(code, EXIT_SETUP)
            self.assertFalse((out / "llama-3.1-8b-q4" / "llama-bench.json").exists())

    def test_soak_script_runs_preflight_before_the_driver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            proc = subprocess.run(
                [
                    str(ROOT / "scripts" / "phase1_soak.sh"),
                    "--out",
                    str(out),
                    "--models-dir",
                    str(Path(tmp) / "models"),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, EXIT_SETUP)
            self.assertIn("AGX preflight failed closed", proc.stderr)
            self.assertFalse((out / "llama-3.1-8b-q4" / "scorecard.json").exists())


if __name__ == "__main__":
    unittest.main()
