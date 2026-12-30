import unittest

from harness.native_decode import decode_scorecard


class NativeDecode(unittest.TestCase):
    def setUp(self):
        raw = [dict(n_gen=32, n_depth=16352, samples_ns=[1, 800000000, 400000000])]
        self.report = dict(
            schema="hypermesh-certification-measurements-v1", measurement_state="passed",
            run_id="fixture", hardware_fingerprint="hw", environment_hash="env",
            collector_commit="commit", backend="metal", device="MTL0",
            model_sha256="a" * 64, runtime_sha256="b" * 64, context_tokens=16384,
            generated_tokens=32, warmup_decode_ms=600000,
            batches=[dict(phase="warmup", repetitions=750), dict(phase="measured", repetitions=3)],
            samples=[dict(raw=raw, elapsed_ms=800, tokens_per_second=40),
                     dict(raw=raw, elapsed_ms=400, tokens_per_second=80)])

    def test_counts_only_final_samples_once(self):
        card = decode_scorecard(self.report)
        self.assertEqual(card["samples"], 2)
        self.assertEqual(card["runtime_sha256"], "b" * 64)
        metrics = card["inference_sustained"]
        self.assertEqual(metrics["measured_decode_ns"], 1200000000)
        self.assertEqual(metrics["measured_tokens"], 64)
        self.assertAlmostEqual(metrics["aggregate_decode_tok_s"], 64 / 1.2)
        self.assertEqual(metrics["decode_tok_s_p50_after_throttle"], 60)
        self.assertEqual(metrics["decode_tok_s_p95_after_throttle"], 78)
        self.assertIsNone(metrics["ttft_ms_p50_after_throttle"])
        self.assertNotIn("passed", card)

    def test_incomplete_or_different_run(self):
        for change in (dict(measurement_state="failed"), dict(warmup_decode_ms=599999),
                       dict(context_tokens=4096), dict(samples=[]), dict(runtime_image="oci")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                decode_scorecard(dict(self.report, **change))
        self.report["samples"][1]["tokens_per_second"] = 40
        with self.assertRaises(ValueError):
            decode_scorecard(self.report)

    def test_batch_temperatures_are_not_per_sample_or_junction_readings(self):
        self.report.update(os="linux", backend="vulkan", device="Vulkan0")
        warm, final = self.report["batches"]
        warm["thermal_c"] = 79.5
        summary = decode_scorecard(self.report)["power_thermals"]
        self.assertEqual(summary["max_observed_c"], 79.5)
        self.assertIsNone(summary["measured_batch_end_c"])
        final["thermal_c"] = 72
        summary = decode_scorecard(self.report)["power_thermals"]
        self.assertEqual(summary["thermal_samples"], 2)
        self.assertEqual(summary["measured_batch_end_c"], 72)
        self.assertEqual(summary["max_observed_c"], 79.5)
        self.assertIn("sysfs", summary["thermal_method"])
        self.assertIsNone(summary["wall_watts_load"])
        self.assertNotIn("junction_c_max", summary)
        final["thermal_c"] = float("nan")
        summary = decode_scorecard(self.report)["power_thermals"]
        self.assertIsNone(summary["measured_batch_end_c"])
        self.assertEqual(summary["thermal_samples"], 1)

    def test_gpu_and_thermal_zones_are_independent(self):
        self.report.update(os="linux", backend="hip", device="ROCm0")
        warm, final = self.report["batches"]
        warm.update(thermal_c=80, amdgpu_hwmon_max_c=65)
        final.update(amdgpu_hwmon_max_c=58.5)
        summary = decode_scorecard(self.report)["power_thermals"]
        self.assertIsNone(summary["measured_batch_end_c"])
        self.assertEqual(summary["max_observed_c"], 80)
        gpu = summary["amdgpu"]
        self.assertEqual(gpu["thermal_samples"], 2)
        self.assertEqual(gpu["max_observed_c"], 65)
        self.assertEqual(gpu["measured_batch_end_c"], 58.5)
        self.assertIn("hwmon", gpu["thermal_method"])
        final["amdgpu_hwmon_max_c"] = False
        self.assertIsNone(decode_scorecard(self.report)["power_thermals"]["amdgpu"]["measured_batch_end_c"])

    def test_absent_sensors(self):
        for system in ("darwin", "linux"):
            summary = decode_scorecard(dict(self.report, os=system))["power_thermals"]
            self.assertEqual(summary["thermal_samples"], 0)
            self.assertIsNone(summary["thermal_method"])
            self.assertIsNone(summary["max_observed_c"])
            self.assertIsNone(summary["measured_batch_end_c"])

    def test_platform_and_run_times_come_from_host(self):
        for system, arch, backend, device in [
            ("darwin", "arm64", "metal", "MTL0"),
            ("linux", "amd64", "vulkan", "Vulkan0"),
            ("linux", "386", "cpu", "none"),
            ("linux", "arm64", "vulkan", "Vulkan0"),
        ]:
            with self.subTest(system=system, arch=arch):
                fields = dict(os=system, arch=arch, backend=backend, device=device,
                              started_at="2026-12-29T10:00:00Z", completed_at="2026-12-29T10:15:03Z")
                card = decode_scorecard(dict(self.report, **fields))
                for key, value in fields.items():
                    self.assertEqual(card[key], value)
                self.assertNotIn("class_id", card)

    def test_missing_platform_and_times_stay_unknown(self):
        card = decode_scorecard(self.report)
        for key in ("os", "arch", "started_at", "completed_at"):
            self.assertIsNone(card[key])

    def test_bad_metadata_does_not_discard_decode_rates(self):
        card = decode_scorecard(dict(self.report, os=["linux"], arch="arm 64",
                                     started_at="2026-02-30T10:00:00Z", completed_at=42))
        for key in ("os", "arch", "started_at", "completed_at"):
            self.assertIsNone(card[key])
        self.assertEqual(card["inference_sustained"]["decode_tok_s_p50_after_throttle"], 60)

    def test_preserves_fractional_utc_timestamp(self):
        start = "2026-12-29T10:00:00.123456789Z"
        card = decode_scorecard(dict(self.report, started_at=start, completed_at="2026-12-29"))
        self.assertEqual(card["started_at"], start)
        self.assertIsNone(card["completed_at"])

    def test_native_interval_preserves_nanosecond_order(self):
        second = "2026-12-29T10:00:00"
        for start, end, valid in [
            ("Z", ".000000001Z", True),
            (".1Z", ".100000000Z", True),
            (".100000000Z", ".1Z", True),
            (".100000001Z", ".1Z", False),
            (".1Z", "Z", False),
        ]:
            with self.subTest(start=start, end=end):
                card = decode_scorecard(dict(self.report, started_at=second + start,
                                             completed_at=second + end))
                self.assertEqual(card["started_at"], second + start)
                self.assertEqual(card["completed_at"], second + end if valid else None)
                self.assertEqual(card["inference_sustained"]["decode_tok_s_p50_after_throttle"], 60)

    def test_matrix_matches_only_detected_system_and_native_load(self):
        from harness.native_candidates import candidates

        self.report["context_tokens"] = 4096
        self.report["samples"][0]["raw"][0]["n_depth"] = 4064
        card = decode_scorecard(dict(self.report, system_id="amd-ryzen-ai-max-395",
                                     backend="vulkan", device="Vulkan0", os="linux", arch="amd64"))
        row = dict(system="amd-ryzen-ai-max-395", backend="llama-cpp-vulkan", context="4096",
                   task="chat", loader="gguf", sha256="a" * 64, status="skipped")
        rows = [row, dict(row, system="amd-ryzen-ai-max-495"), dict(row, loader="oci"),
                dict(row, backend="hip-rocm"), dict(row, context="16384"),
                dict(row, sha256="b" * 64), dict(row, task="embedding")]
        self.assertEqual(candidates(card, rows), [row])
        self.assertEqual(row["status"], "skipped")
        self.assertEqual(candidates(decode_scorecard(self.report), rows), [])
        self.assertEqual(candidates(dict(card, system_id=None), rows), [])
        self.assertEqual(candidates(dict(card, model_sha256=""), [dict(row, sha256="")]), [])

    def test_itx_plus_candidates_use_checked_in_context(self):
        import csv
        from harness.native_candidates import MATRIX, candidate_report

        with MATRIX.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        system = "radxa-rock-5-itx-plus"
        target = next(row for row in rows if row["system"] == system
                      and row["backend"] == "llama-cpp-cpu" and row["model"] == "llama-3.1-8b-q4")
        report = dict(self.report, system_id=system, backend="cpu", device="none",
                      os="linux", arch="arm64", model_sha256=target["sha256"])
        mismatch = candidate_report(decode_scorecard(report), iter(rows))
        self.assertEqual(mismatch["candidates"], [])
        self.assertIn(4096, mismatch["available_context_tokens"])
        report["context_tokens"] = 4096
        report["samples"][0]["raw"][0]["n_depth"] = 4064
        result = candidate_report(decode_scorecard(report), iter(rows))
        self.assertEqual(result["candidates"], [target])
