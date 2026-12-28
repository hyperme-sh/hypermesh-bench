#!/usr/bin/env python3
"""TTFT client: unavailable / stub leave metrics null. No invented tok/s."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from ttft_client import percentile, run_ttft  # noqa: E402


class TtftClientTest(unittest.TestCase):
    def test_percentile_empty_is_none(self) -> None:
        self.assertIsNone(percentile([], 50))

    def test_percentile_single(self) -> None:
        self.assertEqual(percentile([10.0], 95), 10.0)

    def test_stub_writes_nulls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "ttft_hot.json"
            payload = run_ttft(out_path=dest, stub=True, hot_window_s=600)
            self.assertEqual(payload["status"], "not_run")
            self.assertIsNone(payload["ttft_ms_p50"])
            self.assertIsNone(payload["decode_tok_s_p50"])
            written = json.loads(dest.read_text(encoding="utf-8"))
            self.assertIsNone(written["ttft_ms_p95"])

    def test_unavailable_endpoint_nulls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "ttft_hot.json"
            payload = run_ttft(
                out_path=dest,
                endpoint="http://127.0.0.1:1/v1/chat/completions",
                hot_window_s=0,
                reps=1,
                timeout_s=0.2,
            )
            self.assertEqual(payload["status"], "unavailable")
            self.assertIsNone(payload["ttft_ms_p50"])
            self.assertIsNone(payload["decode_tok_s_p50"])
            self.assertEqual(payload["n_samples"], 0)


if __name__ == "__main__":
    unittest.main()


class UsageTest(unittest.TestCase):
    def test_tokens_are_not_chunks(self):
        from io import BytesIO
        from unittest.mock import patch
        from ttft_client import measure_one
        chunk = b'data: {"choices":[{"delta":{"content":"multiple words"}}]}\n'
        usage = b'data: {"choices":[],"usage":{"completion_tokens":9}}\n'
        timing = b'data: {"timings":{"predicted_n":8,"predicted_ms":2000}}\n'
        for trailer, expected in [(usage + timing, 4.0), (usage, None), (b"", None)]:
            with patch("urllib.request.urlopen", return_value=BytesIO(chunk * 2 + trailer)), patch(
                "ttft_client.time.perf_counter", side_effect=[0, 1, 2, 3]
            ):
                sample = measure_one("http://localhost", prompt="probe", max_tokens=16, timeout_s=1)
                self.assertEqual(sample["decode_tok_s"], expected)

    def test_hot_window_generates_load_before_sampling(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch(
            "ttft_client.measure_one", return_value={"ttft_ms": 5, "decode_tok_s": 7}
        ) as measure:
            times = iter([0, 0, 300, 600])
            result = run_ttft(out_path=Path(tmp) / "hot.json", hot_window_s=600, reps=1,
                              clock=lambda: next(times))
            self.assertEqual(measure.call_count, 3)
            self.assertEqual(result["n_samples"], 1)

    def test_incomplete_series_cannot_report_partial_percentiles(self):
        from unittest.mock import patch
        good = {"ttft_ms": 5, "decode_tok_s": 7}
        for failure in (None, dict(good, decode_tok_s=None)):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp, patch(
                "ttft_client.measure_one", side_effect=[good, failure]
            ):
                dest = Path(tmp) / "hot.json"
                result = run_ttft(out_path=dest, reps=2)
                self.assertEqual(result["status"], "unavailable")
                self.assertIsNone(result["ttft_ms_p50"])
                self.assertIsNone(result["decode_tok_s_p95"])
                self.assertEqual(result, json.loads(dest.read_text()))

    def test_all_repetitions_use_streaming_requests(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch(
            "ttft_client.measure_one", side_effect=[
                {"ttft_ms": 5, "decode_tok_s": 7},
                {"ttft_ms": 9, "decode_tok_s": 11},
            ]
        ):
            result = run_ttft(out_path=Path(tmp) / "hot.json", reps=2)
            self.assertEqual(result["n_samples"], 2)
            self.assertEqual(result["ttft_ms_p50"], 7)
            self.assertEqual(result["decode_tok_s_p50"], 9)
