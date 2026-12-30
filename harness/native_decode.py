"""Summarize a Host sustained native decode report without qualifying a device."""
from datetime import datetime
import re
import json
import math
import sys

from harness.ttft_client import percentile


def measured_decode(report):
    samples = report["samples"]
    batches = report["batches"]
    if (not samples or len(batches) < 2 or batches[-1]["phase"] != "measured"
            or any(b["phase"] != "warmup" for b in batches[:-1])):
        raise ValueError("missing sustained batch sequence")

    # Host repeats the same final process output per sample. Its prefix
    # primes the reloaded model and is not part of the measured window.
    raw = samples[0]["raw"]
    row, = raw
    times = row["samples_ns"]
    tokens = report["generated_tokens"]
    if (len(times) != batches[-1]["repetitions"] or len(times) <= len(samples)
            or row["n_gen"] != tokens or row["n_depth"] + tokens != report["context_tokens"]):
        raise ValueError("inconsistent final batch")
    rates = []
    measured_ns = 0
    for sample, ns in zip(samples, times[-len(samples):]):
        if sample["raw"] != raw or type(ns) not in (int, float) or ns <= 0 or not math.isfinite(ns):
            raise ValueError("inconsistent decode timing")
        rate = tokens * 1e9 / ns
        if (rate <= 0 or not math.isfinite(rate) or sample["elapsed_ms"] != ns // 1_000_000
                or not math.isclose(rate, sample["tokens_per_second"])):
            raise ValueError("decode sample differs from final batch")
        rates.append(rate)
        measured_ns += ns
    return rates, measured_ns


def thermal_series(report, field, method):
    readings = []
    final = None
    if report.get("os") == "linux":
        for batch in report["batches"]:
            value = batch.get(field)
            final = None
            if type(value) in (int, float) and math.isfinite(value):
                readings.append(value)
                final = value
    return {
        "thermal_method": method if readings else None,
        "thermal_samples": len(readings),
        "max_observed_c": max(readings, default=None),
        "measured_batch_end_c": final,
    }


def thermal_summary(report):
    """Keep host-wide AMD GPU readings separate from Linux thermal zones."""
    return {
        **thermal_series(report, "thermal_c", "linux_sysfs_thermal_zone_max_at_batch_end"),
        "amdgpu": thermal_series(report, "amdgpu_hwmon_max_c", "linux_amdgpu_hwmon_max_at_batch_end"),
        "wall_watts_load": None,
        "power_method": None,
    }


def platform_name(value):
    return value if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]*", value) else None


def host_timestamp(value):
    """Preserve Go's UTC timestamp exactly, including nanoseconds."""
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?Z", value
    ):
        return None
    try:
        datetime.fromisoformat(value[:19])
    except ValueError:
        return None
    return value


def utc_key(timestamp):
    """Compare validated UTC strings without rounding to microseconds."""
    seconds, _, fraction = timestamp[:-1].partition(".")
    return seconds, fraction.ljust(9, "0")


def decode_scorecard(report):
    if (report["schema"] != "hypermesh-certification-measurements-v1"
            or report["measurement_state"] != "passed" or report.get("runtime_image")
            or report.get("warmup_decode_ms", 0) < 600_000):
        raise ValueError("expected successful sustained native measurement")
    rates, measured_ns = measured_decode(report)
    measured_tokens = report["generated_tokens"] * len(rates)
    start = host_timestamp(report.get("started_at"))
    end = host_timestamp(report.get("completed_at"))
    if start and end and utc_key(end) < utc_key(start):
        end = None
    identity = ("run_id", "hardware_fingerprint", "collector_commit", "environment_hash",
                "backend", "model_sha256", "runtime_sha256", "context_tokens",
                "generated_tokens", "warmup_decode_ms")
    return {
        "schema": "native-decode-scorecard-v1",
        **{key: report[key] for key in identity},
        "device": report.get("device"),
        "system_id": report.get("system_id"),
        "os": platform_name(report.get("os")),
        "arch": "386" if report.get("arch") == "386" else platform_name(report.get("arch")),
        "started_at": start,
        "completed_at": end,
        "samples": len(rates),
        "power_thermals": thermal_summary(report),
        "inference_sustained": {
            "measured_decode_ns": measured_ns,
            "measured_tokens": measured_tokens,
            "aggregate_decode_tok_s": measured_tokens * 1e9 / measured_ns,
            "decode_tok_s_p50_after_throttle": percentile(rates, 50),
            "decode_tok_s_p95_after_throttle": percentile(rates, 95),
            "ttft_ms_p50_after_throttle": None,
            "ttft_ms_p95_after_throttle": None,
        },
    }


if __name__ == "__main__":
    json.dump(decode_scorecard(json.load(sys.stdin)), sys.stdout, allow_nan=False)
