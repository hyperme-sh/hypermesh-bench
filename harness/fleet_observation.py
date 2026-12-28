"""Reduce observed post-warmup counters to a versioned Host handoff."""
import json
import math
import sys

UNITS = {
    "chat": ("tokens", "tokens_per_second"),
    "speech": ("audio_seconds", "audio_seconds_per_second"),
    "vision": ("frames", "frames_per_second"),
    "embedding": ("embeddings", "embeddings_per_second"),
}


def observation(card, window):
    """window is collector output, never the requested run configuration."""
    run = card["run"]
    if run.get("skip_reason") or run.get("passed") is not True:
        raise ValueError("failed or skipped run")
    if (window.get("stub") is not False or card["harness"].get("stub", False) is not False
            or window.get("sustained") is not True):
        raise ValueError("requires a real sustained observation")
    if not run.get("run_id") or window["run_id"] != run["run_id"]:
        raise ValueError("different run")
    task = window["task"]
    if task not in UNITS or window["unit"] != UNITS[task][0]:
        raise ValueError("unsupported task or incorrect units")
    backend, version = window["backend"], window["runner_version"]
    for field in (backend, version):
        if not isinstance(field, str) or not field.strip() or field.lower().strip() in {
            "unknown", "unsupported", "tbd", "stub", "unconfigured",
        }:
            raise ValueError("missing runner identity")
    if card["host"]["backend"] != backend:
        raise ValueError("backend mismatch")
    elapsed = 0
    total = 0
    samples = window["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("missing samples")
    for sample in samples:
        ms, count = sample["elapsed_ms"], sample["count"]
        if sample["phase"] != "measured" or type(ms) is not int or ms <= 0:
            raise ValueError("requires measured duration")
        if (type(count) not in (float, int) or not math.isfinite(count)
                or count <= 0 or (task != "speech" and type(count) is not int)):
            raise ValueError("invalid work counter")
        elapsed += ms
        total += count
    rate = total * 1000 / elapsed
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid rate")
    return {
        "schema": "fleet-observation-v1", "run_id": run["run_id"],
        "sample_ms": elapsed, "sustained": True, "samples": len(samples),
        "metric": UNITS[task][1], "rate": rate,
        "runner_version": version, "backend": backend, "passed": True, "stub": False,
    }


if __name__ == "__main__":
    data = json.load(sys.stdin)
    json.dump(observation(data["scorecard"], data["window"]), sys.stdout, allow_nan=False)
