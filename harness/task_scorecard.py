"""Reduce measured task counters without producing or publishing an approval."""
import json
import sys

from harness.fleet_observation import observation

TASKS = {
    "classification": "vision",
    "detection": "vision",
    "ocr": "vision",
    "whisper": "speech",
    "embedding": "embedding",
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def quality(kind, samples):
    """Pool raw counters so different batch sizes receive their actual weight."""
    def total(key, *, bounded=False):
        result = 0
        for sample in samples:
            value = sample[key]
            if type(value) is not int or value < 0 or (bounded and value > sample["count"]):
                raise ValueError(f"invalid {key}")
            result += value
        return result

    if kind == "detection":
        matched = total("true_positives")
        return {
            "precision": ratio(matched, matched + total("false_positives")),
            "recall": ratio(matched, matched + total("false_negatives")),
        }
    if kind == "classification":
        return {"top1_accuracy": ratio(total("correct", bounded=True), total("count"))}
    if kind == "embedding":
        return {"retrieval_hit_rate_at_1": ratio(total("hits_at_1", bounded=True), total("count"))}
    unit = "character" if kind == "ocr" else "word"
    errors = total("substitutions") + total("insertions") + total("deletions")
    return {unit + "_error_rate": ratio(errors, total("reference_" + unit + "s"))}


def task_scorecard(card, window):
    kind = window["workload"]
    if TASKS.get(kind) != window["task"]:
        raise ValueError("workload differs from observed task")
    measured = observation(card, window)
    samples = window["samples"]
    return {
        "schema": "task-scorecard-v1",
        "run_id": measured["run_id"],
        "catalog_id": card["run"]["catalog_id"],
        "device_id": card["run"]["device_id"],
        "class_id": card["run"]["class_id"],
        "identity": card["identity"],
        "backend": measured["backend"],
        "runner_version": measured["runner_version"],
        "task": window["task"],
        "workload": kind,
        "sample_ms": measured["sample_ms"],
        "samples": measured["samples"],
        "throughput": {measured["metric"]: measured["rate"]},
        "quality": quality(kind, samples),
    }


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    json.dump(task_scorecard(payload["scorecard"], payload["window"]), sys.stdout, allow_nan=False)
