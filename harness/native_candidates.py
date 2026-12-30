"""Find possible native GGUF matrix rows without changing their status."""
import csv
import json
from pathlib import Path
import sys

from harness.native_decode import decode_scorecard

MATRIX = Path(__file__).resolve().parents[1] / "catalog" / "matrix.csv"
BACKENDS = {"cpu": "llama-cpp-cpu", "cuda": "cuda-jetson", "hip": "hip-rocm",
            "metal": "metal", "vulkan": "llama-cpp-vulkan"}


def candidates(card, rows):
    system = card.get("system_id")
    backend = BACKENDS.get(card["backend"])
    digest = card["model_sha256"]
    if not system or not backend or not digest:
        return []
    return [row for row in rows
            if row["system"] == system and row["backend"] == backend
            and row["loader"] == "gguf" and row["task"] == "chat"
            and row["sha256"] == digest and row["context"] == str(card["context_tokens"])]


if __name__ == "__main__":
    summary = decode_scorecard(json.load(sys.stdin))
    with MATRIX.open(newline="", encoding="utf-8") as source:
        matches = candidates(summary, csv.DictReader(source))
    json.dump({"scorecard": summary, "candidates": matches}, sys.stdout, allow_nan=False)
