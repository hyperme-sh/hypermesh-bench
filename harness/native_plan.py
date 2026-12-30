"""Prepare native measurement inputs from the matrix without executing them."""
import argparse
import csv
import json
import sys

from harness.native_candidates import BACKENDS, MATRIX


def plan(rows, system=None):
    names = {matrix: host for host, matrix in BACKENDS.items()}
    for row in rows:
        if system is not None and row["system"] != system:
            continue
        backend = names.get(row["backend"])
        if (not backend or row["loader"] != "gguf" or row["task"] != "chat"
                or not row["sha256"] or not row["revision"]):
            continue
        yield {
            "row": row,
            "wrapper_args": ["--sustained", backend, row["context"]],
            "model_sha256": row["sha256"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", help="Host benchmark system ID")
    args = parser.parse_args()
    with MATRIX.open(newline="", encoding="utf-8") as source:
        json.dump(list(plan(csv.DictReader(source), args.system)), sys.stdout, indent=2)
