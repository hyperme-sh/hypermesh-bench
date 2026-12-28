#!/usr/bin/env python3
"""Validate a certification scorecard against the JSON Schema.

Default: schema only (Phase 0 null scorecards must pass).
--path-b: enroll rules from docs/SCORECARD.md (loader-specific runtime identity).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

try:
    import jsonschema
except ImportError:  # pragma: no cover
    jsonschema = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA = ROOT / "schemas" / "scorecard.schema.json"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_schema(scorecard: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    if jsonschema is None:
        return ["jsonschema is not installed; pip install -r requirements.txt"]
    validator = jsonschema.Draft202012Validator(schema)
    return [f"{list(e.path)}: {e.message}" for e in validator.iter_errors(scorecard)]


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != "" and value != "TBD"


def matrix_diagnostics(scorecard: dict[str, Any]) -> list[str]:
    """Report matrix eligibility separately from Path B measurements."""
    errors: list[str] = []
    host = scorecard.get("host") or {}
    identity = scorecard.get("identity") or {}
    inference = scorecard.get("inference_sustained") or {}
    run = scorecard.get("run") or {}
    if run.get("skip_reason") or (scorecard.get("harness") or {}).get("stub"):
        errors.append("skipped or stub run cannot qualify")
    for key in ("class_id", "device_id"):
        if not run.get(key) or run[key] != host.get(key):
            errors.append(f"run and host must agree on {key}")
    if not run.get("catalog_id") or run["catalog_id"] != identity.get("catalog_id"):
        errors.append("run and artifact must agree on catalog_id")
    if type(inference.get("hot_window_s")) is not int or inference["hot_window_s"] < 600:
        errors.append("below the thin-v1 catalog hot window of 600 seconds")
    return errors


def validate_path_b(scorecard: dict[str, Any]) -> list[str]:
    """Enroll / certification rules. Does not invent a tok/s threshold."""
    errors: list[str] = []
    identity = scorecard.get("identity") or {}
    inference = scorecard.get("inference_sustained") or {}
    peak = inference.get("peak_vs_sustained") or {}
    reliability = scorecard.get("reliability") or {}
    host = scorecard.get("host") or {}

    if host.get("loader") == "gguf":
        executable = identity.get("executable_sha256")
        if not isinstance(executable, str) or not re.fullmatch(r"[0-9a-f]{64}", executable):
            errors.append("identity.executable_sha256 must identify the native runner")
        if not _nonempty_str(identity.get("artifact_hash")):
            errors.append("identity.artifact_hash must be non-empty for loader=gguf")
    elif not _nonempty_str(identity.get("image_hash")):
        errors.append("identity.image_hash must be non-empty for OCI")
    elif host.get("loader") == "oci" and "@" not in identity["image_hash"]:
        errors.append("identity.image_hash for oci must be repo@digest, not a bare sha256")

    if host.get("power_mode") in (None, ""):
        errors.append("host.power_mode must be recorded")
    if host.get("backend") in ("cuda-jetson", "cuda-sm87") and host.get("nvpmodel_id") is None:
        errors.append("host.nvpmodel_id must be recorded")

    for warning in matrix_diagnostics(scorecard):
        print(f"warning: {warning}", file=sys.stderr)
    ttft = inference.get("ttft_ms_p50_after_throttle")
    decode = inference.get("decode_tok_s_p50_after_throttle")
    if ttft is None or decode is None:
        errors.append(
            "sustained ttft_ms_p50_after_throttle and decode_tok_s_p50_after_throttle "
            "must be measured after the hot window"
        )

    if peak.get("peak_decode_tok_s") is not None and peak.get("sustained_decode_tok_s") is None:
        errors.append("peak-only submission fails Path B")

    if reliability.get("unexpected_restart") is True:
        errors.append("unexpected reboot during soak fails Path B")

    return errors


def emit_example() -> dict[str, Any]:
    # Local import keeps check_scorecard usable if map_llama_bench is missing.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from map_llama_bench import empty_scorecard

    return empty_scorecard()


def check_file(path: Path, schema: dict[str, Any], path_b: bool) -> list[str]:
    try:
        scorecard = load_json(path)
    except json.JSONDecodeError as exc:
        return [f"{path}: invalid JSON: {exc}"]
    if not isinstance(scorecard, dict):
        return [f"{path}: scorecard must be an object"]
    errors = [f"{path}: {e}" for e in validate_schema(scorecard, schema)]
    if path_b:
        errors.extend(f"{path}: {e}" for e in validate_path_b(scorecard))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecards", nargs="*", type=Path)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument(
        "--path-b",
        action="store_true",
        help="Apply Path B enroll rules (Phase 0 stubs will fail this on purpose)",
    )
    parser.add_argument(
        "--emit-example",
        action="store_true",
        help="Print a schema-valid null scorecard and exit",
    )
    args = parser.parse_args(argv)

    if args.emit_example:
        json.dump(emit_example(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    schema = load_json(args.schema)
    if not args.scorecards:
        if sys.stdin.isatty():
            parser.error("pass scorecard paths, stdin, or --emit-example")
        try:
            scorecard = json.load(sys.stdin)
        except json.JSONDecodeError as exc:
            print(f"stdin: invalid JSON: {exc}", file=sys.stderr)
            return 1
        errors = validate_schema(scorecard, schema)
        if args.path_b:
            errors.extend(validate_path_b(scorecard))
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        print("ok (stdin)")
        return 0

    all_errors: list[str] = []
    for path in args.scorecards:
        all_errors.extend(check_file(path, schema, args.path_b))

    if all_errors:
        print("\n".join(all_errors), file=sys.stderr)
        return 1
    print(f"ok ({len(args.scorecards)} scorecard(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
