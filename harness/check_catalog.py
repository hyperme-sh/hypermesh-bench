#!/usr/bin/env python3
"""Lint the AGX batch-12 pins and Product-2 catalog.

Refuses TBD hashes, invented tok/s on catalog scorecards, and a sellable
row that is not status=certified. Does not download weights.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
MEASURED_KEYS = (
    "usable_ram_gib",
    "ram_after_load_gib",
    "context_fit_no_swap",
    "ttft_ms_p50_after_throttle",
    "ttft_ms_p95_after_throttle",
    "decode_tok_s_p50_after_throttle",
    "decode_tok_s_p95_after_throttle",
    "prefill_tok_s_p50",
    "wall_watts_idle",
    "wall_watts_load",
    "tokens_per_kwh",
    "image_hash",
    "artifact_hash",
    "passed",
)


def load_yaml(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise SystemExit("PyYAML is not installed; pip install -r requirements.txt")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a mapping")
    return data


def check_batch(path: Path) -> list[str]:
    errors: list[str] = []
    manifest = load_yaml(path)
    models = list(manifest.get("models") or [])
    if len(models) != 12:
        errors.append(f"{path}: expected 12 models, got {len(models)}")
    seen: set[str] = set()
    for row in models:
        mid = row.get("id")
        if not mid:
            errors.append(f"{path}: model row missing id")
            continue
        if mid in seen:
            errors.append(f"{path}: duplicate model id {mid}")
        seen.add(mid)
        sha = row.get("sha256")
        if not isinstance(sha, str) or not SHA256_RE.match(sha):
            errors.append(f"{path}: {mid}: sha256 must be 64 hex (got {sha!r})")
        if sha in ("TBD", "<pin>", None, ""):
            errors.append(f"{path}: {mid}: sha256 is unpinned")
        revision = str(row.get("revision") or "")
        if not re.fullmatch("[0-9a-f]{40}", revision) or f"/resolve/{revision}/" not in str(row.get("url") or ""):
            print(f"warning: {path}: {mid}: missing immutable source revision", file=sys.stderr)
        if not row.get("url"):
            errors.append(f"{path}: {mid}: missing url")
        if not row.get("file"):
            errors.append(f"{path}: {mid}: missing file")
        size = row.get("size_bytes")
        if size is not None and (not isinstance(size, int) or size <= 0):
            errors.append(f"{path}: {mid}: size_bytes must be a positive int")
    first = manifest.get("first_model_id")
    if first != "llama-3.1-8b-q4":
        errors.append(f"{path}: first_model_id must be llama-3.1-8b-q4")
    return errors


def certified_errors(row: dict[str, Any], card: dict[str, Any]) -> list[str]:
    """Validate the published envelope against its specific catalog assignment."""
    errors = []
    for key in ("class_id", "catalog_id", "backend", "loader"):
        if not row.get(key) or row[key] != card.get(key):
            errors.append(f"mismatched {key}")
    if (row.get("certified") is not True or row.get("visibility") != "listed"
            or card.get("passed") is not True or card.get("stub") is not False
            or card.get("unexpected_restart") is not False or card.get("oom") is not False):
        errors.append("requires a clean physical pass")
    if card.get("artifact_hash") != (row.get("artifact") or {}).get("sha256"):
        errors.append("model hash mismatch")
    image = card.get("image_hash")
    if (not isinstance(image, str) or image != row.get("runtime_digest")
            or not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image)):
        errors.append("runtime digest mismatch")
    profile = row.get("power_profile")
    if not isinstance(profile, dict) or not profile or card.get("power_profile") != profile:
        errors.append("mismatched power profile")
    if card.get("power_method") != "wall_meter" or not card.get("thermal_method"):
        errors.append("missing measurement method")
    for key in ("usable_ram_gib", "ram_after_load_gib", "wall_watts_load", "junction_c_max",
                "ttft_ms_p50_after_throttle", "ttft_ms_p95_after_throttle",
                "decode_tok_s_p50_after_throttle", "decode_tok_s_p95_after_throttle"):
        value = card.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            errors.append(f"missing measurement {key}")
    for key, minimum in (("hot_window_s", 600), ("context_fit_no_swap", row.get("advertised_context"))):
        value = card.get(key)
        if type(value) is not int or type(minimum) is not int or minimum <= 0 or value < minimum:
            errors.append(f"insufficient {key}")
    return errors


def check_catalog(path: Path, batch: dict[str, Any] | None = None) -> list[str]:
    errors: list[str] = []
    catalog = load_yaml(path)
    if catalog.get("class_id") != "fyber-agx-orin-64gb":
        errors.append(f"{path}: class_id must be fyber-agx-orin-64gb")
    if catalog.get("product") != 2:
        errors.append(f"{path}: product must be 2 (Full Model catalog)")
    sell = str(catalog.get("sell_rule") or "").lower()
    if "certified" not in sell:
        errors.append(f"{path}: sell_rule must require status=certified")
    rows = list(catalog.get("rows") or [])
    if len(rows) != 12:
        errors.append(f"{path}: expected 12 catalog rows, got {len(rows)}")
    if catalog.get("first_catalog_id") != "llama-3.1-8b-q4":
        errors.append(f"{path}: first_catalog_id must be llama-3.1-8b-q4")
    if not rows:
        return errors

    first = rows[0]
    if first.get("catalog_id") != "llama-3.1-8b-q4":
        errors.append(f"{path}: first row must be llama-3.1-8b-q4")
    if first.get("advertised_context") != 4096:
        errors.append(f"{path}: llama-3.1-8b-q4 advertised_context must start at 4096")
    notes = str(first.get("advertised_context_notes") or "")
    if "usable_ram" not in notes:
        errors.append(f"{path}: llama-3.1-8b-q4 must document usable_ram for ctx")
    power = first.get("power_profile") or {}
    if power.get("nvpmodel_id") != 2 or power.get("watts") != 30:
        errors.append(f"{path}: llama-3.1-8b-q4 power_profile must be 30W / nvpmodel 2")
    loaders = first.get("loaders") or []
    if "oci" not in loaders or "gguf" not in loaders:
        errors.append(f"{path}: llama-3.1-8b-q4 loaders must include oci and gguf")
    if first.get("backend") != "cuda-jetson":
        errors.append(f"{path}: llama-3.1-8b-q4 backend must be cuda-jetson")

    batch_by_id: dict[str, dict[str, Any]] = {}
    if batch:
        for row in batch.get("models") or []:
            if row.get("id"):
                batch_by_id[str(row["id"])] = row

    seen: set[str] = set()
    for row in rows:
        cid = row.get("catalog_id")
        if not cid:
            errors.append(f"{path}: row missing catalog_id")
            continue
        if cid in seen:
            errors.append(f"{path}: duplicate catalog_id {cid}")
        seen.add(cid)
        status = row.get("status")
        if status not in ("soak_pending", "certified", "rejected", "candidate"):
            errors.append(f"{path}: {cid}: invalid status {status!r}")
        if status != "certified" and row.get("visibility") == "listed":
            errors.append(f"{path}: {cid}: must not be listed unless certified")
        if status != "certified" and row.get("certified") is True:
            errors.append(f"{path}: {cid}: certified=true requires status=certified")
        artifact = row.get("artifact") or {}
        sha = artifact.get("sha256")
        if not isinstance(sha, str) or not SHA256_RE.match(sha):
            errors.append(f"{path}: {cid}: artifact.sha256 must be 64 hex")
        scorecard = row.get("scorecard") or {}
        if status == "certified":
            # The catalog sell_rule requires measured, pinned envelopes.
            # Advisory compatibility diagnostics never grant certification.
            errors.extend(f"{path}: {cid}: {msg}" for msg in certified_errors(row, scorecard))
        if row.get("class_id") != catalog.get("class_id"):
            print(f"warning: {path}: {cid}: mismatched catalog class", file=sys.stderr)
        for key in (() if status == "certified" else MEASURED_KEYS):
            if key in scorecard and scorecard[key] is not None:
                errors.append(
                    f"{path}: {cid}: scorecard.{key} must be null until measured "
                    f"(got {scorecard[key]!r})"
                )
        if cid in batch_by_id:
            bsha = batch_by_id[cid].get("sha256")
            if bsha and sha and bsha != sha:
                errors.append(f"{path}: {cid}: catalog sha256 != batch-12 pin")
        if cid != "llama-3.1-8b-q4" and status == "soak_pending":
            errors.append(
                f"{path}: {cid}: only llama-3.1-8b-q4 is soak_pending; others are candidate"
            )
        if cid != "llama-3.1-8b-q4" and status not in ("candidate", "certified", "rejected"):
            errors.append(f"{path}: {cid}: expected candidate until soaked")

    if "llama-3.1-8b-q4" not in seen:
        errors.append(f"{path}: missing required catalog_id llama-3.1-8b-q4")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "models" / "agx64-batch12.yaml",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=ROOT / "catalog" / "agx64.yaml",
    )
    args = parser.parse_args(argv)

    errors = check_batch(args.manifest)
    batch = load_yaml(args.manifest) if args.manifest.is_file() else None
    errors.extend(check_catalog(args.catalog, batch))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("ok: batch-12 pins + catalog/agx64.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
