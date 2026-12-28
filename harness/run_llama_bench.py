#!/usr/bin/env python3
"""Invoke llama-bench (native or OCI) and write llama-bench.json.

Never invent tok/s. If the binary is missing, write a not_run stub
(or fail when --require-bench). OCI devices follow the requested backend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path(__file__).resolve().parent
sys.path.insert(0, str(HARNESS))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore


def load_yaml(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise SystemExit("PyYAML is not installed; pip install -r requirements.txt")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a mapping")
    return data


def load_pack(pack_dir: Path) -> dict[str, Any]:
    pack_yaml = pack_dir / "pack.yaml"
    if not pack_yaml.exists():
        raise SystemExit(f"pack.yaml not found in {pack_dir}")
    return load_yaml(pack_yaml)


# Use the same llama.cpp selectors as Host internal/certmeasure.
DEVICES = {
    "cuda-jetson": "CUDA0",
    "cuda-sm87": "CUDA0",
    "hip-rocm": "ROCm0",
    "llama-cpp-vulkan": "Vulkan0",
    "metal": "MTL0",
    "llama-cpp-cpu": "none",
}


def accelerator_failure(backend: str, raw: Any) -> str | None:
    """Check every reported benchmark cell against the assigned accelerator."""
    expected = DEVICES.get(backend)
    if expected is None:
        return "unsupported_benchmark_runner"
    rows = raw.get("results", [raw]) if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        return "cpu_measurement_missing" if expected == "none" else "accelerator_measurement_missing"
    for row in rows:
        if expected == "none":
            if not isinstance(row, dict) or row.get("devices") != "none":
                return "cpu_device_mismatch"
            if type(row.get("n_gpu_layers")) is not int or row["n_gpu_layers"] != 0:
                return "cpu_offload_mismatch"
            continue
        if not isinstance(row, dict) or row.get("devices") != expected:
            return "accelerator_device_mismatch"
        layers = row.get("n_gpu_layers")
        if type(layers) is not int or layers <= 0:
            return "accelerator_offload_missing"
    return None


def pack_bench_args(pack: dict[str, Any]) -> list[str]:
    prefill = pack.get("prefill_tokens") or [512, 2048]
    if isinstance(prefill, list):
        p_arg = ",".join(str(int(x)) for x in prefill)
    else:
        p_arg = str(prefill)
    n_arg = str(int(pack.get("gen_tokens") or 128))
    r_arg = str(int(pack.get("reps") or 5))
    layers = 0 if pack.get("backend") == "llama-cpp-cpu" else int(pack.get("ngl") or 99)
    ngl = str(layers)
    args = [
        "-p",
        p_arg,
        "-n",
        n_arg,
        "-r",
        r_arg,
        "-ngl",
        ngl,
        "--output-format",
        "json",
    ]
    device = DEVICES.get(pack.get("backend"))
    if device:
        args.extend(["-dev", device])
    if layers and pack.get("flash_attn", True):
        args.extend(["-fa", "1"])
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def executable_hash(path: Path) -> str | None:
    try:
        return sha256_file(path)
    except OSError:
        # Execute-only installations can still run without a readable binary.
        return None


def find_llama_bench(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() and os.access(explicit, os.X_OK) else None
    env = os.environ.get("LLAMA_BENCH") or os.environ.get("HM_LLAMA_BENCH")
    if env:
        path = Path(env)
        if path.is_file() and os.access(path, os.X_OK):
            return path
    bin_dir = os.environ.get("LLAMA_BIN_DIR") or os.environ.get("HM_LLAMA_BIN_DIR")
    candidates: list[Path] = []
    if bin_dir:
        candidates.append(Path(bin_dir) / "llama-bench")
    which = shutil.which("llama-bench")
    if which:
        candidates.append(Path(which))
    candidates.extend(
        [
            ROOT / ".cache" / "llama.cpp" / "build-sm87" / "bin" / "llama-bench",
            Path("/opt/hypermesh/bin/llama-bench"),
        ]
    )
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def not_run_payload(reason: str) -> dict[str, Any]:
    return {"status": "not_run", "reason": reason, "results": []}


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _parse_bench_stdout(text: str) -> Any:
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        if start < 0:
            start = text.find("{")
        if start >= 0:
            try:
                return json.loads(text[start:])
            except json.JSONDecodeError:
                return None
        return None


def run_native(
    binary: Path,
    *,
    model_path: Path,
    pack: dict[str, Any],
    extra_args: list[str] | None = None,
    timeout_s: int = 3600,
) -> tuple[int, Any, str]:
    cmd = [str(binary), "-m", str(model_path), *pack_bench_args(pack)]
    if extra_args:
        cmd.extend(extra_args)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, None, str(exc)
    parsed = _parse_bench_stdout(proc.stdout or "")
    err = (proc.stderr or "").strip()
    return proc.returncode, parsed, err


def run_oci(
    image: str,
    *,
    model_path: Path,
    pack: dict[str, Any],
    models_dir: Path,
    extra_args: list[str] | None = None,
    timeout_s: int = 3600,
    require_bench: bool = True,
) -> tuple[int, Any, str]:
    devices = {
        "cuda-jetson": ["--runtime=nvidia"],
        "cuda-sm87": ["--runtime=nvidia"],
        "llama-cpp-cpu": [],
        "llama-cpp-vulkan": ["--device=/dev/dri"],
        "hip-rocm": ["--device=/dev/dri", "--device=/dev/kfd"],
    }.get(pack.get("backend", "cuda-jetson"))
    if devices is None:
        print("warning: unrecognized backend, using the existing NVIDIA OCI profile", file=sys.stderr)
        devices = ["--runtime=nvidia"]
    if not shutil.which("docker"):
        return 1, None, "docker not found"
    try:
        rel = model_path.resolve().relative_to(models_dir.resolve())
        container_model = f"/models/{rel.as_posix()}"
        mount = f"{models_dir.resolve()}:/models:ro"
    except ValueError:
        container_model = "/models/model.gguf"
        mount = f"{model_path.resolve()}:{container_model}:ro"
    cmd = [
        "docker",
        "run",
        "--rm",
        *devices,
        "--network=none" if pack.get("isolate_network") else "--network=host",
        "--entrypoint=/bin/sh",
        "-v",
        mount,
        "-e",
        f"REQUIRE_BENCH={'1' if require_bench else '0'}",
        "--",
        image,
        "-c",
        'exec "${LLAMA_BIN_DIR:+${LLAMA_BIN_DIR}/}llama-bench" "$@"',
        "llama-bench",
        "-m",
        container_model,
        *pack_bench_args(pack),
    ]
    if extra_args:
        cmd.extend(extra_args)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, None, str(exc)
    parsed = _parse_bench_stdout(proc.stdout or "")
    err = (proc.stderr or "").strip()
    return proc.returncode, parsed, err


def inspect_image_digest(image: str) -> str | None:
    """Select a digest from the requested repository before docker run."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*(?:@sha256:[a-f0-9]{64})?", image):
        return None
    if not shutil.which("docker"):
        return None
    ref, _, pin = image.partition("@")
    repo = ref.rsplit(":", 1)[0] if ":" in ref.split("/")[-1] else ref
    inspect = ["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", "--", image]
    try:
        proc = subprocess.run(inspect, capture_output=True, text=True, check=False)
        if proc.returncode:
            # Preserve docker run's pull-if-missing behavior on a cold host.
            pull = subprocess.run(["docker", "pull", "--", image], capture_output=True, check=False)
            if pull.returncode:
                return None
            proc = subprocess.run(inspect, capture_output=True, text=True, check=False)
        refs = json.loads(proc.stdout) if not proc.returncode else None
    except (OSError, ValueError):
        return None
    if not isinstance(refs, list):
        return None
    matches = set()
    for candidate in refs:
        if not isinstance(candidate, str):
            continue
        name, _, digest = candidate.partition("@")
        if name == repo and (not pin or pin == digest) and re.fullmatch("sha256:[0-9a-f]{64}", digest):
            matches.add(candidate)
    return matches.pop() if len(matches) == 1 else None


def run_llama_bench(
    *,
    out_path: Path,
    pack: dict[str, Any],
    model_path: Path | None = None,
    binary: Path | None = None,
    image: str | None = None,
    models_dir: Path | None = None,
    stub: bool = False,
    require_bench: bool = False,
    extra_args: list[str] | None = None,
    runner_identity: dict[str, str] | None = None,
) -> dict[str, Any]:
    if stub:
        payload = not_run_payload("stub; llama-bench not invoked")
        write_json(out_path, payload)
        return payload

    if image:
        if model_path is None or models_dir is None:
            payload = not_run_payload("oci loader needs --model and --models-dir")
            write_json(out_path, payload)
            if require_bench:
                raise SystemExit("llama-bench oci run missing model/models-dir")
            return payload
        resolved = inspect_image_digest(image)
        code, parsed, err = run_oci(
            resolved or image,
            model_path=model_path,
            pack=pack,
            models_dir=models_dir,
            extra_args=extra_args,
            require_bench=require_bench,
        )
        if code == 0 and parsed is not None:
            if runner_identity is not None:
                runner_identity["image_ref"] = image
                if resolved:
                    runner_identity["image_hash"] = resolved
            write_json(out_path, parsed)
            return parsed if isinstance(parsed, dict) else {"results": parsed}
        reason = err or f"oci llama-bench exited {code} with non-JSON stdout"
        payload = not_run_payload(reason)
        write_json(out_path, payload)
        if require_bench:
            raise SystemExit(reason)
        return payload

    bench = find_llama_bench(binary)
    if bench is None or model_path is None or not model_path.is_file():
        reason = (
            "llama-bench binary missing"
            if bench is None
            else f"model file missing: {model_path}"
        )
        payload = not_run_payload(reason)
        write_json(out_path, payload)
        if require_bench:
            raise SystemExit(reason)
        return payload

    bench = bench.resolve()
    before = executable_hash(bench) if runner_identity is not None else None
    code, parsed, err = run_native(
        bench, model_path=model_path, pack=pack, extra_args=extra_args
    )
    if code == 0 and parsed is not None:
        if runner_identity is not None and before and before == executable_hash(bench):
            runner_identity["executable_sha256"] = before
        write_json(out_path, parsed)
        return parsed if isinstance(parsed, dict) else {"results": parsed}
    reason = err or f"llama-bench exited {code} with non-JSON stdout"
    payload = not_run_payload(reason)
    write_json(out_path, payload)
    if require_bench:
        raise SystemExit(reason)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=ROOT / "packs" / "thin-v1")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--image", default=os.environ.get("HM_IMAGE_DIGEST") or None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--require-bench", action="store_true")
    args = parser.parse_args(argv)
    pack = load_pack(args.pack)
    models_dir = args.models_dir
    if models_dir is None and args.model is not None:
        models_dir = args.model.parent
    try:
        run_llama_bench(
            out_path=args.out,
            pack=pack,
            model_path=args.model,
            binary=args.binary,
            image=args.image,
            models_dir=models_dir,
            stub=args.stub,
            require_bench=args.require_bench,
        )
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 1
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
