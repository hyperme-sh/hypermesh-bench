"""Expand class-specific benchmark candidates. No row grants publication."""
import csv
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
BATCH = yaml.safe_load((ROOT / "models/agx64-batch12.yaml").read_text())["models"]
DEVKIT = {m["id"]: m for m in yaml.safe_load((ROOT / "models/devkit-gguf.yaml").read_text())["models"]}
J4012 = yaml.safe_load((ROOT / "models/j4012.yaml").read_text())["models"]
CPU = "llama-cpp-cpu"
VK = "llama-cpp-vulkan"
CUDA = "cuda-jetson"
TARGETS = {
    "jetson-agx-orin": ("agx-large", [CUDA]),
    "seeed-j4012": ("nx-volume", [CUDA]),
    "thor": ("thor", [CUDA]),
    "amd-ryzen-ai-max-395": ("amd-halo-vulkan-lab", [VK, "hip-rocm"]),
    "amd-ryzen-ai-max-495": ("amd-halo-vulkan-lab", [VK, "hip-rocm"]),
    "apple-silicon": ("darwin-arm64-lab", ["metal"]),
    "radxa-rock-5": ("", [CPU]),
    "radxa-rock-5-itx-plus": ("", [CPU, VK]),
    "radxa-orion-o6n": ("", [CPU]),
    "renesas-rz-v2h": ("", [CPU]),
    "radxa-dragon-q8b": ("", [CPU, VK]),
}
SPECIAL = {
    ("renesas-rz-v2h", "drp-ai"): {"classification": ["resnet50", "mobilenetv2"],
        "detection": ["yolov8n", "yolo11n"], "ocr": ["ocr"]},
    ("radxa-rock-5-itx-plus", "rkllm"): {"chat": ["qwen2.5-0.5b", "qwen2.5-3b", "qwen3-vl-2b"]},
    ("radxa-rock-5-itx-plus", "rknn"): {"speech": ["whisper-base"], "embedding": ["clip"],
        "detection": ["yolov8n"], "vision-encoder": ["qwen3-vl-2b"]},
    ("radxa-dragon-q8b", "qnn-genie"): {"chat": ["qwen2.5-0.5b", "qwen2.5-3b"]},
    ("radxa-dragon-q8b", "qnn-onnx"): {"speech": ["whisper-small"],
        "embedding": ["embed-minilm"], "detection": ["yolov8n"]},
}
FIELDS = "system plane_class backend loader task model revision sha256 size_bytes quant context power status reason".split()


def rows():
    for system, (plane, backends) in TARGETS.items():
        power = "30W-mode-2" if system == "jetson-agx-orin" else "record-on-device"
        for backend in backends:
            models = list(BATCH)
            if system == "seeed-j4012":
                models.extend(J4012)
            if backend == VK and system.startswith("amd-"):
                models.append({
                    "id": "qwen3-coder-30b-a3b-halo-q4-k-m",
                    "revision": "b17cb02dd882d5b6ab62fc777ad2995f19668350",
                    "sha256": "fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad",
                    "size_bytes": 18556689568, "quant": "Q4_K_M", "context": 32768,
                })
            if system.startswith(("radxa-dragon", "radxa-rock-5-itx", "renesas")):
                models.extend(DEVKIT["qwen2.5-" + size] for size in ("0.5b", "1.5b"))
            if system == "radxa-dragon-q8b":
                models.append(DEVKIT["qwen2.5-3b"])
            for model in models:
                for loader in (["oci", "gguf"] if backend == CUDA else ["gguf"]):
                    yield [system, "" if backend == "hip-rocm" else plane, backend, loader, "chat", model["id"],
                           model.get("revision", ""), model.get("sha256", ""), model.get("size_bytes", ""), model.get("quant", ""),
                           model.get("context", 4096), power, "skipped",
                           "signed runner pending" if model.get("revision") else "source pin pending"]
    tasks = dict(SPECIAL)
    tasks["seeed-j4012", "task-specific"] = {"speech": ["whisper-small"], "embedding": ["embed-minilm"]}
    tasks["renesas-rz-v2h", "task-specific"] = {"embedding": ["embed-minilm"]}
    for (system, backend), groups in tasks.items():
        for task, models in groups.items():
            for model in models:
                yield [system, TARGETS[system][0], backend, backend, task, model, "", "", "", "",
                       4096 if task == "chat" else "", "record-on-device", "skipped", "adapter and model pin pending"]
    for addon in ("google-coral-edge-tpu", "radxa-aicore-ax-m1", "radxa-aicore-dx-m1",
                  "radxa-aicore-dx-m1m", "radxa-aicore-sg2300x"):
        yield [addon] + [""] * 11 + ["skipped", "no compatible adapter or model"]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows())
