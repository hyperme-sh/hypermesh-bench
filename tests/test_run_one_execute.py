#!/usr/bin/env python3
"""run_one --execute uses a real binary when present; --stub stays null."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agx_facts import EnrolledHost  # noqa: E402
from run_one import run_one  # noqa: E402
from soak_gate import SoakRefused  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "llama-bench-sample.json"


class RunOneExecuteTest(unittest.TestCase):
    def test_manifest_model_name_must_be_one_output_component(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.yaml"
            manifest.write_text(
                "first_model_id: group/model\nmodels:\n  - id: group/model\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "single output directory name"):
                run_one(
                    manifest_path=manifest,
                    pack_dir=ROOT / "packs" / "thin-v1",
                    model_id=None,
                    out_dir=root / "results",
                )
            self.assertFalse((root / "results").exists())

    def test_model_output_must_use_a_real_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "results"
            out.mkdir()
            target = root / "another-directory"
            target.mkdir()
            (out / "llama-3.1-8b-q4").symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "must not be a symlink"):
                run_one(
                    manifest_path=ROOT / "models" / "agx64-batch12.yaml",
                    pack_dir=ROOT / "packs" / "thin-v1",
                    model_id="llama-3.1-8b-q4",
                    out_dir=out,
                )
            self.assertEqual(list(target.iterdir()), [])

    def test_execute_refuses_when_preflight_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with self.assertRaises(SoakRefused):
                run_one(
                    manifest_path=ROOT / "models" / "agx64-batch12.yaml",
                    pack_dir=ROOT / "packs" / "thin-v1",
                    model_id="llama-3.1-8b-q4",
                    out_dir=out,
                    stub=False,
                    loader="gguf",
                    device_id="dev-not-enrolled",
                )
            self.assertFalse((out / "llama-3.1-8b-q4" / "llama-bench.json").exists())

    def test_execute_with_fake_binary_maps_prefill_not_sustained(self) -> None:
        fixture = FIXTURE.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            enrolled = EnrolledHost(Path(tmp))
            try:
                self._execute_maps(tmp, fixture)
            finally:
                enrolled.close()

    def _execute_maps(self, tmp: str, fixture: str) -> None:
            fake = Path(tmp) / "llama-bench"
            fake.write_text(
                "#!/bin/sh\ncat <<'EOF'\n" + fixture + "\nEOF\n",
                encoding="utf-8",
            )
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            model = Path(tmp) / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
            model.write_bytes(b"not-a-real-gguf")
            out = Path(tmp) / "out"
            path = run_one(
                manifest_path=ROOT / "models" / "agx64-batch12.yaml",
                pack_dir=ROOT / "packs" / "thin-v1",
                model_id="llama-3.1-8b-q4",
                out_dir=out,
                stub=False,
                model_path=model,
                models_dir=Path(tmp),
                binary=fake,
            )
            card = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                card["identity"]["executable_sha256"], hashlib.sha256(fake.read_bytes()).hexdigest()
            )
            inf = card["inference_sustained"]
            self.assertEqual(inf["prefill_tok_s_p50"], 210.5)
            self.assertEqual(inf["peak_vs_sustained"]["peak_decode_tok_s"], 42.0)
            self.assertIsNone(inf["decode_tok_s_p50_after_throttle"])
            self.assertIsNone(inf["ttft_ms_p50_after_throttle"])
            self.assertIsNot(card["run"]["passed"], True)
            self.assertEqual(card["host"]["jetpack_l4t"], "R39.2.1")
            self.assertEqual(card["host"]["cuda"], "13.2.1")
            self.assertEqual(card["host"]["nvpmodel_id"], 2)
            self.assertIs(card["host"]["jetson_clocks"], False)
            self.assertEqual(card["run"]["device_id"], "a6400000-0640-4000-8000-000000000001")

    def test_oci_without_image_never_uses_native_binary(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp, patch(
            "run_one.assert_ready_for_soak", return_value={"device_id": "fixture"}
        ), patch("run_one.run_llama_bench") as bench:
            with self.assertRaisesRegex(SystemExit, "requires an image"):
                run_one(
                    manifest_path=ROOT / "models" / "agx64-batch12.yaml",
                    pack_dir=ROOT / "packs" / "thin-v1",
                    model_id=None, out_dir=Path(tmp), stub=False, loader="oci",
                    binary=Path(tmp) / "llama-bench",
                )
            bench.assert_not_called()

    def test_execute_without_binary_writes_not_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            enrolled = EnrolledHost(Path(tmp))
            try:
                self._execute_without_binary(tmp)
            finally:
                enrolled.close()

    def _execute_without_binary(self, tmp: str) -> None:
            env_bin = os.environ.pop("LLAMA_BENCH", None)
            env_dir = os.environ.pop("LLAMA_BIN_DIR", None)
            try:
                path = run_one(
                    manifest_path=ROOT / "models" / "agx64-batch12.yaml",
                    pack_dir=ROOT / "packs" / "thin-v1",
                    model_id="llama-3.1-8b-q4",
                    out_dir=Path(tmp) / "out",
                    stub=False,
                    loader="gguf",
                )
            finally:
                if env_bin is not None:
                    os.environ["LLAMA_BENCH"] = env_bin
                if env_dir is not None:
                    os.environ["LLAMA_BIN_DIR"] = env_dir
            dest = Path(tmp) / "out" / "llama-3.1-8b-q4"
            raw = json.loads((dest / "llama-bench.json").read_text(encoding="utf-8"))
            self.assertEqual(raw["status"], "not_run")
            card = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("executable_sha256", card["identity"])
            self.assertIsNone(card["inference_sustained"]["prefill_tok_s_p50"])




class RuntimeCommandTest(unittest.TestCase):
    def test_devkit_has_no_agx_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = run_one(manifest_path=ROOT / "models/devkit-gguf.yaml",
                           pack_dir=ROOT / "packs/thin-v1", model_id="qwen2.5-3b",
                           out_dir=Path(tmp), class_id="radxa-rock-5",
                           backend="llama-cpp-cpu", host_probe={"system": "radxa-rock-5"})
            card = json.loads(path.read_text())
            self.assertEqual(card["run"]["catalog_id"], "qwen2.5-3b")
            self.assertEqual(card["host"]["sku"], "radxa-rock-5")
            self.assertIsNone(card["memory"]["advertised_ram_gib"])
            self.assertIsNone(card["memory"]["bandwidth_class"])

    def test_cpu_and_default_offload(self):
        from run_llama_bench import pack_bench_args

        for backend, expected in (("llama-cpp-cpu", "0"), ("cuda-jetson", "99")):
            args = pack_bench_args({"backend": backend, "ngl": 0})
            self.assertEqual(args[args.index("-ngl") + 1], expected)

    def test_llama_device_selection(self):
        from run_llama_bench import pack_bench_args

        for backend, device in (("cuda-jetson", "CUDA0"), ("cuda-sm87", "CUDA0"),
                                ("hip-rocm", "ROCm0"), ("llama-cpp-vulkan", "Vulkan0"),
                                ("metal", "MTL0"), ("llama-cpp-cpu", "none")):
            with self.subTest(backend=backend):
                args = pack_bench_args({"backend": backend})
                self.assertEqual(args[args.index("-dev") + 1], device)
                self.assertEqual(args[args.index("-ngl") + 1], "0" if device == "none" else "99")

    def test_image_inspection_ignores_options(self):
        from unittest.mock import patch
        from run_llama_bench import inspect_image_digest

        with patch("run_llama_bench.subprocess.run") as run:
            self.assertIsNone(inspect_image_digest("--help"))
            run.assert_not_called()

    def test_oci_uses_inspected_digest_and_retains_channel(self):
        from unittest.mock import patch
        from run_llama_bench import run_llama_bench

        repo = "registry:5000/team/llama-runtime"
        channel = repo + ":latest"
        digest = repo + "@sha256:" + "a" * 64
        other = "other/runtime@sha256:" + "b" * 64
        with tempfile.TemporaryDirectory() as tmp, patch(
            "run_llama_bench.shutil.which", return_value="docker"
        ), patch("run_llama_bench.subprocess.run") as inspect, patch(
            "run_llama_bench.run_oci", return_value=(0, [], "")
        ) as execute:
            inspect.return_value.returncode = 0
            for requested, refs, expected in (
                (channel, [other, digest], digest),
                (digest, [other], None),
                (channel, [digest, repo + "@sha256:" + "c" * 64], None),
            ):
                with self.subTest(requested=requested, refs=refs):
                    inspect.return_value.stdout = json.dumps(refs)
                    identity = {}
                    run_llama_bench(
                        out_path=Path(tmp) / "bench.json", pack={}, image=requested,
                        model_path=ROOT / "m", models_dir=ROOT, runner_identity=identity,
                    )
                    self.assertEqual(execute.call_args.args[0], expected or requested)
                    self.assertEqual(identity["image_ref"], requested)
                    self.assertEqual(identity.get("image_hash"), expected)

    def test_devices_and_entrypoint(self):
        from unittest.mock import patch
        from run_llama_bench import run_oci

        with patch("run_llama_bench.shutil.which", return_value="docker"), patch(
            "run_llama_bench.subprocess.run"
        ) as run:
            run.return_value.stdout = "[]"
            for backend, flags in (
                ("cuda-jetson", ["--runtime=nvidia"]),
                ("experimental", ["--runtime=nvidia"]),
                ("llama-cpp-cpu", []),
                ("llama-cpp-vulkan", ["--device=/dev/dri"]),
                ("hip-rocm", ["--device=/dev/dri", "--device=/dev/kfd"]),
            ):
                run_oci("image", model_path=ROOT / "m", models_dir=ROOT,
                        pack={"backend": backend, "ngl": 99})
                cmd = run.call_args.args[0]
                self.assertEqual(cmd[3:cmd.index("--network=host")], flags)
                self.assertIn("--entrypoint=/bin/sh", cmd[:cmd.index("image")])
                self.assertNotIn("--pull=never", cmd)
                self.assertIn("LLAMA_BIN_DIR", cmd[cmd.index("-c") + 1])
                self.assertEqual(cmd[cmd.index("-ngl") + 1],
                                 "0" if backend == "llama-cpp-cpu" else "99")
            run_oci("image", model_path=ROOT.parent / "m", models_dir=ROOT,
                    pack={"backend": "hip-rocm", "isolate_network": True})
            cmd = run.call_args.args[0]
            self.assertIn("--network=none", cmd)
            self.assertIn(f"{ROOT.parent}/m:/models/model.gguf:ro", cmd)


if __name__ == "__main__":
    unittest.main()
