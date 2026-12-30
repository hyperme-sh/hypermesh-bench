"""Exercise the candidate lookup for each pinned native matrix row."""
import csv
import unittest

from harness.native_candidates import MATRIX, candidate_report


class NativeMatrix(unittest.TestCase):
    def test_all_pinned_chat_loads(self):
        host_backend = {
            "cuda-jetson": "cuda",
            "llama-cpp-cpu": "cpu",
            "llama-cpp-vulkan": "vulkan",
            "hip-rocm": "hip",
            "metal": "metal",
        }
        with MATRIX.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        native = [row for row in rows if row["loader"] == "gguf"
                  and row["task"] == "chat" and row["sha256"]]
        self.assertTrue(native)
        for target in native:
            with self.subTest(system=target["system"], model=target["model"],
                              backend=target["backend"], context=target["context"]):
                card = dict(system_id=target["system"], backend=host_backend[target["backend"]],
                            model_sha256=target["sha256"], context_tokens=int(target["context"]))
                result = candidate_report(card, iter(rows))
                self.assertIn(target, result["candidates"])
                self.assertIn(card["context_tokens"], result["available_context_tokens"])
                for match in result["candidates"]:
                    for field in ("system", "backend", "loader", "task", "sha256", "context"):
                        self.assertEqual(match[field], target[field])
