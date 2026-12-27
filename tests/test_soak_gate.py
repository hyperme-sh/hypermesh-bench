"""Known-host enroll plus AGX preflight. No live Jetson."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agx_facts import PASSING_FACTS, EnrolledHost  # noqa: E402
from agx_preflight import evaluate  # noqa: E402
from soak_gate import (  # noqa: E402
    KNOWN_DEVICE_ID,
    SoakRefused,
    assert_ready_for_soak,
)


class SoakGateTest(unittest.TestCase):
    def test_passing_facts_match_the_pins(self) -> None:
        report = evaluate(PASSING_FACTS)
        self.assertIs(report["ok"], True)

    def test_this_machine_is_refused(self) -> None:
        with self.assertRaises(SoakRefused) as caught:
            assert_ready_for_soak("dev-1")
        message = str(caught.exception)
        self.assertIn("AGX preflight failed closed", message)
        self.assertIn(KNOWN_DEVICE_ID, message)

    def test_enrolled_known_host_passes_when_preflight_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            enrolled = EnrolledHost(Path(tmp))
            try:
                ready = assert_ready_for_soak(None)
                self.assertEqual(ready["device_id"], KNOWN_DEVICE_ID)
                cpu = assert_ready_for_soak(None, backend="llama-cpp-cpu")
                self.assertEqual(cpu["device_id"], KNOWN_DEVICE_ID)
                self.assertIs(ready["preflight"]["ok"], True)
                with self.assertRaises(SoakRefused):
                    assert_ready_for_soak("f6124d28-772c-4f1f-8e03-1a7a17724381")
            finally:
                enrolled.close()


    def test_enrollment_and_local_hardware_select_the_job(self):
        from unittest.mock import patch
        from soak_gate import identify_system, apply_probe_facts

        cases = [
            ("Linux", "aarch64", "Orin NX", "nx-volume", "cuda-jetson"),
            ("Linux", "aarch64", "Jetson AGX Thor", "thor", "cuda-jetson"),
            ("Darwin", "arm64", "", "apple-silicon", "metal"),
            ("Linux", "x86_64", "AMD Ryzen AI Max+ 395", "amd-ryzen-ai-max-395", "hip-rocm"),
            ("Linux", "x86_64", "AMD Ryzen AI Max+ PRO 495", "amd-ryzen-ai-max-495", "llama-cpp-vulkan"),
            ("Linux", "aarch64", "Radxa ROCK 5B", "radxa-rock-5", "llama-cpp-cpu"),
            ("Linux", "aarch64", "Radxa Orion O6N", "radxa-orion-o6n", "llama-cpp-cpu"),
            ("Linux", "aarch64", "Renesas RZ/V2H EVK", "renesas-rz-v2h", "llama-cpp-cpu"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "device.json"
            state.write_text('{"device_id":"local","device_secret":"fixture"}')
            for os_name, arch, model, klass, backend in cases:
                system = identify_system(os_name, arch, model)
                with self.subTest(system=system), patch("soak_gate.local_system", return_value=system):
                    kwargs = dict(class_id=klass, backend=backend, state_path=state)
                    ready = assert_ready_for_soak("local", **kwargs)
                    probe = apply_probe_facts({"power_mode": "measured"}, ready["facts"], "local")
                    self.assertEqual(probe["power_mode"], "measured")
                    self.assertEqual(probe["class_id"], klass)
                    with self.assertRaises(SoakRefused):
                        assert_ready_for_soak("other", **kwargs)
                    extra = assert_ready_for_soak("local", **dict(kwargs, backend="experimental"))
                    self.assertTrue(extra["preflight"]["warnings"])
                    self.assertEqual(extra["facts"]["backend"], "experimental")


if __name__ == "__main__":
    unittest.main()
