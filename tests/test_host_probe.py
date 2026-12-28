#!/usr/bin/env python3
"""host_probe: nulls off-box; parse L4T when a fixture file exists."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agx_facts import EnrolledHost  # noqa: E402
from host_probe import apply_to_scorecard, collect, main as probe_main, probe_l4t  # noqa: E402
from map_llama_bench import empty_scorecard  # noqa: E402


class HostProbeTest(unittest.TestCase):
    def test_linux_profile_without_jetson_commands(self):
        with patch("host_probe.sys.platform", "linux"), patch(
            "host_probe._read_text", side_effect=lambda path: "balanced" if path.name == "platform_profile" else None
        ), patch("host_probe._run") as command:
            probe = collect(class_id="amd-ryzen-ai-max-395")
            command.assert_not_called()
            self.assertEqual(probe["power_mode"], "balanced")
            for field in ("nvpmodel_id", "jetson_clocks", "cuda", "jetpack_l4t"):
                self.assertIsNone(probe[field])

    def test_apple_active_mode_or_unknown(self):
        with patch("host_probe.sys.platform", "darwin"), patch("host_probe._run") as command:
            command.return_value = (0, " lowpowermode 0\n powermode 2\n", "")
            self.assertEqual(collect(class_id="apple-silicon")["power_mode"], "powermode=2")
            command.assert_called_once_with(["/usr/bin/pmset", "-g", "live"])
            command.return_value = (1, "", "")
            self.assertIsNone(collect(class_id="darwin-arm64-lab")["power_mode"])

    def test_nx_queries_device_mode(self):
        with patch("host_probe.probe_nvpmodel", return_value=(0, "MAXN", "raw")):
            probe = collect(class_id="nx-volume")
            self.assertEqual(probe["nvpmodel_id"], 0)
            self.assertEqual(probe["power_mode"], "MAXN")

    def test_missing_tegra_release_is_null(self) -> None:
        self.assertIsNone(probe_l4t(release_path=Path("/no/such/nv_tegra_release")))

    def test_parse_l4t_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nv_tegra_release"
            path.write_text(
                "# R36 (release), REVISION: 4.3, GCID: 0, BOARD: p3701, EABI: aarch64, DATE: fake\n",
                encoding="utf-8",
            )
            self.assertEqual(probe_l4t(release_path=path), "R36.4.3")

    def test_collect_off_box_does_not_invent(self) -> None:
        probe = collect(models_dir=Path("/tmp"), out_dir=Path("/tmp"))
        # CI is not JetPack. These stay null unless the file/binary exists.
        if not Path("/etc/nv_tegra_release").exists():
            self.assertIsNone(probe["jetpack_l4t"])
        self.assertIn("disk_free_gib", probe)
        self.assertNotIn("tok_s", probe)

    def test_apply_leaves_unmeasured_null(self) -> None:
        card = empty_scorecard()
        apply_to_scorecard(card, {"jetpack_l4t": None, "cuda": None, "device_id": "dev-1"})
        self.assertEqual(card["host"]["device_id"], "dev-1")
        self.assertEqual(card["run"]["device_id"], "dev-1")
        self.assertIsNone(card["host"]["jetpack_l4t"])

    def test_cli_fails_closed_and_does_not_write_nulls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "host_probe.json"
            code = probe_main(["--write", str(dest)])
            self.assertEqual(code, 3)
            self.assertFalse(dest.exists())

    def test_cli_records_preflight_facts_when_the_host_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            enrolled = EnrolledHost(Path(tmp))
            dest = Path(tmp) / "host_probe.json"
            try:
                code = probe_main(["--write", str(dest), "--device-id", "not-the-agx"])
                self.assertEqual(code, 3)
                self.assertFalse(dest.exists())
                code = probe_main(["--write", str(dest)])
            finally:
                enrolled.close()
            self.assertEqual(code, 0)
            probe = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(probe["jetpack_l4t"], "R39.2.1")
            self.assertEqual(probe["cuda"], "13.2.1")
            self.assertEqual(probe["nvpmodel_id"], 2)
            self.assertEqual(probe["power_mode"], "30W")
            self.assertIs(probe["jetson_clocks"], False)
            self.assertIs(probe["preflight"]["ok"], True)
            self.assertEqual(probe["device_id"], "a6400000-0640-4000-8000-000000000001")


if __name__ == "__main__":
    unittest.main()
