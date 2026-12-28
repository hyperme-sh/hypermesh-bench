import tempfile
import unittest
from pathlib import Path

from harness.linux_telemetry import record, sample


class LinuxTelemetryTest(unittest.TestCase):
    def test_host_delta_server_rss_and_sensor_units(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, data in {
                "proc/stat": "cpu  40 0 10 145 5 0 0 0 40 0",
                "proc/42/status": "VmRSS: 1234 kB",
                "sys/class/thermal/thermal_zone1/temp": "43000",
                "sys/class/hwmon/hwmon0/power1_input": "4250000",
                "sys/class/hwmon/hwmon0/power2_input": "unavailable",
            }.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(data)
            _, row = sample(root, (100, 75), "42")
            self.assertEqual(row["host_cpu_busy_pct"], 25)
            self.assertEqual(row["rss_kib"], 1234)
            self.assertEqual(list(row["thermal_c"].values()), [43])
            self.assertEqual(list(row["sensor_w"].values()), [4.25])

    def test_missing_and_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, row = sample(root, None)
            self.assertIsNone(row["host_cpu_busy_pct"])
            self.assertIsNone(row["rss_kib"])
            self.assertEqual(row["sensor_w"], {})
            with record(root, False):
                pass
            self.assertFalse(list(root.iterdir()))
