"""Best-effort Linux diagnostics, separate from metered scorecard readings."""
from __future__ import annotations

import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def fields(path: Path, key: str) -> list[str]:
    try:
        for line in path.read_text(encoding="ascii").splitlines():
            parts = line.split()
            if parts and parts[0] == key:
                return parts[1:]
    except (OSError, UnicodeError):
        return []  # Optional procfs readings may disappear between samples.
    return []


def counters(root: Path) -> tuple[int, int] | None:
    # Guest times are already included in user and nice.
    values = fields(root / "proc/stat", "cpu")[:8]
    if len(values) < 5 or not all(v.isdecimal() for v in values):
        return None
    ticks = list(map(int, values))
    return sum(ticks), ticks[3] + ticks[4]


def sensors(root: Path, pattern: str, scale: int) -> dict[str, float]:
    result = {}
    for path in (root / "sys/class").glob(pattern):
        try:
            result[str(path.relative_to(root / "sys/class"))] = int(path.read_text()) / scale
        except (OSError, ValueError):
            continue
    return result


def sample(root: Path, previous, pid: str = "self"):
    current = counters(root)
    busy = None
    if previous and current:
        elapsed = current[0] - previous[0]
        idle = current[1] - previous[1]
        if elapsed > 0 and 0 <= idle <= elapsed:
            busy = 100 * (elapsed - idle) / elapsed
    rss = fields(root / "proc" / pid / "status", "VmRSS:")
    kib = int(rss[0]) if len(rss) == 2 and rss[0].isdecimal() and rss[1] == "kB" else None
    return current, {
        "unix_ns": time.time_ns(),
        "host_cpu_busy_pct": busy,
        "rss_source": "soak" if pid == "self" else "server",
        "rss_kib": kib,
        "thermal_c": sensors(root, "thermal/thermal_zone*/temp", 1000),
        "sensor_w": sensors(root, "hwmon/hwmon*/power*_input", 1_000_000),
    }


@contextmanager
def record(dest: Path, enabled: bool, server_pid: str = ""):
    stop = threading.Event()
    path = dest / "linux-telemetry.jsonl"
    pid = server_pid if server_pid.isascii() and server_pid.isdecimal() else "self"

    def collect():
        previous = None
        try:
            with path.open("w", encoding="utf-8") as output:
                while True:
                    previous, row = sample(Path("/"), previous, pid)
                    print(json.dumps(row), file=output, flush=True)
                    if stop.wait(1):
                        break
        except OSError as exc:
            print(f"Linux telemetry unavailable: {exc}", file=sys.stderr)

    if not enabled or sys.platform != "linux":
        yield
        return
    worker = threading.Thread(target=collect, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
