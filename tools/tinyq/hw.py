"""Raspberry Pi hardware readings for the benchmark (temperature, clock, throttling, memory).

Adapted from my eurosat-onboard-transfer benchmark. Every reading returns None
when the file or command is missing, so the same code runs on a PC for a dry
run; such a run is then marked invalid, never silently accepted.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np

THERMAL_ZONE = Path("/sys/class/thermal/thermal_zone0/temp")
CPU_FREQ = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
CPU_GOVERNOR = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
BOARD_MODEL = Path("/proc/device-tree/model")
# The firmware throttling word is also exposed in sysfs on Raspberry Pi
# kernels; distributions without vcgencmd (Kali) may still have one of these.
THROTTLED_SYSFS = (
    Path("/sys/devices/platform/soc/soc:firmware/get_throttled"),
    Path("/sys/devices/platform/axi/axi:firmware/get_throttled"),
)
# The Pi 5 firmware throttles around 85 C; the spec rejects runs above 80 C.
MAX_TEMPERATURE_C = 80.0

THROTTLE_BITS = {
    0: "under_voltage_now", 1: "freq_capped_now", 2: "throttled_now", 3: "soft_temp_limit_now",
    16: "under_voltage_occurred", 17: "freq_capped_occurred", 18: "throttled_occurred",
    19: "soft_temp_limit_occurred",
}


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip("\x00\n ")
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    text = _read_text(path)
    try:
        return None if text is None else int(text)
    except ValueError:
        return None


def read_temperature_c() -> float | None:
    milli = _read_int(THERMAL_ZONE)
    return None if milli is None else milli / 1000


def read_cpu_freq_mhz() -> float | None:
    khz = _read_int(CPU_FREQ)
    return None if khz is None else khz / 1000


def parse_throttled(output: str) -> int:
    """'throttled=0x50005' -> 0x50005."""
    key, _, hexvalue = output.strip().partition("=")
    if key != "throttled" or not hexvalue:
        raise ValueError(f"unexpected vcgencmd output: {output!r}")
    return int(hexvalue, 16)


def read_throttled() -> int | None:
    """Firmware throttling word from vcgencmd, else sysfs, else None."""
    if shutil.which("vcgencmd") is not None:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, check=False)
        if out.returncode == 0:
            return parse_throttled(out.stdout)
    for path in THROTTLED_SYSFS:
        text = _read_text(path)
        if text:
            try:
                return int(text, 16)
            except ValueError:
                continue
    return None


def decode_throttled(value: int) -> dict[str, bool]:
    return {name: bool(value >> bit & 1) for bit, name in THROTTLE_BITS.items()}


def peak_rss_mb() -> float | None:
    """Peak resident memory of the calling process (VmHWM), Linux only."""
    text = _read_text(Path("/proc/self/status"))
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return None


def board_info() -> dict:
    return {
        "board": _read_text(BOARD_MODEL) or platform.processor() or platform.machine(),
        "machine": platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu_governor": _read_text(CPU_GOVERNOR),
    }


def latency_stats(latencies_ms) -> dict:
    """Percentiles with numpy's default linear interpolation."""
    x = np.asarray(latencies_ms, dtype=float)
    if x.size < 2:
        raise ValueError("need at least two latencies")
    return {
        "n": int(x.size), "mean_ms": float(x.mean()), "std_ms": float(x.std(ddof=1)),
        "p50_ms": float(np.percentile(x, 50)), "p95_ms": float(np.percentile(x, 95)),
        "p99_ms": float(np.percentile(x, 99)), "min_ms": float(x.min()), "max_ms": float(x.max()),
    }


def run_is_valid(freqs_mhz, temps_c, throttled_before, throttled_after) -> tuple[bool, list[str]]:
    """A run counts only if the clock never moved and nothing throttled (rules of docs/SPEC.md).

    With the firmware word, any active throttling or new event invalidates the
    run. Without it, the clock must stay constant and the CPU below 80 C.
    Missing clock readings (PC dry run) always invalidate.
    """
    reasons = []
    freqs = [f for f in freqs_mhz if f is not None]
    temps = [t for t in temps_c if t is not None]
    if not freqs:
        reasons.append("no CPU frequency readings")
    elif max(freqs) != min(freqs):
        reasons.append(f"CPU frequency changed during the run ({min(freqs):.0f}-{max(freqs):.0f} MHz)")
    if temps and max(temps) >= MAX_TEMPERATURE_C:
        reasons.append(f"CPU reached {max(temps):.1f} C (limit {MAX_TEMPERATURE_C:.0f} C)")
    if throttled_before is None or throttled_after is None:
        if not temps:
            reasons.append("no throttling word and no temperature readings")
    else:
        active = [k for k, v in decode_throttled(throttled_after).items() if v and k.endswith("_now")]
        if active:
            reasons.append(f"throttling active at the end: {active}")
        new_events = throttled_after & ~throttled_before
        if new_events >> 16:
            reasons.append(f"new throttling events during the run: 0x{new_events:x}")
    return not reasons, reasons
