#!/usr/bin/env python3
"""Windows RX 7900 XTX + Host Memory + WDDM SharedUsage + TDR Event Log telemetry snapshot.

Portable Windows telemetry helper used during interleaved benchmarks to log board power,
GPU clocks, junction/VRAM temperature, dedicated vs shared WDDM memory, and Windows TDR
driver reset events.

Usage (Windows Python):
    python scripts/win_gpu_telemetry.py --tdr-minutes 15
    python scripts/win_gpu_telemetry.py --pid 12345 --strata-dir C:\\path\\to\\Strata
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any


class PerformanceInformation(ctypes.Structure):
    _fields_ = (
        [("cb", wintypes.DWORD)]
        + [
            (name, ctypes.c_size_t)
            for name in (
                "CommitTotal",
                "CommitLimit",
                "CommitPeak",
                "PhysicalTotal",
                "PhysicalAvailable",
                "SystemCache",
                "KernelTotal",
                "KernelPaged",
                "KernelNonpaged",
                "PageSize",
            )
        ]
        + [(name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")]
    )


def read_host_memory() -> dict[str, Any]:
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if not psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    ps = info.PageSize
    mib = 1024 * 1024
    return {
        "phys_total_mib": round(info.PhysicalTotal * ps / mib, 1),
        "phys_avail_mib": round(info.PhysicalAvailable * ps / mib, 1),
        "commit_total_mib": round(info.CommitTotal * ps / mib, 1),
        "commit_limit_mib": round(info.CommitLimit * ps / mib, 1),
        "commit_peak_mib": round(info.CommitPeak * ps / mib, 1),
        "commit_headroom_mib": round((info.CommitLimit - info.CommitTotal) * ps / mib, 1),
    }


def read_adl(strata_dir: str | None) -> dict[str, Any]:
    """Read AMD ADL PMLog sensors via Strata's bundled serve.telemetry module if available."""
    if strata_dir:
        candidate = Path(strata_dir)
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    try:
        from serve import telemetry as strata_tel  # type: ignore[import-not-found]
    except Exception as exc:
        return {"unavailable": f"serve.telemetry not importable (pass --strata-dir or set STRATA_DIR): {exc}"}

    g = strata_tel._AmdWin(0)
    try:
        time.sleep(0.15)
        base = g.read()
        d = g._read_pmlog()
        sensors: dict[str, Any] = {}
        if d is not None:

            def val(sid: int) -> Any:
                s = d.sensors[sid]
                return s.value if s.supported else None

            sensors = {
                "gfx_clk_mhz": val(1),
                "mem_clk_mhz": val(2),
                "temp_edge_c": val(8),
                "temp_vram_c": val(9),
                "temp_junction_c": val(27),
                "activity_gfx_pct": val(19),
                "activity_mem_pct": val(20),
                "board_power_w": val(73),
            }
        return {
            "adl_dedicated_used_mib": round(base["mem_used"] / (1024 * 1024), 1) if base.get("mem_used") else None,
            "adl_vram_total_mib": round(base["mem_total"] / (1024 * 1024), 1) if base.get("mem_total") else None,
            "util_pct": base.get("util"),
            "power_w": base.get("power"),
            "temp_c": base.get("temp"),
            **sensors,
        }
    finally:
        g.close()


def read_wddm_and_tdr(pid: int | None, since_minutes: int) -> dict[str, Any]:
    pid_filter = f"pid_{pid}_" if pid else ""
    ps_script = f"""
$out = @{{}}
$adapters = @()
Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction SilentlyContinue | ForEach-Object {{
    if ($_.DedicatedUsage -gt 0 -or $_.SharedUsage -gt 0 -or $_.TotalCommitted -gt 0) {{
        $adapters += @{{
            name = $_.Name
            dedicated_mib = [math]::Round($_.DedicatedUsage / 1MB, 1)
            shared_mib = [math]::Round($_.SharedUsage / 1MB, 1)
            committed_mib = [math]::Round($_.TotalCommitted / 1MB, 1)
        }}
    }}
}}
$out.adapters = $adapters
$proc_rows = @()
if ("{pid_filter}" -ne "") {{
    Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction SilentlyContinue | Where-Object {{ $_.Name -like "{pid_filter}*" }} | ForEach-Object {{
        $proc_rows += @{{
            name = $_.Name
            dedicated_mib = [math]::Round($_.DedicatedUsage / 1MB, 1)
            shared_mib = [math]::Round($_.SharedUsage / 1MB, 1)
            local_mib = [math]::Round($_.LocalUsage / 1MB, 1)
            nonlocal_mib = [math]::Round($_.NonLocalUsage / 1MB, 1)
            committed_mib = [math]::Round($_.TotalCommitted / 1MB, 1)
        }}
    }}
}}
$out.process = $proc_rows
$ev = @()
Get-WinEvent -FilterHashtable @{{LogName="System"; ProviderName="Display","amdwddmg","amdkmdag","dxgkrnl"; StartTime=(Get-Date).AddMinutes(-{since_minutes})}} -MaxEvents 20 -ErrorAction SilentlyContinue | ForEach-Object {{
    $ev += @{{
        time = $_.TimeCreated.ToString("o")
        provider = $_.ProviderName
        id = $_.Id
        level = $_.LevelDisplayName
        msg = ($_.Message -replace "\\s+", " ").Substring(0, [math]::Min(200, ($_.Message -replace "\\s+", " ").Length))
    }}
}}
$out.tdr_events = $ev
$out | ConvertTo-Json -Depth 5 -Compress
"""
    p = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if p.returncode != 0 or not p.stdout.strip():
        return {"error": p.stderr.strip() or "powershell returned empty output"}
    return json.loads(p.stdout.strip())


def main() -> None:
    if sys.platform != "win32":
        print("win_gpu_telemetry.py must be executed with Windows Python.", file=sys.stderr)
        sys.exit(2)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pid", type=int, default=None, help="Optional Windows PID of strata.exe")
    ap.add_argument("--tdr-minutes", type=int, default=60, help="Lookback window for TDR events")
    ap.add_argument(
        "--strata-dir",
        default=os.environ.get("STRATA_DIR"),
        help="Path to Strata checkout containing serve/telemetry.py (or set STRATA_DIR)",
    )
    args = ap.parse_args()

    snap = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host_memory": read_host_memory(),
        "gpu_adl": read_adl(args.strata_dir),
        "wddm": read_wddm_and_tdr(args.pid, args.tdr_minutes),
    }
    print(json.dumps(snap, indent=2))


if __name__ == "__main__":
    main()
