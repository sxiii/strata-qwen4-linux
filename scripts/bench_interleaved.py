#!/usr/bin/env python3
"""Portable N=3 interleaved benchmark & telemetry runner against a Strata OpenAI-compatible server.

Measures deterministic greedy prefill (pp8192, pp18k) and decode (tg128, p18k) throughput,
parses both solo and multi-slot Strata serve engine log lines cleanly (never conflating
per-slot decode with interval-union aggregate decode), and optionally samples Windows GPU
power/clocks/temp/VRAM/TDR telemetry via scripts/win_gpu_telemetry.py.

Usage:
    python3 scripts/bench_interleaved.py --base-url http://127.0.0.1:8080/v1 --rounds 3
    python3 scripts/bench_interleaved.py --base-url http://127.0.0.1:8080/v1 --engine-log strata.log --out bench.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

# Matches both solo (`strata serve: prompt ...`) and batched slot (`strata serve[slot N]: ...`) lines.
SERVE_LINE_RE = re.compile(
    r"strata serve(?:\[[^\]]+\])?:\s*prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*(\d+)\s+read\s+"
    r"in\s+(\d+)\s+ms\s*\(([\d.]+)\s+tok/s\),\s*(\d+)\s+generated\s+in\s+(\d+)\s+ms\s*\(([\d.]+)\s+tok/s\)"
    r"(?:,\s*drafts accepted\s+(\d+)\s+of\s+(\d+))?"
)
VRAM_START_RE = re.compile(r"strata serve:\s*(\d+)\s+MiB of VRAM free with everything loaded")
EVICT_RE = re.compile(r"(evict|expert cache miss|cache eviction)", re.IGNORECASE)


def parse_serve_log(log_text: str) -> dict[str, Any]:
    """Parse Strata server log into structured request timings, startup free VRAM, and eviction count."""
    rows: list[dict[str, Any]] = []
    for m in SERVE_LINE_RE.finditer(log_text):
        rows.append(
            {
                "prompt_tokens": int(m.group(1)),
                "reused_tokens": int(m.group(2)),
                "read_tokens": int(m.group(3)),
                "prefill_ms": int(m.group(4)),
                "prefill_tok_s": float(m.group(5)),
                "gen_tokens": int(m.group(6)),
                "decode_ms": int(m.group(7)),
                "decode_tok_s": float(m.group(8)),
                "drafts_accepted": int(m.group(9)) if m.group(9) is not None else None,
                "drafts_total": int(m.group(10)) if m.group(10) is not None else None,
            }
        )
    vram_m = VRAM_START_RE.search(log_text)
    evictions = sum(1 for ln in log_text.splitlines() if EVICT_RE.search(ln))
    return {
        "startup_vram_free_mib": int(vram_m.group(1)) if vram_m else None,
        "eviction_lines": evictions,
        "requests": rows,
    }


def build_synthetic_prompt(target_tokens_approx: int, needle: str = "QZ-9941-XTX-PARITY") -> str:
    """Deterministic repeatable long-context needle + code-copy probe (no private repo content)."""
    header = (
        "Read the following technical specification log carefully. "
        "At the end, repeat the exact verification token and the Python function signature verbatim.\n\n"
    )
    block = (
        "Section {i}: RDNA3 Wave32 register budget and Infinity Cache residency check. "
        "All 40 layers keep 256 experts resident in dedicated GDDR6 with zero spill bytes.\n"
    )
    needle_block = (
        f"\nVERIFICATION_TOKEN: {needle}\n"
        "```python\n"
        "def compute_wave32_tile_stride(rows: int, cols: int, *, pad_align: int = 32) -> int:\n"
        "    return ((cols + pad_align - 1) // pad_align) * pad_align * rows\n"
        "```\n\n"
    )
    # ~24 tokens per block
    n_blocks = max(4, target_tokens_approx // 24)
    mid = n_blocks // 2
    parts = [header]
    for i in range(n_blocks):
        if i == mid:
            parts.append(needle_block)
        parts.append(block.format(i=i))
    parts.append(
        "\nTask: Output ONLY the VERIFICATION_TOKEN and the exact `def compute_wave32_tile_stride(...)` "
        "signature from the log above, followed by a concise 3-bullet summary."
    )
    return "".join(parts)


class TelemetrySampler:
    """Optional background sampler invoking scripts/win_gpu_telemetry.py on Windows."""

    def __init__(self, win_python: str | None, telemetry_script: Path, strata_dir: str | None) -> None:
        self.win_python = win_python
        self.telemetry_script = telemetry_script
        self.strata_dir = strata_dir
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def _run(self) -> None:
        assert self.win_python is not None
        cmd = [self.win_python, str(self.telemetry_script), "--tdr-minutes", "15"]
        if self.strata_dir:
            cmd += ["--strata-dir", self.strata_dir]
        while not self._stop.is_set():
            try:
                p = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=15,
                )
                if p.returncode == 0 and p.stdout.strip():
                    j = json.loads(p.stdout)
                    adl = j.get("gpu_adl") or {}
                    used = float(adl.get("adl_dedicated_used_mib") or 0.0)
                    tot = float(adl.get("adl_vram_total_mib") or 24560.0)
                    self.samples.append(
                        {
                            "power_w": float(adl.get("board_power_w") or adl.get("power_w") or 0.0),
                            "gfx_clk_mhz": float(adl.get("gfx_clk_mhz") or 0.0),
                            "temp_junc_c": float(adl.get("temp_junction_c") or 0.0),
                            "free_vram_mib": round(tot - used, 1) if tot > 0 else None,
                            "tdrs": len((j.get("wddm") or {}).get("tdr_events") or []),
                        }
                    )
            except Exception:
                pass
            self._stop.wait(1.2)

    def start(self) -> None:
        if not self.win_python:
            return
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=10)
        if not self.samples:
            return {"n_samples": 0}
        act = [s for s in self.samples if s["gfx_clk_mhz"] > 500.0] or self.samples
        free_vals = [s["free_vram_mib"] for s in self.samples if s["free_vram_mib"] is not None]
        return {
            "n_samples": len(self.samples),
            "n_active": len(act),
            "med_power_w": round(statistics.median([s["power_w"] for s in act]), 1),
            "med_gfx_clk_mhz": round(statistics.median([s["gfx_clk_mhz"] for s in act]), 0),
            "peak_junc_c": round(max(s["temp_junc_c"] for s in self.samples), 1),
            "min_free_vram_mib": round(min(free_vals), 1) if free_vals else None,
            "max_tdrs": max(s["tdrs"] for s in self.samples),
        }


def call_chat(base_url: str, model: str, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    usage = body.get("usage") or {}
    return {
        "wall_s": round(wall_s, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "output_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "content_len": len(content),
    }


def summarize_vals(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {}
    return {
        "med": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
        "vals": [round(v, 2) for v in vals],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--engine-log", type=Path, default=None, help="Optional Strata server log to parse exact engine timings")
    ap.add_argument("--win-python", default=None, help="Optional Windows python.exe for ADL telemetry polling")
    ap.add_argument("--strata-dir", default=None, help="Optional Strata repo path for serve.telemetry")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    probes = [
        ("tg128", "Write a concise Python implementation of merge sort with type annotations.", 128),
        ("pp8192", build_synthetic_prompt(8192), 16),
        ("p18k", build_synthetic_prompt(18000), 256),
    ]

    sampler = TelemetrySampler(
        args.win_python,
        Path(__file__).resolve().parent / "win_gpu_telemetry.py",
        args.strata_dir,
    )
    sampler.start()
    rounds_out: list[dict[str, Any]] = []
    try:
        for r in range(1, args.rounds + 1):
            rec: dict[str, Any] = {"round": r, "probes": {}}
            for name, prompt, max_tok in probes:
                res = call_chat(args.base_url, args.model, [{"role": "user", "content": prompt}], max_tok)
                rec["probes"][name] = res
                print(
                    f"[R{r}] {name:6s}: wall={res['wall_s']:6.2f}s ptok={res['prompt_tokens']} "
                    f"ctok={res['completion_tokens']} sha12={res['output_sha256'][:12]}",
                    flush=True,
                )
            rounds_out.append(rec)
    finally:
        telemetry = sampler.stop()

    report: dict[str, Any] = {
        "base_url": args.base_url,
        "rounds": rounds_out,
        "telemetry": telemetry,
        "wall_summary": {
            name: summarize_vals([r["probes"][name]["wall_s"] for r in rounds_out]) for name, _, _ in probes
        },
    }
    if args.engine_log and args.engine_log.is_file():
        report["engine_log"] = parse_serve_log(args.engine_log.read_text(encoding="utf-8", errors="replace"))

    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote benchmark report to {args.out}")
    else:
        print(json.dumps(report["wall_summary"], indent=2))


if __name__ == "__main__":
    main()
