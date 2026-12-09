#!/usr/bin/env python3
"""Bit-exact logit comparator, T-invariance verifier, and live greedy-determinism checker.

Subcommands:
    compare-logits REF.bin CAND.bin [--max-abs 0.0]
        Compare two STRATA_LOGITS_DUMP binary files float-by-float across every T=1..16 record.
    check-t-inv T1.bin T4.bin T8.bin ...
        Verify row-0 FP32 logits are bit-identical across speculative window sizes T.
    check-greedy --base-url http://127.0.0.1:8080/v1 [--repeats 3]
        Verify repeatable greedy determinism and needle recall against a running Strata server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any


def parse_logits_dump(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    off = 0
    recs: list[dict[str, Any]] = []
    while off + 24 <= len(data):
        magic, t_val, n_vocab, rec_idx, pos = struct.unpack_from("<iiiiq", data, off)
        off += 24
        nbytes = t_val * n_vocab * 4
        if off + nbytes > len(data):
            break
        raw_rows = [data[off + r * n_vocab * 4 : off + (r + 1) * n_vocab * 4] for r in range(t_val)]
        off += nbytes
        recs.append({"magic": magic, "T": t_val, "n_vocab": n_vocab, "rec": rec_idx, "pos": pos, "rows": raw_rows})
    return recs


def compare_logits_files(ref_path: Path, cand_path: Path, max_abs_tol: float = 0.0) -> dict[str, Any]:
    ref = parse_logits_dump(ref_path)
    cand = parse_logits_dump(cand_path)
    if not ref:
        return {"ok": False, "reason": "empty_reference_dump"}
    if len(ref) != len(cand):
        return {"ok": False, "reason": f"record_count_mismatch {len(ref)} vs {len(cand)}"}

    total_floats = 0
    bit_diff = 0
    max_abs = 0.0
    per_t: dict[str, dict[str, Any]] = {}

    for a, b in zip(ref, cand):
        if a["T"] != b["T"] or a["pos"] != b["pos"] or a["n_vocab"] != b["n_vocab"]:
            return {"ok": False, "reason": f"header_mismatch rec={a['rec']}"}
        t_diffs = 0
        t_max = 0.0
        for ra, rb in zip(a["rows"], b["rows"]):
            total_floats += a["n_vocab"]
            if ra != rb:
                fa = struct.unpack(f"<{a['n_vocab']}f", ra)
                fb = struct.unpack(f"<{a['n_vocab']}f", rb)
                for va, vb in zip(fa, fb):
                    if va != vb:
                        t_diffs += 1
                        d = abs(va - vb)
                        if d > t_max:
                            t_max = d
        bit_diff += t_diffs
        if t_max > max_abs:
            max_abs = t_max
        key = str(a["T"])
        entry = per_t.setdefault(key, {"records": 0, "diff_floats": 0, "max_abs": 0.0})
        entry["records"] += 1
        entry["diff_floats"] += t_diffs
        entry["max_abs"] = max(entry["max_abs"], t_max)

    ok = (bit_diff == 0) if max_abs_tol == 0.0 else (max_abs <= max_abs_tol)
    return {
        "ok": ok,
        "records": len(ref),
        "total_floats": total_floats,
        "bit_diff": bit_diff,
        "max_abs": max_abs,
        "per_t": per_t,
    }


def check_t_invariance(dump_paths: list[Path]) -> dict[str, Any]:
    rows: dict[int, bytes] = {}
    for p in dump_paths:
        recs = parse_logits_dump(p)
        if not recs:
            return {"ok": False, "reason": f"empty dump: {p}"}
        rows[recs[0]["T"]] = recs[0]["rows"][0]
    if 1 not in rows:
        return {"ok": False, "reason": "T=1 reference dump is required"}
    ref_row = rows[1]
    per_t = {str(t): (raw == ref_row) for t, raw in sorted(rows.items())}
    return {"ok": all(per_t.values()), "per_t": per_t}


def check_greedy(base_url: str, model: str, repeats: int, expected_sha12: str | None) -> dict[str, Any]:
    needle = "QZ-9941-XTX-PARITY"
    sig = "def compute_wave32_tile_stride(rows: int, cols: int, *, pad_align: int = 32) -> int:"
    prompt = (
        f"Repeat verbatim the token `{needle}` and the exact signature `{sig}` "
        "followed by a 2-sentence explanation of Wave32 SIMD lanes on RDNA 3."
    )
    url = base_url.rstrip("/") + "/chat/completions"
    shas: list[str] = []
    needle_hits: list[bool] = []
    for _ in range(repeats):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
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
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        shas.append(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12])
        needle_hits.append((needle in text) and (sig in text))

    deterministic = len(set(shas)) == 1
    anchor_ok = True if expected_sha12 is None else (shas[0] == expected_sha12)
    return {
        "ok": deterministic and all(needle_hits) and anchor_ok,
        "deterministic": deterministic,
        "shas": shas,
        "needle_hits": needle_hits,
        "anchor_ok": anchor_ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare-logits", help="Compare two STRATA_LOGITS_DUMP files")
    p_cmp.add_argument("ref", type=Path)
    p_cmp.add_argument("cand", type=Path)
    p_cmp.add_argument("--max-abs", type=float, default=0.0)

    p_tinv = sub.add_parser("check-t-inv", help="Verify row-0 T-invariance across dumps")
    p_tinv.add_argument("dumps", nargs="+", type=Path)

    p_gr = sub.add_parser("check-greedy", help="Check live server greedy determinism")
    p_gr.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p_gr.add_argument("--model", default="qwen4")
    p_gr.add_argument("--repeats", type=int, default=3)
    p_gr.add_argument("--expected-sha12", default=None)

    args = ap.parse_args()
    if args.cmd == "compare-logits":
        res = compare_logits_files(args.ref, args.cand, args.max_abs)
    elif args.cmd == "check-t-inv":
        res = check_t_invariance(args.dumps)
    else:
        res = check_greedy(args.base_url, args.model, args.repeats, args.expected_sha12)

    print(json.dumps(res, indent=2))
    sys.exit(0 if res.get("ok") else 1)


if __name__ == "__main__":
    main()
