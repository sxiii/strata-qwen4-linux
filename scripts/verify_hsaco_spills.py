#!/usr/bin/env python3
"""Verify zero VGPR/SGPR scratch spills (.private_segment_fixed_size == 0) in compiled HIP kernels.

On Windows HIP (clang-cl / TheRock), `.cu.obj` is a COFF object wrapping one or more
embedded AMDGPU ELF (HSACO) code objects. Passing `.cu.obj` directly to `llvm-readobj --notes`
fails because COFF has no ELF notes section. This tool locates embedded `\\x7fELF` AMDGPU
HSACO blobs (or reads raw ELF `.o`/`.hsaco` directly on Linux), runs `llvm-readobj --notes`,
and fails non-zero if any kernel has `.private_segment_fixed_size > 0` or if zero kernels
are found.

Usage:
    python3 scripts/verify_hsaco_spills.py path/to/rdna_mmvq.cu.obj --llvm-readobj path/to/llvm-readobj
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def extract_amdgpu_elfs(blob: bytes) -> list[bytes]:
    """Extract all embedded 64-bit little-endian AMDGPU (EM_AMDGPU = 224) ELF images."""
    elfs: list[bytes] = []
    pos = 0
    while True:
        idx = blob.find(b"\x7fELF", pos)
        if idx < 0:
            break
        if idx + 64 <= len(blob):
            ei_class, ei_data = blob[idx + 4], blob[idx + 5]
            e_machine = struct.unpack_from("<H", blob, idx + 18)[0]
            if ei_class == 2 and ei_data == 1 and e_machine == 224:
                e_shoff = struct.unpack_from("<Q", blob, idx + 40)[0]
                e_shentsize, e_shnum = struct.unpack_from("<HH", blob, idx + 58)
                end_off = e_shoff + e_shentsize * e_shnum
                if e_shnum > 0 and e_shoff > 0 and idx + end_off <= len(blob):
                    max_end = end_off
                    for s in range(e_shnum):
                        sh_base = idx + e_shoff + s * e_shentsize
                        sh_type = struct.unpack_from("<I", blob, sh_base + 4)[0]
                        sh_off = struct.unpack_from("<Q", blob, sh_base + 24)[0]
                        sh_size = struct.unpack_from("<Q", blob, sh_base + 32)[0]
                        if sh_type != 8:  # skip SHT_NOBITS
                            max_end = max(max_end, sh_off + sh_size)
                    if idx + max_end <= len(blob):
                        elfs.append(blob[idx : idx + max_end])
                        pos = idx + max_end
                        continue
        pos = idx + 4
    return elfs


def audit_object(obj_path: Path, llvm_readobj: str) -> dict[str, Any]:
    raw = obj_path.read_bytes()
    elfs = extract_amdgpu_elfs(raw)
    if not elfs:
        return {
            "obj": obj_path.name,
            "embedded_elfs": 0,
            "rc": 1,
            "error": "No embedded AMDGPU ELF (EM_AMDGPU=224) code objects found",
            "kernels_checked": 0,
            "spilling_count": 0,
            "spills": [],
            "kernels": [],
        }

    kernels: list[dict[str, Any]] = []
    spills: list[dict[str, Any]] = []
    worst_rc = 0

    with tempfile.TemporaryDirectory(prefix="hsaco_audit_") as tmp:
        for i, elf in enumerate(elfs):
            hsaco = Path(tmp) / f"codeobj_{i}.hsaco"
            hsaco.write_bytes(elf)
            p = subprocess.run(
                [llvm_readobj, "--notes", str(hsaco)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
            if p.returncode != 0:
                worst_rc = p.returncode
                continue
            cur_name: str | None = None
            for line in p.stdout.splitlines():
                m_name = re.search(r"\.name:\s+(\S+)", line)
                if m_name:
                    cur_name = m_name.group(1)
                m_priv = re.search(r"\.private_segment_fixed_size:\s+(\d+)", line)
                if m_priv and cur_name is not None:
                    priv = int(m_priv.group(1))
                    entry = {"name": cur_name, "priv": priv}
                    kernels.append(entry)
                    if priv > 0:
                        spills.append(entry)
                    cur_name = None

    return {
        "obj": obj_path.name,
        "embedded_elfs": len(elfs),
        "rc": worst_rc if (worst_rc != 0 or len(kernels) > 0) else 1,
        "kernels_checked": len(kernels),
        "spilling_count": len(spills),
        "spills": spills,
        "kernels": kernels,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("obj", type=Path, help="Path to compiled .cu.obj / .o / .hsaco file")
    ap.add_argument(
        "--llvm-readobj",
        default=os.environ.get("LLVM_READOBJ") or shutil.which("llvm-readobj") or "llvm-readobj",
        help="Path to llvm-readobj binary (or set LLVM_READOBJ)",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    if not args.obj.is_file():
        print(f"FAIL: object file not found: {args.obj}", file=sys.stderr)
        sys.exit(1)

    result = audit_object(args.obj, args.llvm_readobj)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    ok = result["rc"] == 0 and result["kernels_checked"] > 0 and result["spilling_count"] == 0
    status = "PASS" if ok else "FAIL"
    print(
        f"{status}: {result['obj']} | elfs={result['embedded_elfs']} "
        f"kernels={result['kernels_checked']} spills={result['spilling_count']} rc={result['rc']}"
    )
    if result["spills"]:
        for s in result["spills"]:
            print(f"  SPILL: {s['name']} private_segment_fixed_size={s['priv']}", file=sys.stderr)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
