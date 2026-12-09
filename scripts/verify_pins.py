#!/usr/bin/env python3
"""Verify patch series and tuning table sizes and SHA-256 digests against pins.json.

Usage:
    python3 scripts/verify_pins.py
    python3 scripts/verify_pins.py --pins pins.json --strata-dir /path/to/patched/Strata
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_section(repo_root: Path, section_name: str, section: dict, sizes_only: bool) -> list[str]:
    base_dir = repo_root / section["dir"]
    files: dict[str, list] = section["files"]
    errors: list[str] = []
    for rel_name, (expected_size, expected_sha) in sorted(files.items()):
        p = base_dir / rel_name
        if not p.is_file():
            errors.append(f"[{section_name}] {rel_name}: missing ({p})")
            continue
        actual_size = p.stat().st_size
        if actual_size != expected_size:
            errors.append(f"[{section_name}] {rel_name}: size {actual_size} != pinned {expected_size}")
            continue
        if not sizes_only:
            actual_sha = sha256_file(p)
            if actual_sha != expected_sha:
                errors.append(f"[{section_name}] {rel_name}: sha256 {actual_sha} != pinned {expected_sha}")
    # Also ensure no unexpected untracked patch files sit in patches/hip
    if section_name == "patches" and base_dir.is_dir():
        on_disk = {p.name for p in base_dir.glob("*.patch")}
        extra = sorted(on_disk - set(files.keys()))
        for name in extra:
            errors.append(f"[{section_name}] {name}: present on disk but not listed in pins.json")
    return errors


def verify_strata_tree(strata_dir: Path, engine_pin: dict) -> list[str]:
    errors: list[str] = []
    p = subprocess.run(
        ["git", "-C", str(strata_dir), "rev-parse", "HEAD^{tree}"],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        return [f"[strata] git rev-parse HEAD^{{tree}} failed: {p.stderr.strip()}"]
    actual_tree = p.stdout.strip()
    expected_tree = engine_pin["patched_tree"]
    if actual_tree != expected_tree:
        errors.append(f"[strata] HEAD^{{tree}} = {actual_tree} != pinned {expected_tree}")

    p_eng = subprocess.run(
        ["git", "-C", str(strata_dir), "rev-parse", "HEAD:engine"],
        capture_output=True,
        text=True,
    )
    if p_eng.returncode == 0:
        actual_eng = p_eng.stdout.strip()
        expected_eng = engine_pin["patched_engine_tree"]
        if actual_eng != expected_eng:
            errors.append(f"[strata] HEAD:engine = {actual_eng} != pinned {expected_eng}")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pins", type=Path, default=None, help="Path to pins.json (default: repo root)")
    ap.add_argument("--sizes", action="store_true", help="Verify byte sizes only (skip SHA-256)")
    ap.add_argument("--strata-dir", type=Path, default=None, help="Optional patched Strata checkout to verify tree SHA")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    pins_path = args.pins or (repo_root / "pins.json")
    pins = json.loads(pins_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    errors.extend(verify_section(repo_root, "patches", pins["patches"], args.sizes))
    errors.extend(verify_section(repo_root, "tuning", pins["tuning"], args.sizes))
    if args.strata_dir is not None:
        errors.extend(verify_strata_tree(args.strata_dir, pins["engine"]))

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        sys.exit(1)

    n_patches = len(pins["patches"]["files"])
    n_tuning = len(pins["tuning"]["files"])
    mode = "size-only" if args.sizes else "size+sha256"
    extra = f" + strata tree {pins['engine']['patched_tree'][:12]}" if args.strata_dir else ""
    print(f"PASS: verified {n_patches} patches + {n_tuning} tuning file(s) ({mode}){extra}")


if __name__ == "__main__":
    main()
