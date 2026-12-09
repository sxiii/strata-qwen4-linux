# Building & Running on Windows 11 — AMD Radeon RX 7900 XTX (`gfx1100`)

This guide reproduces the exact frozen binary (`patches/hip/0001..0020` on `Niko1221/Strata @ v0.2.27`) on Windows 11 with **zero System32 or Windows registry modifications**.

---

## Prerequisites

1. **GPU & Driver:** AMD Radeon RX 7900 XTX (`24 GiB`, `gfx1100`) with stock AMD Adrenalin Windows driver providing `C:\WINDOWS\SYSTEM32\amdhip64_7.dll`.
2. **Build Tools:**
   - Git for Windows (`git.exe`)
   - CMake `>= 3.24` (`cmake.exe`)
   - Ninja (`ninja.exe`)
   - Visual Studio 2022 Build Tools (Windows SDK + MSVC CRT headers/libs for linking)
   - Python `>= 3.10` (`python.exe`)
3. **AMD TheRock Windows ROCm `10.2.0` SDK** (required — **do NOT use ROCm 6.4 / LLVM 20.0.0**, which has a `permlanex16` Wave32 codegen bug on `gfx1100`):

```powershell
python -m venv C:\work\rocm-venv
C:\work\rocm-venv\Scripts\pip.exe install --pre --index-url https://rocm.nightlies.amd.com/v2/gfx110X-dgpu/ `
    rocm==10.2.0a20260930 `
    rocm-sdk-core==10.2.0a20260930 `
    rocm-sdk-devel==10.2.0a20260930 `
    rocm-sdk-device-gfx1100==10.2.0a20260930 `
    rocm-sdk-libraries==10.2.0a20260930
```

> If the exact nightly wheel timestamp rotates upstream, install the newest `10.2.0` `gfx110X-dgpu` wheel set and confirm `clang++ --version` reports LLVM 22+ and `scripts/verify_hsaco_spills.py` reports `52/52` kernels with `private_segment_fixed_size == 0`.

---

## Step 1 — Verify Recipe Integrity

From the root of this repository:

```powershell
python scripts\verify_pins.py
```

Expected output:
```text
PASS: verified 20 patches + 1 tuning file(s) (size+sha256)
```

---

## Step 2 — Clone, Patch, Verify Tree SHA, Build & Audit Spills

Run inside a **Visual Studio x64 Native Tools Command Prompt** (or PowerShell with `vcvars64` imported):

```powershell
.\scripts\setup_windows.ps1 `
    -StrataDir C:\work\Strata `
    -RocmDevelRoot C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel
```

What `setup_windows.ps1` verifies automatically:
1. Checks out `Niko1221/Strata @ v0.2.27` (`117c554a849ee34b46be7055de552d32fb1aa2b1`) and asserts base tree SHA `b2a6d32ea5ae182e8113fbfe98f00a5790b7be6c`.
2. Applies all 20 patches (`patches/hip/0001..0020`) via `git am` with `0` conflicts.
3. Asserts exact patched tree SHA **`8b1198cf9b2e91cf0b1d855e062faaa55ffdbd46`** (and `engine/` tree SHA **`471aa52db03847a5cf081a1ef1e9fa213dd04eaf`**).
4. Configures CMake with `-DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_PORTABLE=ON`.
5. Builds `strata.exe`.
6. Compiles & runs `gfx11_extra_test` (`gfx11_extra_test: OK`).
7. Extracts embedded AMDGPU HSACO from `rdna_mmvq.cu.obj` and verifies **`52 / 52` kernels have `0` register spill bytes** (`scripts/verify_hsaco_spills.py`).

> **License notice:** Because Patch `0020` enables `STRATA_JSON_COPY=1` by default on discrete RDNA 3, keep [`THIRD_PARTY_MIT_LLAMAMPERE.md`](../THIRD_PARTY_MIT_LLAMAMPERE.md) alongside any redistributed `strata.exe`.

---

## Step 3 — Prepare Model & Strata Pack

1. Download Unsloth's **`Qwen4-35B-A3B-UD-IQ3_XXS`** split GGUF (`00001-of-00002.gguf` trunk `17,214,963,808` bytes + `00002-of-00002.gguf` Per-Layer Embeddings).
2. Pack the 40-layer trunk (`pack-iq3xxs-trunk40` + `qwen4-35b-a3b-iq3xxs-trunk40.gguf` + `expert-profile-40x256.bin`) using Strata's standard `strata pack` workflow documented in `Niko1221/Strata`'s `docs/AMD_HIP.md` / `docs/MODELS.md`.
3. Place the packed artifacts under a directory (e.g. `C:\models\qwen4`):
   - `pack-iq3xxs-trunk40/`
   - `qwen4-35b-a3b-iq3xxs-trunk40.gguf`
   - `Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf` (PLE shard)
   - `expert-profile-40x256.bin`

---

## Step 4 — Launch & Verify

### Recommended `1`-Env Profile (`LT75` + `--prefill 8192`)

```powershell
.\scripts\serve_lt75.ps1 `
    -StrataExe C:\work\Strata\build-therock102\strata.exe `
    -RocmBin C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel\bin `
    -ModelDir C:\models\qwen4 `
    -DraftVocab C:\work\Strata\data\draft_vocab_latin.bin `
    -Prefill 8192
```

Check startup logs for all 4 health markers:
- `native dense: STRATA_HIP_SLAB_ARENA=1 packed 496 tensors into 1 slab (1612.3 / 1612.3 MiB used, 0 individual allocs)`
- `prefill gemm: hipBLASLt tuning enabled (75 rows, gfx1100, version 100500)`
- `10240 of 10240` (or `10240 resident experts`)
- `strata serve: ~3750 MiB of VRAM free with everything loaded`

### Quick Determinism & Speed Sanity Check

```powershell
python gates\verify_gates.py check-greedy --base-url http://127.0.0.1:8080/v1 --repeats 3
python scripts\bench_interleaved.py --base-url http://127.0.0.1:8080/v1 --rounds 3
```

---

## Troubleshooting

- **Missing ROCm DLLs at launch:** Ensure `$RocmBin` (`_rocm_sdk_devel\bin`) is prepended to `PATH` (handled automatically by `serve_bare.ps1` and `serve_lt75.ps1`). Do **not** copy DLLs into `C:\Windows\System32`.
- **hipBLASLt tuning table ignored:** Confirm `STRATA_HIPBLASLT_TUNING` points to `tuning\gfx1100-hipblaslt-100500-qwen4-2048-75row.txt` and that your TheRock `hipBLASLt` runtime reports version `100500`. If a future TheRock version bumps the hipBLASLt version string, re-run Strata's built-in hipBLASLt tuner or run `serve_bare.ps1` (`3.1–3.3K tok/s` prefill at `--prefill 8192` with zero tuning file).
- **Tight VRAM from desktop apps / browsers:** Close heavy GPU-accelerated browser tabs or switch to `-Prefill 4096` (`configs/profile_lt75_pf4096.json`), keeping `--vram-reserve-mib 1536`.
