# Bare-CLI Defaults Cleanup & Interleaved Benchmark (`Patch 0020`)

> **Archive context:** Sanitized engine-only milestone report for `Patch 0020` (`Iter 14 Step 1`), which fixed discrete RDNA 3 bare-CLI defaults, verified `52/52` zero-spill embedded HSACO kernels, proved `36.3M`/`35.3M`-float bit-exactness, and validated `--prefill 8192` with `0 MiB` VRAM penalty.

**Date:** 2026-12-09  
**Patch Scope (`4` files, `+59 / -16` lines, zero new kernels):**
- `engine/src/kernels/cuda/rdna_mmvq.cu` (`+12 / -8`)
- `engine/include/strata/spec/json_copy_drafter.hpp` (`+1 / -1`)
- `engine/include/strata/core/gfx11_extra.hpp` (`+14 / -5`)
- `engine/src/core/gfx11_extra_test.cpp` (`+32 / -2`)

---

## 1. Root Causes Fixed in Patch `0020`

1. **`STRATA_RDNA_Q80_WMMA` accidentally default-ON at `T >= 9`:** `rdna_mmvq.cu` checked `v != nullptr && v[0] == '0'`, leaving `Q80_WMMA` (`max_kl = 0.118`, slower than `Q80_WIDE16`) active on bare CLI when unset. Fixed to strict opt-in (`v != nullptr && v[0] == '1'`) and gated its 4 MiB split-K partial buffer allocation behind opt-in.
2. **Legacy `gfx11` default switch list wasted `~1.45 GiB` VRAM bare:** `gfx11_discrete_exact_env()` still set 4 harmful flags (`STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_EXPDEC`, `STRATA_GDN_SPLIT`) while leaving 12 proven bit-exact wins (`STRATA_HIP_SLAB_ARENA=1`, `STRATA_DF_PLE=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_OUT_QUANT_FUSE=1`, `STRATA_VERIFY_ZERO_DOORBELL_SYNC=1`, `STRATA_GDN_QKVZ_FUSE=1`, `STRATA_NORM_ROPE=1`, `STRATA_QSA_PAIR_FUSE=1`, `STRATA_HC_Q8_RDNA=2`, `STRATA_JSON_COPY=1`, `STRATA_DEFER_MTP=1`, `STRATA_PF_EXPERT_BATCH=1` + `MAX_ROWS=64`) off. All 12 are now promoted via `set_if_unset` (any explicit `=0` user kill switch wins), and `STRATA_LOOKCONF` is defaulted OFF.
3. **Opt-in / memory-heavy flags kept strictly default OFF:** `STRATA_RDNA_Q6K_WMMA=0`, `STRATA_RDNA_Q80_WMMA=0`, `STRATA_PF_H11P_Q4KD=0`, `STRATA_PF_W16_CACHE_MIB=0`, `STRATA_APPLOCAL_HIP=0`, `STRATA_SPEC_COST=0`, `STRATA_QSA_UNION=0`.

---

## 2. Verification & Interleaved Results Summary

All raw metrics live in [`runs/20261209_step1_interleaved/`](../../runs/20261209_step1_interleaved/):
- **`gfx11_extra_test`:** `OK` (`32` Linux / `34` Windows entries).
- **HSACO Zero-Spill Audit (`rdna_mmvq.cu.obj`):** `rc = 0`, **`52 / 52` kernels `private_segment_fixed_size == 0`**.
- **`T=1..16` Bit-Exact Logits:** `bit_diff = 0`, `max_abs = 0.0` across **`36,254,720`** floats (BARE `0`-env) and **`35,261,440`** floats (`1`-env `LT75` vs full pinned `d20a930` AND vs frozen `667ede1`); **`5 / 5`** `T`-invariance.
- **Interleaved `N=3` A-B-C (`--prefill 4096`, `+15%` PL, `0` evictions, `0` TDRs):**
  - Stock `0.2.26` BARE (`0` env): `nospec` `120.8 / 109.1 tok/s`; Solo MTP `cur_mean = 151.6`, `p18k = 224.4`, `pp18k = 2,400.2`; free VRAM `2,189 / 2,241 MiB`.
  - Patched BARE (`0` env): `nospec` **`149.2 / 146.0 tok/s`** (`+23.5% / +33.8%`); Solo MTP **`cur_mean = 251.7`** (`+66.0%`), **`p18k = 379.4`** (`+69.1%`), `pp18k = 2,633.1`; free VRAM **`3,786 / 4,047 MiB`** (`+1,597 / +1,806 MiB`).
- **Paired `N=3` `--prefill 8192` vs `--prefill 4096` (`W16 = 0`, `1`-env `LT75`):**
  - `pp8192`: `2,955.5 -> 3,534.1 tok/s` (`+19.6%`)
  - `pp18k`: `3,187.4 -> 3,787.2 tok/s` (`+18.8%`)
  - `pp24k`: `3,027.6 -> 3,826.1 tok/s` (`+26.4%`)
  - `pp45k`: `2,983.0 -> 3,929.5 tok/s` (`+31.7%`)
  - `p18k`: `353.0 tok/s`, SHA `a1b3dfaa02f6` (`3/3` exact); startup / min free VRAM `3,752 / 4,053 MiB` (`0 MiB` penalty); Long-form anchors A/B wall `59.07 s -> 50.99 s` (`-13.7%` raw wall / `-12.2%` per-token across two distinct deterministic chunking trajectories).
