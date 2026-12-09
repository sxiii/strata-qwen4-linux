# HIP Patch Series (`patches/hip/`)

This directory holds the complete, numbered 20-patch `git format-patch` series applied cleanly on top of upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) tag **`v0.2.27`** (`117c554a849ee34b46be7055de552d32fb1aa2b1`).

## Tree Provenance & `git am` Verification

| Checkpoint | Value |
|---|---|
| Upstream repository | `https://github.com/Niko1221/Strata.git` |
| Upstream tag / commit | `v0.2.27` (`117c554a849ee34b46be7055de552d32fb1aa2b1`) |
| Upstream base tree SHA | `b2a6d32ea5ae182e8113fbfe98f00a5790b7be6c` |
| Apply command | `git am patches/hip/*.patch` (`0` conflicts, `0` fuzz) |
| Verified post-patch tree SHA | `8b1198cf9b2e91cf0b1d855e062faaa55ffdbd46` |
| Verified post-patch `engine/` tree SHA | `471aa52db03847a5cf081a1ef1e9fa213dd04eaf` |
| Local development snapshot (`b4f2ce9` -> `900c694`) `engine/` C++ diff vs patched upstream | `0` lines (`git diff --ignore-cr-at-eol -- engine/src engine/include engine/cmake engine/CMakeLists.txt`) |

Verify hashes before applying with `python3 scripts/verify_pins.py`.

## Patch Table (`0001` .. `0020`)

| # | Patch File | Bytes | SHA-256 (prefix) | Summary |
|---:|---|---:|---|---|
| 01 | `0001-feat-hip-enable-STRATA_Q4_OPT-fused-256x8-router-and.patch` | 10,333 | `903ed5e54b24` | Enable `STRATA_Q4_OPT` fused `256x8` MoE router & plan on `gfx1100` |
| 02 | `0002-perf-hip-fix-rdna_q80_wmma-split-K-and-route-T-8-to-.patch` | 16,109 | `c1cdec15b95e` | Fix `rdna_q80_wmma` split-K and route `T <= 8` to coalesced `small_mmvq` (WMMA later defaulted OFF in patch 20) |
| 03 | `0003-perf-hip-exact-FP32-2-kernel-RDNA3-HC-Q8_0.patch` | 17,089 | `f53bfd7c5399` | Exact-FP32 2-kernel RDNA3 Hyper-Connection `Q8_0` (`272`-WG down + `tsum q32` up) |
| 04 | `0004-perf-mtp-default-lossless-draft-only-sliding-window-.patch` | 5,992 | `98c497d2dc14` | Default lossless draft-only MTP sliding window (`W = 4096`, `128` sinks; `STRATA_MTP_WINDOW`/`SINK`) |
| 05 | `0005-perf-hip-Wave32-RDNA3-QSA-INT8-v3-attention-default.patch` | 34,033 | `19456ddf2a66` | Wave32 RDNA3 QSA INT8 v3 attention default + opt-in union KV-reuse; drop `STRATA_ATTN_LANECELL=1` |
| 06 | `0006-perf-hip-RDNA3-q4_lite-2048-512-MoE-sub16-fused-gate.patch` | 28,489 | `e9c72d41ec95` | RDNA3 `q4_lite` (`2048/512`) MoE `sub16` fused gate/up + `sub8` down kernels |
| 07 | `0007-perf-hip-RDNA3-GDN-2D-grid-a-b-fused-conv-a-b-split.patch` | 20,899 | `38cbbdbd867f` | RDNA3 GDN 2D-grid `a/b`, fused `conv+a/b`, split recurrence, 128-thread `out_norm`, `fuse_hits` |
| 08 | `0008-perf-hip-HC-v2-aligned-4-u32-RPW-4-gr_down-GDN-out_n.patch` | 17,689 | `c1f60118576b` | HC v2 aligned-4 `u32` `RPW=4` `gr_down` + GDN `out_norm` `T`-invariance fix |
| 09 | `0009-feat-spec-MIT-JSON-escape-copy-spec-LookConf-DeferMt.patch` | 44,220 | `5416d89abf17` | MIT JSON-escape copy-speculation + `LookConf` + `DeferMtpGuard` (`THIRD_PARTY_MIT_LLAMAMPERE.md`) |
| 10 | `0010-feat-spec-opt-in-copy-resume-cursor.patch` | 29,386 | `5c205d927c25` | Opt-in 3/48 edit-break Copy-Resume cursor (`STRATA_COPY_RESUME=0/1`, default OFF) |
| 11 | `0011-feat-spec-opt-in-dflash2-causal-drafter-hooks.patch` | 47,265 | `18af27312da6` | Opt-in DFlash 2 `N=2048` (`NH=16/NKV=2/GQA=8`) causal drafter + prefill block-input taps |
| 12 | `0012-perf-hip-zero-doorbell-sync-gdn-qkvz-fusion-vhead.patch` | 51,025 | `fb658af902b3` | Zero-doorbell sync, `kVerifyMaxT` window fill, DF2 D2D split, GDN `qkv+z` fusion, Wave32 `vhead_bitplane`, opt-in `STRATA_PF_W16_CACHE_MIB` |
| 13 | `0013-fix-spec-guard-suffix-chain-window-cap-by-lookup_max_t.patch` | 2,283 | `869dbe9ca7b8` | Guard suffix/chain window cap by `lookup_max_t` (`<= kVerifyNarrowT` vs `kVerifyMaxT`) |
| 14 | `0014-perf-hip-split-graph-verify-qsa-pair-fusions-pf-batch.patch` | 51,419 | `91a011776b12` | Split-graph verify launch (`k=2/4/8`), QSA `wk+wv` & `idx_k+idx_q` pair fusions, `STRATA_PF_EXPERT_BATCH` grouped IQ3_XXS/IQ3_S prefill |
| 15 | `0015-feat-batch-opt-in-multi-slot-df2-max-t-16.patch` | 42,375 | `e15234af7b03` | Opt-in `STRATA_BATCH_DF2_MAX_T=16` multi-slot verify (`n <= 16`) |
| 16 | `0016-perf-hip-out-quant-fuse-and-opt-in-batch-buckets.patch` | 62,881 | `734aa33c55db` | `STRATA_BATCH_DRAFT_BUCKETS=1|2`, `STRATA_IDLE_PREFILL_BORROW=1`, `STRATA_OUT_QUANT_FUSE=1` (40x GDN+QSA->q8_1) |
| 17 | `0017-perf-hip-slab-arena-h11p-q4k-hgl-flush-wmma-det.patch` | 76,589 | `2bec36fdcc0d` | `STRATA_HIP_SLAB_ARENA=1` (496 tensors -> 1 slab, `~462 MiB` standalone WDDM overhead saved; part of `+1.6–1.8 GiB` combined recovery), opt-in app-local CLR hook, `H11P Q4_K`, HGL flush, Q8_0 WMMA determinism |
| 18 | `0018-perf-hip-bit-exact-rdna3-verify-kernels-t9-16-cliff.patch` | 33,450 | `dbcc5af22076` | Bit-exact RDNA3 verify kernels: router 256-WG, GDN split `T >= 8`, `T = 9..16` cliff reduction (`-191` net / `-221` cliff launches/round out of `+439`; hot-L3 2-slice HC beat 1-pass `wide16` and was kept) |
| 19 | `0019-perf-hip-hc-gr-up-nsplit-and-opt-in-q6k-wmma.patch` | 16,588 | `8788ed7aa500` | Bit-exact HC `gr_up` N-split (`T <= 2`) + opt-in Q6_K LM Head Wave32 WMMA (`T >= 10`, default OFF, `KL = 8.81e-12`) |
| 20 | `0020-fix-defaults-discrete-rdna3-bare-cli-defaults.patch` | 7,443 | `722b13a319ee` | Fix discrete RDNA3 bare-CLI defaults: flip `Q80_WMMA` & `LOOKCONF` OFF, remove 4 legacy flags (`Q8/Q6_PACKED`, `EXPDEC`, `GDN_SPLIT`), promote 12 bit-exact wins via `set_if_unset` |

> **Third-party notice:** Patch `0009` ports `JsonCopyDrafter` and `LookConf` from `JakeATX/llamAmpere` (`v0.8.1`, commit `56cec26e`, MIT License). Because Patch `0020` enables `STRATA_JSON_COPY=1` by default on discrete RDNA 3, `THIRD_PARTY_MIT_LLAMAMPERE.md` must ship alongside binaries built from this series.
