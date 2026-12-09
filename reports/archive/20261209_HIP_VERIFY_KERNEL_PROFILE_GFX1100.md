# Measure-Before-Code HIP Verify-Kernel Deep Profile (`gfx1100`, Pre-Patch `0018`)

> **Archive context:** Sanitized engine-only technical profile captured on `Patch 0017` (`667ede1`) prior to writing `Patches 0018–0020`. Explains both the physical `~245–265 tok/s` sustained solo ceiling on 24 GiB GDDR6 and the exact `+439`-kernel `T = 8 -> 10` cliff that Patch `0018` reduced by **`-191` net / `-221` cliff launches/round** (keeping hot-L3 2-slice HC, which beat 1-pass `wide16`).

**Date:** 2026-12-09  
**Hardware / Power Disclosure:** AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, `gfx1100`, `96` CUs / `48` WGPs, `960 GB/s` peak GDDR6 bandwidth, **`+15%` AMD Power Limit** disclosed), Windows 11 host (stock AMD Adrenalin CLR: `C:\WINDOWS\SYSTEM32\amdhip64_7.dll`).  
**Engine Snapshot Profiled:** `Patch 0017` (`667ede1`), `STRATA_HIP_SLAB_ARENA=1` (`496` tensors -> `1` slab `1,612.3 MiB`), `STRATA_VERIFY_QDEDUP=1`, `STRATA_GDN_SPLIT=0`, `STRATA_SPEC_COST=0`, `STRATA_HC_Q8_RDNA=2`, public `75`-row hipBLASLt tuning table, `--expert-cache 10240` (`100%` VRAM resident, `0` CPU experts), `--kv int8`.  
**Model:** `Qwen4-35B-A3B-UD-IQ3_XXS` (`n_layers=40` [`30` GDN + `10` QSA], `n_embd=2048`, `n_ff=512`, `hc=4`, `hc_lr=256`, `n_expert=256`, `top_k=8`, `n_vocab=248,320`).  
**Workloads:** Strictly GPU-serial sweeps on `20K` ctx (`19,530` tok) and `2K` ctx (`1,970` tok) across `T = 1, 2, 3, 4, 6, 8, 10, 12, 16` (`STRATA_SPEC_T_CYCLE`), separating unprofiled controls from `STRATA_VERIFY_PROFILE=1`, `STRATA_ROUTE_STATS=1`, and `STRATA_VERIFY_NODES=1`.

---

## 1. Exact GDDR6 Bandwidth Accounting & Theoretical Floor

- Fixed per-round weights (dense + HC + router + shared + LM head + PLE): **`2.201 GB`**
- Read-only GDN recurrent state (30 layers): **`62.9 MB`**
- Routed MoE active expert payload (`40`-layer weighted mix): **`1.3845 MB / active expert`** (`63.9%` gate/up + SwiGLU + `q8_1`, `36.1%` down)
- Theoretical `960 GB/s` GDDR6 floor: **`2.82 ms` (`T=1`)**, **`3.31 ms` (`T=3`)**, **`3.56 ms` (`T=4`)**, **`4.13 ms` (`T=8`)**, **`4.79 ms` (`T=16`)**.
- Measured profiled GPU verify (`20K` ctx, pre-Patch `0018`): **`7.66 / 9.03 / 9.73 / 12.43 / 20.59 ms`** (`36.8%` peak at `T=1`, `33.2%` at `T=8`, collapsing to `23.2%` at `T=16`).
- `STRATA_VERIFY_PROFILE=1` inserted exactly `+822` `gpu_stamp` nodes (`+1.06` to `+2.05 ms`, median `+1.31 ms`), so unprofiled GPU verify times were `~1.0–1.3 ms` lower than profiled totals.

---

## 2. Per-Stage GPU Verify Breakdown (`20K` Ctx, `T = 1..16`, `ms/round`)

| Stage (40L unless noted) | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` | `T=10` | `T=12` | `T=16` | **`Δ(8→10)`** | **`% @ T=8`** | **`% @ T=16`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Routed MoE (`VRAM hits`, 40L)** | `1.048` | `1.489` | `1.757` | `2.078` | `2.676` | `3.087` | `3.554` | `3.941` | `4.489` | `+0.467` | `24.8%` | `21.8%` |
| **HC `up` (`hc0+hc1`, 80× `Q8_0`)** | `0.765` | `0.852` | `0.901` | `0.939` | `1.175` | `1.127` | **`2.182`** | **`2.420`** | **`2.880`** | **`+1.055`** | `9.1%` | `14.0%` |
| **HC `down` (`hc0+hc1`, 80× `Q8_0`)** | `0.521` | `0.565` | `0.656` | `0.718` | `0.833` | `0.936` | `1.016` | `0.993` | `1.105` | `+0.080` | `7.5%` | `5.4%` |
| **GDN `qkv+z` (30L `Q6_K`)** | `0.903` | `1.096` | `0.943` | `0.956` | `1.077` | `1.197` | **`1.972`** | **`1.905`** | **`2.204`** | **`+0.775`** | `9.6%` | `10.7%` |
| **GDN `conv + ab` (30L)** | `0.212` | `0.217` | `0.217` | `0.225` | `0.242` | `0.238` | `0.230` | `0.281` | `0.276` | `-0.008` | `1.9%` | `1.3%` |
| **GDN `rec` (30L state RO)** | `0.222` | `0.268` | `0.365` | `0.331` | `0.458` | `0.540` | `0.589` | `0.749` | `0.850` | `+0.049` | `4.3%` | `4.1%` |
| **GDN `out-proj` (30L `Q8_0`)** | `0.402` | `0.427` | `0.437` | `0.446` | `0.473` | `0.500` | **`0.730`** | `0.835` | `0.922` | **`+0.230`** | `4.0%` | `4.5%` |
| **QSA `q + k/v + idx` (10L)** | `0.502` | `0.505` | `0.508` | `0.530` | `0.540` | `0.601` | **`0.744`** | `0.785` | `1.007` | **`+0.143`** | `4.8%` | `4.9%` |
| **QSA `attn + kv + topk` (10L)** | `0.818` | `0.835` | `0.889` | `0.961` | `1.223` | `1.366` | `1.480` | `1.710` | `2.027` | `+0.114` | `11.0%` | `9.8%` |
| **QSA `out-proj` (10L `Q8_0`)** | `0.159` | `0.163` | `0.164` | `0.172` | `0.182` | `0.186` | **`0.240`** | `0.262` | `0.304` | **`+0.054`** | `1.5%` | `1.5%` |
| **LM Head (`Q6_K` + `out_hc`)** | `0.635` | `0.671` | `0.629` | `0.610` | `0.648` | `0.752` | **`1.354`** | **`1.335`** | **`1.729`** | **`+0.602`** | `6.0%` | `8.4%` |
| **Shared Expert (`shared+quant`, 40L)** | `0.462` | `0.448` | `0.423` | `0.502` | `0.499` | `0.557` | **`0.941`** | **`0.918`** | **`1.156`** | **`+0.384`** | `4.5%` | `5.6%` |
| **Router (`proj+topk`, 40L)** | `0.392` | `0.505` | `0.509` | `0.552` | `0.590` | `0.720` | **`0.571`** | `0.600` | `0.719` | **`-0.149`** | `5.8%` | `3.5%` |
| **Layer-1 PLE (`ple_l1`)** | `0.307` | `0.354` | `0.330` | `0.403` | `0.433` | `0.313` | `0.634` | `0.702` | `0.624` | `+0.321` | `2.5%` | `3.0%` |
| **Norm / Plan / Combine / Gap** | `0.269` | `0.272` | `0.270` | `0.275` | `0.295` | `0.268` | `0.261` | `0.268` | `0.264` | `-0.007` | `2.2%` | `1.3%` |
| **TOTAL GPU Verify (`ms`)** | **`7.66`** | **`8.71`** | **`9.03`** | **`9.73`** | **`11.38`** | **`12.43`** | **`16.54`** | **`17.74`** | **`20.59`** | **`+4.11`** | **`100%`** | **`100%`** |

---

## 3. Source Dissection of the `+439`-Kernel `T = 8 -> 10` Cliff (Reduced by `-191` Net / `-221` Cliff Launches in Patch `0018`)

`STRATA_VERIFY_NODES=1` accounted for **100% (`855 -> 1,294 = +439` kernels, `0` unexplained)** of the `T = 8 -> 10` jump:

| # | Source Location | Pre-Patch `0018` `T <= 8` Guard | Extra Kernels (`T=8→10`) | Cliff `Δ(8→10)` | Outcome in Patches `0018–0020` |
|---:|---|---|---:|---:|---|
| 1 | `fused_gr.cu` | `kFusedGrMaxT = 8` (2× pass on `363.8 MB` HC) | `+162` | `+1.135 ms` | Hot-L3 2-slice HC beat 1-pass `wide16` HC and was kept; `T<=2` HC `gr_up` N-split added in `Patch 0019` |
| 2 | `rdna_mmvq.cu` | `c0 += 8` loop on `619.3 MB` GDN `Q6_K` | `+30` | `+0.775 ms` | Fixed bit-exact wide `Q6_K` `T=9..16` (`Patch 0018`) |
| 3 | `verify.cpp` | Outer `h0 += 8` loop on `417.2 MB` LM Head | `+1` | `+0.602 ms` | Unchunked LM Head `T=9..16` (`Patch 0018`) + opt-in Q6K WMMA (`Patch 0019`, default OFF) |
| 4 | `native_mmvq.cu` | `ncols > 8` split on `690.8 MB` `Q8_0` | `+140` | `+0.811 ms` | Fixed bit-exact `Q80_WIDE16` (`Patch 0018`); flipped lossy `Q80_WMMA` OFF (`Patch 0020`) |
| 5 | `native_bf16.cu` | `n_tok > 8` fallback + unfused sigmoid | `+90` | `-0.149 ms` (router 256-WG!) | Promoted `256`-WG router to `T <= 8` & extended BF16 aux/pair (`Patch 0018`) |
| 6 | `qsa_select.cu` | `MQ = 8` config branch | `0` (grid ×10–16) | `+0.124 ms` (`2K`) | Raised `MQ = 16` (`Patch 0018`) |
| 7 | `verify.cpp` | `STRATA_DF_PLE=0` default | `+16` | `+0.321 ms` | Promoted bit-exact `STRATA_DF_PLE=1` default-ON (`Patch 0020`) |
