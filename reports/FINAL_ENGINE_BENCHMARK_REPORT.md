# Final Frozen Engine Benchmark Report — Qwen4-35B-A3B on AMD Radeon RX 7900 XTX (`gfx1100`)

**Status:** **FROZEN ENGINE BASELINE (`3/3` Peer Review UNANIMOUS PASS)**  
**Date:** 2026-12-09  
**Upstream Base:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) tag **`v0.2.27`** (`117c554a849ee34b46be7055de552d32fb1aa2b1`, base tree `b2a6d32e...`)  
**Patched Series:** `patches/hip/0001..0020` -> verified git tree **`8b1198cf9b2e91cf0b1d855e062faaa55ffdbd46`** (`engine/` tree `471aa52db03847a5cf081a1ef1e9fa213dd04eaf`)  
**Reference Binary SHA-256:** `036ebe5a997568ac4f66bbe5476101c170db945990c96beadd77aff4e4ae6699`  
**Toolchain & Runtime:** AMD TheRock Windows nightlies **`rocm 10.2.0a20260930`** (`clang++` LLVM 22+), stock Adrenalin Windows CLR (`C:\WINDOWS\SYSTEM32\amdhip64_7.dll`, zero System32 or registry edits)  
**Hardware & Power Disclosure:** AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, RDNA 3, `gfx1100`, 96 CUs / 48 WGPs, 96 MB Infinity Cache), Windows 11 WDDM, **`+15%` AMD Adrenalin Power Limit** (identical across all interleaved arms; power, `gfx_clk`, junction temp, free VRAM, and Windows TDR events continuously logged at `~1.2 s` intervals)  
**Raw Evidence Files:** [`runs/20261209_step1_interleaved/`](../runs/20261209_step1_interleaved/) (`step1_gate_results.json`, `step1_spills_hsaco.json`, `step1_summary.json`)

---

## 1. Executive Verdict (Brutally Honest Summary)

1. **Sustained solo performance achieved:**
   - **`0`-env BARE (`--prefill 8192`):** **`251.7 tok/s`** `cur_mean` (`24K`/`45K` decode, `pf4096`), **`375.1–379.4 tok/s`** `p18k` (`146–149 tok/s` raw `T=1` `nospec`), **`3,083–3,295 tok/s`** prefill (`8K–45K`), **`3,786–4,052 MiB`** free VRAM.
   - **Recommended `1`-env `LT75` + `--prefill 8192`:** **`3,534–3,930 tok/s`** prefill (`8K–45K`, **`+18.8%` to `+31.7%`** over `--prefill 4096`), **`353.0 tok/s`** `p18k` (~6% lower decode than BARE on identical `a1b3dfaa02f6` output; bundled `LT75 + W16=1024` `cur_mean = 235.0 tok/s` in §3.1), **`3,752–4,053 MiB`** free VRAM (**`0 MiB`** VRAM penalty vs `pf4096`).
   - **VRAM & stability:** **`+1.6–1.8 GiB`** combined free-VRAM recovery vs stock `v0.2.26` (`STRATA_HIP_SLAB_ARENA=1` saves `~462 MiB` standalone WDDM overhead + removing legacy `Q8_PACKED`/`Q6_PACKED`/`EXPDEC` saves `~1.1 GiB` + keeping `W16=0`), **`10,240 / 10,240` experts resident**, **`0` evictions**, **`0` TDRs**.
   - **Internal long-context solo decode trajectory:** In separate internal multi-turn agentic sessions (not reproducible from this engine-only repository), pure decode rose from **`~170–182 tok/s`** (`170.1` median / `176–182` aggregate on Day 1) to **`244–252 tok/s`** (`+39–48%`).
2. **Ceiling honestly stated:** **We did NOT reach `300+ tok/s` sustained solo decode.** Per-stage HIP verify profiling across `T = 1..16` (archived in [`reports/archive/20261209_HIP_VERIFY_KERNEL_PROFILE_GFX1100.md`](archive/20261209_HIP_VERIFY_KERNEL_PROFILE_GFX1100.md)) proved that even after cutting **`-191` net / `-221` cliff launches/round** out of the `+439`-node `T = 8 -> 10` cliff (keeping hot-L3 2-slice HC, which beat 1-pass `wide16`) and removing under-occupied router/GDN/HC (`T<=2` N-split) bottlenecks, `24 GiB` GDDR6 bandwidth (`960 GB/s` peak) combined with `Qwen4-35B-A3B`'s 256-expert MoE + 30 GDN + 10 QSA + Hyper-Connections and built-in MTP's `~2.3–2.8` accepted tokens/round caps bit-exact sustained solo decode at `~245–265 tok/s`. Lossy shortcuts (`HC INT8` `KL 8–17.7`, `Q8_0 WMMA` `KL 0.118`) failed fidelity gates and were rejected or defaulted OFF.
3. **Zero-env bare parity restored:** Patch `0020` promoted all 12 proven bit-exact wins into `gfx11_discrete_exact_env()`, removed 4 harmful legacy defaults (`Q8_PACKED`, `Q6_PACKED`, `EXPDEC`, `GDN_SPLIT`), and flipped `STRATA_RDNA_Q80_WMMA` and `STRATA_LOOKCONF` to default OFF. A fresh user running `0` env vars gets full VRAM recovery (`3,786–4,052 MiB` free) and bit-exact `T=1..16` logits out of the box; adding **`1` env var** (`STRATA_HIPBLASLT_TUNING`) unlocks the full `3.5–3.9K tok/s` prefill tier.

---

## 2. Gate 1 — Numerical, Zero-Spill & Determinism Proof

Source: [`runs/20261209_step1_interleaved/step1_gate_results.json`](../runs/20261209_step1_interleaved/step1_gate_results.json) & [`step1_spills_hsaco.json`](../runs/20261209_step1_interleaved/step1_spills_hsaco.json) (zero-spill, `T=1..16` bit-exactness, `T`-invariance; `serve_parity_*` in `step1_gate_results.json` was the preliminary startup/slab/`p18k` precheck) and [`step1_summary.json`](../runs/20261209_step1_interleaved/step1_summary.json) (`pf_pair.*.opus_r1` for Long-form anchors A/B).

| Gate Check | Configuration | Verified Result |
|---|---|---|
| **`gfx11_extra_test`** | `clang++ -std=c++20` (+ `arch_defaults.cpp`) | **`OK`** (`32` Linux / `34` Windows default entries; `0` banned flags) |
| **Embedded HSACO Zero-Spill Audit** | `rdna_mmvq.cu.obj` via `scripts/verify_hsaco_spills.py` | **`rc = 0`, `52 / 52` kernels `private_segment_fixed_size == 0`** |
| **`T=1..16` Bit-Exact Logits (BARE)** | BARE `0`-env vs `d20a930` ref (explicit equiv env, no LT) | **`bit_diff = 0`, `max_abs = 0.0`** across **`36,254,720`** FP32 floats (`20/20` records) |
| **`T=1..16` Bit-Exact Logits (`1`-env `LT75`)** | `1`-env `LT75` vs full `20+`-env pinned `d20a930` | **`bit_diff = 0`, `max_abs = 0.0`** across **`35,261,440`** FP32 floats (`19/19` records) |
| **`T=1..16` Bit-Exact vs Frozen `667ede1`** | `1`-env `LT75` vs frozen Patch `0017` baseline | **`bit_diff = 0`, `max_abs = 0.0`** across **`35,261,440`** FP32 floats (`19/19` records) |
| **`T`-Invariance (`T = 1, 4, 8, 10, 16`)** | BARE `0`-env row-0 FP32 logits | **`5 / 5 True`** |
| **`p18k` Greedy Anchor (`3/3`)** | `LT75` (`pf4096`/`pf8192`) & BARE `pf8192` | **`a1b3dfaa02f6` (`3/3` exact)**; BARE `pf4096` = `b8d55503c4dc` (`3/3`, identical to Stock `0.2.26`) |
| **Long-form anchors A/B (`pf_pair.*.opus_r1`)** | `LT75`, `pf4096` vs `pf8192` (`step1_summary.json`) | `pf4096`: `311a197f86954631` (`3,548`) + `8bced20e83885dd7` (`5,538`) = `9,086` tok (`59.07 s`); `pf8192`: `70aab87fe7102205` (`3,675`) + `782526bb7d444b8d` (`5,263`) = `8,938` tok (`50.99 s`, `-13.7%` wall / `-12.2%` per-tok) |

---

## 3. Gate 2 — `N = 3` Interleaved `A-B-C` Benchmark (`--prefill 4096`)

Rotated order (`R1: A-B-C`, `R2: B-C-A`, `R3: C-A-B`) on identical `--pack pack-iq3xxs-trunk40`, `--expert-cache 10240`, `--kv int8`, `--kv-resident 20480`, `--vram-reserve-mib 1536`, `--ple-io direct`, `--prefill 4096`, `+15%` PL. Source: [`step1_summary.json`](../runs/20261209_step1_interleaved/step1_summary.json).

### 3.1 Solo MTP (`--mtp q4_0-dvocab --spec 7 --spec-min-p 0.35 --lookup-chain 4`)

| Metric (`N=3` Medians `[min..max]`) | **Arm A: Stock `0.2.26` BARE (`0` env)** | **Arm B: Recipe BARE (`0` env)** | **Arm C: Recipe `LT75 + W16=1024`** | **B vs A** | **B vs C** |
|---|---:|---:|---:|---:|---:|
| **`pp8192` (tok/s)** | `2,503.7` `[2,497.4..2,534.1]` | `2,739.4` `[2,726.7..2,752.8]` | **`2,993.0`** `[2,528.9..3,029.8]` | `+9.4%` | `-8.5%` *(C +9.3%)* |
| **`pp18k` (tok/s)** | `2,400.2` `[2,398.4..2,401.8]` | `2,633.1` `[2,626.6..2,637.7]` | **`3,271.9`** `[3,265.7..3,288.6]` | `+9.7%` | `-19.5%` *(C +24.3%)* |
| **`pp24k` (tok/s)** | `2,318.3` `[2,315.6..2,322.4]` | `2,515.4` `[2,509.4..2,515.8]` | **`3,076.2`** `[3,069.6..3,094.4]` | `+8.5%` | `-18.2%` *(C +22.3%)* |
| **`pp45k` (tok/s)** | `2,259.5` `[2,251.4..2,264.8]` | `2,466.6` `[2,449.9..2,474.2]` | **`3,021.4`** `[2,994.9..3,032.6]` | `+9.2%` | `-18.4%` *(C +22.5%)* |
| **`tg128` decode (tok/s)** | `141.7` `[138.1..152.0]` | **`239.5`** `[226.3..261.5]` | `229.4` `[226.1..232.0]` | **`+69.0%`** | **`+4.4%`** |
| **`p18k` decode (tok/s)** | `224.4` `[223.8..228.5]` | **`379.4`** `[361.4..388.7]` | `349.2` `[345.8..368.4]` | **`+69.1%`** | **`+8.6%`** |
| **`cur_p1` 24K (tok/s)** | `169.3` `[167.5..172.1]` | **`283.2`** `[278.6..286.2]` | `259.2` `[258.8..260.6]` | **`+67.3%`** | **`+9.2%`** |
| **`cur_p2` 45K (tok/s)** | `134.3` `[133.9..136.8]` | **`220.4`** `[220.3..221.5]` | `211.2` `[207.5..213.3]` | **`+64.1%`** | **`+4.4%`** |
| **`cur_mean` (tok/s)** | `151.6` `[150.9..154.4]` | **`251.7`** `[250.0..253.3]` | `235.0` `[234.0..236.2]` | **`+66.0%`** | **`+7.1%`** |
| **Startup Free VRAM (MiB)** | `2,189` `[2,174..2,339]` | **`3,786`** `[3,641..3,786]` | `3,746` `[3,584..3,746]` | **`+1,597`** | **`+40`** |
| **Min Free VRAM (MiB)** | `2,241` `[2,233..2,388]` | **`4,047`** `[4,039..4,051]` | `2,949` `[2,939..2,956]` | **`+1,806`** | **`+1,098`** |
| **Med Power / `gfx_clk` / Junc** | `367.0 W` / `2,906 MHz` / `82 °C` | `376.5 W` / `2,908 MHz` / `85 °C` | `358.5 W` / `2,908 MHz` / `83 °C` | `0` ev / `0` TDR | `0` ev / `0` TDR |

### 3.2 Raw `nospec` (`T = 1`, `--mtp none --spec 2 --suffix-draft 0`)

| Metric (`N=3` Medians `[min..max]`) | **Arm A: Stock `0.2.26` BARE** | **Arm B: Recipe BARE** | **Arm C: Recipe `LT75 + W16=1024`** | **B vs A** |
|---|---:|---:|---:|---:|
| **`tg128` decode (tok/s)** | `120.8` `[107.8..121.7]` | **`149.2`** `[147.1..152.4]` | **`150.8`** `[149.7..152.6]` | **`+23.5%`** |
| **`p18k` decode (tok/s)** | `109.1` `[107.1..112.8]` | **`146.0`** `[145.1..146.2]` | `143.3` `[143.2..143.5]` | **`+33.8%`** |
| **`pp18k` prefill (tok/s)** | `2,382.0` `[2,379.3..2,385.5]` | `2,604.8` `[2,587.0..2,609.9]` | **`3,060.9`** `[3,051.8..3,063.2]` | `+9.4%` (`+28.5%` C) |
| **Startup / Min Free VRAM (MiB)** | `2,922` / `3,284` | **`4,411` / `4,660`** | `4,369` / `3,570` | **`+1,489` / `+1,376`** |
| **Med Power / `gfx_clk` / Junc** | `357.0 W` / `2,926 MHz` / `79 °C` | `373.0 W` / `2,918 MHz` / `82 °C` | `368.0 W` / `2,988 MHz` / `75 °C` | `0` ev / `0` TDR |

---

## 4. Gate 3 — Paired `--prefill 8192` vs `--prefill 4096` (`N = 3`, `W16 = 0`)

Alternated pair order (`R1: 4096->8192`, `R2: 8192->4096`, `R3: 4096->8192`) on the frozen binary (`W16=0`).

| Metric (`N=3` Medians `[min..max]`) | **BARE `pf4096`** | **BARE `pf8192`** | **Δ BARE** | **`LT75` `pf4096`** | **`LT75` `pf8192` (Rec.)** | **Δ `LT75`** |
|---|---:|---:|---:|---:|---:|---:|
| **`pp8192` (tok/s)** | `2,740.8` `[2,289..2,742]` | `3,295.0` `[3,276..3,301]` | `+20.2%` | `2,955.5` `[2,510..2,999]` | **`3,534.1`** `[3,346..3,551]` | **`+19.6%`** |
| **`pp18k` (tok/s)** | `2,602.9` `[2,603..2,609]` | `3,082.6` `[3,083..3,083]` | `+18.4%` | `3,187.4` `[3,177..3,194]` | **`3,787.2`** `[3,780..3,799]` | **`+18.8%`** |
| **`pp24k` (R1, tok/s)** | `2,507.1` | `3,174.4` | `+26.6%` | `3,027.6` | **`3,826.1`** | **`+26.4%`** |
| **`pp45k` (R1, tok/s)** | `2,469.9` | `3,194.5` | `+29.3%` | `2,983.0` | **`3,929.5`** | **`+31.7%`** |
| **`p18k` decode (tok/s)** | `368.4` | `375.1` | `+1.8%` | `352.6` | **`353.0`** | `+0.1%` |
| **`p18k` SHA (`3/3`)** | `b8d55503c4dc` | **`a1b3dfaa02f6`** | Exact `3/3` | **`a1b3dfaa02f6`** | **`a1b3dfaa02f6`** | Exact `3/3` |
| **Startup / Min Free VRAM (MiB)** | `3,795` / `4,053` | `3,795` / `4,052` | `0 MiB` | `3,752` / `4,045` | **`3,752` / `4,053`** | **`0 MiB`** |
| **Med Power / `gfx_clk` / Junc** | `376 W` / `2,896` / `80 °C` | `368 W` / `2,814` / `82 °C` | Clean | `317 W` / `2,941` / `73 °C` | `362 W` / `2,892` / `79 °C` | Clean |

---

## 5. Errata & Accounting Transparency (Prior Internal Reports)

For full scientific transparency, three accounting errors discovered during our pre-freeze forensic audit of earlier internal experimental notes are documented here:

1. **`STRATA_RDNA_Q80_WMMA` bare default:** Prior to Patch `0020`, `rdna_mmvq.cu` left `STRATA_RDNA_Q80_WMMA` accidentally default-ON at `T >= 9` when unset (`max_kl = 0.118`), even though pinned runs forced it `=0`. **Fixed in Patch `0020` (`rdna_mmvq.cu:676-700`, strictly default OFF).**
2. **Multi-slot (`concurrency = 3`) `agg_dec` log parser bug:** Earlier multi-slot parser runs matched only solo `strata serve:` log lines (`batch_log_lines = 0`), printing solo-tail speeds (`244.8–264.0 tok/s`) as multi-slot aggregate decode. Reconciled against raw engine timings (`89,840` tokens, `668.3 s` E2E wall, `740.5 s` summed per-slot decode), the true `concurrency = 3` multi-slot metrics are **`121.3 tok/s/slot`** mean per-slot decode, **`219.6 tok/s`** true interval-union GPU aggregate decode, and **`134.4 tok/s`** E2E wall throughput. Multi-slot batching used a private local drafter not redistributed here and is excluded from public headline claims.
3. **COFF `.cu.obj` vs embedded AMDGPU HSACO:** Passing a Windows COFF `.cu.obj` directly to `llvm-readobj --notes` returns `rc = 1` with `0` kernels checked. `scripts/verify_hsaco_spills.py` extracts the embedded `EM_AMDGPU` (`224`) ELF code object first and verifies **`rc = 0`, `52 / 52` kernels `private_segment_fixed_size == 0`**.
