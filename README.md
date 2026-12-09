# Qwen4-35B-A3B on AMD Radeon RX 7900 XTX (24 GiB, RDNA 3, `gfx1100`) — Strata HIP Recipe

> **GPU naming note:** The repository slug (`qwen4-35b-a3b-amd-9700-xtx-recipe`) is preserved as created; every patch, tuning row, and benchmark in this repository targets **one AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, RDNA 3, `gfx1100`, 96 CUs / 48 WGPs, 96 MB Infinity Cache)** on Windows 11 (WDDM).

---

## Status & Honest Headline

This repository is a **frozen, reproducible, bit-exact engine recipe** built on upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) **`v0.2.27`** (`117c554`) plus **20 verified HIP/speculation patches** (`patches/hip/0001..0020`) and a **public 75-row `gfx1100` hipBLASLt tuning table**, running **Unsloth `Qwen4-35B-A3B-UD-IQ3_XXS`** (`10,240 / 10,240` experts resident in VRAM, `131,072`-token context, built-in Apache-2.0 MTP speculative head — zero private drafter weights required).

**Measured reality across BOTH profiles on one AMD Radeon RX 7900 XTX (Windows 11, stock Adrenalin CLR, `+15%` AMD Power Limit disclosed):**

- **`0`-env BARE (`configs/profile_bare_0env.json`, `--prefill 8192`):** **`251.7 tok/s`** `cur_mean` (`24K`/`45K` decode, `pf4096`), **`375.1–379.4 tok/s`** `p18k` (`146–149 tok/s` raw `T=1` `nospec`), **`3,083–3,295 tok/s`** prefill (`8K–45K` at `--prefill 8192`), **`~3.80–4.05 GiB`** free VRAM.
- **Recommended `1`-env `LT75 + pf8192` (`configs/profile_lt75_pf8192.json`):** **`3,534–3,930 tok/s`** prefill (`8K–45K`, **`+18.8%` to `+31.7%`** over `pf4096`), **`353.0 tok/s`** `p18k` (~6% lower decode than BARE on identical `a1b3dfaa02f6` output; bundled `LT75 + W16=1024` `cur_mean = 235.0 tok/s` in Table 1), **`~3.75–4.05 GiB`** free VRAM (**`0 MiB`** VRAM penalty vs `pf4096`).
- **Content-dependent solo MTP decode:** Built-in MTP decode speed varies by workload and context regime — **`~220–265 tok/s`** generating or editing code (including `59K–91K` multi-turn coding), **`~143–160 tok/s`** on long-context codebase reading (`16K–256K` all-VRAM), **`~127–130 tok/s`** tiered over DDR4 (`384K–512K`), and **`~146–151 tok/s`** raw `nospec` (`T=1`, without MTP).
- **VRAM & stability:** **`+1.6–1.8 GiB`** combined free-VRAM recovery vs stock `v0.2.26` (`STRATA_HIP_SLAB_ARENA=1` contributes `~462 MiB` standalone WDDM overhead savings + removing legacy `Q8_PACKED`/`Q6_PACKED`/`EXPDEC` saves `~1.1 GiB` + keeping `W16=0`), **`10,240 / 10,240` experts resident**, **`0` evictions**, **`0` TDRs**, stock `C:\WINDOWS\SYSTEM32\amdhip64_7.dll` (`0` System32 or Windows registry edits).
- **Internal long-context solo decode trajectory:** In separate internal multi-turn agentic sessions (not reproducible from this engine-only repository), pure decode rose from **`~170–182 tok/s`** (`170.1` median / `176–182` aggregate on Day 1) to **`244–252 tok/s`** (`+39–48%`).
- **What we did NOT hit (stated upfront):** We did **not** reach `300+ tok/s` sustained solo decode on general reasoning/agentic workloads. Per-round HIP verify profiling (`T=1..16`) showed why: at `~2.3–2.8` accepted tokens/round with built-in MTP, memory bandwidth (`24 GiB` GDDR6 across 256-expert MoE + 30 GDN + 10 QSA + Hyper-Connections) bounds sustained solo decode around `~245–265 tok/s`, and aggressive lossy shortcuts (`HC INT8`, `Q8_0 WMMA`) broke logit fidelity (`KL 0.118–17.7`) and were rejected or defaulted OFF.
- **Power disclosure:** All benchmark tables below were measured with **`+15%` AMD Adrenalin Power Limit** (`~360–380 W` sustained board power, continuously sampled alongside `gfx_clk`, junction temperature, free VRAM, and Windows TDR logs across interleaved rounds).

---

## Recipe Card

| Item | Pin / Value |
|---|---|
| **GPU** | AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, RDNA 3, `gfx1100`, 96 CUs / 48 WGPs, 96 MB Infinity Cache) |
| **OS & Runtime** | Windows 11 (WDDM), stock Adrenalin CLR (`C:\WINDOWS\SYSTEM32\amdhip64_7.dll`), zero System32/registry edits |
| **HIP Compiler / SDK** | AMD TheRock Windows nightlies **`rocm 10.2.0a20260930`** (`clang++` LLVM 22+; avoids ROCm 6.4 LLVM 20.0.0 `permlanex16` silicon codegen bug) |
| **Upstream Engine** | [`Niko1221/Strata`](https://github.com/Niko1221/Strata) tag **`v0.2.27`** (`117c554a849ee34b46be7055de552d32fb1aa2b1`, base tree `b2a6d32e...`) |
| **Patch Series** | `patches/hip/0001..0020` (`git am` clean, `0` conflicts -> verified tree **`8b1198cf9b2e91cf0b1d855e062faaa55ffdbd46`**) |
| **Model & Quant** | Unsloth **`Qwen4-35B-A3B-UD-IQ3_XXS`** (`pack-iq3xxs-trunk40`, `10,240/10,240` resident experts, `--kv int8`, `--kv-resident 20480`, `--ple-io direct`) |
| **Drafter (Default)** | Built-in Apache-2.0 MTP (`--mtp q4_0-dvocab --spec 7 --spec-min-p 0.35 --lookup-chain 4`) + default-ON MIT `JsonCopyDrafter` |
| **Recommended Profile** | **`1`-env `LT75` + `--prefill 8192`** (`configs/profile_lt75_pf8192.json`, `tuning/gfx1100-hipblaslt-100500-qwen4-2048-75row.txt`) |
| **Zero-Env Profile** | **`0`-env BARE** (`configs/profile_bare_0env.json`) — all 12 bit-exact RDNA 3 wins + HIP slab arena activate automatically |
| **Power Limit** | `+15%` AMD Adrenalin Power Limit (`~360–380 W` sustained; identical across all interleaved arms) |
| **Verification Manifest** | [`pins.json`](pins.json) + `python3 scripts/verify_pins.py` |

---

## Measured Speed

All numbers below come directly from [`runs/20261209_step1_interleaved/step1_summary.json`](runs/20261209_step1_interleaved/step1_summary.json) (parsed from exact `strata serve:` engine log lines across `N = 3` rotated interleaved rounds, with continuous ~1.2 s ADL PMLog power/clock/temperature/VRAM/TDR telemetry).

### 1. Interleaved `N = 3` A-B-C Benchmark (`--prefill 4096`, Rotated Order `R1: A-B-C`, `R2: B-C-A`, `R3: C-A-B`)

- **Arm A (`Stock 0.2.26 BARE`):** Upstream prebuilt `v0.2.26` (`prebuilt-0.1.74` + bundled system ROCm) — **`0` env vars**.
- **Arm B (`Recipe BARE`):** Patched `v0.2.27` + `0001..0020` (`TheRock 10.2.0`) — **`0` env vars**.
- **Arm C (`Recipe Pinned`):** Patched `v0.2.27` + `0001..0020` (`TheRock 10.2.0`) — `STRATA_HIPBLASLT_TUNING=75-row` + `STRATA_PF_W16_CACHE_MIB=1024`.

> **Attribution note:** Arm A vs Arm B measures the **cumulative 20-patch + TheRock `10.2.0` gain a fresh bare-CLI user gets out of the box** (`0` env vars). Arm B vs Arm C compares bare vs bundled `LT75 + W16=1024` on the identical binary (Arm B beats Arm C on decode by `+7.1% cur_mean` / `+8.6% p18k` / `+4.4% tg128` and on VRAM by `+1,098 MiB`, while Arm C beats Arm B on prefill by `+24.3% pp18k`). Table 2 isolates `W16=0` on prefill, `p18k`, and Long-form anchors A/B (proving `W16=1024` costs `1,096 MiB` VRAM for only `+2.6%` prefill and should stay default-OFF; no separate `LT75, W16=0` `cur_mean` run was taken).

#### Solo MTP (`--mtp q4_0-dvocab --spec 7 --spec-min-p 0.35 --lookup-chain 4`)

| Metric (`N=3` Medians `[min..max]`) | **Arm A: Stock `0.2.26` BARE (`0` env)** | **Arm B: Recipe BARE (`0` env)** | **Arm C: Recipe `LT75 + W16=1024`** | **B vs A** | **B vs C** |
|---|---:|---:|---:|---:|---:|
| **`pp8192` (tok/s)** | `2,503.7` `[2,497..2,534]` | `2,739.4` `[2,727..2,753]` | **`2,993.0`** `[2,529..3,030]` | `+9.4%` | `-8.5%` *(C +9.3%)* |
| **`pp18k` (tok/s)** | `2,400.2` `[2,398..2,402]` | `2,633.1` `[2,627..2,638]` | **`3,271.9`** `[3,266..3,289]` | `+9.7%` | `-19.5%` *(C +24.3%)* |
| **`pp24k` (tok/s)** | `2,318.3` `[2,316..2,322]` | `2,515.4` `[2,509..2,516]` | **`3,076.2`** `[3,070..3,094]` | `+8.5%` | `-18.2%` *(C +22.3%)* |
| **`pp45k` (tok/s)** | `2,259.5` `[2,251..2,265]` | `2,466.6` `[2,450..2,474]` | **`3,021.4`** `[2,995..3,033]` | `+9.2%` | `-18.4%` *(C +22.5%)* |
| **`tg128` decode (tok/s)** | `141.7` `[138.1..152.0]` | **`239.5`** `[226.3..261.5]` | `229.4` `[226.1..232.0]` | **`+69.0%`** | **`+4.4%`** |
| **`p18k` decode (tok/s)** | `224.4` `[223.8..228.5]` | **`379.4`** `[361.4..388.7]` | `349.2` `[345.8..368.4]` | **`+69.1%`** | **`+8.6%`** |
| **`cur_p1` 24K decode (tok/s)** | `169.3` `[167.5..172.1]` | **`283.2`** `[278.6..286.2]` | `259.2` `[258.8..260.6]` | **`+67.3%`** | **`+9.2%`** |
| **`cur_p2` 45K decode (tok/s)** | `134.3` `[133.9..136.8]` | **`220.4`** `[220.3..221.5]` | `211.2` `[207.5..213.3]` | **`+64.1%`** | **`+4.4%`** |
| **`cur_mean` decode (tok/s)** | `151.6` `[150.9..154.4]` | **`251.7`** `[250.0..253.3]` | `235.0` `[234.0..236.2]` | **`+66.0%`** | **`+7.1%`** |
| **Startup / Min Free VRAM (MiB)** | `2,189` / `2,241` | **`3,786` / `4,047`** | `3,746` / `2,949` *(W16=-1.1G)* | **`+1,597` / `+1,806`** | **`+40` / `+1,098`** |
| **Med Power / `gfx_clk` / Peak Junc** | `367.0 W` / `2,906 MHz` / `82 °C` | `376.5 W` / `2,908 MHz` / `85 °C` | `358.5 W` / `2,908 MHz` / `83 °C` | `0` evict / `0` TDR | `0` evict / `0` TDR |

#### Raw `nospec` (`T = 1`, `--mtp none --spec 2 --suffix-draft 0`)

| Metric (`N=3` Medians `[min..max]`) | **Arm A: Stock `0.2.26` BARE (`0` env)** | **Arm B: Recipe BARE (`0` env)** | **Arm C: Recipe `LT75 + W16=1024`** | **B vs A** | **B vs C** |
|---|---:|---:|---:|---:|---:|
| **`tg128` decode (tok/s)** | `120.8` `[107.8..121.7]` | **`149.2`** `[147.1..152.4]` | **`150.8`** `[149.7..152.6]` | **`+23.5%`** | `-1.1%` |
| **`p18k` decode (tok/s)** | `109.1` `[107.1..112.8]` | **`146.0`** `[145.1..146.2]` | `143.3` `[143.2..143.5]` | **`+33.8%`** | `+1.9%` |
| **`pp18k` prefill (tok/s)** | `2,382.0` `[2,379..2,386]` | `2,604.8` `[2,587..2,610]` | **`3,060.9`** `[3,052..3,063]` | `+9.4%` | `-14.9%` *(C +17.5%)* |
| **Startup / Min Free VRAM (MiB)** | `2,922` / `3,284` | **`4,411` / `4,660`** | `4,369` / `3,570` | **`+1,489` / `+1,376`** | **`+42` / `+1,090`** |

### 2. Recommended Profile — Paired `--prefill 8192` vs `--prefill 4096` (`N = 3` Interleaved, `W16 = 0`)

Tested on the frozen patched binary (`036ebe5a...`) with **`W16=0`** under both **`0`-env BARE** and **`1`-env `LT75`** (`STRATA_HIPBLASLT_TUNING` only):

| Metric (`N=3` Medians `[min..max]`) | **BARE `pf4096`** | **BARE `pf8192`** | **`LT75` `pf4096`** | **`LT75` `pf8192` (Recommended)** | **Δ `LT75` (`8192` vs `4096`)** |
|---|---:|---:|---:|---:|---:|
| **`pp8192` (tok/s)** | `2,740.8` | `3,295.0` `[3,276..3,301]` | `2,955.5` `[2,510..2,999]` | **`3,534.1`** `[3,346..3,551]` | **`+19.6%`** |
| **`pp18k` (tok/s)** | `2,602.9` | `3,082.6` `[3,083..3,083]` | `3,187.4` `[3,177..3,194]` | **`3,787.2`** `[3,780..3,799]` | **`+18.8%`** |
| **`pp24k` (R1, tok/s)** | `2,507.1` | `3,174.4` | `3,027.6` | **`3,826.1`** | **`+26.4%`** |
| **`pp45k` (R1, tok/s)** | `2,469.9` | `3,194.5` | `2,983.0` | **`3,929.5`** | **`+31.7%`** |
| **`p18k` decode (tok/s)** | `368.4` | `375.1` | `352.6` | **`353.0`** | `+0.1%` |
| **`p18k` SHA (`3/3`)** | `b8d55503c4dc` | **`a1b3dfaa02f6`** (`3/3`) | **`a1b3dfaa02f6`** (`3/3`) | **`a1b3dfaa02f6`** (`3/3`) | Exact `3/3` |
| **Long-form anchors A/B (ctok / wall)** | `9,004` / `63.18 s` | `9,017` / `55.61 s` | **`9,086` / `59.07 s`** *(pf4096 anchor)* | **`8,938` / `50.99 s`** *(pf8192 anchor)* | **`-13.7%` wall / `-12.2%` per-tok** |
| **Startup / Min Free VRAM (MiB)** | `3,795` / `4,053` | `3,795` / `4,052` | `3,752` / `4,045` | **`3,752` / `4,053`** | **`0 MiB` penalty** |
| **Med Power / `gfx_clk` / Peak Junc** | `376 W` / `2,896` / `80 °C` | `368 W` / `2,814` / `82 °C` | `317 W` / `2,941` / `73 °C` | `362 W` / `2,892` / `79 °C` | `0` evict / `0` TDR |

---

## High-Context (`128K` / `256K` / `512K` Tiered DDR4) & Multi-Session Concurrency

Because `STRATA_HIP_SLAB_ARENA=1` + bare-CLI default cleanup recovered `+1.6–1.8 GiB` of WDDM VRAM, one **24 GiB RX 7900 XTX (`10,240/10,240` experts resident, `1`-env `LT75`, `--prefill 8192`, `+15%` PL, `96 GiB DDR4` host RAM)** scales cleanly from **`128K`/`256K` 100% all-VRAM** to **`512K` tiered** and **`N = 2 / 4 / 8` concurrent sessions** (`0` expert evictions, `0` TDRs across all runs). Full tables, 6-turn coding loop (`45.7K → 91.3K`, `218.9 tok/s` pure decode / `180.6 tok/s` E2E / `86.2%` warm KV hit), and portable configs live in [`docs/HIGH_CONTEXT_AND_CONCURRENCY.md`](docs/HIGH_CONTEXT_AND_CONCURRENCY.md) and [`runs/20261209_highctx_and_multislot/`](runs/20261209_highctx_and_multislot/). *(Note: the codebase-reading and coding-session prompts were drawn from a private Python project not redistributed here, so these high-context rows are reference measurements rather than byte-for-byte reproducible from this repository.)*

| Profile / Case | `N` | Mode (`max_ctx / kv_res`) | Live Ctx (Total) | Cold Prefill (`tok/s`) | Per-Slot Dec (`tok/s`) | **True Agg Dec (`tok/s`)** | **vs `1×` Solo** | Min Free VRAM (`MiB`) | Host RAM (`GiB`, DDR4) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Solo `16K → 112K`** | `1` | `131072 / 131072` (100% VRAM) | `15.9K → 111.3K` | `3,167 → 3,096` | `151.3 → 145.0` *(codebase reading)* | `151.3 → 145.0` | `1.00×` | `2,541` | — |
| **Solo `128K` 6-Turn Coding** | `1` | `131072 / 131072` (100% VRAM) | `45.7K → 91.3K` | `2,956` *(cold)* | **`218.9`** *(252–263 code)* | **`218.9`** *(180.6 E2E)* | `1.00×` | `2,333` | — |
| **Solo `256K` Coding** | `1` | `262144 / 262144` (**100% VRAM**) | **`255.5K`** | **`2,850.5`** | **`152.3`** | **`152.3`** | `1.00×` | **`1,149`** | `61.69` |
| **Solo `512K` Tiered** | `1` | `524288 / 131072` (DDR4 Tiered) | **`506.0K`** | **`2,417.4`** | **`127.4`** | **`127.4`** | `1.00×` | **`1,884`** | `68.15` |
| **`2×` Coding (All-VRAM)** | `2` | `81920 / 81920` (All-VRAM) | `134.2K` | `2,322.4` | `80.7` *(lockstep `1.83×`)* | **`147.8`** | **`0.85×`** *(vs 174.7)* | `1,199` | `59.52` |
| **`4×64K` (Best Multi-Session)** | `4` | `65536 / 32768` (DDR4 Tiered) | `196.1K` | **`2,901.3`** | `43.9` *(lockstep `3.69×`)* | **`162.0`** | **`0.84×`** *(vs 193.2)* | **`1,678`** | `63.91` |
| **`4×128K` Coding (`512K`)** | `4` | `131072 / 32768` (DDR4 Tiered) | **`443.4K`** | **`2,665.0`** | *(cold pipelined wave)* | — | — | `1,101` | `71.55` |
| **`8×64K` Max (`512K`)** | `8` | `65536 / 16384` (DDR4 Tiered) | **`390.5K`** | **`2,763.5`** | `22.3` *(lockstep `6.84×`)* | **`152.6`** | **`0.79×`** *(vs 193.2)* | `773` | `71.15` |

- **Honest multi-session takeaway:** Under Apache-2.0 `--batch-mtp`, lockstep multi-slot aggregate decode runs at **`0.79×–0.85×` of `1×` solo** because `--batch-mtp` shares a fixed `kVerifyNarrowT = 8` verify window across active slots (`N=8` splits `1×8` = zero speculation/slot) and raises 256-expert MoE fan-out. Use **`N = 1` Solo** (`configs/profile_lt75_pf8192.json`, `profile_lt75_256k_vram.json`, `profile_lt75_512k_tiered.json`) for maximum raw throughput and lowest latency, or **`N = 4` (`kv_resident = 32768`, `configs/profile_lt75_batch4_sweetspot.json`)** for multi-agent/multi-user workloads with tool/`pytest`/human think gaps (avoiding Windows WDDM prefill throttling seen when pushing tiered `N=4` to `kv_resident = 49152`).

---

## Verification Gates

All numerical and safety evidence is committed in [`runs/20261209_step1_interleaved/`](runs/20261209_step1_interleaved/) and pinned in [`gates/anchors.json`](gates/anchors.json):

| Gate | Scope | Verified Result |
|---|---|---|
| **Unit test (`gfx11_extra_test`)** | `clang++ -std=c++20` (linked with `arch_defaults.cpp`) | **`gfx11_extra_test: OK`** (`32` Linux / `34` Windows default table entries, `0` banned flags) |
| **Zero-Spill HSACO ELF Audit** | Extracted embedded AMDGPU ELF from `rdna_mmvq.cu.obj` via `scripts/verify_hsaco_spills.py` | **`rc = 0`, `52 / 52` kernels `private_segment_fixed_size == 0` (`0` spills)** |
| **Bit-Exact Logits (`T=1..16`, BARE `0`-env)** | BARE patched `strata.exe` vs reference `d20a930` (explicit equiv env, no LT) | **`bit_diff = 0`, `max_abs = 0.0` across `36,254,720` (`36.3M`) FP32 floats (`20/20` records)** |
| **Bit-Exact Logits (`T=1..16`, `1`-env `LT75`)** | `1`-env `LT75` vs full `20+`-env pinned `d20a930` AND vs frozen `667ede1` base | **`bit_diff = 0`, `max_abs = 0.0` across `35,261,440` (`35.3M`) FP32 floats (`19/19` records)** |
| **`T`-Invariance (`T = 1, 4, 8, 10, 16`)** | Row-0 FP32 logits under BARE `0`-env | **`5 / 5 True`** (zero speculative window-size drift) |
| **Greedy `p18k` Determinism (`3/3`)** | `LT75` (`pf4096` & `pf8192`) and BARE `pf8192` | **`a1b3dfaa02f6`** (`3/3` identical); BARE `pf4096` matches Stock `0.2.26` BARE (`b8d55503c4dc`, `3/3`) |
| **Long-form anchors A/B (`pf4096` vs `pf8192`)** | Cold-vs-cold 4K + 6K structured generation (`LT75`, `step1_summary.json` `pf_pair.*.opus_r1`) | `pf4096`: `311a197f86954631` (`3,548`) + `8bced20e83885dd7` (`5,538`) = `9,086` tok; `pf8192`: `70aab87fe7102205` (`3,675`) + `782526bb7d444b8d` (`5,263`) = `8,938` tok |

### Running `gates/verify_gates.py`

```powershell
# 1. Compare two STRATA_LOGITS_DUMP binary files float-by-float across T=1..16 (bit-exact):
python gates\verify_gates.py compare-logits ref_logits.bin cand_logits.bin --max-abs 0.0

# 2. Verify row-0 FP32 T-invariance across speculative window dumps (T=1, 4, 8, 10, 16):
python gates\verify_gates.py check-t-inv tinv_T1.bin tinv_T4.bin tinv_T8.bin tinv_T10.bin tinv_T16.bin

# 3. Verify live server greedy determinism & needle recall (3 repeats):
python gates\verify_gates.py check-greedy --base-url http://127.0.0.1:8080/v1 --repeats 3
```

---

## Features & Default Switch Policy

Patch `0020` fixes `gfx11_discrete_exact_env()` (`engine/include/strata/core/gfx11_extra.hpp`) so every proven bit-exact RDNA 3 optimization activates automatically via `set_if_unset` (any explicit `=0` user kill switch always wins):

- **Promoted Default-ON (`12` bit-exact wins):**
  `STRATA_HIP_SLAB_ARENA=1` (packs 496 dense tensors into 1 slab, saving `~462 MiB` standalone WDDM overhead — combining with removing `Q8_PACKED`/`Q6_PACKED`/`EXPDEC` (`~1.1 GiB`) and keeping `W16=0` for the full `+1.6–1.8 GiB` recovery vs Stock `0.2.26`), `STRATA_DF_PLE=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_OUT_QUANT_FUSE=1`, `STRATA_VERIFY_ZERO_DOORBELL_SYNC=1`, `STRATA_GDN_QKVZ_FUSE=1`, `STRATA_NORM_ROPE=1`, `STRATA_QSA_PAIR_FUSE=1`, `STRATA_HC_Q8_RDNA=2`, `STRATA_JSON_COPY=1`, `STRATA_DEFER_MTP=1`, `STRATA_PF_EXPERT_BATCH=1` (`MAX_ROWS=64`).
- **Removed Harmful / Legacy Defaults (`5`):**
  `STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_EXPDEC`, `STRATA_GDN_SPLIT`, `STRATA_LOOKCONF` (`=0`).
- **Strictly Opt-In Default-OFF (experimental, lossy, or VRAM-heavy):**
  `STRATA_RDNA_Q80_WMMA=0` (failed `KL <= 0.005` at `KL=0.118`), `STRATA_RDNA_Q6K_WMMA=0` (opt-in `T >= 10`, `KL=8.81e-12`), `STRATA_PF_W16_CACHE_MIB=0` (`-1.1 GiB` VRAM tax for `+2.6%` prefill), `STRATA_PF_H11P_Q4KD=0`, `STRATA_APPLOCAL_HIP=0`, `STRATA_SPEC_COST=0`, `STRATA_QSA_UNION=0`.

---

## Known Limits

1. **Sustained solo ceiling (`~245–265 tok/s`):** Built-in Apache-2.0 MTP averages `~2.3–2.8` accepted tokens/round on reasoning/agentic workloads. Breaking `300+ tok/s` sustained solo requires either a stronger open speculative drafter or higher memory bandwidth, not further bit-exact kernel micro-tuning on `gfx1100`.
2. **Power limit (`+15%` AMD PL):** Benchmarks ran at `+15%` PL (`~360–380 W`). At stock `0%` PL (`~355 W` board cap), expect slightly lower sustained boost clocks during long `45K` prefills.
3. **Why `STRATA_PF_W16_CACHE_MIB=0` stays default OFF:** Caching dequantized FP16 prefill weights consumes `1,096 MiB` VRAM for only `+2.6%` prefill (`3,187 -> 3,272 tok/s`). Using `--prefill 8192` + `75`-row LT delivers `3,787–3,930 tok/s` at **`0 MiB` VRAM penalty**.
4. **Why `STRATA_RDNA_Q80_WMMA=0` stays default OFF:** Measured `max_kl = 0.118` (23× above `0.005` gate) and slower than Patch `0018`'s bit-exact 1-pass `Q80_WIDE16` kernel.
5. **Single-stream `q8_cnt` assumption:** The fused verify scratch/quantization counters in `fused_gr.cu` / `rdna_mmvq.cu` assume Strata's single-verify-stream execution model (safe under standard `strata serve`; concurrent multi-stream verify invocations on the same context would require per-stream state).
6. **Multi-slot (`concurrency=3`) batching is experimental and excluded from headline claims:** Multi-slot `concurrency=3` experiments used a locally trained private DFlash 2 drafter (**not redistributed here**). Reconciled multi-slot throughput on long-context workloads was **`121.3 tok/s/slot`** per-slot mean (`219.6 tok/s` true interval-union GPU aggregate, `134.4 tok/s` E2E) — slower per-slot than solo `~250 tok/s` and sensitive to KV-headroom pressure on 24 GiB.
7. **Target scope:** Verified on Windows 11 + AMD Radeon RX 7900 XTX (`gfx1100`) + TheRock `10.2.0`. Linux ROCm and RDNA 4 (`gfx1201`) are not tested by this recipe.

---

## Build and Run (Windows, RX 7900 XTX)

Full step-by-step instructions (including TheRock `10.2.0` installation and `strata pack` setup) are in [`docs/BUILD_WINDOWS_XTX.md`](docs/BUILD_WINDOWS_XTX.md).

### 1. Verify Recipe Pins

```powershell
python scripts\verify_pins.py
```

### 2. Clone, Patch, Verify Tree SHA, Build & Zero-Spill Audit

```powershell
.\scripts\setup_windows.ps1 `
    -StrataDir C:\work\Strata `
    -RocmDevelRoot C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel
```

This checks out `Niko1221/Strata @ v0.2.27` (`117c554`), applies `patches/hip/0001..0020` via `git am`, asserts exact patched tree SHA `8b1198cf9b2e91cf0b1d855e062faaa55ffdbd46`, compiles `strata.exe` for `gfx1100`, runs `gfx11_extra_test`, and audits `rdna_mmvq.cu.obj` for `52/52` zero-spill kernels.

### 3. Serve (Recommended `1`-Env `LT75` + `--prefill 8192`)

```powershell
.\scripts\serve_lt75.ps1 `
    -StrataExe C:\work\Strata\build-therock102\strata.exe `
    -RocmBin C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel\bin `
    -ModelDir C:\models\qwen4 `
    -DraftVocab C:\work\Strata\data\draft_vocab_latin.bin `
    -Prefill 8192
```

Or run completely **zero-env bare** (`configs/profile_bare_0env.json`):

```powershell
.\scripts\serve_bare.ps1 `
    -StrataExe C:\work\Strata\build-therock102\strata.exe `
    -RocmBin C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel\bin `
    -ModelDir C:\models\qwen4 `
    -DraftVocab C:\work\Strata\data\draft_vocab_latin.bin `
    -Prefill 8192
```

---

## The Patch Series (`patches/hip/`)

20 clean `git format-patch` files applied on `Niko1221/Strata @ v0.2.27` (`117c554` -> verified tree `8b1198cf...`). Full SHA-256 table in [`patches/hip/SERIES.md`](patches/hip/SERIES.md):

| Range | Theme | Key Result |
|---|---|---|
| `0001–0003` | Router 256×8, `small_mmvq` `T<=8`, exact-FP32 2-kernel RDNA 3 HC `Q8_0` | Replaced slow generic HIP paths; eliminated `T<=8` WMMA overhead |
| `0004–0008` | Lossless MTP sliding window `W=4096`, Wave32 QSA INT8 v3, `q4_lite` MoE `sub16/sub8`, GDN 2D/fused/split, HC v2 | Major solo decode uplift (`+50%` over stock) + `T`-invariance fixed |
| `0009–0011` | MIT `JsonCopyDrafter` (`llamAmpere`), opt-in Copy-Resume, opt-in DFlash 2 hooks | Structured-output copy acceleration (default ON via `STRATA_JSON_COPY=1`) |
| `0012–0014` | Zero-doorbell sync, GDN `qkv+z` fusion, QSA pair fusions, split-graph verify, `STRATA_PF_EXPERT_BATCH` | Prefill & decode kernel launch reduction (`pp18k` > `3.7K` w/ `LT75`) |
| `0015–0016` | Opt-in multi-slot `DF2_MAX_T=16`, draft buckets, idle prefill borrow, `STRATA_OUT_QUANT_FUSE=1` | 40× GDN+QSA->`q8_1` fusion; experimental multi-slot plumbing (default OFF) |
| `0017` | **`STRATA_HIP_SLAB_ARENA=1`** (496 tensors -> 1 slab), opt-in app-local CLR hook, `H11P`, HGL flush | **`~462 MiB`** standalone WDDM overhead saved (combining with removing `Q8/Q6_PACKED`/`EXPDEC` + `W16=0` for **`+1.6–1.8 GiB`** total free VRAM vs Stock `0.2.26`) |
| `0018–0019` | Bit-exact `T=9..16` cliff reduction (`-191` net / `-221` cliff launches/round out of `+439`; hot-L3 2-slice HC beat 1-pass `wide16` and was kept), router 256-WG, GDN split `T>=8`, HC `gr_up` N-split (`T<=2`), opt-in Q6_K WMMA (`KL=8.81e-12`) | Cut `T=8->10` cliff; `52/52` zero-spill kernels |
| `0020` | Discrete RDNA 3 bare-CLI defaults cleanup (`Q80_WMMA` & `LOOKCONF` OFF, remove 4 legacy flags, promote 12 bit-exact wins) | `0`-env bare matches pinned performance & VRAM; `bit_diff=0` across `36.3M` floats |

---

## What Didn't Work (Summary)

Full negative-results engineering log in [`docs/WHAT_DIDNT_WORK.md`](docs/WHAT_DIDNT_WORK.md):

| Dead End | Measured Outcome | Decision |
|---|---|---|
| **ROCm 6.4 (LLVM 20.0.0)** | `permlanex16` Wave32 silicon codegen corruption on `gfx1100` | Banned; require AMD TheRock `10.2.0` (LLVM 22+) |
| **`STRATA_HC_Q8_RDNA` INT8 HC** | `KL = 8.0–17.7` logit collapse | Rejected; kept exact-FP32 HC (`STRATA_HC_Q8_RDNA=2`) |
| **`STRATA_RDNA_Q80_WMMA` (`T >= 9`)** | `max_kl = 0.118` (23× over `0.005` gate) and slower than `Q80_WIDE16` | Flipped default OFF in Patch `0020` |
| **`STRATA_PF_W16_CACHE_MIB=1024`** | `-1,096 MiB` VRAM for only `+2.6%` prefill (`3,187 -> 3,272 tok/s`) | Kept default OFF; `--prefill 8192` gives `+19..32%` at `0 MiB` cost |
| **`TreeWY` / `SAM` / `HybridSpec`** | 256-expert MoE routing fan-out explodes with tree width; SAM/HybridSpec net neutral/negative | Rejected |
| **Persistent-group MoE `sgrid` reuse (Item 3d)** | Passed `bit_diff=0` & `priv=0`, but regressed Solo MTP `T4..T16` by `+0.03..+0.57 ms` due to static `g += gridDim.y` tail-wave imbalance on skewed MoE groups | Reverted |
| **App-local `#17666` CLR overlap** | Falsified on stock Adrenalin Windows WDDM; zero clean E2E win | Kept opt-in OFF (`STRATA_APPLOCAL_HIP=0`), stay on stock CLR |
| **Multi-slot `agg_dec` parser bug** | Missed batched slot log lines and overstated multi-slot (`concurrency=3`) decode (`244.8` vs true `121.3` per-slot / `219.6` interval-union) | Formally corrected via Erratum in `FINAL_ENGINE_BENCHMARK_REPORT.md`; fixed in `scripts/bench_interleaved.py` |

---

## Repository Map

```text
.
├── README.md                          # Recipe card, honest speed tables, gates, build & run
├── DECISION_LOG.md                    # Append-only chronological engine engineering log
├── pins.json                          # Machine-readable upstream, patch, tuning & anchor pins
├── LICENSE                            # MIT License (recipe repo)
├── THIRD_PARTY_MIT_LLAMAMPERE.md      # Verbatim MIT notice for JsonCopyDrafter (must ship w/ binaries)
├── patches/hip/                       # 20 verified git format-patch files + SERIES.md
├── tuning/                            # Public 75-row gfx1100 hipBLASLt tuning table
├── configs/                           # Portable 0-env bare, 1-env LT75 (128K/256K/512K), and 4x64K sweet-spot profiles
├── scripts/                           # setup_windows.ps1, serve_*.ps1, verify_pins.py, verify_hsaco_spills.py, bench_interleaved.py, win_gpu_telemetry.py
├── gates/                             # anchors.json + verify_gates.py (logits bit-exact, T-inv, greedy)
├── docs/                              # BUILD_WINDOWS_XTX.md, HIGH_CONTEXT_AND_CONCURRENCY.md, WHAT_DIDNT_WORK.md, BENCHMARK_METHODOLOGY.md
├── runs/                              # Sanitized raw JSONs (20261209_step1_interleaved/ + 20261209_highctx_and_multislot/)
└── reports/                           # FINAL_ENGINE_BENCHMARK_REPORT.md + sanitized engine archive/
```

---

## Credits & Licences

- **Recipe repository (docs, configs, scripts, tuning):** MIT License ([`LICENSE`](LICENSE)).
- **Upstream engine & `patches/hip/`:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.27`), MIT License (`Copyright (c) 2026 Niko1221 and the Strata contributors`).
- **JSON-escape copy drafter (`Patch 0009`):** Ported from [`JakeATX/llamAmpere`](https://github.com/JakeATX/llamAmpere) (`v0.8.1`, commit `56cec26e`), MIT License — verbatim notice in [`THIRD_PARTY_MIT_LLAMAMPERE.md`](THIRD_PARTY_MIT_LLAMAMPERE.md).
- **Recipe-card structure inspiration:** [`jayleaton/qwen4-35b-a3b-tensorfold`](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold) (`r9700` recipe card).
- **Model & Quantization:** Qwen team (`Qwen4-35B-A3B`, Apache-2.0) and Unsloth (`UD-IQ3_XXS` GGUF; no weights are redistributed in this repository).
- **Toolchain:** AMD TheRock Windows ROCm `10.2.0` nightlies.

<!-- benchmark: qwen4-mtp-2026-12-09 -->

## Benchmark: Qwen4-35B-A3B-UD-IQ3_XXS — MTP enabled

**Date:** 2026-12-09  
**Hardware:** AMD Radeon RX 7900 XTX 24GB  
**Backend:** HIP / ROCm  
**Engine:** Strata  
**Model:** Qwen4-35B-A3B-UD-IQ3_XXS  
**Quantization:** IQ3_XXS trunk + native MTP runtime  
**Context:** 8192 tokens  
**KV cache:** INT8  

### Performance comparison

| Metric | Without MTP | With MTP |
|---|---:|---:|
| Generation speed | 144.3 tok/s | **193.7 tok/s** |
| Time per token | 6.93 ms | **5.16 ms** |
| Generated tokens | 1024 | 1024 |

**Generation speed improvement: +34.3%**

### MTP statistics

| Metric | Result |
|---|---:|
| Draft tokens proposed | 568 |
| Draft tokens accepted | 436 |
| Acceptance rate | 76.8% |
| MTP runtime VRAM | 508 MiB |
| MTP experts VRAM | 432 MiB |
| MTP dense weights VRAM | 61 MiB |

### Prompt performance

| Metric | Result |
|---|---:|
| Prompt tokens | 48 |
| Prompt processing time | 308.7 ms |
| Prompt processing speed | 155.5 tok/s |

### Configuration

```json
{
  "args": [
    "--mtp", "/home/sn/ai-models/qwen4/mtp-qwen4-35b-runtime",
    "--draft", "mtp",
    "--suffix-draft", "0",
    "--spec", "2"
  ]
}
```

### Notes

- MTP draft layer successfully loaded from the extracted Qwen4 GGUF shard.
- MTP runtime loaded 508 MiB into GPU VRAM.
- 436 draft tokens were accepted out of 568 proposed.
- Suffix drafting was disabled to isolate MTP performance.
- Benchmark generated 1024 completion tokens.
- Results are from a Linux / ROCm 7.17 environment and should not be directly compared with benchmarks from other software stacks.

