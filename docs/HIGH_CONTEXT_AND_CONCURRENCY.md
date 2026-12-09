# High-Context (`128K` / `256K` / `512K` Tiered DDR4) & Multi-Session Concurrency Guide

Measured on the frozen patched binary (`Niko1221/Strata @ v0.2.27` + `patches/hip/0001..0020`, tree `8b1198cf9b2e...`, reference binary SHA-256 `036ebe5a...`) on **one AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, `gfx1100`) + `96 GiB DDR4` host RAM** (Windows 11 WDDM, stock Adrenalin CLR, `+15%` AMD Power Limit disclosed).

- **Environment:** **1 env var only** (`STRATA_HIPBLASLT_TUNING` pointing to `tuning/gfx1100-hipblaslt-100500-qwen4-2048-75row.txt`).
- **Common flags:** `--prefill 8192 --kv int8 --expert-cache 10240 --ple-io direct --mtp q4_0-dvocab --spec 7 --spec-min-p 0.35 --lookup-chain 4` (`+ --batch N --batch-mtp` for `N > 1`).
- **Hard invariants maintained across EVERY run below:** **`10,240 / 10,240` experts GPU-resident**, **`0` GPU expert evictions**, **`0` Windows TDRs**.
- **Raw JSON evidence:**
  - [`runs/20261209_highctx_and_multislot/coding_sim_16k_112k_summary.json`](../runs/20261209_highctx_and_multislot/coding_sim_16k_112k_summary.json)
  - [`runs/20261209_highctx_and_multislot/highctx_concurrency_matrix_summary.json`](../runs/20261209_highctx_and_multislot/highctx_concurrency_matrix_summary.json)
- **Prompt provenance note:** The codebase-reading and 6-turn coding-session prompts below were drawn from a private Python project not redistributed in this repository; those rows are reference measurements rather than byte-for-byte reproducible from this repo.

---

## 1. Single-Session Context Scaling (`16K` → `256K` All-VRAM → `512K` Tiered DDR4)

Because Patch `0017` + Patch `0020` recovered `+1.6–1.8 GiB` of WDDM VRAM, **full `128K` (`131,072`) AND full `256K` (`262,144`) INT8 KV fit 100% in VRAM alongside all `10,240 / 10,240` experts** with over `1.0–2.5 GiB` of free VRAM remaining. Pushing to **`512K` (`524,288`)** keeps `128K` resident in VRAM and streams the remaining `384K` KV seamlessly from **`96 GiB DDR4` system RAM**.

| Context Point | Mode (`max_ctx / kv_res`) | Prompt Tok | Cold Prefill (`tok/s`) | TTFT (`s`) | Ctok | Decode (`tok/s`) | Min Free VRAM (`MiB`) | Host RAM (`GiB`, DDR4) | Med Pwr / `gfx_clk` / Junc | Evict / TDR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`16K` (Codebase reading)** | `131072 / 131072` (100% VRAM) | `15,909` | `3,166.7` | `5.14` | `512` | `151.3` | `2,557` | — | `337 W` / `2,984 MHz` / `72 °C` | `0 / 0` |
| **`32K` (Codebase reading)** | `131072 / 131072` (100% VRAM) | `32,109` | `3,202.1` | `10.29` | `512` | `159.0` | `2,556` | — | `330 W` / `2,964 MHz` / `76 °C` | `0 / 0` |
| **`64K` (Codebase reading)** | `131072 / 131072` (100% VRAM) | `62,864` | `3,166.3` | `20.18` | `512` | `153.7` | `2,549` | — | `336 W` / `2,868 MHz` / `80 °C` | `0 / 0` |
| **`96K` (Codebase reading)** | `131072 / 131072` (100% VRAM) | `95,212` | `3,120.4` | `30.75` | `512` | `143.1` | `2,541` | — | `335 W` / `2,888 MHz` / `80 °C` | `0 / 0` |
| **`112K` (Codebase reading)** | `131072 / 131072` (100% VRAM) | `111,315` | `3,096.1` | `36.32` | `512` | `145.0` | `2,541` | — | `344 W` / `2,892 MHz` / `82 °C` | `0 / 0` |
| **`256K` Solo Coding** | **`262144 / 262144` (100% VRAM)** | **`255,482`** | **`2,850.5`** | `89.63` | `640` | **`152.3`** | **`1,149`** | `61.69` | `355 W` / `2,878 MHz` / `88 °C` | **`0 / 0`** |
| **`384K` Solo Tiered** | `524288 / 131072` (DDR4 Tiered) | **`404,688`** | **`2,571.9`** | `157.35` | `512` | **`129.8`** | **`1,877`** | `62.66` | `350 W` / `2,880 MHz` / `87 °C` | **`0 / 0`** |
| **`512K` Solo Tiered** | `524288 / 131072` (DDR4 Tiered) | **`505,998`** | **`2,417.4`** | `209.31` | `512` | **`127.4`** | **`1,884`** | `68.15` | `349 W` / `2,874 MHz` / `88 °C` | **`0 / 0`** |

*Takeaways:*
- From `16K` to `112K` (`7×` context), prefill drops only **`-2.2%`** (`3,166.7 -> 3,096.1 tok/s`) and free VRAM varies by only `16 MiB` (`2,557 -> 2,541 MiB`) because all 128K INT8 KV is pre-allocated in VRAM.
- At **`255,482` tokens** (`256K` all-VRAM, [`configs/profile_lt75_256k_vram.json`](../configs/profile_lt75_256k_vram.json)), cold prefill holds **`2,850.5 tok/s`** and coding decode holds **`152.3 tok/s`** with **`1,149 MiB` free VRAM**.
- Even at **`505,998` tokens** (`512K` tiered over DDR4, [`configs/profile_lt75_512k_tiered.json`](../configs/profile_lt75_512k_tiered.json)), cold prefill holds **`2,417.4 tok/s`** and decode holds **`127.4 tok/s`** (`+26.9 GiB` host RAM over the `41.25 GiB` idle baseline; `1,884 MiB` free VRAM). Note that higher-bandwidth DDR5 systems should see slightly higher tiered KV streaming headroom, while even DDR4 sustains `127–130 tok/s` at 400K–506K context.

---

## 2. Realistic 6-Turn Multi-File Python Coding + `pytest`/`ruff` Loop (`45.7K` → `91.3K`)

Simulated an isolated end-to-end 6-turn software engineering workflow on a real multi-file Python 3.12 codebase (`--max-context 131072 --kv-resident 131072`, `reasoning_effort="low"`, `temp=0.0`): architecture planning -> core module implementation & bug fix -> CLI integration -> comprehensive `pytest` suite -> real `pytest`/`ruff` debug loop -> full `git diff` self-review.

| Turn | Task | Prompt Tok | Cached (`KV Hit %`) | Uncached | Prefill (`s` / `tok/s`) | TTFT (`s`) | Ctok | Decode (`s` / `tok/s`) | Tool / `pytest` (`s`) | Turn Wall (`s`) | Min Free VRAM (`MiB`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | Architecture & Plan | `45,699` | `0` (`0.0%`) | `45,699` | `15.46` / `2,956.2` | `15.59` | `8,098` | `46.79` / `173.1` | `0.00` | `62.35` | `2,333` |
| **2** | Core Impl (2 modules) | `50,429` | `45,695` (`90.6%`) | `4,734` | `2.03` / `2,331.0` | `2.18` | `8,593` | `39.64` / `216.8` | `0.67` | `42.49` | `2,361` |
| **3** | CLI Integration | `59,099` | `50,425` (`85.3%`) | `8,674` | `3.32` / `2,611.2` | `3.45` | `2,125` | `8.07` / **`263.3`** | `0.01` | `11.53` | `2,559` |
| **4** | Write `pytest` Suite | `61,266` | `59,095` (`96.5%`) | `2,171` | `1.49` / `1,458.1` | `1.60` | `7,838` | `39.65` / `197.7` | `6.09` | `47.33` | `2,553` |
| **5** | Debug/Fix + Harden | `69,731` | `61,262` (`87.9%`) | `8,469` | `3.57` / `2,374.9` | `3.69` | `16,152` | `63.96` / **`252.5`** | `6.18` | `73.83` | `2,421` |
| **6** | Diff Review & Polish | `91,318` | `69,727` (`76.4%`) | `21,591` | `7.49` / `2,881.0` | `7.62` | `12,053` | `52.55` / **`229.3`** | `5.99` | `66.16` | `2,389` |

- **Session Totals:** **`54,859` completion tokens** in **`303.69 s` (`5m04s`)** (`284.76 s` LLM + `18.94 s` real `pytest`/`ruff`), **`86.2%` warm KV hit rate** (Turns 2–6), **`218.9 tok/s` overall pure decode** (`252.5–263.3 tok/s` during code generation at `59K–70K` context and `229.3 tok/s` at `91.3K`), **`180.6 tok/s` true E2E wall throughput** (including all 6 prefills + real `pytest`/`ruff`), `min_free_vram = 2,333 MiB`, `359.5 W` med power, `2,976 MHz` med clock, `88 °C` peak junction, `0` evictions, `0` TDRs.
- **Honest Coding Quality:** `4 files changed, +1,494 / -16 lines`; **`0` `ruff` errors** on every turn; **`130 / 130` pre-existing tests passing (`0` regressions)**; new test suite progressed `12 / 17` (Turn 4) → `14 / 21` (Turn 5, after adding 4 adversarial tests) → **`17 / 21`** (Turn 6; `147 / 151` total). Zero remaining production-code bugs; all 4 remaining failures were test-file assertion mistakes (including asserting `300 / 1500 = 0.2 tok/s` in the test while the generated module correctly computed `200.0 tok/s`).

---

## 3. Verified All-VRAM Ceilings & Multi-Slot Capacity (`N = 1, 2, 4, 8`)

Probed exact per-slot `--kv-resident` ceilings beside `10,240 / 10,240` resident experts on Windows 11 WDDM (`~20.3 GiB` practical dedicated budget after desktop compositor):

| Concurrency (`--batch N`) | Max All-VRAM `--kv-resident` / Slot | Total All-VRAM Context | Startup / ADL Free VRAM (`MiB`) | Recommended Tiered `--kv-resident` / Slot | Notes |
|---:|---:|---:|---:|---:|---|
| **`N = 1` (Solo)** | **`262,144`** (`256K`) | **`256K`** | `1,013` / `1,209` | `131,072` (for `512K` tiered) | Full `256K` all-VRAM; `512K` tiered leaves `1,884 MiB` free |
| **`N = 2` (`--batch-mtp`)** | **`81,920`** (`80K`) | **`160K`** | `963` / `1,283` | `81,920` (for `2×128K` tiered) | `98K/112K/128K` crossed `~20.3 GiB` WDDM dedicated cap |
| **`N = 4` (`--batch-mtp`)** | **`49,152`** (`48K`) | **`192K`** | `796` / `1,131` | **`32,768`** (`4×64K` / `4×128K` tiered) | **Critical WDDM finding below:** use `32,768` for tiered `N=4`! |
| **`N = 8` (`--batch-mtp`)** | — *(tiered)* | `128K` VRAM + `384K` RAM | `670` / `964` | **`16,384`** (`8×64K = 512K` total) | Booted cleanly on first try w/ `10,240/10,240` experts, `0` evict |

> **Important Windows WDDM Finding for Tiered `--batch 4`:** When running tiered `--batch 4 --max-context 65536` at the tight `kv_resident = 49,152` boundary (`start_free = 629 MiB`, `strata_dedicated = 20.32 GiB`), Windows WDDM throttled prefill to `885 tok/s` (`217 W`). Stepping down to **`--kv-resident 32768`** (`start_free = 1,237 MiB`, `strata_dedicated = 19.62 GiB`) restored full **`2,901.3 tok/s`** aggregate prefill (`350 W`) with **`1,684 MiB` min free VRAM** — and scaled cleanly to `4 × 128K = 512K` total at **`2,665.0 tok/s`** aggregate prefill (`1,101 MiB` min free VRAM)!

---

## 4. Multi-Session Concurrency Matrix — Does `N > 1` Beat `1×` Solo?

### 4.1 True Lockstep Concurrent Decode (`Turn 2`, `99.9%` Warm KV Reuse, `1×` vs `2×` vs `4×` vs `8×`)

After Turn 1 warms all `N` distinct prompts into the RAM conversation cache (`--conversation-cache-mib 16384/24576`), Turn 2 launches all `N` follow-up prompts simultaneously (`max_tokens = 1,024` for `1×`/`2×`/`4×`, `768` for `8×`), achieving true lockstep overlap (`eff_c = effective_decode_concurrency = sum(decode_s) / union_decode_s` — a slot-overlap concurrency measure, not a token ratio):

| Case | `N` | Config (`max_ctx / kv_res`) | Live Ctx (Total) | `eff_c` | TTFT `[min..max]` (`s`) | Per-Slot Dec (`tok/s`) | **True Agg Dec (`tok/s`)** | **vs `1×` Solo** | Wave E2E (`tok/s`) | Min Free VRAM (`MiB`) | Host RAM (`GiB`, DDR4) | Pwr / Clk / Junc |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`1×` Solo Coding** | `1` | `131072 / 131072` (VRAM) | `67,723` | `1.00×` | `0.38` | **`174.7`** | **`174.7`** | `1.00×` | **`164.0`** | `2,663` | `56.29` | `349 W` / `2,816` / `78 °C` |
| **`2×` Coding (VRAM)** | `2` | `81920 / 81920` (All-VRAM) | `134,247` | `1.83×` | `1.69..3.96` | `80.7` `[73.9..88.8]` | **`147.8`** | **`0.85×`** | `131.7` | `1,199` | `59.52` | `291 W` / `2,993` / `77 °C` |
| **`1×` Solo Doc Audit** | `1` | `131072 / 131072` (VRAM) | `45,819` | `1.00×` | `0.32` | **`193.2`** | **`193.2`** | `1.00×` | **`182.0`** | `2,566` | `57.41` | `333 W` / `3,008` / `76 °C` |
| **`4×` Doc Audit (`256K`)** | `4` | `65536 / 32768` (Tiered) | `196,124` | `3.69×` | `1.16..4.92` | `43.9` `[40.5..47.7]` | **`162.0`** | **`0.84×`** | `154.9` | `1,678` | `63.91` | `309 W` / `2,947` / `76 °C` |
| **`8×` Doc Audit (`512K`)** | `8` | `65536 / 16384` (Tiered) | `390,496` | `6.84×` | `1.23..12.50` | `22.3` `[19.1..26.7]` | **`152.6`** | **`0.79×`** | `148.1` | `773` | `71.15` | `310 W` / `2,966` / `77 °C` |

### 4.2 Simultaneous Cold-Arrival Multi-Slot Waves (`2×`, `4×`, `8×`)

On simultaneous long cold prompts (`42K–125K` each) with short outputs (`128–640` tok), Strata overlaps Slot `k`'s decode inside Slot `k+1`'s `15–45 s` prefill (`eff_c = 1.0×` disjoint decode intervals). Aggregate prefill and wave latency are the primary metrics here:

| Case | `N` (ok) | Config (`max_ctx / kv_res`) | Total Prompt Tok | **Agg Prefill (`tok/s`)** | Cold TTFT `[min..max]` (`s`) | Min Free VRAM (`MiB`) | Peak Host RAM (`GiB`, DDR4) | Evict / TDR |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`2×74K` Coding (All-VRAM)** | `2/2` | `81920 / 81920` | `138,063` | `2,322.4` | `26.8..59.5` | `994` | `59.87` | `0 / 0` |
| **`2×120K` Coding (Tiered)** | `2/2` | `131072 / 81920` | `246,693` | `2,327.5` | `48.6..106.0` | `1,000` | `64.98` | `0 / 0` |
| **`4×42K` Doc Audit (All-VRAM)** | `4/4` | `49152 / 49152` | `173,558` | `2,341.8` | `14.0..74.1` | `868` | `60.24` | `0 / 0` |
| **`4×64K` Doc Audit (Tiered `kv=32K`)** | `4/4` | `65536 / 32768` | `195,812` | **`2,901.3`** | `15.9..67.5` | **`1,684`** | `62.03` | `0 / 0` |
| **`4×128K` Coding (`512K` Tiered)** | `4/4` | `131072 / 32768` | **`443,423`** | **`2,665.0`** | `36.7..166.4` | **`1,101`** | `71.55` | `0 / 0` |
| **`8×64K` Doc Audit (`512K` Tiered)** | **`8/8`** | `65536 / 16384` | **`389,872`** | **`2,763.5`** | `17.3..141.1` | `615` | `69.36` | `0 / 0` |

---

## 5. Honest Verdict & Practical Profile Recommendations

**Does multi-session concurrency beat `1×` solo on pure GPU decode throughput under Apache-2.0 `--batch-mtp`? No (`0.79×`–`0.85×` vs `1×` solo).**

- **Root cause:** Apache-2.0 `--batch-mtp` shares a fixed **`kVerifyNarrowT = 8`** verify window across all active slots (`N=1` gets `T=8` for one sequence; `N=2` splits `4+4`; `N=4` splits `2×4`; `N=8` splits `1×8` = zero speculation per slot!), and unrelated concurrent prompts increase active 256-expert MoE fan-out plus `N×` GDN/KV reads.
- **Choose the right profile for your workload:**
  1. **Single-user / serialized batch queue (maximum speed & lowest latency):** Use **`N = 1` Solo** — [`configs/profile_lt75_pf8192.json`](../configs/profile_lt75_pf8192.json) (`128K`, `2.5+ GiB` free), [`configs/profile_lt75_256k_vram.json`](../configs/profile_lt75_256k_vram.json) (`256K` 100% VRAM, `1.15 GiB` free), or [`configs/profile_lt75_512k_tiered.json`](../configs/profile_lt75_512k_tiered.json) (`512K` tiered over DDR4, `1.88 GiB` free).
  2. **Multi-agent / multi-user workflows with CPU/tool/`pytest`/human think gaps (best `N > 1` multi-session option):** Use **`N = 4` (`4 × 64K` tiered, `kv_resident = 32768`)** — [`configs/profile_lt75_batch4_sweetspot.json`](../configs/profile_lt75_batch4_sweetspot.json) delivers **`162.0 tok/s` true aggregate decode** (`43.9 tok/s/slot`, `0.84×` solo), **`2,901.3 tok/s`** cold aggregate prefill, **`1,678 MiB` free VRAM**, `63.9 GiB` DDR4 RAM, `0` evictions, and `0` TDRs, hiding GPU idle gaps between concurrent tool calls!
  3. **Maximum multi-tenant capacity:** **`8 × 64K` (`512K` total, `kv_resident = 16384`)** serves 8 simultaneous `~50K` sessions cleanly at `22.3 tok/s/slot` (`152.6 tok/s` agg, `2,763.5 tok/s` agg prefill, `773 MiB` free VRAM, `71.2 GiB` DDR4 RAM, `0` evictions, `0` TDRs).
