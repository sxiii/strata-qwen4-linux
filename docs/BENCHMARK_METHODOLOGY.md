# Benchmark & Verification Methodology

Every number in this repository was gathered under strict, repeatable rules designed to eliminate thermal drift, silent numerical regressions, and multi-slot throughput inflation.

---

## 1. Interleaved `N = 3` Multi-Arm Protocol

Sequential A-then-B benchmarks on a 350–400 W air-cooled GPU are easily biased by heat-soak or background Windows WDDM activity. All head-to-head comparisons therefore use **rotated interleaved rounds**:

- **3-Arm `A-B-C` sweeps:** `Round 1: A -> B -> C`, `Round 2: B -> C -> A`, `Round 3: C -> A -> B`.
- **2-Arm paired sweeps (`pf4096` vs `pf8192`):** `Round 1: 4096 -> 8192`, `Round 2: 8192 -> 4096`, `Round 3: 4096 -> 8192`.
- **Reported statistic:** Always report **`median [min..max]`** across all `N = 3` rounds, never single-run cherry-picks.
- **Process isolation:** `strata.exe` is stopped cleanly between every arm; zero lingering GPU processes are confirmed before moving on.

---

## 2. Continuous Hardware & WDDM Safety Telemetry

During every benchmark arm, `scripts/win_gpu_telemetry.py` polls Windows at `~1.2 s` intervals for:
- **AMD ADL PMLog:** board power (`W`), `gfx_clk` (`MHz`), memory clock (`MHz`), junction / edge / VRAM temperature (`°C`), dedicated VRAM used (`MiB`).
- **Windows Host Memory (`GetPerformanceInfo`):** physical available RAM and commit headroom (`MiB`).
- **Windows WDDM & Event Log:** `GPUAdapterMemory` dedicated/shared usage and System Event Log TDR checks across `Display`, `amdwddmg`, `amdkmdag`, `dxgkrnl` (every accepted benchmark arm requires **`0` evictions** and **`0` TDRs**).
- **Power disclosure:** All runs in `runs/20261209_step1_interleaved/` ran under **`+15%` AMD Adrenalin Power Limit**, identically applied across Stock (`Arm A`), Recipe BARE (`Arm B`), and Recipe Pinned (`Arm C`) — confirmed by tight median clocks (`2,906–2,908 MHz` across all three MTP arms).

---

## 3. Three-Part Bit-Exact Numerical Gate

No kernel change is accepted into default-ON `gfx1100` paths unless it passes all three checks simultaneously:

1. **Zero Register Spills (`scripts/verify_hsaco_spills.py`):** Extract every embedded `EM_AMDGPU` (`224`) ELF HSACO image from compiled Windows COFF `.cu.obj` files and assert `rc = 0`, `kernels_checked > 0`, and **`private_segment_fixed_size == 0`** for `100%` of kernels (`52 / 52` in `rdna_mmvq.cu.obj`).
2. **Full `T = 1..16` FP32 Logit Bit-Exactness (`gates/verify_gates.py compare-logits`):** Run `STRATA_SPEC_T_CYCLE=1,2,...,16` with `STRATA_LOGITS_DUMP` and compare every raw FP32 logit byte against the frozen reference binary:
   - Default-ON changes require **`bit_diff = 0`, `max_abs = 0.0`** across `35.3M–36.3M` floats (`~141 MB` FP32).
   - Opt-in approximate kernels (like `STRATA_RDNA_Q6K_WMMA`) require **`KL <= 0.005`** and remain strictly **default OFF**.
3. **Speculative `T`-Invariance (`gates/verify_gates.py check-t-inv`):** Row-0 FP32 logits at `T = 1, 4, 8, 10, 16` must be bit-identical (`5 / 5 True`) so speculative window size never perturbs model predictions.

### Copy-Paste CLI Usage (`gates/verify_gates.py`)

```powershell
# Bit-exact FP32 logit comparison across T=1..16 (exits 0 iff bit_diff == 0):
python gates\verify_gates.py compare-logits ref_logits.bin cand_logits.bin --max-abs 0.0

# Row-0 T-invariance check across single-T dumps (T=1 reference required):
python gates\verify_gates.py check-t-inv tinv_T1.bin tinv_T4.bin tinv_T8.bin tinv_T10.bin tinv_T16.bin

# Live OpenAI-compatible server greedy determinism & needle recall check:
python gates\verify_gates.py check-greedy --base-url http://127.0.0.1:8080/v1 --model qwen4 --repeats 3
```

> **Raw JSON key note:** In `runs/20261209_step1_interleaved/step1_summary.json`, the raw JSON key `opus_r1` (`full_p1` / `full_p2`) under `pf_pair.*` records **Long-form anchors A/B** — two fixed 4K + 6K structured generation prompts used to verify deterministic long-generation trajectories across `--prefill 4096` vs `--prefill 8192`.

---

## 4. Exact Engine Log Accounting (Avoiding the Multi-Slot `agg_dec` Trap)

HTTP client wall-clock timing mixes prompt prefill, JSON serialization, and network jitter into decode rates. All pure prefill and pure decode figures in this repository are parsed directly from Strata's own `strata serve:` engine timing lines:

```text
strata serve: prompt 18112 tokens = 0 reused + 18112 read in 4782 ms (3787.2 tok/s), 206 generated in 584 ms (353.0 tok/s), drafts accepted ...
```

For multi-slot concurrency (`c > 1`), **three distinct metrics must always be reported separately** (never conflated):
1. **Per-slot mean decode:** `total_completion_tokens / sum(per_slot_engine_decode_s)` (e.g., `121.3 tok/s/slot` in our `concurrency=3` multi-slot audit).
2. **True interval-union GPU aggregate decode:** `total_completion_tokens / union_duration(active_decode_intervals)` (e.g., `219.6 tok/s`).
3. **End-to-end wall throughput:** `total_completion_tokens / total_wall_s` (e.g., `134.4 tok/s`).
