# What Didn't Work — Negative Results & Rejected Paths (`gfx1100`)

Every optimization below was actually built, profiled, or audited on AMD Radeon RX 7900 XTX (`24 GiB`, RDNA 3, `gfx1100`, Windows WDDM) and either **failed numerical gates, regressed speed/VRAM, or proved falsified**. Documented here so nobody burns GPU hours repeating them.

---

## 1. Compiler & Runtime Dead Ends

### ROCm 6.4 (LLVM 20.0.0) `permlanex16` Silicon Codegen Bug
- **Symptom:** Wave32 lane-shuffle / `permlanex16` reductions in custom RDNA 3 HIP kernels silently produced corrupted activations/logits when compiled with Windows ROCm 6.4 (`LLVM 20.0.0`).
- **Resolution:** Upgraded permanently to AMD TheRock Windows nightlies **`rocm 10.2.0a20260930`** (`LLVM 22+`). All `T=1..16` bit-exact gates (`36.3M` floats, `bit_diff = 0`) and `52/52` zero-spill HSACO audits pass cleanly on TheRock `10.2.0`.

### App-Local ROCm `#17666` CLR Overlap Hook (`STRATA_APPLOCAL_HIP=1`)
- **Hypothesis:** Loading an app-local patched `amdhip64` CLR DLL could reduce Windows WDDM command-submission overhead.
- **Measured outcome:** Falsified in controlled A/B tests on stock Adrenalin Windows WDDM — delivered no clean E2E speedup while introducing runtime coupling risk.
- **Resolution:** Kept strictly opt-in OFF (`STRATA_APPLOCAL_HIP=0`). Ship and run against stock `C:\WINDOWS\SYSTEM32\amdhip64_7.dll` with zero System32 or registry modifications.

---

## 2. Numerical / Quantization Failures (Rejected by Gate)

### `STRATA_HC_Q8_RDNA` INT8 Hyper-Connection Experiment
- **Hypothesis:** Quantizing Hyper-Connection (`gr_down` / `gr_up`) activations/accumulators to INT8 would cut per-round verify latency.
- **Measured outcome:** Severe logit divergence (**`KL = 8.0` to `17.7`** vs FP32 reference, orders of magnitude above the `KL <= 0.005` budget).
- **Resolution:** Rejected and never merged. Kept exact-FP32 2-kernel RDNA 3 HC (`STRATA_HC_Q8_RDNA=2`, `bit_diff = 0`).

### `STRATA_RDNA_Q80_WMMA` at `T >= 9`
- **Hypothesis:** Using RDNA 3 Wave32 WMMA for `Q8_0` projections at larger verify windows (`T = 9..16`) would speed up wide speculative rounds.
- **Measured outcome:** Failed the `KL <= 0.005` fidelity gate (**`max_kl = 0.118`**) AND was slower than Patch `0018`'s bit-exact 1-pass `STRATA_Q80_WIDE16` kernel. Worse, prior to Patch `0020`, an inverted env check left it accidentally default-ON at `T >= 9` on bare CLI!
- **Resolution:** Flipped strictly default OFF in Patch `0020` (`rdna_mmvq.cu:676-700`) and gated its 4 MiB split-K partial buffer allocation behind explicit opt-in (`STRATA_RDNA_Q80_WMMA=1`).

---

## 3. Kernel & Memory Trade-Offs That Lost

### `STRATA_PF_W16_CACHE_MIB=1024` (FP16 Prefill Weight Cache)
- **Hypothesis:** Caching dequantized FP16 prefill weights in `1 GiB` VRAM would accelerate long-context prefill.
- **Measured outcome (`N=3` paired on `LT75`, `pf4096`):**
  - `W16=1024`: `pp18k = 3,271.9 tok/s`, min free VRAM = **`2,949 MiB`**
  - `W16=0`: `pp18k = 3,187.4 tok/s`, min free VRAM = **`4,045 MiB`**
  - **Net trade:** `-1,096 MiB` VRAM for only `+2.6%` prefill! Meanwhile switching `--prefill 4096 -> 8192` with `W16=0` lifted `pp18k` to **`3,787.2 tok/s`** (`+18.8%`) and `pp45k` to **`3,929.5 tok/s`** (`+31.7%`) at **`0 MiB` VRAM cost** (`4,053 MiB` min free).
- **Resolution:** Kept `STRATA_PF_W16_CACHE_MIB=0` default OFF.

### Persistent-Group MoE `sgrid` Reuse (Item 3d)
- **Hypothesis:** Replacing per-group `grid.y = cap_groups` with persistent grid-strided (`g += gridDim.y`) workgroups reusing `sgrid` across skewed MoE expert groups would cut redundant reloads and empty early-exit workgroups on `gfx1100`.
- **Measured outcome:** Passed both `bit_diff = 0` and `priv = 0` (`0` register spills), **but regressed Solo MTP `T4..T16` by `+0.03..+0.57 ms`** due to static `g += gridDim.y` tail-wave imbalance on skewed MoE expert groups.
- **Resolution:** Reverted before commit.

### Legacy `gfx11` Default Flags (`STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_EXPDEC`, `STRATA_GDN_SPLIT`, `STRATA_LOOKCONF`)
- **Measured outcome:** Leaving these 5 legacy flags default-ON on bare CLI wasted **`~1.45 GiB` of VRAM** (`2,353` vs `3,786 MiB` free) and degraded bare throughput compared to our tuned bit-exact stack.
- **Resolution:** Removed all 4 banned flags from `gfx11_discrete_exact_env()` and flipped `STRATA_LOOKCONF` to default OFF in Patch `0020`.

---

## 4. Speculative Decoding Dead Ends on 256-Expert MoE

### `TreeWY` (Tree Speculation)
- **Why it failed:** `Qwen4-35B-A3B` routes 8 of 256 experts per token. Every extra speculative branch multiplies unique active experts per layer, rapidly saturating GDDR6 bandwidth and destroying the verify speedup that tree speculation provides on dense models.
- **Resolution:** Rejected. Stick to linear speculative chains (`--spec 7 --spec-min-p 0.35 --lookup-chain 4`) + zero-cost exact token-ID JSON copy (`STRATA_JSON_COPY=1`).

### `SAM` & `HybridSpec`
- **Why they failed:** Added draft/matching complexity and latency overhead without beating the simpler `MTP + lookup-chain + JsonCopyDrafter` combination on structured long-context prompts.
- **Resolution:** Rejected.

### `STRATA_RDNA_Q6K_WMMA=1` (`T >= 10`) on Solo MTP
- **Why it stays opt-in OFF:** Passed fidelity cleanly (`KL = 8.81e-12`, near-exact FP32), **but** solo MTP rarely executes `T >= 10` verify rounds, so solo E2E speedup is unmeasurable. Kept strictly opt-in (`STRATA_RDNA_Q6K_WMMA=1`) for experimental wide-window workloads only.

---

## 5. Multi-Slot Batching & Accounting Traps

### Multi-Slot (`concurrency = 3`) Batching vs Solo (`c = 1`)
- **Reality:** Running 3 concurrent long-context slots on a single 24 GiB RX 7900 XTX tightened KV headroom (`--kv-resident 16384 --vram-reserve-mib 2048`) and delivered **`121.3 tok/s/slot`** mean per-slot decode (`219.6 tok/s` true interval-union GPU aggregate, `134.4 tok/s` E2E wall throughput) using a locally trained private DFlash 2 drafter — **not** an E2E win over solo `~250 tok/s` (`148–159 tok/s` E2E wall).
- **Parser trap (fixed in this repo):** Earlier benchmark scripts matched only solo `strata serve: prompt ...` lines, yielding `batch_log_lines = 0` and reporting solo-tail speeds as multi-slot `agg_dec` (`244.8` instead of `121.3` per-slot / `219.6` interval-union). `scripts/bench_interleaved.py` matches both solo and `[slot N]` lines cleanly and never conflates per-slot and aggregate decode.
