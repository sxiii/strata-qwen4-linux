> This build and test record is based on the [Qwen4-35B-A3B AMD Strata recipe](https://github.com/Foxfire1st/qwen4-35b-a3b-amd-9700-xtx-recipe) and is a Linux/Garuda port of [Niko1221/Strata](https://github.com/Niko1221/Strata) for the AMD Radeon RX 7900 XTX. The Strata source is kept in [`Strata/`](Strata/); this root README documents the local setup and benchmark results.

# Qwen4-35B-A3B on Strata — Linux / Garuda

This project combines the Strata inference engine with the local patches, configuration, and benchmark notes used for Qwen4-35B-A3B on Linux.

## Test platform

| Component | Tested setup |
|---|---|
| Operating system | Garuda Linux |
| GPU | AMD Radeon RX 7900 XTX, 24 GB, RDNA 3 (`gfx1100`) |
| CPU | AMD Ryzen 7 5800X, 8 cores |
| System RAM | 64 GiB installed (2 × 32 GiB DDR4-3200; 128 GiB motherboard capacity) |
| Kernel | Linux 7.3.6-zen1-2-zen (`x86_64`) |
| GPU runtime | HIP / ROCm 7.17 |
| Engine | Strata, source based on commit `11b33ea` with local changes |
| Model | Qwen4-35B-A3B-UD-IQ3_XXS |
| Quantization | IQ3_XXS trunk with native Qwen4 MTP runtime |
| KV cache | INT8 |
| Short-prompt test | 48 prompt tokens; 1,024 generated tokens |
| Long-prompt test | RFC 9110 prompt, 20,092 tokens |


## Short-prompt benchmarks

Short-prompt runs used a 48-token prompt. The cache-hit run reused 44 tokens, so only 4 prompt tokens were newly processed.

| Configuration | Decode (tok/s) | Prompt time (ms) | Prompt throughput (tok/s) | Draft / accepted | Acceptance |
|---|---:|---:|---:|---:|---:|
| MTP, spec 2, no cache — best comparable run | **193.7** | 308.7 | 155.5 | 568 / 436 | 76.76% |
| MTP, spec 2, no cache — second run | 185.8 | 301.5 | 159.2 | 594 / 410 | 69.0% |
| MTP, spec 2, cache hit (44 tokens cached) | 195.1 | 101.1 | — | — | — |
| MTP, spec 4 | 193.6 | 188.8 | 254.2 | 1,323 / 563 | 42.6% |
| MTP, spec 3 | 171.3 | 284.7 | 168.6 | 958 / 525 | 54.8% |
| MTP, spec 2 with batch-MTP | 145.5 | 376.4 | 127.5 | 583 / 421 | 72.2% |

The best comparable short-prompt decode result was **193.7 tok/s** with spec 2 and no cache. Spec 4 was nearly tied at 193.6 tok/s, with lower draft acceptance. The 195.1 tok/s cache-hit result is not a full-prompt comparison.

## Long-prompt benchmarks

Both runs used the same 20,092-token RFC 9110 prompt and MTP spec 2. The prefill chunk size changed between runs.

| Prefill chunk | Decode (tok/s) | Prompt time (ms) | Prompt throughput (tok/s) | Draft / accepted | Acceptance |
|---:|---:|---:|---:|---:|---:|
| 4,096 | **187.8** | 9,415.0 | 2,134 | 567 / 437 | 77.1% |
| 8,192 | 156.4 | 8,091.7 | 2,483 | 561 / 443 | 79.0% |

For interactive decode, start with `--prefill 4096`. Use `--prefill 8192` when prompt processing speed matters more than decode throughput.

### Downloading and preparing the RFC 9110 prompt

The benchmark prompt was prepared from the RFC Editor text file with the following Bash commands. The first 80 KB are kept, ending at a line boundary; Strata reported this prompt as 20,092 tokens.

```bash
mkdir -p ~/ai-models/bench-prompts
cd ~/ai-models/bench-prompts

curl -L --fail --retry 3 \
  https://www.rfc-editor.org/rfc/rfc9110.txt \
  -o rfc9110-full.txt

# Keep the first 80 KB, ending at a line boundary
head -c 80000 rfc9110-full.txt | sed '$d' > rfc9110-18k.txt

wc -c -w rfc9110-18k.txt
```

## Scope and notes

- These results are from Linux/Garuda on an RX 7900 XTX using ROCm 7.17.
- The measurements are user-run experiments; they are not Windows or TheRock results.
- Short-prompt cache-hit numbers are reported separately because the run processed only 4 new prompt tokens.
- Results can vary with prompt, cache state, and speculative decoding settings.

## Source and license

Strata source and its upstream license are in [`Strata/`](Strata/). This repository contains the Linux-oriented changes and test record for this setup.
