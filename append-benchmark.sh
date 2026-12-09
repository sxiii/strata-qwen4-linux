
#!/usr/bin/env bash
set -euo pipefail

README="${1:-README.md}"
MARKER="<!-- benchmark: qwen4-mtp-2026-12-09 -->"

if [[ ! -f "$README" ]]; then
    echo "ERROR: README not found: $README"
    exit 1
fi

if grep -Fq "$MARKER" "$README"; then
    echo "Benchmark results already exist in $README. Nothing changed."
    exit 0
fi

cat >> "$README" <<'EOF'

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

EOF

echo "Successfully appended benchmark results to: $README"
