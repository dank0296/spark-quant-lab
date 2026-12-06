---
license: apache-2.0
language:
  - en
library_name: sglang
tags:
  - dgx-spark
  - gb10
  - nvfp4
  - sglang
  - speculative-decoding
  - moe
base_model: Qwen/Qwen4-35B-A3B
---

# Qwen4-35B-A3B · NVFP4 + DFLASH2 · DGX Spark (GB10)

Serving recipe and measured benchmarks for **Qwen4-35B-A3B** quantized to **NVFP4** and served
with **SGLang** plus a **DFLASH2 speculative draft** on a single NVIDIA DGX Spark.

This repository holds the configuration and results, not the weights. Weights come from the
links below.

## Weights

| component | source |
|---|---|
| NVFP4 weights (44 GB) | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| DFLASH2 draft (754 MB) | `RadixArk/Qwen4-35B-A3B-Dflash2` |
| base model (Apache-2.0) | `Qwen/Qwen4-35B-A3B` |

## Measured on

- 1× DGX Spark (GB10), 121 GB unified, 20-core ARM, CUDA 13, kernel 7.0.0-1025-nvidia
- SGLang image `lmsysorg/sglang:qwen4-arm64`
- `--tp-size 1 --mem-fraction-static 0.85 --context-length 65536 --max-running-requests 64`
- DFLASH speculative decoding, block size 8, bf16 draft KV cache, block verification

| concurrency | decode tok/s | per-request tok/s | TTFT |
|---|---|---|---|
| concurrency | decode tok/s | per-request tok/s | TTFT |
|---|---|---|---|
| 1 | 56.5 | 56.3 | 83 ms |
| 2 | 93.4 | 48.2 | 140 ms |
| 4 | 142.1 | 37.0 | 161 ms |
| 8 | 208.7 | 27.3 | 235 ms |

Resident memory: **~26 GB of 121 GB**. Full 65,536-token context.

Prefill: **4,053 tok/s** (3582 tokens).

Method: `bench/sweep.py`, three runs per level, temperature 0, 256 output tokens, median
reported. Raw JSON is committed in the source repo.

## Notes

- The 44 GB on-disk size is dominated by a ~41 GB n-gram embedding table, not by the experts.
- `--mem-fraction-static 0.6` (the value in the vendor example) leaves no KV cache on GB10 and
  the container exits 137. 0.85 is required here.
- Hermes Agent refuses any model reporting a context below 64,000 tokens, hence 65,536.
- `--reasoning-parser qwen4` keeps the thinking block out of `content`; without it every reply
  leaks reasoning into the message body.

## Licence

Configuration and results: MIT. Model weights retain their upstream licences.
