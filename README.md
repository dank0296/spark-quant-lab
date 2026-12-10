# spark-quant-lab

Measured recipes for running quantized open-weight models on **NVIDIA DGX Spark (GB10)** —
one box and two boxes — with the exact commands, the exact flags, and the numbers that came
out of them. No vendor slides, no "up to" figures.

The point of this repo is reproducibility: every number here was produced by `bench/sweep.py`
against a live server, on the hardware named in the result file. If you get different numbers,
the result file tells you what to change.

## What's here

```
bench/sweep.py                  stdlib-only sweep: TTFT, decode tok/s at c1/c2/c4/c8, prefill
recipes/qwen4-35b-a3b-nvfp4/    SGLang + NVFP4 + DFLASH2 on 1x GB10 (docker compose)
recipes/glm53-flash-2.66bpw-onebox/  GLM-5.3-Flash 321B at 2.66 bpw EXL3 on 1x GB10, full 262k
results/                        raw JSON output — the source of every table below
docs/                           model cards, post drafts, notes
```

![decode throughput by concurrency](results/qwen4-nvfp4-tp1.svg)

## Recipes

### GLM-5.3-Flash · 2.66 bpw EXL3 · 1× DGX Spark · 262,144 context

321.3B-param hybrid MoE converted from the 328 GB FP8 source. 104 GB of weights, 16 shards,
~114 GB resident of 121.7 GB. **262,144 tokens prefilled on one box** (model config allows 1,048,576; untested above 262k) — KV for 127k
tokens measured at 0.32 GB because 34 of 45 layers are linear attention.

| context | TTFT | prefill | decode |
|---|---|---|---|
| short | — | — | 19.3 tok/s |
| 8.2k | 12.4 s | 665 tok/s | 19.0 tok/s |
| 32.9k | 34.0 s | 970 tok/s | 16.2 tok/s |
| 127k | 168.9 s | 752 tok/s | 17.2 tok/s |
| 261k | 361.0 s | 723 tok/s | 15.3 tok/s |

Conversion: 24.4 h on one GB10, `-b 2.6 -hb 6 -mb 4 -hq 2 -ss 8192`. Open question: no eval
against FP8 yet — quality evidence is smoke tests only. See the recipe README.

### Qwen4-35B-A3B · NVFP4 · 1× DGX Spark

56.8B total / 3B active MoE, NVFP4 weights, DFLASH2 speculative draft, 65,536 context.

| concurrency | decode tok/s | per-request tok/s | TTFT (ms) |
|---|---|---|---|
| 1 | 56.5 | 56.3 | 83 ms |
| 2 | 93.4 | 48.2 | 140 ms |
| 4 | 142.1 | 37.0 | 161 ms |
| 8 | 208.7 | 27.3 | 235 ms |

Prefill: **4,053 tok/s** (3582 prompt tokens in 0.884 s). Resident footprint: ~26 GB of 121 GB unified memory.

Why NVFP4 and not BF16: the BF16 checkpoint is 113.6 GB and technically fits in 121 GB, but it
leaves nothing for KV cache. NVFP4 lands around 26 GB resident with the full 65k context, and
the model carries a ~41 GB n-gram embedding table that dominates the on-disk size either way.

## Running the sweep yourself

```bash
# on the Spark, against a locally served model
python3 bench/sweep.py \
  --base-url http://127.0.0.1:30000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --concurrency 1,2,4,8 --runs 3 --max-tokens 256 \
  --out results/qwen4-nvfp4-tp1.json
```

It prints a line per concurrency level and writes the full JSON, including the server's own
speculative-decoding counters when the server exposes `/metrics`.

## Hardware

- DGX Spark (GB10), 121 GB unified memory, 20-core ARM, 200 Gb/s ConnectX-7
- Software: SGLang, CUDA 13, kernel 7.0.0-1025-nvidia (unless a result says otherwise)

## Licence

MIT for the code and recipes. Model weights keep their own licences — Qwen4-35B-A3B is
Apache-2.0; the NVFP4 quant and DFLASH2 draft are linked in the recipe README.
