---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
tags:
  - exl3
  - exllamav3
  - exl3-quantization
  - quantization
  - dgx-spark
  - spark
  - tensorfold
  - moe
  - deepseek-v4.1
  - deepseek-v4.1-flash
  - 1m-context
---

# DeepSeek-V4.1-Flash-1214 — EXL3 2.4 bpw (Dank AI)

Independent EXL3 (EAQ, `mul1`) quantization of [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT), sized to run on **two DGX Sparks** (GB10, 121.7 GB unified each) at the model's native 1,048,576-token context.

Not affiliated with DeepSeek or with other Spark recipes. Base weights and architecture are DeepSeek's; the engine is upstream exllamav3 / TensorFold.

## What is in this repo

| | |
| --- | --- |
| Core weights | **36 shards, 166.8 GiB** (`model-00001-of-00036.safetensors` …) |
| Decoder bits | **2.43** average (`bits: 2.43`, EXL3 `mul1`) |
| Head / lm_head | 6 bits (`head_bits: 6`) |
| MTP (DSpark) | **4 bits, uniform** (`mtp_bits: 4`; shared and routed experts both 4.0 → k2 `{8,8}`) |
| Vision tower | 16 bits = unquantized bf16 (`-vb 16`) |
| Engram tables | **not included** — see below |

The 189 GB Engram table (`ngram_embedding.safetensors`) is deliberately left out of this repo — it would triple the download and it is not re-quantized. It is the base release's original FP8 Engram data, used unchanged; fetch it from `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors`). TensorFold serves it from its packed per-rank format; the raw FP8 shards are what the packer consumes.

## Recipe

Produced with [exllamav3](https://github.com/turboderp-org/exllamav3) `convert.py` (v1.7.2):

```
convert.py -i DeepSeek-V4.1-Flash-1214-FP8 \
           -o DeepSeek-V4.1-Flash-1214-EXL3-2.4bpw \
           -w exl3-work-1214 \
           -b 2.4 -hb 6 -mb 4 -hq 2 -vb 16 -ss 8192
```

- codebook `mul1`, EAQ calibration 250 rows × 2048 columns
- measured expert bitrate on the finished pack: 2.50 bpw on most layers (2.00 on the low-sensitivity middle layers), shared experts 6.0, attention/head 6.0, MTP experts 4.0 (see "MTP / DSpark" below)
- conversion ran 2 d 06 h 50 m on one DGX Spark (GB10, sm_121, aarch64)

## MTP / DSpark

`-hq 2` promoted the three MTP layers' `shared_experts` to 8 bpw while the MTP routed experts were 4 bpw. TensorFold's dsv41 engine has expert-width instances only for `{8,8}`, `{2,10}`, `{2,12}` (k2 = 2 × bpw), so that mix (`k2Range(8, 16)`) failed with `NoInstance` at boot with drafts on.

Fix shipped in this repo: the MTP component was re-quantized alone at uniform 4 bpw and its 4,836 tensors spliced into `model-00035-of-00036.safetensors` and `model-00036-of-00036.safetensors` (key set and index unchanged):

```
python util/convert_mtp.py -m DeepSeek-V4.1-Flash-1214-FP8 -mb 4 -hq 0 -o mtp-4bit.safetensors
```

Width check after the splice: `mtp 0/1/2 gu: k2 8..8 (ok)`, `dn: k2 8..8 (ok)` — every layer group inside a supported instance. Drafts now run (`DSpark + copies`, depth cap 5, acceptance **0.57** accepted/drafted on the bench prompts).

## How to run (two DGX Sparks, GB10)

The pack is designed for the TensorFold TP=2 recipe — it will not fit on one Spark.

1. Download this pack to the head box:

```
hf download dank02/DeepSeek-V4.1-Flash-1214-EXL3-2.4bpw-DankAI --local-dir ~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.4bpw
```

2. Grab the base model's Engram shards 47/48 (`~189 GB`, not in this repo) as described above, and the 2-Spark recipe:

```
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
```

3. Point `scripts/local.sh` at this pack (`MODEL_DIR` / `WORKER_MODEL_DIR`), then:

```
./scripts/prepare.sh   # builds the engine image (patches 0001-0110), syncs weights, packs Engram, AOT assets
./start.sh             # rank 1 on the worker, rank 0 on the head, smoke test
python3 tools/bench.py --suite decode,multi --streams 1,2,4 --reps 2
```

Flags, timings and the conversion recipe: https://github.com/dank0296/spark-quant-lab/tree/main/recipes/deepseek-v4.1-flash-1214-2.4bpw-2x-spark

## Measured: two DGX Sparks, TensorFold TP=2

Served with the 2× DGX Spark TensorFold recipe (TP=2, 1M context per stream, 1.5M-token shared FP8 MLA KV pool, PARALLEL=4, thinking off, T=0). **DSpark drafts ON**. Both Sparks at matched GPU clocks; no other model resident.

| Metric | measured (drafts on) |
| --- | --- |
| Decode, 1 stream | **58.4 tok/s** (TTFT 0.21 s) |
| Decode, 2 streams | **90.5 tok/s** aggregate (46.0 per stream) |
| Decode, 4 streams | **140.9 tok/s** aggregate (35.9 per stream) |
| Draft acceptance | 0.57 accepted / drafted |
| Errors in bench | 0 |

Prefill (measured on the same harness before the MTP splice; drafts do not touch prefill):

| Metric | measured |
| --- | --- |
| Prefill 2K | 2,433 tok/s (TTFT 0.81 s) |
| Prefill 8K | 2,850 tok/s (TTFT 2.76 s) |
| Prefill 32K | 2,968 tok/s (TTFT 10.58 s) |

Decode ladder with the recipe's `tools/bench.py` (`--suite decode,multi --streams 1,2,4 --reps 2`), speculative decoding on. Prefill with `--suite prefill` before the MTP splice. For reference, the same pack with drafts off measured 42.7 / 70.5 / 115.9 tok/s at 1 / 2 / 4 streams.

**No quality/KL number yet.** We do not have a teacher-forced full-vocab KL against the FP8 source for this pack; treat it as unmeasured until one is published.

## Files

- `model-*.safetensors` — 36 EXL3 core shards (shards 35 and 36 carry the 4 bpw MTP tensors)
- `model.safetensors.index.json`, `config.json`, `tokenizer*`, `chat_template.jinja`
- `LICENSE` — MIT, from the base model

## Credits

- Base model: **DeepSeek-AI** — DeepSeek-V4.1-Flash-1214 (MIT)
- Quantizer: **turboderp / exllamav3** (MIT)
- Serving engine: **TensorFold** (`dsv41-serve`, CUDA kernels, RoCE transport) by **Ash Hart ([ashhart](https://github.com/ashhart))** and TensorFold contributors (Apache-2.0)
- 2× DGX Spark serving recipe + engine patch series: **Mia's AI Lab ([MiaAI-Lab](https://github.com/MiaAI-Lab))** and contributors (Apache-2.0)
- Independent 2.4 bpw quantization, the uniform 4 bpw MTP re-quant/splice, and measurements: **Dank AI**

No upstream affiliation or endorsement is implied.
