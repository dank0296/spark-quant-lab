# Serving the 2.66 bpw pack on TensorFold

This is the second serving path for the same checkpoint. The ExLlamaV3 route is in
[`recipes/glm53-flash-2.66bpw-onebox/`](../recipes/glm53-flash-2.66bpw-onebox/); this page is how to
run those shards on [TensorFold](https://github.com/ashhart/TensorFold) instead, and what breaks when
you do.

Nothing here re-quantizes anything. The pack is plain EXL3 safetensors — both engines read the same
16 shards.

## What you need

| item | value used here |
|---|---|
| checkpoint | `GLM-5.3-Flash-EXL3-2.6bpw-vb16`, 16 shards, 111,756,939,800 bytes (`results/glm53-v2-vb16.json`) |
| engine | TensorFold native, `tensorfold-native 1.3.0` |
| image | `tensorfold-glm53-spark:aeafabe3aab4` |
| box | 1× DGX Spark GB10, 121.7 GB unified, sm_121 (**aarch64**) |
| KV cache | `fp8` |

The image is built from the upstream recipe `MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark`; that repo is
where the launch flags come from. `start.sh` reads a `scripts/local.sh` of local overrides.

## Minimum working configuration

```bash
# scripts/local.sh — the only file the launcher reads for these
MODEL_SOURCE=local
MODEL_DIR=/home/dank02/models/GLM-5.3-Flash-EXL3-2.6bpw-vb16
HOST=127.0.0.1          # loopback + API key; the server binds open otherwise
PORT=8888
CONTEXT=32768
DRAFTER=none
VISION=1                # v2 shards only — see the vision section
TENSORFOLD_API_KEY=…    # 600-permission env file, never in the repo
```

```bash
cd ~/src/GLM-5.3-Flash-1210-DGX-Spark
MODEL_DIR=/home/dank02/models/GLM-5.3-Flash-EXL3-2.6bpw-vb16 DRAFTER=none PARALLEL=1 ./start.sh restart
```

Sanity checks, in order — a bench that starts against a dead port measures nothing:

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8888/health                  # 200
curl -s -H "Authorization: Bearer $TENSORFOLD_API_KEY" http://127.0.0.1:8888/v1/models # lists GLM-5.3-Flash
curl -s http://127.0.0.1:8888/v1/chat/completions -H "Authorization: Bearer $TENSORFOLD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3-Flash","max_tokens":32,"messages":[{"role":"user","content":"Reply with OK"}]}'
```

The startup line is the state of record — it prints the memory budget and whether drafts are on:

```
[tensorfold] serving GLM-5.3-Flash at http://127.0.0.1:8888/v1 (sampling: temperature 1.0, top_p 0.95;
drafts: off; context: 32768; loaded in 64.0s)
```

## `DRAFTER=none`, and why the obvious explanation is wrong

The published pack has **no usable MTP head as shipped**, but *not* because the checkpoint lacks one.
This is worth stating precisely because the wrong version of it has been published and retracted once
already:

- The FP8 source carries **1,760 tensors** at `model.language_model.layers.45.*` — the head is the
  layer past `num_hidden_layers: 45`, not a key named `mtp` or `nextn`.
- This pack carries **3,508** tensors at that layer, and `config.json` records `mtp_bits: 4`.
- TensorFold's draft path wants an **unquantized** `layers.45.eh_proj.weight`; the converter wrote it
  as EXL3 (`eh_proj.trellis`, `.suh`, `.svh`, `.mul1`), so the loader stops:

  ```
  error: checkpoint has no tensor model.language_model.layers.45.eh_proj.weight
  tensorfold: the native CUDA engine cannot load /model with its own glue kernels (MissingTensor)
  ```

So: **`DRAFTER=none` is a build decision, not a property of the checkpoint.** A full `-mb 16`
re-convert is the clean fix and costs ~28 h plus ~11.5 GB (the whole layer at bf16 is ~15.3 GB against
3.83 GB at 4 bpw), which will not fit beside the weights. The cheap fix is a one-tensor overlay:

```bash
# 64 MiB, bf16, from the FP8 source; drop the four quantized eh_proj.* index entries, add the .weight
python3 graft-mtp.py        # this repo's copy of the recipe's script
MODEL_DIR=~/models/GLM-5.3-Flash-EXL3-2.6bpw-vb16-mtp DRAFTER=mtp PARALLEL=1 ./start.sh restart
```

Measured with the overlay: **31.4 tok/s decode** against 21.6 without (+45%), model 103.22 → 107.39 GiB,
and **streams drop 4 → 1** (`--parallel 4` then needs 1.76 GiB that is not there). GSM8K with drafts on
stayed at 0.980 ± 0.010. The trade is real and belongs in the same sentence as the gain.

## Vision

**v2 shards: on.** `VISION=1` loads all **347/347** visual tensors, and an OCR probe returned the exact
nonce (`results/glm53-v2-vb16.json` → `vision_test`).

**v1 shards: off, and here is the exact failure.** With the tower quantized at the architecture default
`vision_bits: 6`, the loader refuses:

```
PartialVisionTower: 247 of 347 tensors;
model.visual.blocks.0.attn.proj.weight is missing
```

The fused keys (`mul1`/`suh`/`svh`/`trellis`) are the quantized form of that tensor, not missing data —
so "the tensors are there, it must be a false alarm" is the wrong read, and starting with `VISION=1`
anyway costs a restart loop.

The repair is a **re-convert with `-vb 16`** (help: "1-8, or 16 to store unquantized"), not a tower
swap. Measured: 28 h wall clock on one GB10, output **111.76 GB / 16 shards**, 347/347 at load.

### VISION BLOCK — OCR nonce test

Left as a named block in the original brief for a result that landed before publication. It is filled
from the committed result rather than estimated:

| item | value | source |
|---|---|---|
| verdict | PASS | `results/glm53-v2-vb16.json` → `vision_test` |
| nonce expected | `V5N655` | same |
| answer | "The text is V5N655, the square is red, and the circle is green." | same |
| extra probes | `VISION-OK-42`, `K7QW2M` read correctly | same |

One practical note from that work: ask for the **text first**. A shape-first phrasing (`read the text
and name the colours`) can score a false FAIL because the model answers the easier clause.

## Limits, and what they now cost

- **Image size is configurable here.** The stock engine refuses over **10 MB encoded, 8192 px a side,
  or 16 MP decoded**. Recipe patch `0094` turns those into two environment variables (upstream as
  [TensorFold#7942](https://github.com/ashhart/TensorFold/pull/7942), in the next release):

  ```bash
  export TENSORFOLD_VISION_MAX_SIDE=16384        # stock 8192
  export TENSORFOLD_VISION_MAX_PIXELS=89478485   # stock 16,777,216
  ```

  Measured on the patched build, one image per request:

  | image | before | now |
  |---|---|---|
  | 4576×3900 invoice, 17.8 MP, 0.52 MB | `400 image 1 exceeds the limits` | accepted, 30.6 s, 4,093 prompt tokens, full page correct |
  | A4 at 600 dpi, 4960×7016, 34.8 MP, 0.97 MB | refused | accepted, 14.0 s, 4,011 prompt tokens, **4/4 fields exact** |
  | 10,000×10,000, 100 MP | refused | refused as undecodable — hard ceiling is Pillow's bomb bound, 89,478,485 px |

  Prompt tokens stay at ~4.0k at every size because the tower resizes into its visual-token budget:
  bigger images get through the door, but detail past that budget comes from `--vision-image-tokens`,
  not resolution. On a stock build the client workarounds still hold — downscale to 1600 px, or tile
  2×2 / 3×3 — both measured 6/6 fields.
- **PDF needs the arm64 library.** `--vision-pdf` works (PDFium, chromium/7725) and is enabled in this
  recipe, but GB10's userland is **aarch64**: an x86_64 `libpdfium.so` fails with the same generic
  "libpdfium.so is required" message. Use `pdfium-linux-arm64.tgz`. A PDF page then reads in ~13 s, at
  its native raster size under the limits above.

## What this path is not

- Not the fastest decode on this box. TensorFold fixes prefill and TTFT; decode is within a token or
  two of ExLlamaV3 (see [`engine-ab.md`](engine-ab.md)).
- Not parallel. Streams queue; the aggregate does not move with `--parallel`.
- Not a quality claim. Quality numbers in `results/glm53-v2-vb16.json` come from GSM8K/HumanEval on the
  v2 shards; there is no KLD against FP8.
