# GLM-5.3-Flash · 2.66 bpw EXL3 · one DGX Spark

321.3B-param hybrid MoE (288 experts, 8 active) converted from the 328 GB FP8 source to EXL3 at
2.66 bpw and served on a **single** GB10, tested to a **262,144-token context** (the config allows 1,048,576 — we have only run 262k).

- **Weights:** 111.7 GB, 16 shards, ~114 GB resident of 121.7 GB unified
- **Load:** ~60 s
- **Decode:** 15–19 tok/s (ExLlamaV3) · **21.6 tok/s** median (TensorFold, v2 shards, four 256-token runs)
- **Quality:** GSM8K **0.975 ± 0.011** default sampling, **0.980 ± 0.010** at temperature 0 (n=200, 5-shot, Inspect AI)
- **Drafter:** off — the MTP head is present but quantized at `mtp_bits: 4`; TensorFold's `DRAFTER=mtp` needs `-mb 16`
- **Prefill:** 665–970 tok/s (ExLlamaV3) · **1,171–2,813 tok/s** (TensorFold)
- **Vision:** works on the v2 shards — tower stored unquantized with `-vb 16` (347/347 tensors, OCR verified)
- **Full 262k context works** — KV reservation ~0.72 GB

## Convert

```bash
git clone --depth 1 https://github.com/turboderp-org/exllamav3 ~/src/exllamav3
python3 -m venv ~/venvs/exl3
~/venvs/exl3/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
cd ~/src/exllamav3 && ~/venvs/exl3/bin/pip install -r requirements.txt \
  && ~/venvs/exl3/bin/pip install -e . --no-build-isolation

cd ~/src/exllamav3 && ~/venvs/exl3/bin/python convert.py \
  -i ~/models/GLM-5.3-Flash-FP8 \
  -o ~/models/GLM-5.3-Flash-EXL3-2.6bpw \
  -w ~/models/exl3-work \
  -b 2.6 -hb 6 -mb 4 -hq 2 -ss 8192
```

Wall clock: **24.4 h** on one GB10 (start 2026-12-07 18:05 UTC, finish 2026-12-09 04:37 UTC).
Dense layers are ~7 min; MoE layers settle at **~52 min** (872 tensors each).

### v2: the vision fix

The command above takes the architecture default `vision_bits: 6`, which strips the unfused
image-tower weights TensorFold needs. Re-run with the tower stored unquantized:

```bash
cd ~/src/exllamav3 && ~/venvs/exl3/bin/python convert.py \
  -i ~/models/GLM-5.3-Flash-FP8 \
  -o ~/models/GLM-5.3-Flash-EXL3-2.6bpw-vb16 \
  -w ~/models/exl3-work \
  -b 2.6 -hb 6 -mb 4 -hq 2 -ss 8192 -vb 16
```

Wall clock **28 h** (2026-12-10 20:08 → 2026-12-12 00:13 UTC), output 111.76 GB in 16 shards.
Result: 347/347 visual tensors load, OCR verified on the served model with a random-nonce PNG.

Resume after a kill — never restart from zero:

```bash
~/venvs/exl3/bin/python convert.py -w ~/models/exl3-work -r
```

## Flags that matter

| flag | why |
|---|---|
| `-b 2.6` | target bits; final logged bitrate is **2.66** after promotion |
| `-hb 6` | 6-bit head — cheap, protects the output projection |
| `-hq 2` | promotes attention + shared-expert layers; costs ~+0.06 bpw, buys most of the MoE fidelity |
| `-mb 4` | MTP module at 4 bpw |
| `-ss 8192` | 8 GB shards → 16 files |
| *(omit `-mae`)* | per-expert Hessians turn 24 h into ~37 h; not worth it here |

## Serve

The bundled exllamav3 `Generator` is enough, or run the thin OpenAI-compatible shim used for these
numbers (`glm53-serve.py`, FastAPI + uvicorn, binds `127.0.0.1:8200`).

Requirements that bite:

- Load with an explicit GPU split — `-gs 115`. Without it some modules land on `cpu` and generation is
  silently 10× slower.
- `tokenizer.encode()` is **batched**; `len(ids)` is the batch size, not the token count.
- The chat template uses `{% break %}` — render it with `jinja2.ext.loopcontrols` or it fails to compile.
- Thinking is emitted inside `<|assistant|><think>`. Split on `</think>`; with `reasoning_effort: low`
  the model answers directly and the split is a no-op.

## Measured

Raw JSON: `../../results/glm53-onebox-2.66bpw.json`.

| context | TTFT | prefill | decode |
|---|---|---|---|
| short | — | — | 19.3 tok/s |
| 8.2k | 12.4 s | 665 tok/s | 19.0 tok/s |
| 32.9k | 34.0 s | 970 tok/s | 16.2 tok/s |
| 127k | 168.9 s | 752 tok/s | 17.2 tok/s |
| 261k | 361.0 s | 723 tok/s | 15.3 tok/s |

## Why the context is cheap

Read the config before estimating KV from dense-GQA arithmetic. This stack is **34 linear-attention
layers (constant state) + 11 MLA layers** with a 512-dim latent (`kv_lora_rank: 512`,
`qk_rope_head_dim: 0`).

Measured: **127k tokens cost 0.32 GB of KV**. A 262,144-token cache reservation is ~0.72 GB. A
GQA-style estimate is roughly 8× too high and produces a false "this tops out near 40k" claim.

## Caveats

- **No eval.** No KLD or benchmark-suite comparison against the FP8 source was run. The quality
  evidence here is smoke tests: coherent, on-topic answers at 8k, 32k, 127k and 261k.
- Decode rate is the honest single-stream number. Batched serving was not measured.
- Conversion time is dominated by MoE layers; a faster box shortens the dense front end, not the tail.
