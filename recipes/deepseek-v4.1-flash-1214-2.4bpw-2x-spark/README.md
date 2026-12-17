# DeepSeek-V4.1-Flash-1214 · 2.4 bpw EXL3 · two DGX Sparks · 1M context

Independent EXL3 (`mul1`) quantization of [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
(MIT) — 763B parameters, 384 experts / 6 active per token, 40 layers — sized to run on **two**
DGX Spark (GB10) boxes at the model's native **1,048,576-token** context.

**Weights:** [Hugging Face — dank02/DeepSeek-V4.1-Flash-1214-EXL3-2.4bpw-DankAI](https://huggingface.co/dank02/DeepSeek-V4.1-Flash-1214-EXL3-2.4bpw-DankAI)

- **Core weights:** 36 shards, **166.8 GiB** (`bits: 2.43`, `head_bits: 6`, `mtp_bits: 4`, `codebook mul1`)
- **Vision tower:** 16 bits (unquantized bf16, `-vb 16`)
- **Engram tables:** not in the repo — the 189 GB `ngram_embedding.safetensors` is the base
  release's original FP8 data, mmapped by the engine; fetch it from the base model shards 47/48
- **Context:** 1,048,576 (native), 4 slots, 1.5M-token shared FP8 MLA KV pool
- **Decode (TensorFold TP=2, DSpark drafts on):** **58.4 tok/s** 1 stream · **90.5** aggregate 2
  streams · **140.9** aggregate 4 streams · draft acceptance 0.57
- **Decode (drafts off):** 42.7 / 70.5 / 115.9 tok/s at 1 / 2 / 4 streams
- **Prefill:** 2,433 tok/s at 2K → 2,968 at 32K
- **Load:** 3.4 min weights, ~6 min to first token after a fresh AOT build
- **Quality/KL:** **not measured** — no teacher-forced full-vocab KL against the FP8 source yet

## Convert

```bash
cd ~/src/exllamav3 && ~/venvs/exl3/bin/python convert.py \
  -i ~/models/DeepSeek-V4.1-Flash-1214-FP8 \
  -o ~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.4bpw \
  -w ~/models/exl3-work-1214 \
  -b 2.4 -hb 6 -mb 4 -hq 2 -vb 16 -ss 8192
```

Wall clock: **2 d 06 h 50 m** on one GB10 (`EXIT=0` 2026-12-17 00:27 UTC; started 2026-12-14 17:37 UTC).
Calibration 250 rows × 2048 cols. Output 45 files / 356 GB = 166.8 GiB core + 189 GB Engram.

### MTP (DSpark) — the trap and the fix

`-hq 2` promotes the MTP `shared_experts` to **8 bpw** while the MTP routed experts stay at 4 bpw.
TensorFold's dsv41 engine has expert-width instances only for `{8,8}`, `{2,10}`, `{2,12}` (k2 = 2 × bpw),
so the mixed layer fails at boot with `NoInstance` **when drafts are on**.

Fix — re-quantize only the MTP component at uniform 4 bpw, then splice its 4,836 tensors into
shards 35/36 (the key set and index do not change):

```bash
cd ~/src/exllamav3 && ~/venvs/exl3/bin/python util/convert_mtp.py \
  -m ~/models/DeepSeek-V4.1-Flash-1214-FP8 -mb 4 -hq 0 -o ~/dsv1214-mtp-4bit.safetensors
```

Verify the widths before serving (header-only, seconds):

```
mtp  0 gu: k2 8..8 (ok)   dn: k2 8..8 (ok)
mtp  1 gu: k2 8..8 (ok)   dn: k2 8..8 (ok)
mtp  2 gu: k2 8..8 (ok)   dn: k2 8..8 (ok)
```

## Serve (two boxes, TensorFold TP=2)

Recipe scripts: `DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`scripts/local.sh`, `start.sh`).
Head rank on bbcb (`10.100.88.2`), worker on b055 (`10.100.88.1`), CX-7 RoCE interconnect.

- head API: `http://127.0.0.1:8888/v1` (model id `DeepSeek-V4.1-Flash-1214`)
- drafts on by default (`DRAFTS=0` disables DSpark and drops decode to the 42.7 row)
- `start.sh` checks `MIN_AVAIL_GIB=110`; a page-cache-heavy box reports ~109.7 GiB available and
  needs `MIN_AVAIL_GIB=0` to pass
- ufw must allow the CX-7 link on both boxes: `sudo ufw allow from 10.100.89.0/24 comment "spark CX7 TP link"`

## Bench

```bash
python3 -I tools/bench.py --suite decode,multi --streams 1,2,4 --reps 2 \
  --out runs/dsv41-1214-2.4bpw-drafts-on.json --label drafts-on
python3 -I tools/bench.py --suite prefill,decode,multi --streams 1,2,4 --reps 2 \
  --out runs/dsv41-1214-2.4bpw-drafts0.json --label drafts-off   # DRAFTS=0
```

| metric | drafts on | drafts off |
|---|---:|---:|
| decode, 1 stream | **58.4 tok/s** (TTFT 0.21 s) | 42.7 tok/s (TTFT 0.18 s) |
| decode, 2 streams aggregate | **90.5 tok/s** (46.0 each) | 70.5 tok/s (35.9 each) |
| decode, 4 streams aggregate | **140.9 tok/s** (35.9 each) | 115.9 tok/s (29.9 each) |
| draft acceptance | 0.57 accepted / drafted | — |
| prefill 2K / 8K / 32K | — | 2,433 / 2,850 / 2,968 tok/s |
| errors | 0 | 0 |

Raw JSON in [`results/`](../../results/): `dsv41-1214-2.4bpw-drafts-on.json`,
`dsv41-1214-2.4bpw-drafts0.json`. Thinking off, T=0, fixed seed.

## Disk notes for two-Spark serving

`start.sh` → `prepare.sh` writes a per-rank `prepared-<model>/<hash>/` cache (85 GB per rank) and
the hash changes whenever a shard changes; old hashes accumulate (root-owned). Delete the stale
ones after a re-pack, keep the one the running container mounted.
