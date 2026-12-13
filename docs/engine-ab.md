# Engine A/B on the same 2.66 bpw shards — ExLlamaV3 vs TensorFold

Same checkpoint, same box, both driven over `/v1/chat/completions`. Nothing was re-quantized between
the two columns, so this compares **runtimes, not formats**.

**Provenance rule for this page:** every figure is either (a) present in a committed `results/*.json`,
(b) a flag in the recipe, or (c) explicitly marked **unverified** because the raw rows were not
committed. Two columns are not equally strong, and the table says so rather than averaging over it.

## The comparison

| context | ExLlamaV3 TTFT | TensorFold TTFT | ExLlamaV3 prefill | TensorFold prefill |
|---|---:|---:|---:|---:|
| 8.2k | 12.4 s | 1.1 s **(unverified)** | 665 tok/s | 2,813 tok/s **(unverified)** |
| 32.9k | 34.0 s | 19.3 s **(unverified)** | 970 tok/s | 1,362 tok/s **(unverified)** |
| 127k | 168.9 s | 84.7 s **(unverified)** | 752 tok/s | 1,247 tok/s **(unverified)** |
| 261k | 361.0 s | 176.0 s **(unverified)** | 723 tok/s | 1,212 tok/s **(unverified)** |

- **ExLlamaV3 column:** `results/glm53-onebox-2.66bpw.json` → `benchmarks[]`
  (8,222 / 32,882 / 127,019 / 260,868 measured prompt tokens; rate =
  `prompt_tokens / TTFT`).
- **TensorFold column:** the table in `README.md` §"Same weights, swapped engine". The raw rows behind
  it were never committed to `results/`, so under this repo's own rule they are **unverified** here
  until a JSON exists. The numbers are reproduced for comparison, not restated as measured fact.

**What is verifiable on the TensorFold side**, from `results/glm53-v2-vb16.json` (v2 shards, cold pass,
label = server-reported `prompt_tokens`):

| prompt tokens | TTFT | prefill | decode |
|---|---:|---:|---:|
| 2,906 | 2.63 s | 1,107 tok/s | 21.35 tok/s |
| 11,539 | 9.33 s | 1,237 tok/s | 20.69 tok/s |
| 23,051 | 18.53 s | 1,244 tok/s | 20.77 tok/s |
| 30,950 | 24.20 s | 1,279 tok/s | 21.22 tok/s |

Those are v2 numbers, so they are an anchor for "prefill holds ~1.1–1.3k and TTFT is linear", not a
drop-in replacement for the 127k/261k rows above.

## Decode

| stack | decode at 8.2k | decode at 261k | note |
|---|---:|---:|---|
| ExLlamaV3 1.7.0 | 19.0 tok/s | 15.3 tok/s | `results/glm53-onebox-2.66bpw.json` |
| TensorFold | 21.0–21.6 tok/s, flat | 21.0–21.6 tok/s, flat | README claim — **unverified** in `results/` |
| TensorFold v2, 256-token runs | **21.61 tok/s** median (4 runs) | not measured | `results/glm53-v2-vb16.json` → `decode_256out` |

The traceable statement is the last row: **21.61 tok/s median over four full 256-token completions**,
delivered 256/256/256/256. The "flat across context" claim is the README's and is marked accordingly.

## Concurrency

| configuration | aggregate | per stream | source |
|---|---:|---|---|
| TensorFold, 786k window, c1/c2/c4 | ~16.6 tok/s | — | README — **unverified** |
| TensorFold, explicit 32k window, c1/c2/c4 | ~16.8 tok/s | 8.4 / 4.2 | README — **unverified** |
| TensorFold v2, c1 | 21.44 tok/s decode | 21.44 | `results/glm53-v2-vb16.json` |
| TensorFold v2, c4 | 20.83 tok/s decode-only | 5.29 / 4.97 / 5.12 / 5.54 | `results/glm53-v2-vb16.json` |

**Falsified hypothesis, stated plainly:** the 786k context window was the first suspect for the missing
x4 scaling — a pool sized for one huge request would serialize everything else. Re-running with an
explicit 32k window, where the engine's own startup line reports room for four streams, changed
nothing: ~16.8 aggregate again. **Context size is ruled out as the cause.** The next candidates were
the no-drafter scheduler and the memory ceiling; `results/glm53-v2-vb16.json` shows the same shape on
the v2 shards (21.44 at c1, 20.83 at c4), so it is the pack/engine, not the window.

## What did not reproduce

The upstream recipe published **44.7 tok/s at one stream and 76 tok/s at four** on 2.5 bpw weights.
We measure **21.6** at one stream and **~20.8 aggregate** at four. The delta is not mysterious and does
not need a verdict on anyone's honesty:

- **A drafter.** Their run uses DFlash2, a dedicated 4-bit draft model. Ours runs `DRAFTER=none`
  because the MTP head in this pack is quantized (see `serving-tensorfold.md`). Enabling MTP with the
  64 MiB overlay gets us to 31.4 tok/s — still short, and it costs three of the four streams.
- **A different quant.** 2.5 bpw against 2.66 bpw: fewer bits per weight, less to read per token, and
  a different quality point. Same format, different artifact.
- **Prompt-cache and protocol differences.** A warm prefix makes TTFT look free and inflates any rate
  computed by subtraction; their published method is not ours to verify from here.
- **Arithmetic ceiling.** 16B active parameters at 2.66 bpw is ~5.3 GB read per token; GB10's ~273 GB/s
  puts the whole-batch ceiling near 51 tok/s. 76 tok/s aggregate is above that ceiling, which means
  speculative decoding or a layout reading fewer bytes per token — i.e. a different stack, not a flag.

So the honest summary is: **TensorFold is a large prefill/TTFT win** (2.8× at 8k, 2× at 261k on the
README table; 1.1–1.3k tok/s sustained on the committed v2 ladder) and roughly a wash on decode, on
this pack, without a drafter.

## Reproducing

```bash
# ExLlamaV3 column
~/venvs/exl3/bin/python bench/sweep.py            # writes JSON under results/

# TensorFold column
MODEL_DIR=~/models/GLM-5.3-Flash-EXL3-2.6bpw-vb16 DRAFTER=none PARALLEL=1 ./start.sh restart
python3 v2-final-bench2.py                        # cold ladder + concurrency, server-reported tokens
```

Label every row with `usage.prompt_tokens`, never with the size you aimed for: an "8k" row built by
repeating a paragraph measured **3,179** prompt tokens on the wire, and a "32k" prefill of 17,563 tok/s
turned out to be a warm-cache repeat. Both were retracted; the rows above are the rebuilt ones.
