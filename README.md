<h1 align="center">Dank AI — DGX Spark LLM Recipes</h1>

<p align="center">
  <strong>Measured builds on NVIDIA DGX Spark (GB10) — one box and two</strong>
</p>

<img src="docs/glm53-onebox-infographic.png" alt="GLM-5.3-Flash 321B at 2.66 bpw on one DGX Spark" width="100%">

<p align="center">
  <sub>by <a href="https://x.com/dank0296">Dank AI</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/dank0296" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Sponsor%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor on GitHub" height="28"></a>
  <a href="https://x.com/dank0296" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow on X" height="28"></a>
  <a href="https://huggingface.co/dank02" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Weights%20on%20Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Weights on Hugging Face" height="28"></a>
</p>

Quantized open-weight models served on **one or two NVIDIA DGX Spark** boxes — the exact flags,
the exact commands, and the numbers that came out of them. Every figure below is read from a JSON
file in [`results/`](results/), produced by [`bench/sweep.py`](bench/sweep.py) against a live
server. No vendor slides, no "up to".

If you get different numbers, the result file tells you what to change.

---

## Our builds

| build | model | quant | box | engine | context | decode | prefill | artifact |
|---|---|---|---:|---|---|---:|---:|---|
| [`glm53-flash-2.66bpw-onebox`](recipes/glm53-flash-2.66bpw-onebox/) | GLM-5.3-Flash 321.3B (288 experts / 8 active) | EXL3 **2.66 bpw** (`mul1`) · vision ✓ | 1× GB10 | ExLlamaV3 1.7.0 → TensorFold | 262,144 tested | 15.3–19.3 tok/s (EXL3)<br>**21.6** (TensorFold v2, 256-token runs) | 665–970 tok/s (EXL3)<br>**1,171–2,813** (TensorFold) | **111.7 GB** · 16 shards · 24.4 h + 28 h (`-vb 16`) |
| [`qwen4-35b-a3b-nvfp4`](recipes/qwen4-35b-a3b-nvfp4/) | Qwen4-35B-A3B 56.8B (3B active) | NVFP4 + DFLASH2 draft | 1× GB10 | SGLang | 65,536 | 56.5 → **208.7** tok/s at c1→c8 | 4,053 tok/s | 44 GB weights · ~26 GB resident |
| [`deepseek-v4.1-flash-1214-2.4bpw-2x-spark`](recipes/deepseek-v4.1-flash-1214-2.4bpw-2x-spark/) | DeepSeek-V4.1-Flash-1214 763B (384 experts / 6 active) | EXL3 **2.43 bpw** (`mul1`) · vision ✓ | 2× GB10 | TensorFold TP=2 | **1,048,576** | **58.4** tok/s (c1) · **140.9** aggregate (c4), DSpark drafts on | 2,433–2,968 tok/s | **166.8 GiB** · 36 shards + 189 GB Engram |
| [`docs/comparison-sage-exl3.md`](docs/comparison-sage-exl3.md) | Qwen4-35B-A3B | NVFP4 vs SAGE-EXL3 4.65 bpw | 1× GB10 | SGLang vs TabbyAPI | 65k vs 262k | 65.1 vs **77.4** tok/s (same harness) | — | 26 GB vs ~69 GiB resident |

---

## GLM-5.3-Flash · 2.66 bpw EXL3 · 1× DGX Spark · 262,144 context

321.3B-param hybrid MoE converted from the 328 GB FP8 source. **111.7 GB of weights in 16 shards**,
~114 GB resident of 121.7 GB, loaded in ~60 s.

> **v2 (current shards): vision works.** The re-convert ran with `-vb 16`, so the image tower is
> stored unquantized — TensorFold loads **347 of 347** visual tensors where the first pack managed
> 247. Verified by image on the served model: a rendered PNG with a random nonce came back as
> *"The text is V5N655, the square is red, and the circle is green."*
>
> **Dense pages now go in at full size.** Recipe patch `0094` makes the engine's image limits
> configurable (`TENSORFOLD_VISION_MAX_SIDE`, `TENSORFOLD_VISION_MAX_PIXELS`; upstream #7942).
> Measured: a 17.8 MP invoice that used to return `400` is accepted and transcribed in full, and an
> A4 at 600 dpi (34.8 MP) returns 4/4 fields exact. Prompt tokens stay ~4.0k either way — the tower
> resizes into its visual-token budget, so detail past that comes from `--vision-image-tokens`.
>
> Quality re-measured on these shards (Inspect AI, `inspect_evals/gsm8k`, n=200, 5-shot):
> **0.975 ± 0.011** at default sampling, **0.980 ± 0.010** at temperature 0 — against **0.920 ± 0.019**
> for the earlier pack under the same harness. The rebuild did not cost quality.
>
> Decode: **21.6 tok/s** median over four 256-token runs, 256/256/256/256 delivered, TTFT 0.24–0.27 s
> at ~40-token prompts. The older 21.8 row was measured on 63-token completions; same rate, softer
> protocol, now replaced. Bitrate unchanged at 2.66 bpw.
>
> One thing we will not paper over: the rebuild is **not bit-identical** to v1 — sampled expert tensors
> differ (6 of 8), which is why the v1 score had to be re-measured rather than inherited.
> Weights: [Hugging Face](https://huggingface.co/dank02/GLM-5.3-Flash-EXL3-2.66bpw-DankAI).

Serving notes for this checkpoint: [TensorFold path](docs/serving-tensorfold.md) · [engine A/B](docs/engine-ab.md).

| context | TTFT | prefill | decode |
|---|---:|---:|---:|
| short | — | — | 19.3 tok/s |
| 8.2k | 12.4 s | 665 tok/s | 19.0 tok/s |
| 32.9k | 34.0 s | 970 tok/s | 16.2 tok/s |
| 127k | 168.9 s | 752 tok/s | 17.2 tok/s |
| 261k | 361.0 s | 723 tok/s | 15.3 tok/s |

Conversion: **24.4 h** on one GB10 with `-b 2.6 -hb 6 -mb 4 -hq 2 -ss 8192`
(`-mae` omitted — per-expert Hessians turn 24 h into ~37 h).

### Same weights, swapped engine — TensorFold

We kept our checkpoint and ran it on [TensorFold](https://github.com/ashhart/TensorFold) instead
of stock ExLlamaV3. Prefill and TTFT improved substantially; decode and concurrency did not.

| context | ExLlamaV3 TTFT | TensorFold TTFT | ExLlamaV3 prefill | TensorFold prefill |
|---|---:|---:|---:|---:|
| 8.2k | 12.4 s | **1.1 s** | 665 | **2,813** |
| 32.9k | 34.0 s | **19.3 s** | 970 | **1,362** |
| 127k | 168.9 s | **84.7 s** | 752 | **1,247** |
| 261k | 361.0 s | **176.0 s** | 723 | **1,212** |

Decode: **21.0–21.6 tok/s, flat** across context (ExLlamaV3 fell 19.0 → 15.3).
Concurrency: **~16.8 tok/s aggregate at c1, c2 and c4** — flat, so this pack does not parallelise
on TensorFold. Re-tested at a 32k window to rule out context size; it stayed 16.8.

Two honest caveats, both measured:

- **No drafter on this build — and the reason is not a missing head.** The checkpoint does ship the
  MTP layer: `model.language_model.layers.45.*` is present in the FP8 source (1,760 tensors) and in
  this pack (3,508 quantized tensors), with `mtp_bits: 4` in `config.json`. TensorFold's `DRAFTER=mtp`
  path instead wants an **unquantized** `layers.45.eh_proj.weight`, and the converter wrote that
  projection as EXL3 (`eh_proj.trellis`, `.suh`, `.svh`, `.mul1`):

  ```
  error: checkpoint has no tensor model.language_model.layers.45.eh_proj.weight
  tensorfold: the native CUDA engine cannot load /model with its own glue kernels (MissingTensor)
  ```

  Enabling drafts needs `-mb 16` (`--mtp_bits`: "1-8, 1.5/2.5/3.5 (mul1 codebook), or 16 to store
  unquantized") — a full re-convert, the same class of fix as `-vb 16`. Until then every decode
  figure here is drafter-off. *(Correction: an earlier version of this file said the upstream ships
  zero `layers.45.*` tensors. That was wrong — the search looked for keys named `mtp`/`nextn`.)*
  The other drafter option is DFlash2, which is CC BY-NC-ND 4.0 — unusable commercially.
- **Vision needed the `-vb 16` re-convert — now shipped.** The architecture default is
  `vision_bits: 6`, which strips the unfused image-tower weights the loader needs
  (`PartialVisionTower: 247 of 347`). The current shards pass `-vb 16` and load the full 347,
  with OCR proven on the served model.

---

## Qwen4-35B-A3B · NVFP4 + DFLASH2 · 1× DGX Spark

56.8B total / 3B active, NVFP4 experts with a DFLASH2 speculative draft, 65,536 context,
**~26 GB resident** of 121 GB.

| concurrency | decode tok/s | per-request | TTFT |
|---|---:|---:|---:|
| 1 | 56.5 | 56.3 | 83 ms |
| 2 | 93.4 | 48.2 | 140 ms |
| 4 | 142.1 | 37.0 | 161 ms |
| 8 | **208.7** | 27.3 | 235 ms |

Prefill **4,053 tok/s**. See the [recipe](recipes/qwen4-35b-a3b-nvfp4/) for the compose file and
the TP=2 node pair.

### Head-to-head: NVFP4 vs SAGE-EXL3

Same prompts, same request shape, same harness (`bench/cruz_protocol.py`), median of 12 runs:

| stack | all | code | prose | devops | resident |
|---|---:|---:|---:|---:|---:|
| NVFP4 + DFLASH2 (ours) | 65.1 | **132.3** | 50.8 | 65.1 | ~26 GB |
| SAGE-EXL3 4.65 bpw + DFlash2 | **77.4** | 126.2 | **65.0** | **77.4** | 68.8–72.8 GiB |

The trade is memory: their stack keeps a 20.97B-param n-gram table at BF16 in RAM (38.15 GiB),
which buys context depth and prose/devops speed; ours is 2.7× leaner and wins on code.

---

## DeepSeek-V4.1-Flash-1214 · 2.43 bpw EXL3 · 2× DGX Spark · 1,048,576 context

763B-param MoE (384 experts, 6 active, 40 layers) quantized from the FP8 release to **2.43 bpw** —
**166.8 GiB of core weights in 36 shards** plus the base model's 189 GB FP8 Engram table. Served
across two GB10s with TensorFold TP=2 at the native 1M context, 4 slots.

**Weights: [Hugging Face](https://huggingface.co/dank02/DeepSeek-V4.1-Flash-1214-EXL3-2.4bpw-DankAI)** · recipe and flags: [recipes/deepseek-v4.1-flash-1214-2.4bpw-2x-spark/](recipes/deepseek-v4.1-flash-1214-2.4bpw-2x-spark/)

| metric | drafts on (DSpark) | drafts off |
|---|---:|---:|
| decode, 1 stream | **58.4 tok/s** (TTFT 0.21 s) | 42.7 tok/s |
| decode, 2 streams aggregate | **90.5 tok/s** | 70.5 tok/s |
| decode, 4 streams aggregate | **140.9 tok/s** | 115.9 tok/s |
| draft acceptance | 0.57 | — |
| prefill 2K → 32K | — | 2,433 → 2,968 tok/s |
| errors | 0 | 0 |

> **The MTP trap.** `-mb 4 -hq 2` leaves the three MTP layers' `shared_experts` at 8 bpw while the
> routed experts are 4 bpw; TensorFold's dsv41 engine only has `{8,8}`, `{2,10}`, `{2,12}` width
> instances, so drafts fail at boot with `NoInstance`. Fix: `util/convert_mtp.py -mb 4 -hq 0`,
> splice the 4,836 MTP tensors into shards 35/36, then verify every group is `k2 8..8`. That took
> single-stream decode from 42.7 to 58.4 tok/s.
>
> **Not measured:** no teacher-forced full-vocab KL against the FP8 source for this pack.

---

## Reproduce

```bash
# on the Spark, against a locally served model
python3 bench/sweep.py \
  --base-url http://127.0.0.1:30000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --concurrency 1,2,4,8 --runs 3 --max-tokens 256 \
  --out results/qwen4-nvfp4-tp1.json
```

It prints one line per concurrency level and writes the full JSON, including the server's own
speculative-decoding counters when `/metrics` is exposed.

## Hardware

- NVIDIA DGX Spark (GB10) — 121.7 GB unified memory, 20-core ARM, 200 Gb/s ConnectX-7
- CUDA 13, kernel 7.0.0-1025-nvidia, aarch64
- Engines: ExLlamaV3 1.7.0, TensorFold (Zig/CUDA, `sm_121`), SGLang

## Layout

```
bench/sweep.py                        stdlib-only sweep: TTFT, decode at c1/c2/c4/c8, prefill
bench/cruz_protocol.py                3 prompts × 4 repeats, rate = tokens / (last − first)
recipes/glm53-flash-2.66bpw-onebox/   EXL3 conversion + serving, TensorFold A/B
recipes/qwen4-35b-a3b-nvfp4/          SGLang + NVFP4 + DFLASH2, compose (TP=1 and TP=2 nodes)
recipes/deepseek-v4.1-flash-1214-2.4bpw-2x-spark/  EXL3 2.4 bpw on 2× GB10, MTP 4 bpw fix, TP=2 serve
results/                              raw JSON — the source of every table above
docs/                                 model cards, post drafts, comparisons
```

---

## Credits & License

**Our contribution:** the EXL3 2.4 bpw quantization of DeepSeek-V4.1-Flash-1214 and its published
weights, the uniform 4 bpw MTP re-quant + splice that makes DSpark drafts load, the two-Spark
measurements (1M context on 2× 121.7 GB), the 2.66 bpw GLM-5.3-Flash one-box conversion, the
ExLlamaV3 ↔ TensorFold A/B, the NVFP4 vs SAGE-EXL3 head-to-head, and the bench harness in this repo.

**Standing on other people's work:**

| component | author | license |
|---|---|---|
| [TensorFold](https://github.com/ashhart/TensorFold) `dsv41` engine + CUDA kernels (native Zig) | [Ash Hart (ashhart)](https://github.com/ashhart) and TensorFold contributors | Apache-2.0 |
| GB10 / 2× DGX Spark serving recipe (`start.sh`, `prepare.sh`, `scripts/config.sh`) + engine patch series `0001`–`0110` | [MiaAI-Lab](https://github.com/MiaAI-Lab) ([@MiaAI_lab](https://x.com/MiaAI_lab)) and contributors — krunkosaurus, laidick, npushkarev, Mikehutu, NiloLemos, Mauvis Ledford, Robert Wojciechowski, Alexbob0, webzone, john, SvangenStudios, yume-arasaki, eduffd | Apache-2.0 (see their repo) |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | turboderp | MIT |
| [SGLang](https://github.com/sgl-project/sglang) | LMSYS / SGLang team | Apache-2.0 |
| GLM-5.3-Flash weights | [zai-org](https://huggingface.co/zai-org/GLM-5.3-Flash) | MIT |
| DeepSeek-V4.1-Flash-1214 weights | [deepseek-ai](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | MIT |
| Qwen4-35B-A3B base weights | Qwen | Apache-2.0 |
| Qwen4 NVFP4 + DFLASH2 quants | RadixArk | per their model cards |
| SAGE-EXL3 recipe (comparison column) | [vcruz305](https://github.com/vcruz305) | see their repo |
| DFlash2 drafter (not used here) | incoai | **CC BY-NC-ND 4.0** — non-commercial |

**License:** MIT for the code, recipes and scripts in this repository — see [LICENSE](LICENSE).
Model weights keep their own licenses; quantized artifacts inherit the terms of the model they
were derived from. Nothing here grants rights to the DFlash2 drafter.

---

<p align="center">
  <sub>Built and measured on real hardware by <a href="https://x.com/dank0296">Dank AI</a> · <a href="https://dizzbot.com">dizzbot.com</a></sub>
</p>
