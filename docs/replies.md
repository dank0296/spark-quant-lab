# Reply drafts — measured numbers only

Rule for every reply: one number this account's audience cannot get from their post, and a
link only where it earns its place. No "great post", no emoji walls.

Our key numbers (from `results/qwen4-nvfp4-tp1.json`, 1× GB10, 256 output tokens, median of 3):

| | |
|---|---|
| decode c1 | **56.5 tok/s** |
| decode c8 | **208.7 tok/s** (3.69× scaling) |
| prefill | **4,053 tok/s** |
| TTFT c1 / c8 | 83 ms / 235 ms |
| resident | **26 GB of 121 GB**, 65,536 ctx |
| speculative accept length | 2.3–2.8 (block size 8) |

---

## 1 · @0xSero — concurrency is the number nobody publishes

> The gap between c1 and c8 is where these boxes actually live. Qwen4-35B NVFP4 on one GB10:
> 56.5 tok/s single stream, 208.7 tok/s at 8 concurrent — 3.69× for 8× the load, so per-request
> drops to 27.3 tok/s. TTFT only goes 83 → 235 ms.
>
> The single-stream number everyone posts is the flattering one.

Attach: the bar chart. Link in a separate reply if asked.

---

## 2 · @MiaAI_lab — EAQ on GB10, same engine family

> Engine-aware quantization is the right frame for these boxes. On Qwen4-35B (NVFP4 + DFLASH2,
> SGLang, 1× GB10) the memory side is what makes it usable: 26 GB resident of 121 GB, which is
> what leaves room for a real 65k KV cache. BF16 is 113.6 GB — it "fits" and still isn't servable.
>
> Prefill on the same box: 4,053 tok/s over a 3.6k prompt.
>
> Curious whether EAQ's TensorFold path beats that prefill number on GB10 specifically, where
> these are compute-light and bandwidth-heavy.

Honest, asks a real question, does not claim to have reproduced EAQ.

---

## 3 · @UnslothAI — the quant choice is a KV-cache decision

> Quant choice on unified-memory boxes is really a KV-cache decision. Qwen4-35B at NVFP4 is
> 26 GB resident on a 121 GB GB10; the BF16 checkpoint is 113.6 GB. Both "fit", but only one
> leaves 65k of context usable — the other exits 137 the moment a second request queues.
>
> 56.5 tok/s single stream, 208.7 at c8 with DFLASH2.

---

## 4 · @RadixArk — a consumer's measurements, not a benchmark claim

> Running your Qwen4-35B-A3B NVFP4 + Dflash2 build on a single GB10 via SGLang (block size 8,
> bf16 draft KV, block verification): 56.5 tok/s c1, 208.7 tok/s c8, prefill 4,053 tok/s,
> accept length 2.3–2.8, 26 GB resident.
>
> Two things worth knowing downstream: `--mem-fraction-static 0.6` leaves zero KV cache on
> GB10 (exit 137 loop, 0.85 works), and the block-size-8 draft leaves ~1.5–2× of accept length
> on the table vs the card's 4.35 — still unclaimed on my side.

This is the highest-value reply of the four: it gives the quant author real field data.

---

## 5 · r/LocalLLaMA — post, not reply

Title: **Qwen4-35B-A3B NVFP4 + DFLASH2 on one DGX Spark: 56.5 tok/s single stream, 208.7 at c8,
4,053 tok/s prefill (raw JSON included)**

Body: the table, two traps (`--mem-fraction-static`, `init: true`), and the repo link. Flair:
Discussion. Answer every "can it do X" question with a measurement or "not measured yet".

---

## Cadence guardrails

- 5 replies/day max, only with a number.
- Never reply twice to the same post with the same number.
- If someone posts better numbers on the same hardware, reply with "what were your flags?" —
  the answer is content for the next post.
- Log every reply (account, URL, number used) in `docs/replies-log.md` so numbers are not reused.
