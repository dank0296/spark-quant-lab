# Post drafts — Week 1

Voice rules: first person, no emoji spam, no "game-changer", no thread of opinions.
Every post carries one measured number and one thing the reader can run.

---

## 1 — the launch post (attach: sparkDash screenshot or sweep chart)

> Qwen4-35B-A3B on a single DGX Spark, NVFP4, 65k context, DFLASH2 draft.
>
> 56 tok/s single stream, 209 tok/s at 8 concurrent, 83 ms to first token.
> 26 GB of the 121 GB box, so the KV cache has room.
>
> The whole recipe — compose file, flags, sweep script, raw JSON — is here:
> github.com/dank0296/spark-quant-lab
>
> Numbers are from `bench/sweep.py` against the live server, three runs per level.

---

## 2 — the "why NVFP4 and not BF16" post (attach: table)

> People ask why I quantize Qwen4 to NVFP4 when a Spark has 121 GB.
>
> BF16 is 113.6 GB. It fits. It also leaves ~8 GB for KV cache, which at 65k context is not
> enough to be useful — the serve degrades the moment a second request arrives.
>
> NVFP4: 26 GB resident, full 65k context, 56 tok/s.
>
> Fitting is not the same as being servable.

---

## 3 — the "one flag that cost me an afternoon" post (attach: none)

> Serving Qwen4 with SGLang on GB10: `--mem-fraction-static 0.6` — the value from the vendor
> example — leaves zero KV cache on a 121 GB box and the container exits 137 in a loop.
>
> 0.85 is the number that works. Same model, same image, one flag.
>
> Also: `init: true` in the compose file, or a wedged container becomes a zombie Docker can't
> signal and every recreate fails.

---

## Reply targets for the week

Reply with data, never with "great post":

- @0xSero — EXL3 suite, DGX Spark Handbook
- @MiaAI_lab — EAQ, sparkDash
- @UnslothAI — GGUF quants
- @RadixArk — NVFP4 quants
- r/LocalLLaMA, r/DGX_Spark — post the repo, not a teaser
