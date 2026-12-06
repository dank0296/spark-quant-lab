# NVFP4 (SGLang) vs SAGE-EXL3 4.65 bpw (TabbyAPI) — same harness, one DGX Spark

Both measured with **the same prompts, the same rate definition, and the same request shape**:
3 fixed prompts × 4 repeats, 300 new tokens, temperature 0, streamed; rate =
`completion_tokens / (last_token_time − first_token_time)`.

Source for the EXL3 column: `vcruz305/Qwen4-35B-A3B-SAGE-EXL3-recipe` → `dgx-spark/README.md`
(4.65 bpw, DFlash2 `sparse_draft_head=32768`, unquantized BF16 n-gram table in RAM).
NVFP4 column: measured here on the same rig, `bench/cruz_protocol.py`, raw rows in
`results/cruz-protocol-nvfp4.json`.

| stack | all (median of 12) | code | prose | devops |
|---|---|---|---|---|
| NVFP4 + DFLASH2 · SGLang · 65k ctx | 65.1 | **132.3** | 50.8 | 65.1 |
| SAGE-EXL3 4.65 bpw + DFlash2 · TabbyAPI · 262k ctx | **77.4** | 126.2 | **65.0** | **77.4** |

## What the difference actually is

The two stacks make opposite bets on the same 121 GiB pool.

| | NVFP4 (ours) | SAGE-EXL3 4.65 bpw (Cruz) |
|---|---|---|
| device/MoE payload | ~26 GB total resident | 21.81 GiB in 3 shards + MTP mixer |
| n-gram table (20.97B params) | quantized into the NVFP4 payload | **38.15 GiB, unquantized BF16, in RAM** |
| measured footprint | ~26 GB | **68.75–72.77 GiB** |
| context | 65,536 | **262,144** (FP16 KV, 5.50 GiB at 262k) |
| quality vs BF16 source | **not measured** | top-1 93.70%, mean KLD 0.0290 |

So Cruz spends ~2.7× the memory to keep the n-gram table at full precision and buys context
depth and prose/devops throughput with it. Our stack is 2.7× leaner and wins on code.

Neither is "better" in the abstract — they are different operating points, and only one of them
has published a quality number. That is the gap worth closing next: NVFP4 has no KLD/top-1
measurement here, so any claim that it is "as good" is currently unsupported.

## Caveats (stated, not buried)

- Different engines, different quants, different drafters — this compares **stacks**, not formats.
- Cruz's numbers are medians of 12 requests on his prompts; ours are medians of 12 on the same
  prompts, so the shape matches even though the servers do not.
- Our server runs the `qwen4` reasoning parser and thinking is on by default; the rate counts
  reasoning tokens in both stacks, but a thinking pass changes what "300 tokens" contains.
- Cruz measured under a 1976 MHz clock cap; our box is not clock-locked.
- His long-context rows go to 98,734 tokens. Ours stop at 65,536 by configuration, not by memory —
  the weights leave ~90 GB free, so a 262k context is plausible and unmeasured.
