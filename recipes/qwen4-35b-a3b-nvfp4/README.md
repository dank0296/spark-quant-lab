# Qwen4-35B-A3B · NVFP4 + DFLASH2 · one DGX Spark

56.8B total / 3B active MoE served by SGLang on a single GB10, 65,536 context, with a
DFLASH2 speculative draft. ~26 GB resident of 121 GB unified memory.

## Files

- `Qwen4-35B-A3B-NVFP4` — 44 GB, 11 shards (weights + the model's large n-gram embedding table)
- `Qwen4-35B-A3B-Dflash2` — 754 MB speculative draft

Place both under `/models` on the host (or change the volume line).

## Run

```bash
docker compose up -d
# first boot compiles CUDA kernels for sm_121a; ~15 min cold, seconds warm if you keep
# the kernel cache mounted
curl -s localhost:30000/v1/models
```

## Flags that matter

| flag | why |
|---|---|
| `--tp-size 1` | one GB10 is enough for this model; a second Spark is not needed |
| `--mem-fraction-static 0.85` | 0.6 leaves no KV cache on GB10 and the container exits 137 |
| `--context-length 65536` | Hermes Agent refuses any model under a 64,000-token window |
| `--reasoning-parser qwen4` | otherwise the thinking block leaks into `content` |
| `--tool-call-parser qwen4` | required for OpenAI-style `tool_calls` |
| `init: true` | without it a wedged container becomes a zombie Docker cannot signal |
| `restart: unless-stopped` | survives reboot |

## Measured

See `../../results/` for the raw JSON this table came from.

| concurrency | decode tok/s | per-request tok/s | TTFT |
|---|---|---|---|
| 1 | 56.5 | 56.3 | 83 ms |
| 2 | 93.4 | 48.2 | 140 ms |
| 4 | 142.1 | 37.0 | 161 ms |
| 8 | 208.7 | 27.3 | 235 ms |

Prefill 4,053 tok/s at 3582 prompt tokens. Raw JSON: `results/qwen4-nvfp4-tp1.json` (repo root).
