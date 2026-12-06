#!/usr/bin/env python3
"""
sweep.py — measure decode / prefill / concurrency behaviour of an OpenAI-compatible
local inference server. Stdlib only (no pip installs), so it runs on a bare DGX Spark.

Usage:
  python3 sweep.py --base-url http://127.0.0.1:30000 --model Qwen4-35B-A3B-NVFP4 \
                   --concurrency 1,2,4,8 --runs 3 --max-tokens 256 --out results.json

What it reports, per concurrency level:
  - ttft_ms      : median time to first streamed token
  - decode_tps   : aggregate decode tokens/sec  = sum(tokens) / wall_window
  - per_req_tps  : median per-request decode tokens/sec
  - wall_s       : total wall clock for the batch
Plus one prefill probe (long prompt, 1 output token) and any server-side
speculative-decoding metrics scraped from /metrics.
"""
import argparse, json, statistics, threading, time, urllib.request, urllib.error, platform, sys

PROMPT = ("Write one dense technical paragraph about the tradeoffs between 4-bit "
          "weight quantization and 8-bit weight quantization for large mixture-of-experts "
          "language models. Be specific about memory bandwidth and accuracy.")


def post_stream(base, model, prompt, max_tokens, timeout=600):
    """Return dict(start, first, last, tokens, usage). Raises on HTTP error."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    last = t0
    tokens = 0
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    tokens += 1
    end = time.perf_counter()
    if usage and usage.get("completion_tokens"):
        tokens = usage["completion_tokens"]
    return {"start": t0, "first": first or end, "last": last, "end": end,
            "tokens": tokens, "usage": usage}


def run_level(base, model, conc, runs, max_tokens):
    samples = []
    for _ in range(runs):
        out = [None] * conc
        err = [None] * conc

        def worker(i):
            try:
                out[i] = post_stream(base, model, PROMPT, max_tokens)
            except Exception as e:  # noqa: BLE001
                err[i] = repr(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        ok = [o for o in out if o]
        if not ok:
            raise RuntimeError(f"all requests failed at concurrency {conc}: {err[0]}")
        toks = sum(o["tokens"] for o in ok)
        # decode window = from the first token of the earliest request to the
        # last token of the latest one, so queueing time is not counted as decode.
        win_start = min(o["first"] for o in ok)
        win_end = max(o["last"] for o in ok)
        window = max(win_end - win_start, 1e-6)
        samples.append({
            "ttft_ms": statistics.median((o["first"] - o["start"]) * 1000 for o in ok),
            "decode_tps": toks / window,
            "per_req_tps": statistics.median(
                (o["tokens"] - 1) / max(o["last"] - o["first"], 1e-6) for o in ok),
            "wall_s": wall,
            "tokens": toks,
        })
    pick = lambda k: statistics.median(s[k] for s in samples)  # noqa: E731
    return {
        "concurrency": conc,
        "runs": runs,
        "ttft_ms": round(pick("ttft_ms"), 1),
        "decode_tps": round(pick("decode_tps"), 1),
        "per_req_tps": round(pick("per_req_tps"), 1),
        "wall_s": round(pick("wall_s"), 2),
        "tokens_per_run": round(pick("tokens"), 0),
    }


def prefill_probe(base, model, approx_tokens=4000):
    filler = ("The quick brown fox jumps over the lazy dog. " * (approx_tokens // 9 + 1))[:approx_tokens * 4]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": filler + "\nReply with: OK"}],
                       "max_tokens": 1, "temperature": 0}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    dt = time.perf_counter() - t0
    pt = (d.get("usage") or {}).get("prompt_tokens", 0)
    return {"prompt_tokens": pt, "seconds": round(dt, 3),
            "prefill_tps": round(pt / dt, 1) if dt else None}


def server_metrics(base):
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/metrics", timeout=15) as r:
            txt = r.read().decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001
        return {}
    keep = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if any(k in line for k in ("spec_accept", "spec_verify", "num_requests_running")):
            name = line.split("{")[0].split(" ")[0]
            try:
                keep[name] = float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--skip-prefill", action="store_true")
    a = ap.parse_args()

    levels = [int(x) for x in a.concurrency.split(",") if x.strip()]
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": a.model,
        "base_url": a.base_url,
        "client_host": platform.node(),
        "python": platform.python_version(),
        "max_tokens": a.max_tokens,
        "runs_per_level": a.runs,
        "levels": [],
    }
    if not a.skip_prefill:
        try:
            result["prefill"] = prefill_probe(a.base_url, a.model)
            print("prefill:", result["prefill"], flush=True)
        except Exception as e:  # noqa: BLE001
            result["prefill"] = {"error": repr(e)}
    for c in levels:
        r = run_level(a.base_url, a.model, c, a.runs, a.max_tokens)
        result["levels"].append(r)
        print(f"c{c}: decode {r['decode_tps']} tok/s  per-req {r['per_req_tps']}  "
              f"ttft {r['ttft_ms']}ms", flush=True)
    result["server_metrics"] = server_metrics(a.base_url)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
