#!/usr/bin/env python3
"""Cruz-protocol bench (same prompts, same rate definition as vcruz305's dgx-spark/scripts/bench.py)
run against ANY OpenAI-compatible server, so two stacks can be compared on one harness.

client rate = server-reported completion_tokens / (time_of_last_token - time_of_first_token)
3 fixed prompts x 4 repeats, 300 new tokens, temperature 0, streamed.
"""
import argparse, json, statistics, time, urllib.request

PROMPTS = {
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three unit tests.",
    "prose": "Explain how DNS caching works, from the stub resolver to the authoritative server, in about 250 words.",
    "devops": "Write a systemd unit file for a Python web service with automatic restart, then explain each directive.",
}


def run(base, model, prompt, max_tokens, temperature=0.0):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
                                 json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if (d.get("content") or d.get("reasoning_content")) and ttft is None:
                    ttft = time.time() - t0
    total = time.time() - t0
    n = usage.get("completion_tokens")
    win = (total - ttft) if ttft is not None else None
    rate = (n / win) if (n and win and win >= 0.05) else None
    return {"completion_tokens": n, "client_tok_s": round(rate, 2) if rate else None,
            "ttft_s": round(ttft, 3) if ttft else None, "total_s": round(total, 2),
            "server_tok_s": usage.get("completion_tokens_per_sec")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    run(a.base, a.model, "Say hi.", 16)  # warm-up, not reported
    rows = []
    for rep in range(a.repeats):
        for name, prompt in PROMPTS.items():
            r = run(a.base, a.model, prompt, a.max_tokens)
            r.update(name=name, rep=rep)
            rows.append(r)
            print(json.dumps(r), flush=True)

    vals = [r["client_tok_s"] for r in rows if r["client_tok_s"]]
    print(f"\nMEDIAN all ({len(vals)} reqs): {statistics.median(vals):.1f} tok/s  "
          f"min {min(vals):.1f}  max {max(vals):.1f}")
    for name in PROMPTS:
        pv = [r["client_tok_s"] for r in rows if r["name"] == name and r["client_tok_s"]]
        print(f"  {name:<8} median {statistics.median(pv):.1f} (n={len(pv)})")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
