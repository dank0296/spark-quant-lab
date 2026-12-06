#!/usr/bin/env python3
"""HF downloader with no CLI dependency: concurrent, resumable, resumes partial files."""
import os, sys, json, time, threading, urllib.request, urllib.error, pathlib

REPO = sys.argv[1]
DEST = pathlib.Path(os.path.expanduser(sys.argv[2]))
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
tok = os.environ.get("HF_TOKEN", "")


def api(path):
    req = urllib.request.Request(f"https://huggingface.co/api/models/{REPO}{path}",
                                 headers={"User-Agent": "spark-quant-lab"})
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


info = api("?blobs=true")
files = [s for s in info.get("siblings", []) if s.get("rfilename")]
total = sum(s.get("size") or 0 for s in files)
print(f"{REPO}: {len(files)} files, {total/1e9:.1f} GB -> {DEST}", flush=True)
DEST.mkdir(parents=True, exist_ok=True)

lock = threading.Lock()
done_bytes = [0]
todo = list(files)


def fetch(sib):
    name = sib["rfilename"]
    out = DEST / name
    if out.exists() and sib.get("size") and out.stat().st_size == sib["size"]:
        with lock:
            done_bytes[0] += sib["size"]
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "spark-quant-lab"})
            if tok:
                req.add_header("Authorization", f"Bearer {tok}")
            with urllib.request.urlopen(req, timeout=120) as r, open(out, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    with lock:
                        done_bytes[0] += len(chunk)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt+1} {name}: {e!r}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {name}")


def worker():
    while True:
        with lock:
            if not todo:
                return
            sib = todo.pop(0)
        fetch(sib)


start = time.time()
threads = [threading.Thread(target=worker) for _ in range(WORKERS)]
for t in threads:
    t.start()

while any(t.is_alive() for t in threads):
    time.sleep(10)
    el = time.time() - start
    print(f"  {done_bytes[0]/1e9:.1f}/{total/1e9:.1f} GB  "
          f"{done_bytes[0]/max(el,1)/1e6:.0f} MB/s  {el:.0f}s", flush=True)

missing = [s["rfilename"] for s in files if not (DEST / s["rfilename"]).exists()]
print("DONE" if not missing else f"MISSING: {missing}", flush=True)
