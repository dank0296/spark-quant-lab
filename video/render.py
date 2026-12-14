#!/usr/bin/env python3
"""Render the five card stills for one config, headless, at 2x.

    ./render.py configs/glm-5.3-flash-2.66bpw.json

Writes build/<slug>/scene{1..5}.png (2160x2700). Needs a Chromium binary;
set CHROME=/path/to/chrome if it is not on PATH.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [
    os.environ.get("CHROME", ""),
    "/opt/hermes/tools/chromium-1208/chrome-linux64/chrome",
    shutil.which("chromium") or "",
    shutil.which("chromium-browser") or "",
    shutil.which("google-chrome") or "",
    shutil.which("chrome") or "",
]


def find_chrome():
    for c in CANDIDATES:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    sys.exit("no Chromium found — set CHROME=/path/to/chrome")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: render.py <config.json>")
    cfg_path = os.path.abspath(sys.argv[1])
    with open(cfg_path) as f:
        cfg = json.load(f)
    slug = cfg["slug"]
    build = os.path.join(HERE, "build", slug)
    os.makedirs(build, exist_ok=True)

    if not os.path.isfile(os.path.join(HERE, cfg["device_image"])):
        sys.exit(f"missing {cfg['device_image']} in {HERE} — supply your own product shot "
                 "(do not commit someone else's footage)")

    template = open(os.path.join(HERE, "template.html")).read()
    inject = "<script>window.CFG_JSON = " + json.dumps(cfg) + ";</script>\n</head>"
    page = template.replace("</head>", inject)
    tmp = os.path.join(build, "_page.html")
    with open(tmp, "w") as f:
        f.write(page)

    chrome = find_chrome()
    for n in range(1, 6):
        out = os.path.join(build, f"scene{n}.png")
        url = "file://" + tmp + f"?scene={n}"
        cmd = [chrome, "--headless=new", "--no-sandbox", "--hide-scrollbars",
               "--disable-gpu", "--force-device-scale-factor=2",
               "--window-size=1080,1350", "--virtual-time-budget=4000",
               f"--screenshot={out}", url]
        try:
            subprocess.run(cmd, check=True, timeout=120,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            sys.exit(f"scene {n}: Chromium produced nothing in 120 s — headless often hangs on "
                     "this image (GCM registration / zygote). Render through any working "
                     "browser instead, drop the PNGs in as scene1..5.png, then run "
                     "SKIP_RENDER=1 ./make.py <config>.")
        if not os.path.isfile(out):
            sys.exit(f"scene {n} did not render")
        print("wrote", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
