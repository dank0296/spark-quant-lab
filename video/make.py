#!/usr/bin/env python3
"""One command: config in, vertical card video out.

    ./make.py configs/glm-5.3-flash-2.66bpw.json

Steps: render five stills (Chromium) -> synthesize the score (numpy) -> ffmpeg
assembly with slow push-in/out and crossfades. Output: build/<slug>/<slug>.mp4

Env: CHROME (browser binary), PY_NUMPY (python with numpy, defaults to this one),
     FFMPEG (defaults to ffmpeg on PATH).
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("PY_NUMPY", sys.executable)
FFMPEG = os.environ.get("FFMPEG", shutil.which("ffmpeg") or "ffmpeg")


def run(cmd):
    print("+", " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd)))
    subprocess.run(cmd, check=True)


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: make.py <config.json>")
    cfg_path = os.path.abspath(sys.argv[1])
    cfg = json.load(open(cfg_path))
    slug = cfg["slug"]
    build = os.path.join(HERE, "build", slug)
    os.makedirs(build, exist_ok=True)

    if os.environ.get("SKIP_RENDER") == "1":
        print("SKIP_RENDER=1 — using stills already in", build)
        missing = [n for n in range(1, 6) if not os.path.isfile(os.path.join(build, f"scene{n}.png"))]
        if missing:
            sys.exit(f"missing stills: {missing}")
    else:
        run([sys.executable, os.path.join(HERE, "render.py"), cfg_path])
    score = os.path.join(build, "score.wav")
    run([PY, os.path.join(HERE, "score.py"), cfg_path, score])

    t = cfg.get("timing", {})
    d = float(t.get("scene_seconds", 5.6))
    xf = float(t.get("crossfade", 0.5))
    fps = int(t.get("fps", 30))
    zin = "z='min(1+0.00055*on,1.10)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    zout = "z='max(1.10-0.00055*on,1.0)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    zs = [zin, zout, zin, zout, zin]
    offs = [round(d * (i + 1) - xf * (i + 1), 3) for i in range(4)]
    total = d * 5 - xf * 4

    cmd = [FFMPEG, "-y", "-v", "error"]
    for n in range(1, 6):
        cmd += ["-framerate", str(fps), "-loop", "1", "-t", str(d), "-i", os.path.join(build, f"scene{n}.png")]
    cmd += ["-i", score]

    fc = ";".join(
        f"[{i}:v]scale=2160:2700,zoompan={zs[i]}:d=1:s=1080x1350:fps={fps},format=yuv420p[v{i}]"
        for i in range(5))
    fc += f";[v0][v1]xfade=transition=fade:duration={xf}:offset={offs[0]}[x1]"
    fc += f";[x1][v2]xfade=transition=fade:duration={xf}:offset={offs[1]}[x2]"
    fc += f";[x2][v3]xfade=transition=fade:duration={xf}:offset={offs[2]}[x3]"
    fc += f";[x3][v4]xfade=transition=fade:duration={xf}:offset={offs[3]}[vout]"
    fc += (f";[5:a]loudnorm=I=-14:TP=-1.5:LRA=11,"
           f"afade=t=in:st=0:d=0.6,afade=t=out:st={total - 2.2:.2f}:d=2.2[aout]")
    cmd += ["-filter_complex", fc, "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
            "-r", str(fps), "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
            "-movflags", "+faststart", "-shortest", os.path.join(build, f"{slug}.mp4")]
    run(cmd)
    out = os.path.join(build, f"{slug}.mp4")
    print("\nwrote", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
