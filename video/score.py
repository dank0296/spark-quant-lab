#!/usr/bin/env python3
"""Synthesize the backing track for the card video (numpy only, no samples, no licence).

    ./score.py <config.json> <out.wav>

Same structure every time: drone pad, sub pulse, arp 16ths, hats, risers into the
scene changes, an impact before the outro. Seed, tempo and length come from the config.
"""
import json
import sys
import wave

import numpy as np

SR = 44100


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: score.py <config.json> <out.wav>")
    cfg = json.load(open(sys.argv[1]))
    out_path = sys.argv[2]
    a = cfg.get("audio", {})
    dur = float(a.get("duration", 26.0))
    bpm = float(a.get("bpm", 96))
    rng = np.random.default_rng(int(a.get("seed", 7)))

    N = int(SR * dur)
    t = np.arange(N) / SR
    beat = 60.0 / bpm
    mix = np.zeros(N)

    def env(x, a=0.005, d=0.2, s=0.0, r=0.1):
        n = len(x); e = np.ones(n)
        ai, di, ri = max(int(a * SR), 1), max(int(d * SR), 1), max(int(r * SR), 1)
        e[:ai] = np.linspace(0, 1, ai)
        e[ai:ai + di] = np.linspace(1, s, min(di, max(n - ai, 1)))
        e[ai + di:] = s
        if ri < n:
            e[-ri:] *= np.linspace(1, 0, ri)
        return x * e

    def note_hz(m): return 440.0 * 2 ** ((m - 69) / 12)

    def saw(freq, n, detune=0.0):
        tt = np.arange(n) / SR
        out = np.zeros(n)
        for d in (-detune, 0.0, detune):
            out += 2 * ((freq * (1 + d) * tt) % 1.0) - 1
        return out / 3.0

    def lowpass(x, cutoff):
        alpha = np.exp(-2 * np.pi * cutoff / SR)
        y = np.zeros_like(x); acc = 0.0
        for i in range(len(x)):
            acc = (1 - alpha) * x[i] + alpha * acc
            y[i] = acc
        return y

    def add(sig, start, gain=1.0):
        i = int(start * SR); j = min(N, i + len(sig))
        if i < N:
            mix[i:j] += sig[:j - i] * gain

    for m in (45, 48, 52):
        pad = lowpass(saw(note_hz(m), N, detune=0.004), 900)
        swell = np.clip(t / 3.0, 0, 1) * (0.75 + 0.25 * np.sin(2 * np.pi * t / 8.0))
        mix += pad * swell * 0.105

    for b in range(int((dur - 3.6) / beat)):
        n = int(0.42 * SR)
        s = np.sin(2 * np.pi * note_hz(33) * np.arange(n) / SR)
        add(env(s, 0.004, 0.28, 0.12, 0.06), b * beat, 0.5)

    arp = [69, 72, 76, 81, 76, 72]
    st, i = 2.8, 0
    while st < dur - 4:
        n = int(0.20 * SR)
        s = lowpass(saw(note_hz(arp[i % len(arp)]), n, detune=0.01), 2600)
        add(env(s, 0.002, 0.14, 0.02, 0.05), st, 0.16 if i % 4 else 0.22)
        i += 1; st += beat / 4

    def kick(dur=0.28, f0=110, f1=42):
        n = int(dur * SR); tt = np.arange(n) / SR
        f = f1 + (f0 - f1) * np.exp(-tt * 26)
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 9)

    for sec in (5.6, 22.4):
        end = 16.8 if sec < 20 else dur - 0.4
        b = 0
        while sec + b * beat < end:
            add(kick(), sec + b * beat, 0.75); b += 1

    for b in range(int(16.8 / beat)):
        s0 = 5.6 + b * beat + beat / 2
        if s0 > 16.6:
            break
        n = int(0.06 * SR)
        s = rng.normal(0, 1, n) * np.exp(-np.arange(n) / (0.012 * SR))
        add(np.diff(np.concatenate([[0], s])), s0, 0.09)

    def riser(d):
        n = int(d * SR)
        s = rng.normal(0, 1, n)
        ramp = np.linspace(0, 1, n) ** 2
        tone = np.sin(2 * np.pi * np.cumsum(np.linspace(220, 900, n)) / SR) * 0.35
        return (s * 0.6 + tone) * ramp

    for end, d in ((5.6, 2.6), (16.8, 2.2), (22.4, 1.6)):
        add(riser(d), end - d, 0.16)

    n = int(1.2 * SR)
    imp = np.sin(2 * np.pi * np.cumsum(np.linspace(70, 38, n)) / SR) * np.exp(-np.arange(n) / (0.4 * SR))
    add(imp, 22.35, 0.6)

    ir_n = int(1.3 * SR)
    ir = rng.normal(0, 1, ir_n) * np.exp(-np.arange(ir_n) / (0.28 * SR))
    ir[:200] = 0; ir /= np.abs(ir).max()
    out = mix + np.convolve(mix, ir, mode="full")[:N] * 0.22

    out = np.tanh(out * 1.25)
    fi, fo = int(0.6 * SR), int(2.2 * SR)
    out[:fi] *= np.linspace(0, 1, fi)
    out[-fo:] *= np.linspace(1, 0, fo)
    out /= np.abs(out).max() / 0.92

    d = int(0.006 * SR)
    left = out.copy()
    right = np.concatenate([np.zeros(d), out[:-d]]) * 0.96 + out * 0.04
    pcm = (np.stack([left, right], 1) * 32767).astype("<i2")

    with wave.open(out_path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print("wrote", out_path, f"{dur}s", "peak", round(float(np.abs(out).max()), 3))


if __name__ == "__main__":
    main()
