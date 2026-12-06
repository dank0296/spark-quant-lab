#!/usr/bin/env python3
"""Render results.json into a dependency-free SVG bar chart (decode tok/s vs concurrency)."""
import json, sys, pathlib

def render(result_path, out_path):
    d = json.load(open(result_path))
    levels = d["levels"]
    w, h = 720, 380
    pad_l, pad_b, pad_t, pad_r = 70, 60, 50, 30
    plot_w, plot_h = w - pad_l - pad_r, h - pad_b - pad_t
    peak = max(l["decode_tps"] for l in levels) * 1.15
    bar_w = plot_w / (len(levels) * 1.6)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="ui-sans-serif,system-ui,sans-serif">',
             f'<rect width="{w}" height="{h}" fill="#0b0f14"/>',
             f'<text x="{pad_l}" y="30" fill="#e6edf3" font-size="16" font-weight="600">{d["model"]} — decode tok/s on DGX Spark</text>',
             f'<text x="{pad_l}" y="48" fill="#8b949e" font-size="11">{d["generated_at"]} · max_tokens {d["max_tokens"]} · median of {d["runs_per_level"]} runs</text>']
    # axes
    parts.append(f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#30363d"/>')
    for i in range(5):
        y = pad_t + plot_h - plot_h * i / 4
        val = peak * i / 4
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+plot_w}" y2="{y:.1f}" stroke="#1c2128"/>')
        parts.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" fill="#8b949e" font-size="10" text-anchor="end">{val:.0f}</text>')
    for i, l in enumerate(levels):
        bh = plot_h * l["decode_tps"] / peak
        x = pad_l + plot_w * (i + 0.5) / len(levels) - bar_w / 2
        y = pad_t + plot_h - bh
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="#2f81f7"/>')
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{y-8:.1f}" fill="#e6edf3" font-size="12" text-anchor="middle">{l["decode_tps"]:.0f}</text>')
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{pad_t+plot_h+18}" fill="#8b949e" font-size="11" text-anchor="middle">c{l["concurrency"]}</text>')
    parts.append(f'<text x="{pad_l}" y="{h-12}" fill="#8b949e" font-size="10">aggregate decode tokens/sec across concurrent streams · bench/sweep.py</text>')
    parts.append("</svg>")
    pathlib.Path(out_path).write_text("\n".join(parts))
    print("wrote", out_path)

if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "chart.svg")
