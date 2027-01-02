#!/usr/bin/env python3
"""Writes the README banner and charts (light and dark SVG) into docs/."""
from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "light": dict(bg="#ffffff", text="#1f2328", muted="#656d76", grid="#e7eaee", axis="#c9d1d9",
                  s1="#257de0", s2="#f47230", s1soft="#a9cbf2"),
    "dark": dict(bg="#0d1117", text="#e6edf3", muted="#8d96a0", grid="#21262d", axis="#30363d",
                 s1="#338ced", s2="#e76624", s1soft="#1f4f85"),
}

STEPS = [
    ("BF16 trunk (GB10 fixes, Humming experts)", 28.5),
    ("+ NVFP4 trunk", 48.8),
    ("+ NVFP4 MTP drafter", 50.0),
    ("+ NVFP4 draft head", 55.2),
    ("+ FP8 verifier head", 60.3),
    ("+ 2 MTP tokens", 62.1),
    ("+ NVFP4 verifier, Humming trunk = recipe", 65.8),
]
PROMPTS = [  # tok/s, tokens per verify step (final recipe, 1M context, 3 runs)
    ("json", 80.3, 2.54), ("math", 72.5, 2.31), ("edit", 68.6, 2.22), ("translate", 67.1, 2.13),
    ("code", 65.8, 2.11), ("prose", 64.7, 2.07), ("summary", 61.9, 1.99), ("chat", 52.9, 1.68),
]
REQUESTS = [1, 4, 8, 16]
THROUGHPUT = {
    "NemoChonk-Nano-95B-A7B": [67.3, 127.2, 187.9],  # recipe caps at 8 requests
    "Qwen4-35B-A3B": [128, 265, 390, 540],
}


def svg(w, h, t, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img" aria-label="{title}"><title>{title}</title>'
            f'<rect width="{w}" height="{h}" rx="12" fill="{t["bg"]}"/>{body}</svg>\n')


def header(t, title, sub):
    return (f'<text x="32" y="44" font-size="20" font-weight="600" fill="{t["text"]}">{title}</text>'
            f'<text x="32" y="68" font-size="13" fill="{t["muted"]}">{sub}</text>')


def hbars(t, rows, x0, top, width, vmax, row_h, fmt, extra=None, highlight=None):
    out = []
    for v in range(0, int(vmax) + 1, 20):
        x = x0 + width * v / vmax
        out.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{top + row_h * len(rows)}" '
                   f'stroke="{t["grid"]}"/>')
        out.append(f'<text x="{x:.1f}" y="{top + row_h * len(rows) + 18}" font-size="11" '
                   f'text-anchor="middle" fill="{t["muted"]}">{v}</text>')
    for i, row in enumerate(rows):
        label, value = row[0], row[1]
        y = top + i * row_h
        bw = width * value / vmax
        color = t["s1"] if highlight is None or i == highlight else t["s1soft"]
        out.append(f'<text x="{x0 - 12}" y="{y + row_h / 2 + 4}" font-size="13" text-anchor="end" '
                   f'fill="{t["text"]}">{label}</text>')
        out.append(f'<path d="M{x0},{y + 6} h{bw - 4:.1f} a4,4 0 0 1 4,4 v{row_h - 20} a4,4 0 0 1 -4,4 '
                   f'h{-(bw - 4):.1f} z" fill="{color}"/>')
        weight = "600" if highlight is None or i == highlight else "400"
        out.append(f'<text x="{x0 + bw + 8:.1f}" y="{y + row_h / 2 + 4}" font-size="13" font-weight="{weight}" '
                   f'fill="{t["text"]}">{fmt(value)}</text>')
        if extra:
            out.append(f'<text x="{x0 + bw + 52:.1f}" y="{y + row_h / 2 + 4}" font-size="12" '
                       f'fill="{t["muted"]}">{extra(row)}</text>')
    out.append(f'<line x1="{x0}" y1="{top - 8}" x2="{x0}" y2="{top + row_h * len(rows)}" stroke="{t["axis"]}"/>')
    return "".join(out)


def steps_chart(t):
    w, h, x0, top, rh = 820, 428, 330, 96, 38
    body = header(t, "NemoChonk decode, one request, step by step",
                  "tok/s on one DGX Spark; each step checked on GSM8K and logprob drift")
    body += hbars(t, STEPS, x0, top, 400, 80, rh, lambda v: f"{v:.1f}", highlight=len(STEPS) - 1)
    body += (f'<text x="{x0 + 200}" y="{top + rh * len(STEPS) + 42}" font-size="12" text-anchor="middle" '
             f'fill="{t["muted"]}">tokens per second</text>')
    return svg(w, h, t, body, "NemoChonk single-request decode speed by optimization step")


def prompts_chart(t):
    w, h, x0, top, rh = 820, 450, 130, 96, 36
    body = header(t, "NemoChonk decode by prompt type",
                  "tok/s for one request, average 65.8; grey: tokens accepted per verify step (2-token MTP)")
    body += hbars(t, PROMPTS, x0, top, 520, 100, rh, lambda v: f"{v:.1f}",
                  extra=lambda r: f"{r[2]:.2f}/step")
    body += (f'<text x="{x0 + 260}" y="{top + rh * len(PROMPTS) + 42}" font-size="12" text-anchor="middle" '
             f'fill="{t["muted"]}">tokens per second</text>')
    return svg(w, h, t, body, "NemoChonk decode speed by prompt type")


def throughput_chart(t):
    w, h = 820, 400
    x0, x1, y0, y1, vmax = 80, 640, 330, 100, 600
    X = lambda r: x0 + (x1 - x0) * r / 16
    Y = lambda v: y0 - (y0 - y1) * v / vmax
    body = header(t, "Total throughput with concurrent requests",
                  "tok/s summed over all requests, all decoding; one DGX Spark, 1M context recipes")
    for v in range(0, vmax + 1, 100):
        body += (f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{t["grid"]}"/>'
                 f'<text x="{x0 - 10}" y="{Y(v) + 4:.1f}" font-size="11" text-anchor="end" '
                 f'fill="{t["muted"]}">{v}</text>')
    for r in REQUESTS:
        body += (f'<text x="{X(r):.1f}" y="{y0 + 20}" font-size="11" text-anchor="middle" '
                 f'fill="{t["muted"]}">{r}</text>')
    body += (f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{t["axis"]}"/>'
             f'<text x="{(x0 + x1) / 2}" y="{y0 + 44}" font-size="12" text-anchor="middle" '
             f'fill="{t["muted"]}">concurrent requests</text>')
    for (name, vals), color in zip(THROUGHPUT.items(), (t["s1"], t["s2"])):
        pts = " ".join(f"{X(r):.1f},{Y(v):.1f}" for r, v in zip(REQUESTS, vals))
        body += f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>'
        for r, v in zip(REQUESTS, vals):
            body += (f'<circle cx="{X(r):.1f}" cy="{Y(v):.1f}" r="5" fill="{color}" stroke="{t["bg"]}" '
                     f'stroke-width="2"/>')
            ly = Y(v) + 22 if color == t["s1"] else Y(v) - 12
            body += (f'<text x="{X(r):.1f}" y="{ly:.1f}" font-size="12" text-anchor="middle" '
                     f'fill="{t["text"]}">{v:.0f}</text>')
        body += (f'<text x="{X(REQUESTS[len(vals) - 1]) + 14:.1f}" y="{Y(vals[-1]) + 4:.1f}" font-size="13" font-weight="600" '
                 f'fill="{t["text"]}">{name.split("-")[0]}</text>'
                 f'<text x="{X(REQUESTS[len(vals) - 1]) + 14:.1f}" y="{Y(vals[-1]) + 20:.1f}" font-size="11" '
                 f'fill="{t["muted"]}">{name.split("-", 1)[1]}</text>')
        body += (f'<rect x="{X(REQUESTS[len(vals) - 1]) + 4:.1f}" y="{Y(vals[-1]) - 6:.1f}" width="4" height="14" rx="2" '
                 f'fill="{color}"/>')
    return svg(w, h, t, body, "Total throughput versus concurrent requests for NemoChonk and Qwen4")


def banner():
    w, h = 1200, 300
    dots = "".join(
        f'<circle cx="{760 + c * 26}" cy="{40 + r * 26}" r="{1.6 + ((r * 7 + c * 3) % 5) * 0.45:.2f}" '
        f'fill="#76b900" opacity="{0.12 + ((r * 5 + c * 11) % 9) * 0.07:.2f}"/>'
        for r in range(9) for c in range(16))
    bars = "".join(
        f'<rect x="{800 + i * 44}" y="{250 - v}" width="28" height="{v}" rx="4" fill="url(#bar)" opacity="0.9"/>'
        for i, v in enumerate((38, 64, 70, 96, 128, 150, 158, 190)))
    pill = lambda x, top, sub: (
        f'<rect x="{x}" y="196" width="232" height="64" rx="14" fill="#ffffff" fill-opacity="0.06" '
        f'stroke="#ffffff" stroke-opacity="0.14"/>'
        f'<text x="{x + 18}" y="223" font-size="19" font-weight="700" fill="#ffffff">{top}</text>'
        f'<text x="{x + 18}" y="246" font-size="13" fill="#b8c2cc">{sub}</text>')
    body = (
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#0b1220"/><stop offset="1" stop-color="#132a13"/></linearGradient>'
        '<linearGradient id="bar" x1="0" y1="1" x2="0" y2="0">'
        '<stop offset="0" stop-color="#76b900" stop-opacity="0.25"/><stop offset="1" stop-color="#9be22d"/>'
        '</linearGradient></defs>'
        f'<rect width="{w}" height="{h}" rx="16" fill="url(#bg)"/>{dots}{bars}'
        '<text x="48" y="92" font-size="44" font-weight="800" fill="#ffffff">Fast models on one DGX Spark</text>'
        '<text x="48" y="130" font-size="19" fill="#b8c2cc">vLLM recipes and mods for eugr\'s '
        'community spark-vllm-docker</text>'
        + pill(48, "NemoChonk 95B", "~66 tok/s · 1M context") + pill(296, "Qwen4 35B", "~130 tok/s · 1M context")
        + pill(544, "Reproducible", "pinned images, one command"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img" aria-label="Fast models on one DGX Spark">'
            f'<title>Fast models on one DGX Spark</title>{body}</svg>\n')


if __name__ == "__main__":
    (OUT / "banner.svg").write_text(banner())
    for mode, t in THEMES.items():
        (OUT / f"nemochonk-steps-{mode}.svg").write_text(steps_chart(t))
        (OUT / f"nemochonk-prompts-{mode}.svg").write_text(prompts_chart(t))
        (OUT / f"throughput-{mode}.svg").write_text(throughput_chart(t))
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
