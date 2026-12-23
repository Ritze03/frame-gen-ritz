#!/usr/bin/env python3
"""Writes docs/cost-multiplier.svg and docs/cost-resolution.svg and prints the README's tables.
Standard library only; the data is in this file. Run: python3 docs/charts.py"""
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path

# GPU ms per real frame pair. Library 45d672f, RX 7900 XTX (RADV), 8-bit, default settings, fgtest --bench 60.
# Columns: 1280x960 2x, 1080p 2x, 1440p 2x, 1080p 4x, 1080p 2x Perf (flowScale 4).
COLUMNS = ["1280x960 2x", "1080p 2x", "1440p 2x", "1080p 4x", "1080p 2x Perf"]
DATA = [
    ("V1",          "0.26", "0.36", "0.52", "0.52", None),
    ("V2 (Quality)", "0.23", "0.34", "0.53", "0.59", None),
    ("V3",          "0.75", "1.13", "1.90", "1.66", "0.60"),
    ("V3 Hybrid",   "0.80", "1.20", "2.04", "1.88", "0.67"),
    ("V3.5",        "0.97", "1.48", "2.32", "2.02", "0.82"),
    ("V3.5 Hybrid", "1.02", "1.56", "2.44", "2.24", "0.89"),
    ("V4.0",        "0.65", "1.00", "1.58", "1.61", "0.64"),
    ("V4.0 Hybrid", "0.70", "1.08", "1.69", "1.82", "0.73"),
]
MULTS = range(2, 9)
MEASURED = (2, 4)


def cost(row, n):
    """1080p cost at Nx: one estimate + (N-1) syntheses, a straight line through the measured 2x and 4x."""
    c2, c4 = D(row[2]), D(row[4])
    return c2 + (n - 2) * (c4 - c2) / 2


def fmt(x):
    return str(x.quantize(D("0.01"), ROUND_HALF_UP))


# Colours: the validated default categorical slots 1-5 (light / dark); Hybrids are the base colour, faded.
SERIES = {"V1": 1, "V2": 2, "V3": 3, "V3.5": 4, "V4.0": 5}
STYLE = """
svg{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-size:13px}
.bg{fill:#ffffff}.t{fill:#191919}.m{fill:#666666}.grid{stroke:#e6e6e6;stroke-width:1}
.axis{stroke:#999999;stroke-width:1}.lead{stroke:#999999;stroke-width:1;fill:none}
.s1{--c:#257de0}.s2{--c:#f47230}.s3{--c:#00b894}.s4{--c:#f2a600}.s5{--c:#ee7fac}
.r0{fill:#84b9f3}.r1{fill:#257de0}.r2{fill:#0f4a96}
@media (prefers-color-scheme: dark){
.bg{fill:#191919}.t{fill:#efefef}.m{fill:#9c9c9c}.grid{stroke:#333333}.axis{stroke:#777777}.lead{stroke:#777777}
.s1{--c:#338ced}.s2{--c:#e76624}.s3{--c:#00a888}.s4{--c:#d28e05}.s5{--c:#e24d8b}
.r0{fill:#1b64be}.r1{fill:#519ced}.r2{fill:#b6d5f8}
}
.line{stroke:var(--c);stroke-width:2;fill:none}.dot{fill:var(--c);stroke:var(--c);stroke-width:2}
.hollow{stroke:var(--c);stroke-width:2}.hyb{opacity:.55}.dash{stroke-dasharray:5 4}
"""
# .hollow takes the surface colour as its fill
STYLE += ".hollow{fill:#ffffff}@media (prefers-color-scheme: dark){.hollow{fill:#191919}}\n"


def svg(w, h, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">\n'
            f'<title>{title}</title>\n<desc>{desc}</desc>\n<style>{STYLE}</style>\n'
            f'<rect class="bg" width="{w}" height="{h}" rx="6"/>\n' + "\n".join(body) + "\n</svg>\n")


def text(x, y, s, cls="t", anchor="start", extra=""):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" {extra}>{s}</text>'


def line_chart():
    W, H, left, right, top, bottom, ymax = 760, 520, 46, 600, 96, 470, 4.0

    def px(n):
        return left + 12 + (n - 2) * (right - left - 12) / 6

    def py(v):
        return bottom - float(v) / ymax * (bottom - top)

    b = [text(16, 26, "GPU time per real frame pair at 1080p, by multiplier", "t", extra='font-size="16" font-weight="600"'),
         text(16, 46, "milliseconds; RX 7900 XTX, library 45d672f, default settings; lower is cheaper", "m"),
         # marker key
         f'<circle cx="22" cy="63" r="4" fill="#888888"/>', text(32, 67, "measured (2x, 4x)", "m"),
         f'<circle class="m" cx="164" cy="63" r="3.5" style="fill:none;stroke:#888888;stroke-width:2"/>',
         text(174, 67, "calculated (3x, 5x to 8x)", "m"),
         '<path d="M352 63h30" style="stroke:#888888;stroke-width:2;stroke-dasharray:5 4"/>', text(390, 67, "extrapolated", "m"),
         '<path d="M490 63h30" style="stroke:#888888;stroke-width:2;opacity:.45"/>', text(528, 67, "faded: Hybrid", "m")]
    for v in range(0, 5):
        b.append(f'<path class="{"axis" if v == 0 else "grid"}" d="M{left} {py(v):.1f}H{right}"/>')
        b.append(text(left - 8, py(v) + 4, f"{v}", "m", "end"))
    b.append(text(left - 8, top - 8, "ms", "m", "end"))
    for n in MULTS:
        b.append(text(px(n), bottom + 20, f"{n}x", "m", "middle"))
    ends = []
    for row in DATA:
        name = row[0]
        base = name.split()[0]
        cls = f"s{SERIES[base]}" + (" hyb" if "Hybrid" in name else "")
        pts = {n: (px(n), py(cost(row, n))) for n in MULTS}

        def path(ns):
            return "M" + "L".join(f"{pts[n][0]:.1f} {pts[n][1]:.1f}" for n in ns)

        b.append(f'<g class="{cls}"><path class="line" d="{path(range(2, 5))}"/><path class="line dash" d="{path(range(4, 9))}"/>')
        for n in MULTS:
            x, y = pts[n]
            b.append(f'<circle class="{"dot" if n in MEASURED else "hollow"}" cx="{x:.1f}" cy="{y:.1f}" r="{4 if n in MEASURED else 3.5}"/>')
        b.append("</g>")
        ends.append([pts[8][1], pts[8][1], name, cls, cost(row, 8)])
    # direct labels at the line ends, pushed apart to at least 17 px
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 17)
    for y, ly, name, cls, v in ends:
        b.append(f'<path class="lead" d="M{right + 6} {y:.1f}L{right + 18} {ly:.1f}"/>')
        b.append(f'<g class="{cls}"><path class="line" d="M{right + 20} {ly:.1f}h12"/></g>')
        b.append(text(right + 37, ly + 4, f"{name.replace(' (Quality)', '')} {fmt(v)}"))
    b.append(text((left + right) / 2, H - 10, "output frame-rate multiplier", "m", "middle"))
    desc = "; ".join(f"{r[0]}: 2x {r[2]} ms, 4x {r[4]} ms, 8x {fmt(cost(r, 8))} ms (calculated)" for r in DATA)
    return svg(W, H, "GPU time per real frame pair at 1080p from 2x to 8x", desc, b)


def bar_chart():
    W, left, right, top, xmax = 760, 112, 710, 84, 2.5
    group, bar = 56, 14
    H = top + group * len(DATA) + 36

    def px(v):
        return left + float(v) / xmax * (right - left)

    b = [text(16, 26, "GPU time per real frame pair at 2x, by resolution", "t", extra='font-size="16" font-weight="600"'),
         text(16, 46, "milliseconds, all measured; RX 7900 XTX, library 45d672f, default settings", "m")]
    for i, label in enumerate(("1280x960", "1080p", "1440p")):
        x = 16 + i * 110
        b += [f'<rect class="r{i}" x="{x}" y="57" width="12" height="12" rx="2"/>', text(x + 18, 68, label, "m")]
    bottom = top + group * len(DATA)
    for v in ("0", "0.5", "1", "1.5", "2", "2.5"):
        b.append(f'<path class="{"axis" if v == "0" else "grid"}" d="M{px(v):.1f} {top - 4}V{bottom}"/>')
        b.append(text(px(v), bottom + 18, v + (" ms" if v == "2.5" else ""), "m", "middle"))
    for k, row in enumerate(DATA):
        y0 = top + k * group
        b.append(text(left - 10, y0 + 1.5 * bar + 8, row[0], "t", "end"))
        for i, v in enumerate(row[1:4]):
            y = y0 + 4 + i * (bar + 2)
            w = px(v) - left
            b.append(f'<path class="r{i}" d="M{left} {y}h{w - 4:.1f}q4 0 4 4v{bar - 8}q0 4 -4 4H{left}z"/>')
            b.append(text(left + w + 6, y + 11, v, "m", extra='font-size="11"'))
    desc = "; ".join(f"{r[0]}: {r[1]} / {r[2]} / {r[3]} ms" for r in DATA)
    return svg(W, H, "GPU time per real frame pair at 2x for 1280x960, 1080p and 1440p", desc, b)


def tables():
    out = ["| Version | " + " | ".join(COLUMNS) + " |", "|---" * 6 + "|"]
    out += [f"| {r[0]} | " + " | ".join(v or "-" for v in r[1:]) + " |" for r in DATA]
    out += ["", "| Version | " + " | ".join(f"{n}x" for n in MULTS) + " |", "|---" * 8 + "|"]
    out += [f"| {r[0]} | " + " | ".join(fmt(cost(r, n)) if n in MEASURED else f"*{fmt(cost(r, n))}*" for n in MULTS) + " |"
            for r in DATA]
    return "\n".join(out)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    (here / "cost-multiplier.svg").write_text(line_chart())
    (here / "cost-resolution.svg").write_text(bar_chart())
    print(tables())
