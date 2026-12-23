#!/usr/bin/env python3
"""Writes docs/cost-multiplier.svg and docs/cost-resolution.svg and prints the README's tables.
Standard library only; the data is read from docs/measurements.csv. Run: python3 docs/charts.py"""
import csv
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path

# docs/measurements.csv: GPU ms per real frame pair, one row per configuration, 3 rounds each. Library 4f83fbb,
# RX 7900 XTX (RADV), 8-bit, default settings, fgtest --bench 100. The README's tables and the charts are medians of
# the profiled times. setting "perf" is flowScale 4; Learned has none (it needs flowScale 2).
with open(Path(__file__).resolve().parent / "measurements.csv", newline="") as f:
    ROWS = list(csv.DictReader(f))


def median(width, mult, setting, version):
    for r in ROWS:
        if (r["width"], r["multiplier"], r["setting"], r["version"]) == (width, str(mult), setting, version):
            return str(sorted((r[f"profiled_{i}"] for i in (1, 2, 3)), key=D)[1])
    return None


def label(version):
    return version.replace("learnedHalf", "`learnedHalf`")


# (name, 2x at 1280x960 / 1080p / 1440p / 1080p Perf, 1080p at 2x..8x)
DATA = [(label(v),
         tuple(median(w, 2, s, v) for w, s in (("1280", "default"), ("1920", "default"), ("2560", "default"),
                                              ("1920", "perf"))),
         tuple(median("1920", m, "default", v) for m in range(2, 9)))
        for v in dict.fromkeys(r["version"] for r in ROWS)]
COLUMNS = ["1280x960 2x", "1080p 2x", "1440p 2x", "1080p 2x Perf"]
MULTS = range(2, 9)
MEGAPIXELS = (1280 * 960 / 1e6, 1920 * 1080 / 1e6, 2560 * 1440 / 1e6)
# learnedHalf is in the tables only, to keep the charts readable
CHARTED = [r for r in DATA if "learnedHalf" not in r[0]]
SUBTITLE = "milliseconds, all measured; RX 7900 XTX, default settings; lower is cheaper"


def fmt(x):
    return str(D(x).quantize(D("0.01"), ROUND_HALF_UP))


# Colours: the validated default categorical slots 1-6 (light / dark); Hybrids and V2 Performance are the base colour, faded.
SERIES = {"V1": 1, "V2": 2, "V3": 3, "V3.5": 4, "V4": 5, "Learned": 6}
STYLE = """
svg{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-size:13px}
.bg{fill:#ffffff}.t{fill:#191919}.m{fill:#666666}.grid{stroke:#e6e6e6;stroke-width:1}
.axis{stroke:#999999;stroke-width:1}.lead{stroke:#999999;stroke-width:1;fill:none}
.s1{--c:#257de0}.s2{--c:#f47230}.s3{--c:#00b894}.s4{--c:#f2a600}.s5{--c:#ee7fac}.s6{--c:#008a17}
@media (prefers-color-scheme: dark){
.bg{fill:#191919}.t{fill:#efefef}.m{fill:#9c9c9c}.grid{stroke:#333333}.axis{stroke:#777777}.lead{stroke:#777777}
.s1{--c:#338ced}.s2{--c:#e76624}.s3{--c:#00a888}.s4{--c:#d28e05}.s5{--c:#e24d8b}.s6{--c:#0aac23}
}
.line{stroke:var(--c);stroke-width:2;fill:none}.dot{fill:var(--c);stroke:var(--c);stroke-width:2}
.hyb{opacity:.55}
"""


def svg(w, h, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">\n'
            f'<title>{title}</title>\n<desc>{desc}</desc>\n<style>{STYLE}</style>\n'
            f'<rect class="bg" width="{w}" height="{h}" rx="6"/>\n' + "\n".join(body) + "\n</svg>\n")


def text(x, y, s, cls="t", anchor="start", extra=""):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" {extra}>{s}</text>'


def line_chart(title, subject, series, xs, xlabels, ymax, xtitle, desc):
    """series: (name, values as strings); xs: x positions from 0 to 1."""
    W, H, left, right, top, bottom = 780, 520, 46, 600, 96, 470

    def px(x):
        return left + 12 + x * (right - left - 12)

    def py(v):
        return bottom - float(v) / ymax * (bottom - top)

    b = [text(16, 26, title, "t", extra='font-size="16" font-weight="600"'),
         text(16, 46, SUBTITLE, "m"),
         '<path d="M16 63h30" style="stroke:#888888;stroke-width:2;opacity:.45"/>',
         text(54, 67, "faded: Hybrid / V2 Performance", "m")]
    for v in range(0, ymax + 1):
        b.append(f'<path class="{"axis" if v == 0 else "grid"}" d="M{left} {py(v):.1f}H{right}"/>')
        b.append(text(left - 8, py(v) + 4, f"{v}", "m", "end"))
    b.append(text(left - 8, top - 8, "ms", "m", "end"))
    for x, label in zip(xs, xlabels):
        b.append(text(px(x), bottom + 20, label, "m", "middle"))
    ends = []
    for name, values in series:
        faded = " hyb" if "Hybrid" in name or "Performance" in name else ""
        cls = f"s{SERIES[name.split()[0]]}{faded}"
        pts = [(px(x), py(v)) for x, v in zip(xs, values)]
        b.append(f'<g class="{cls}"><path class="line" d="M' + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + '"/>')
        b += [f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="4"/>' for x, y in pts]
        b.append("</g>")
        ends.append([pts[-1][1], pts[-1][1], name, cls, fmt(values[-1])])
    # direct labels at the line ends, pushed apart to at least 17 px
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 17)
    for y, ly, name, cls, v in ends:
        b.append(f'<path class="lead" d="M{right + 6} {y:.1f}L{right + 18} {ly:.1f}"/>')
        b.append(f'<g class="{cls}"><path class="line" d="M{right + 20} {ly:.1f}h12"/></g>')
        b.append(text(right + 37, ly + 4, f"{name} {v}"))
    b.append(text((left + right) / 2, H - 10, xtitle, "m", "middle"))
    return svg(W, H, subject, desc, b)


def multiplier_chart():
    series = [(name, mult) for name, _, mult in CHARTED]
    desc = "; ".join(f"{n}: 2x {fmt(v[0])} ms, 4x {fmt(v[2])} ms, 8x {fmt(v[-1])} ms" for n, v in series)
    return line_chart("GPU time per real frame pair at 1080p, by multiplier",
                      "GPU time per real frame pair at 1080p from 2x to 8x", series,
                      [(n - 2) / 6 for n in MULTS], [f"{n}x" for n in MULTS], 4, "output frame-rate multiplier", desc)


def resolution_chart():
    series = [(name, res[:3]) for name, res, _ in CHARTED]
    desc = "; ".join(f"{n}: " + " / ".join(fmt(x) for x in v) + " ms" for n, v in series)
    lo, hi = MEGAPIXELS[0], MEGAPIXELS[-1]
    return line_chart("GPU time per real frame pair at 2x, by resolution",
                      "GPU time per real frame pair at 2x for 1280x960, 1080p and 1440p", series,
                      [(mp - lo) / (hi - lo) for mp in MEGAPIXELS], ["1280x960", "1080p", "1440p"], 3,
                      "resolution, spaced by pixel count", desc)


def tables():
    def table(head, rows):
        out = ["| Version | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
        return out + [f"| {name} | " + " | ".join(fmt(v) if v else "n/a" for v in vals) + " |" for name, vals in rows]

    return "\n".join(table(COLUMNS, [(r[0], r[1]) for r in DATA]) + [""]
                     + table([f"{n}x" for n in MULTS], [(r[0], r[2]) for r in DATA]))


def raw_tables():
    """The README's "All measurements" block: every row and round, one table per resolution and setting."""
    head = ["Multiplier", "Version"] + [f"{n} {i}" for n in ("Profiled", "Back-to-back") for i in (1, 2, 3)]
    keys = [f"{n}_{i}" for n in ("profiled", "back_to_back") for i in (1, 2, 3)]
    out, group = [], None
    for r in ROWS:
        g = (r["width"], r["height"], r["setting"])
        if g != group:
            group = g
            setting = "Perf (`flowScale` 4)" if g[2] == "perf" else "default settings"
            out += ["", f"**{g[0]}x{g[1]}, {setting}**", "", "| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
        out.append(f"| {r['multiplier']}x | {label(r['version'])} | " + " | ".join(r[k] for k in keys) + " |")
    return "\n".join(out[1:])


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    (here / "cost-multiplier.svg").write_text(multiplier_chart())
    (here / "cost-resolution.svg").write_text(resolution_chart())
    print(tables())
    print()
    print(raw_tables())
