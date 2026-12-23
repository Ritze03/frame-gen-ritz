#!/usr/bin/env python3
"""Writes docs/cost-multiplier.svg and docs/cost-resolution.svg and prints the README's tables.
Standard library only; the data is in this file. Run: python3 docs/charts.py"""
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path

# GPU ms per real frame pair, median of 3 rounds. Library 4f83fbb, RX 7900 XTX (RADV), 8-bit, default settings,
# fgtest --bench 100 (profiled times). Each row: (name, 2x at 1280x960 / 1080p / 1440p / 1080p Perf (flowScale 4),
# 1080p at 2x..8x). Learned has no Perf mode (it needs flowScale 2).
DATA = [
    ("V1",
     ("0.2478", "0.3471", "0.5048", "0.2050"),
     ("0.3471", "0.4393", "0.5093", "0.6072", "0.6812", "0.7691", "0.8411")),
    ("V2 Performance",
     ("0.1575", "0.2258", "0.3472", "0.1551"),
     ("0.2258", "0.3185", "0.3951", "0.4964", "0.5696", "0.6724", "0.7476")),
    ("V2 Quality",
     ("0.2301", "0.3314", "0.5274", "0.2135"),
     ("0.3314", "0.4787", "0.5844", "0.7340", "0.8442", "0.9910", "1.1130")),
    ("V3",
     ("0.7554", "1.1204", "1.9286", "0.5900"),
     ("1.1204", "1.3838", "1.6637", "1.9391", "2.2060", "2.4737", "2.7510")),
    ("V3 Hybrid",
     ("0.7962", "1.1992", "2.0581", "0.6617"),
     ("1.1992", "1.5515", "1.8937", "2.2470", "2.5772", "2.9223", "3.2604")),
    ("V3.5",
     ("0.9761", "1.4942", "2.3650", "0.8086"),
     ("1.4942", "1.7592", "2.0407", "2.3138", "2.5769", "2.8495", "3.1148")),
    ("V3.5 Hybrid",
     ("1.0260", "1.5672", "2.4817", "0.8782"),
     ("1.5672", "1.9180", "2.2542", "2.5906", "2.9484", "3.2993", "3.6325")),
    ("V4.0",
     ("0.6575", "1.0102", "1.6026", "0.6482"),
     ("1.0102", "1.3316", "1.6367", "1.9645", "2.2700", "2.5865", "2.8983")),
    ("V4.0 Hybrid",
     ("0.6989", "1.0774", "1.7106", "0.7256"),
     ("1.0774", "1.4724", "1.8362", "2.2295", "2.6060", "2.9858", "3.3681")),
    ("Learned",
     ("0.8584", "1.3751", "2.7106", None),
     ("1.3751", "1.4610", "1.5303", "1.6256", "1.7010", "1.7962", "1.8736")),
    ("Learned (`learnedHalf`)",
     ("0.7003", "1.0669", "1.7766", None),
     ("1.0669", "1.1740", "1.2617", "1.3427", "1.4343", "1.5296", "1.6044")),
]
COLUMNS = ["1280x960 2x", "1080p 2x", "1440p 2x", "1080p 2x Perf"]
MULTS = range(2, 9)
MEGAPIXELS = (1280 * 960 / 1e6, 1920 * 1080 / 1e6, 2560 * 1440 / 1e6)
# learnedHalf is in the tables only, to keep the charts readable
CHARTED = [r for r in DATA if "learnedHalf" not in r[0]]
SUBTITLE = "milliseconds, all measured; RX 7900 XTX, default settings; lower is cheaper"


def fmt(x):
    return str(D(x).quantize(D("0.01"), ROUND_HALF_UP))


# Colours: the validated default categorical slots 1-6 (light / dark); Hybrids and V2 Performance are the base colour, faded.
SERIES = {"V1": 1, "V2": 2, "V3": 3, "V3.5": 4, "V4.0": 5, "Learned": 6}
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


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    (here / "cost-multiplier.svg").write_text(multiplier_chart())
    (here / "cost-resolution.svg").write_text(resolution_chart())
    print(tables())
