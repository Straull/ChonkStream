"""Charts of a benchmark summary, as SVG, in a light and a dark variant.

    python -I plot.py SUMMARY_JSON [--out DIR] [--prefix chart-]
    python -I plot.py --figures FIGURES_JSON [--out DIR]          the published charts (below)

SUMMARY_JSON is the summary.json that bench/summarize.py writes into a results folder. The charts go to DIR
(default: the folder of SUMMARY_JSON), two files per chart:

    <prefix>memory-light.svg     <prefix>memory-dark.svg      generation speed against the RAM arena (--ram-gb)
    <prefix>domain-light.svg     <prefix>domain-dark.svg      generation speed by prompt
    <prefix>ingestion-light.svg  <prefix>ingestion-dark.svg   prompt ingestion speed against prompt length

A chart whose scenario is absent from the summary, or has fewer than two measured points, is skipped with a message;
no empty chart is written. The light variants are drawn for a white page, the dark ones for GitHub's dark page
(#0d1117). Python standard library only; the SVG files hold no font, no link and no path of this machine.

Optional keys of the summary, used by hand-made or extended inputs (for example a summary whose "context" list was
extended with longer prompts measured outside the suite's profile):
    "plot": {"captions": {"memory": "...", "domain": "...", "ingestion": "..."},   replaces the generated caption
             "label_ranges": true,                                                  labels a point that has a
                                                                                    min-max range with the range
             "series_labels": {"<series>": "legend text", ...},                     legend of a series (below)
             "decimals": 2,                                                         decimals of values under 100
             "decimals_100": 2,                                                     decimals of values from 100 on
                                                                                    (default 0)
             "value_suffix": "",                                                    text after a memory value
             "y_min": 30}                                                           memory chart: axis start
Optional keys of an entry of "memory": "series" (points with the same value form one line, with its own colour and
marker; a legend is drawn when there are two or more series), "label" (the text after the value, instead of
"default"; empty for none) and "label_at" ([dx, dy, "start"|"middle"|"end"]: the value label placed by hand,
relative to the marker, instead of the automatic placement). Optional keys of an entry of "context": "label" (true or false: draw the value above that point or not)
and "label_pos" ("below": under the point; "right": to its right).
The series of "context" are its "option" values.

With --figures the "domain" and "ingestion" charts of the short prompts are drawn from a small file of its measured values:
    {"version": "1.4.0",
     "by_prompt": {"code": X, "fr": X, "story": X, "math": X}, "all_prompts": X, "runs_per_prompt": 3,   tokens/s
     "ingestion": [[prompt tokens, tokens/s], ...], "ingestion_runs": "median of 2 runs, ...",
     "ingestion_version": "1.4.0",              optional: the version of these points, when it is not that of the release
     "experts_vram": N, "experts_ram": N, "served": percent, "misses": per token}     for make_architecture.py
The lines of the two versions before come from published.json beside this script. The memory chart is not drawn that way.
An optional key "real_use" of the same file holds the charts of the series of real use (bench/real), one entry per chart:
    {"depth": {"title": "...", "x": "tokens" or the names of the columns, "x_label": "...", "y_label": "...", "caption": "...",
               "series": [{"name": "...", "points": [[x, y, lowest, highest, note], ...]}, ...]}}
x is a number of tokens (logarithmic axis) or the number of the column, from 0; lowest, highest and note may be left out. A note
("one run") makes the line that leads to the point dashed. The files are <prefix>depth-, first-token- and answer-*.svg.
"""
import argparse
import json
import math
import os
import re
import sys

# ------------------------------------------------------------------ style
THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#1f2328", "ink2": "#59636e", "grid": "#e8e8e8", "axis": "#bdbdbd",
        "series": ["#257de0", "#f47230", "#00b894"],
    },
    "dark": {
        "surface": "#0d1117", "ink": "#e6edf3", "ink2": "#9198a1", "grid": "#262c35", "axis": "#4a525c",
        "series": ["#338ced", "#e76624", "#00a888"],
    },
}
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
W, H = 800, 420
PROMPT_NAMES = {"code": "code", "fr": "French", "story": "story", "math": "mathematics"}
PROMPT_ORDER = ["code", "fr", "story", "math"]


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def text_w(s, size):
    """rough width of a string in the sans-serif fonts above (no font metrics in the standard library)"""
    w = 0.0
    for ch in str(s):
        if ch in "il.,:;'|!() ":
            w += 0.30
        elif ch in "mwMW":
            w += 0.85
        elif ch.isupper() or ch.isdigit():
            w += 0.62
        else:
            w += 0.53
    return w * size


DECIMALS = 1        # decimals of values under 100 in labels; the summary's optional "plot": {"decimals": N} changes it
DECIMALS_100 = 0    # the same from 100 on: "decimals_100"


def num(v):
    if v is None:
        return "-"
    if abs(v) >= 100:
        return "{:,.{}f}".format(v, DECIMALS_100)
    return "{:.{}f}".format(v, DECIMALS)


def nice_ticks(vmax, n=5):
    if vmax <= 0:
        return [0, 1]
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    top = math.ceil(vmax / step) * step
    k = int(round(top / step))
    return [i * step for i in range(k + 1)]


def tick_label(v):
    if v >= 10000:
        return "{:g}K".format(v / 1000)
    if v == int(v):
        return "{:,.0f}".format(v)
    return "{:g}".format(v)


class Svg:
    def __init__(self, theme, title, desc):
        self.t = THEMES[theme]
        self.parts = []
        self.title, self.desc = title, desc

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=13, color="ink", anchor="start", weight="normal", extra="", halo=False):
        if halo:  # a ring of the surface colour keeps a label readable where it crosses a line
            extra += ' stroke="%s" stroke-width="4" stroke-linejoin="round" paint-order="stroke"' % self.t["surface"]
        self.add('<text x="%.1f" y="%.1f" font-size="%g" fill="%s" text-anchor="%s"%s%s>%s</text>' % (
            x, y, size, self.t[color], anchor, ' font-weight="600"' if weight == "bold" else "", extra, esc(s)))

    def line(self, x1, y1, x2, y2, color, width=1.0, dash=None, cap="butt"):
        self.add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%g"%s stroke-linecap="%s"/>' % (
            x1, y1, x2, y2, color, width, ' stroke-dasharray="%s"' % dash if dash else "", cap))

    def render(self):
        head = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" '
                'aria-labelledby="t d" font-family="%s">' % (W, H, W, H, esc(FONT)))
        return "\n".join([head, '<title id="t">%s</title>' % esc(self.title), '<desc id="d">%s</desc>' % esc(self.desc),
                          '<rect width="%d" height="%d" fill="%s"/>' % (W, H, self.t["surface"])] + self.parts + ["</svg>", ""])


def caption_lines(s, size, maxw):
    if text_w(s, size) <= maxw:
        return [s]
    words, lines, cur = s.split(" "), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if text_w(t, size) > maxw and cur:
            lines.append(cur)
            cur = w_
        else:
            cur = t
    lines.append(cur)
    return lines


def frame(svg, title, caption):
    """title at the top, caption at the bottom; returns the bottom y available to the plot"""
    svg.text(24, 34, title, size=17, weight="bold")
    lines = caption_lines(caption, 12.5, W - 48)
    y = H - 14 - 17 * (len(lines) - 1)
    top = y - 14
    for ln in lines:
        svg.text(24, y, ln, size=12.5, color="ink2")
        y += 17
    return top


# ------------------------------------------------------------------ data helpers
def med(s):
    return s.get("median") if isinstance(s, dict) else None


def rng(s):
    if not isinstance(s, dict) or s.get("min") is None or s.get("max") is None:
        return None
    if s["min"] == s["max"]:
        return None
    return s["min"], s["max"]


def short_hw(env):
    g, c, r = env.get("gpu") or {}, env.get("cpu") or {}, env.get("ram") or {}
    gpu = re.sub(r"\b(NVIDIA|GeForce)\s+", "", g.get("name") or "GPU")
    cpu = re.sub(r"\b(AMD|Intel\(R\)|Core\(TM\))\s+|\s+\d+-Core Processor|\s+Processor", "", c.get("model") or "CPU")
    # run_bench.ps1 records the card's memory as vram_total_gib and the RAM Windows sees (TotalPhysicalMemory) in GiB
    # under total_gb: both are binary units, so they are labelled GiB (older summaries had vram_total_gb)
    vram = g.get("vram_total_gib") or g.get("vram_total_gb")
    parts = ["%s %s GiB" % (gpu, round(vram)) if vram else gpu, cpu]
    if r.get("total_gb"):
        parts.append("%s GiB RAM" % round(r["total_gb"]))
    return ", ".join(parts)


def runs_word(env):
    n = env.get("repeats")
    return "median of %s repeats" % n if n and n != 1 else "1 run each"


def caption_for(summary, key, default):
    c = ((summary.get("plot") or {}).get("captions") or {}).get(key)
    return c if c else default


def value_label(stat, summary):
    r = rng(stat)
    if r and (summary.get("plot") or {}).get("label_ranges"):
        return "%s\u2013%s" % (num(r[0]), num(r[1]))
    return num(med(stat))


# ------------------------------------------------------------------ chart (a): generation speed vs RAM arena
def chart_memory(summary, theme):
    env = summary.get("env") or {}
    pts = []
    for e in summary.get("memory") or []:
        y = med(e.get("gen_tps"))
        if y is None:
            continue
        ram = str(e.get("ram"))
        try:
            x, lab = float(ram), None
        except ValueError:
            x = med(e.get("arena_gb"))
            lab = "default"
            if x is None:
                print("plot: memory sweep: the 'default' arena has no measured size; point left out")
                continue
            # the x axis is --ram-gb, in GiB; the measured arena of the summary is in GB (10^9 bytes)
            x = x * 1e9 / 2 ** 30
        if "label" in e:
            lab = e["label"] or None
        pts.append((x, y, e.get("gen_tps"), lab, str(e.get("series") or ""), e.get("label_at")))
    if len(pts) < 2:
        return None, "memory sweep: fewer than two arena sizes measured"
    pts.sort()
    sers = []
    for p in pts:
        if p[4] not in sers:
            sers.append(p[4])
    sers = sers[:3]
    pts = [p for p in pts if p[4] in sers]
    slabels = (summary.get("plot") or {}).get("series_labels") or {}
    svg = Svg(theme, "Generation speed against the RAM given to the experts",
              "Generation speed in tokens per second for each RAM arena size: " +
              "; ".join("%s GiB%s: %s tokens/s%s" % (num(p[0]), " (%s)" % p[3] if p[3] else "", num(p[1]),
                                                    " (%s)" % slabels.get(p[4], p[4]) if len(sers) > 1 else "") for p in pts) + ".")
    cap = caption_for(summary, "memory", "%s; prompt %s, %s generated tokens, %s. Higher is better." % (
        short_hw(env), env.get("sweep_prompt", "?"), env.get("tokens", "?"), runs_word(env)))
    bottom = frame(svg, "Generation speed against the RAM given to the experts", cap)
    L, R, T, B = 78, W - 40, 76, bottom - 46
    t = svg.t
    xmax = max(p[0] for p in pts)
    xt = nice_ticks(xmax * 1.08, 6)
    # optional "plot": {"y_min": V}: the axis starts at V instead of 0 (its first tick then says so)
    ymin = float((summary.get("plot") or {}).get("y_min") or 0)
    yt = nice_ticks(max((rng(p[2]) or (0, p[1]))[1] for p in pts) * 1.12 - ymin, 5)
    yt = [v + ymin for v in yt]
    X = lambda v: L + (R - L) * v / xt[-1]
    Y = lambda v: B - (B - T) * (v - ymin) / (yt[-1] - ymin)
    for v in yt:
        svg.line(L, Y(v), R, Y(v), t["grid"] if v != yt[0] else t["axis"], 1)
        svg.text(L - 8, Y(v) + 4.5, tick_label(v), size=12.5, color="ink2", anchor="end", extra=' font-variant-numeric="tabular-nums"')
    for v in xt:
        svg.line(X(v), B, X(v), B + 5, t["axis"], 1)
        svg.text(X(v), B + 20, tick_label(v), size=12.5, color="ink2", anchor="middle")
    svg.text(L, T - 12, "tokens per second", size=12.5, color="ink2")
    svg.text((L + R) / 2, B + 40, "RAM arena given to the experts (--ram-gb, GiB)", size=12.5, color="ink2", anchor="middle")
    colour = {s: t["series"][i] for i, s in enumerate(sers)}

    def marker(cx, cy, s, size=5.5):
        # one marker shape per series, so that the series differ without colour too: circle, square, diamond
        i = sers.index(s)
        if i == 0:
            return '<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" stroke="%s" stroke-width="2"/>' % (cx, cy, size, colour[s], t["surface"])
        if i == 1:
            a = size * 0.95
            return '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" stroke="%s" stroke-width="2"/>' % (
                cx - a, cy - a, 2 * a, 2 * a, colour[s], t["surface"])
        a = size * 1.3
        return '<path d="M%.1f,%.1f L%.1f,%.1f L%.1f,%.1f L%.1f,%.1f Z" fill="%s" stroke="%s" stroke-width="2"/>' % (
            cx, cy - a, cx + a, cy, cx, cy + a, cx - a, cy, colour[s], t["surface"])

    if len(sers) > 1:          # legend, top right
        lx = R
        for s in reversed(sers):
            txt = slabels.get(s, s or "measured")
            lx -= text_w(txt, 12.5)
            svg.text(lx, T - 11.5, txt, size=12.5)
            svg.add(marker(lx - 12, T - 16, s, 4.5))
            lx -= 34
    for s in sers:
        sp = [p for p in pts if p[4] == s]
        if len(sp) >= 3 or (len(sers) > 1 and len(sp) >= 2):
            svg.add('<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % (
                colour[s], " ".join("%.1f,%.1f" % (X(p[0]), Y(p[1])) for p in sp)))
    # labels: two close points (e.g. 17 GiB and the engine's default arena) must not put their labels on top of each
    # other or on a marker. Each label takes the first free spot among: above right, below right, above left, below left.
    boxes = [(X(p[0]) - 7, Y(p[1]) - 7, X(p[0]) + 7, Y(p[1]) + 7) for p in pts]      # the markers
    if len(sers) > 1:          # the legend
        boxes.append((L + (R - L) * 0.35, T - 30, R, T - 4))
    for x, y, st, lab, s, _at in pts:
        r = rng(st)
        if r:
            svg.line(X(x), Y(max(r[0], ymin)), X(x), Y(r[1]), colour[s], 1.5)
        svg.add(marker(X(x), Y(y), s))
    suffix = (summary.get("plot") or {}).get("value_suffix", " tokens/s")
    for x, y, st, lab, s, at in reversed(pts):  # right to left: the rightmost point has the fewest free spots
        txt = value_label(st, summary) + suffix
        if lab:
            txt += " (%s)" % lab
        if at:                 # placed by hand: [dx, dy, anchor] from the marker
            svg.text(X(x) + at[0], Y(y) + at[1], txt, size=13.5, weight="bold", anchor=at[2] if len(at) > 2 else "start", halo=True)
            continue
        tw = text_w(txt, 13.5)
        cands = []
        for dy in (-10, 24, -30, 44):
            for side in (1, -1):
                lx = X(x) + 12 * side
                x0, x1 = (lx, lx + tw) if side > 0 else (lx - tw, lx)
                if x0 < L or x1 > R + 30:
                    continue
                cands.append((lx, Y(y) + dy, "start" if side > 0 else "end", (x0, Y(y) + dy - 13, x1, Y(y) + dy + 3)))
        best = cands[0] if cands else (X(x) - 12, Y(y) - 10, "end", None)
        for c in cands:
            bx = c[3]
            if all(bx[2] < b[0] or bx[0] > b[2] or bx[3] < b[1] or bx[1] > b[3] for b in boxes):
                best = c
                break
        if best[3]:
            boxes.append(best[3])
        svg.text(best[0], best[1], txt, size=13.5, weight="bold", anchor=best[2], halo=True)
    return svg.render(), None


# ------------------------------------------------------------------ chart (b): generation speed by prompt
def chart_domain(summary, theme):
    env = summary.get("env") or {}
    rows, overall = [], None
    for e in summary.get("generation") or []:
        if med(e.get("gen_tps")) is None:
            continue
        if e.get("prompt") == "all prompts":
            overall = e
        else:
            rows.append(e)
    if len(rows) < 2:
        return None, "generation by prompt: fewer than two prompts measured"
    rows.sort(key=lambda e: (PROMPT_ORDER.index(e["prompt"]) if e["prompt"] in PROMPT_ORDER else 99, str(e["prompt"])))
    names = [PROMPT_NAMES.get(e["prompt"], str(e["prompt"])) for e in rows]
    title = "Generation speed by kind of prompt"
    svg = Svg(theme, title, "Generation speed in tokens per second for each prompt: " +
              "; ".join("%s: %s" % (n, num(med(e["gen_tps"]))) for n, e in zip(names, rows)) +
              ("; all prompts: %s" % num(med(overall["gen_tps"])) if overall else "") + ".")
    cap = caption_for(summary, "domain", "%s; RAM arena %s GiB, %s generated tokens, fixed seeds, %s. Higher is better." % (
        short_hw(env), env.get("ram_gb", "?"), env.get("tokens", "?"), runs_word(env)))
    bottom = frame(svg, title, cap)
    t = svg.t
    L = 24 + max(text_w(n, 13.5) for n in names) + 16
    R, T, B = W - 110, 74, bottom - 46
    vmax = max(max((rng(e["gen_tps"]) or (0, med(e["gen_tps"])))[1] for e in rows),
               med(overall["gen_tps"]) if overall else 0)
    xt = nice_ticks(vmax * 1.05, 5)
    X = lambda v: L + (R - L) * v / xt[-1]
    band = (B - T) / len(rows)
    bh = min(24.0, band * 0.6)
    for v in xt:
        svg.line(X(v), T - 6, X(v), B, t["grid"] if v else t["axis"], 1)
        svg.text(X(v), B + 20, tick_label(v), size=12.5, color="ink2", anchor="middle")
    svg.text((L + R) / 2, B + 40, "generation speed (tokens per second)", size=12.5, color="ink2", anchor="middle")
    col = t["series"][0]
    for i, (e, n) in enumerate(zip(rows, names)):
        cy = T + band * (i + 0.5)
        v = med(e["gen_tps"])
        x0, x1 = X(0), X(v)
        rr = min(4.0, (x1 - x0) / 2)
        y0 = cy - bh / 2
        svg.add('<path d="M%.1f,%.1f H%.1f a%.1f,%.1f 0 0 1 %.1f,%.1f V%.1f a%.1f,%.1f 0 0 1 %.1f,%.1f H%.1f Z" fill="%s"/>' % (
            x0, y0, x1 - rr, rr, rr, rr, rr, y0 + bh - rr, rr, rr, -rr, rr, x0, col))
        svg.text(L - 12, cy + 4.5, n, size=13.5, anchor="end")
    if overall:  # reference line over the bars, under the value labels
        v = med(overall["gen_tps"])
        svg.line(X(v), T - 14, X(v), B, t["ink2"], 1.5, dash="6 4")
        svg.text(X(v), T - 20, "all prompts: %s" % value_label(overall["gen_tps"], summary), size=12.5, color="ink2", anchor="middle")
    for i, e in enumerate(rows):
        cy = T + band * (i + 0.5)
        lx, txt = X(med(e["gen_tps"])) + 8, value_label(e["gen_tps"], summary)
        if overall:            # a label that the reference line would cross goes to the right of the line
            xo = X(med(overall["gen_tps"]))
            if lx - 4 < xo < lx + text_w(txt, 13.5) + 4:
                lx = xo + 8
        svg.text(lx, cy + 4.5, txt, size=13.5, weight="bold", halo=True)
    return svg.render(), None


# ------------------------------------------------------------------ chart (c): ingestion speed vs prompt length
def chart_ingestion(summary, theme):
    env = summary.get("env") or {}
    series = {}
    for e in summary.get("context") or []:
        y = med(e.get("ingest_tps"))
        if y is None:
            continue
        x = med(e.get("prompt_tokens")) or e.get("target")
        if not x:
            continue
        series.setdefault(e.get("option") or "default", []).append((float(x), y, e.get("ingest_tps"), e))
    opts = list(series)
    if len(opts) > 3:
        print("plot: ingestion: %d --ingest options, only the first three are drawn: %s" % (len(opts), ", ".join(opts[:3])))
        opts = opts[:3]
    if sum(len(series[o]) for o in opts) < 2:
        return None, "long context: fewer than two prompt lengths measured"
    for o in opts:
        series[o].sort()
    allpts = [p for o in opts for p in series[o]]
    title = "Prompt ingestion speed against prompt length"
    slabels = (summary.get("plot") or {}).get("series_labels") or {}
    svg = Svg(theme, title, "Prompt ingestion speed in tokens per second: " +
              "; ".join("%s tokens: %s tokens/s%s" % ("{:,.0f}".format(p[0]), num(p[1]),
                                                      "" if len(opts) == 1 else " (%s)" % slabels.get(o, "--ingest %s" % o))
                        for o in opts for p in series[o]) + ".")
    cap = caption_for(summary, "ingestion", "%s; prompts built from the repository's source files, RAM arena %s GiB, %s. Higher is better." % (
        short_hw(env), env.get("ram_gb", "?"), runs_word(env)))
    bottom = frame(svg, title, cap)
    t = svg.t
    L, R, T, B = 78, W - 40, 76, bottom - 46
    if len(opts) > 1 and not slabels:
        lx = L + 150
        for i, o in enumerate(opts):
            lt = "--ingest %s" % o
            svg.add('<circle cx="%.1f" cy="%.1f" r="5" fill="%s"/>' % (lx, T - 16, t["series"][i]))
            svg.text(lx + 10, T - 11.5, lt, size=12.5)
            lx += 30 + text_w(lt, 12.5)
    lo = 2 ** math.floor(math.log2(min(p[0] for p in allpts)) - 0.3)
    hi = 2 ** math.ceil(math.log2(max(p[0] for p in allpts)) + 0.3)
    k0, k1 = int(round(math.log2(lo))), int(round(math.log2(hi)))
    X = lambda v: L + (R - L) * (math.log2(v) - k0) / (k1 - k0)
    yt = nice_ticks(max((rng(p[2]) or (0, p[1]))[1] for p in allpts) * 1.15, 5)
    Y = lambda v: B - (B - T) * v / yt[-1]
    for v in yt:
        svg.line(L, Y(v), R, Y(v), t["grid"] if v else t["axis"], 1)
        svg.text(L - 8, Y(v) + 4.5, tick_label(v), size=12.5, color="ink2", anchor="end")
    step = 1 if k1 - k0 <= 10 else 2
    for k in range(k0, k1 + 1, step):
        v = 2 ** k
        svg.line(X(v), B, X(v), B + 5, t["axis"], 1)
        lab = "{:,}".format(v) if v < 1024 else "%dK" % (v // 1024)
        svg.text(X(v), B + 20, lab, size=12.5, color="ink2", anchor="middle")
    svg.text(L, T - 12, "tokens per second", size=12.5, color="ink2")
    svg.text((L + R) / 2, B + 40, "prompt length (tokens, logarithmic scale)", size=12.5, color="ink2", anchor="middle")
    if len(opts) > 1 and slabels:   # long legend texts: one per line, in the lower right corner, over the grid lines
        lw = max(text_w(slabels.get(o, o), 12.5) for o in opts)
        for i, o in enumerate(opts):
            ly = B - 18 - 19 * (len(opts) - 1 - i)
            svg.add('<circle cx="%.1f" cy="%.1f" r="5" fill="%s"/>' % (R - lw - 16, ly - 4.5, t["series"][i]))
            svg.text(R - lw - 6, ly, slabels.get(o, o), size=12.5, halo=True)
    for i, o in enumerate(opts):
        col, pts = t["series"][i], series[o]
        # one segment per pair of neighbours; dashed when the two points were measured in different modes
        # (for example fp32 caches, then FP8 caches at the longest prompt)
        for a, b in zip(pts, pts[1:]):
            same = (a[3].get("mode") or "") == (b[3].get("mode") or "")
            svg.line(X(a[0]), Y(a[1]), X(b[0]), Y(b[1]), col, 2, dash=None if same else "5 4", cap="round")
        for x, y, st, e in pts:
            r = rng(st)
            if r and abs(Y(r[0]) - Y(r[1])) > 12:   # a range shorter than the marker would be invisible
                svg.line(X(x), Y(r[0]), X(x), Y(r[1]), col, 1.5)
            svg.add('<circle cx="%.1f" cy="%.1f" r="5.5" fill="%s" stroke="%s" stroke-width="2"/>' % (X(x), Y(y), col, t["surface"]))
            if e.get("label") if "label" in e else (len(opts) == 1 or len(allpts) <= 8):
                txt = value_label(st, summary)
                ty = Y(r[1] if r else y) - 10
                tx, anchor = X(x), "middle"
                if e.get("label_pos") == "below":
                    ty = Y(r[0] if r else y) + 23
                elif e.get("label_pos") == "right":
                    tx, ty, anchor = X(x) + 10, Y(y) + 4.5, "start"
                if anchor == "middle" and X(x) + text_w(txt, 13.5) / 2 > R:
                    anchor = "end"
                svg.text(tx, ty, txt, size=13.5, weight="bold", anchor=anchor, halo=True)
    return svg.render(), None


# ------------------------------------------------------------------ the published charts of a release
PUBLISHED_HW = "RTX 5070 Ti 16 GB, Ryzen 7 9800X3D, 32 GB RAM; "


def published_charts(fig, earlier):
    """[(chart key, its summary)] from the figures of a release and the points of earlier versions"""
    ver = fig["version"]
    same = lambda v: {"median": v, "min": v, "max": v}
    gen = [{"prompt": p, "gen_tps": same(fig["by_prompt"][p])} for p in PROMPT_ORDER]
    gen.append({"prompt": "all prompts", "gen_tps": same(fig["all_prompts"])})
    domain = {"generation": gen, "plot": {"decimals": 2, "decimals_100": 2, "captions": {"domain":
        "Version %s. %s--ram-gb 20 --vram-reserve-mb 256, speculative head off, learnt statistics and the shipped library of "
        "routings, 256 generated tokens, fixed seeds, median of %s runs per prompt. Higher is better." % (
            ver, PUBLISHED_HW, fig["runs_per_prompt"])}}}
    ver = fig.get("ingestion_version", ver)                 # the pass was not measured again with this version
    old = [v for v in earlier if v != ver][:2]
    ctx = []
    for i, v in enumerate(reversed(old)):                   # oldest first: it keeps the first colour
        for p in earlier[v]["ingestion"]:
            ctx.append({"option": v, "target": p[0], "prompt_tokens": same(p[0]), "ingest_tps": same(p[1]),
                        "mode": p[2] if len(p) > 2 else "", "label": i == 0, "label_pos": "below"})
    for p in fig["ingestion"]:
        ctx.append({"option": ver, "target": p[0], "prompt_tokens": same(p[0]), "ingest_tps": same(p[1]),
                    "mode": p[2] if len(p) > 2 else "", "label": True})
    ingestion = {"context": ctx, "plot": {"decimals": 2, "series_labels": {v: v for v in old + [ver]}, "captions": {"ingestion":
        PUBLISHED_HW + "--ram-gb 20 --vram-reserve-mb 256 unless named; prompts built from the repository's source and text "
        "files, learnt statistics. %s: %s. 1.3.0: median of 2 runs, the million tokens one run. 1.2.0: one run per length, the "
        "million tokens in four processes (dashed), its 256K point is the first of them. Higher is better." % (
            ver, fig["ingestion_runs"])}}}
    return [("domain", domain), ("ingestion", ingestion)]


# ------------------------------------------------------------------ the charts of the series of real use
def chart_real(c, theme):
    title, names = c["title"], c["x"] if isinstance(c["x"], list) else None
    sers = c["series"][:3]
    pts = [p for s in sers for p in s["points"]]
    if len(pts) < 2:
        return None, "fewer than two points"
    fmt = lambda v: "{:,.0f}".format(v) if v >= 1000 else "%.1f" % v
    where = lambda x: "tokens %s" % names[x] if names else "%s tokens" % "{:,}".format(x)
    svg = Svg(theme, title, c["y_label"][0].upper() + c["y_label"][1:] + ". " + ". ".join("%s: %s" % (
        s["name"], "; ".join("%s: %s%s" % (where(p[0]), fmt(p[1]), " (%s)" % p[4] if len(p) > 4 else "") for p in s["points"])) for s in sers) + ".")
    bottom = frame(svg, title, c["caption"])
    t = svg.t
    L, R, T, B = 78, W - 40, 76 + (22 if len(sers) > 1 else 0), bottom - 46
    yt = nice_ticks(max(p[3] if len(p) > 3 else p[1] for p in pts) * 1.12, 5)
    Y = lambda v: B - (B - T) * v / yt[-1]
    for v in yt:
        svg.line(L, Y(v), R, Y(v), t["grid"] if v else t["axis"], 1)
        svg.text(L - 8, Y(v) + 4.5, tick_label(v), size=12.5, color="ink2", anchor="end")
    if names:
        band = (R - L) / len(names)
        X = lambda v: L + band * (v + 0.5)
        ticks = list(enumerate(names))
    else:
        k0 = math.floor(math.log2(min(p[0] for p in pts)) + 0.1) - 0.5
        k1 = math.ceil(math.log2(max(p[0] for p in pts)) - 0.1) + 0.5
        X = lambda v: L + (R - L) * (math.log2(v) - k0) / (k1 - k0)
        ticks = [(2 ** k, "%dK" % (2 ** k // 1024)) for k in range(math.ceil(k0), math.floor(k1) + 1)]
    for v, lab in ticks:
        svg.line(X(v), B, X(v), B + 5, t["axis"], 1)
        svg.text(X(v), B + 20, lab, size=12.5, color="ink2", anchor="middle")
    svg.text((L + R) / 2, B + 40, c["x_label"], size=12.5, color="ink2", anchor="middle")
    svg.text(L, T - 12, c["y_label"], size=12.5, color="ink2")

    def marker(cx, cy, i):                                  # circle, square, diamond: the series differ without colour too
        col, a = t["series"][i], (5.5, 5.2, 7.2)[i]
        if i == 0:
            return '<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" stroke="%s" stroke-width="2"/>' % (cx, cy, a, col, t["surface"])
        if i == 1:
            return '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" stroke="%s" stroke-width="2"/>' % (cx - a, cy - a, 2 * a, 2 * a, col, t["surface"])
        return '<path d="M%.1f,%.1f L%.1f,%.1f L%.1f,%.1f L%.1f,%.1f Z" fill="%s" stroke="%s" stroke-width="2"/>' % (cx, cy - a, cx + a, cy, cx, cy + a, cx - a, cy, col, t["surface"])

    if len(sers) > 1:                                       # legend, under the title
        lx = 30
        for i, s in enumerate(sers):
            svg.add(marker(lx, 57, i))
            svg.text(lx + 12, 61.5, s["name"], size=12.5)
            lx += 12 + text_w(s["name"], 12.5) + 26
    # with column names, two series stand a little beside each other, so that their ranges do not cover each other
    off = lambda i: (i - (len(sers) - 1) / 2) * 16 if names else 0
    for i, s in enumerate(sers):
        col = t["series"][i]
        for a, b in zip(s["points"], s["points"][1:]):
            svg.line(X(a[0]) + off(i), Y(a[1]), X(b[0]) + off(i), Y(b[1]), col, 2, dash="5 4" if len(b) > 4 else None, cap="round")
    for i, s in enumerate(sers):
        for p in s["points"]:
            x = X(p[0]) + off(i)
            if len(p) > 3 and abs(Y(p[2]) - Y(p[3])) > 12:   # a range shorter than the marker would be invisible
                svg.line(x, Y(p[2]), x, Y(p[3]), t["series"][i], 1.5)
            svg.add(marker(x, Y(p[1]), i))
    for i, s in enumerate(sers):
        for p in s["points"]:
            x, lo, hi = X(p[0]) + off(i), p[2] if len(p) > 3 else p[1], p[3] if len(p) > 3 else p[1]
            y = Y(hi) - 11 if i == 0 else Y(lo) + 23         # the first series is labelled above, the others below
            svg.text(x, y, fmt(p[1]), size=13.5, weight="bold", anchor="middle", halo=True)
    return svg.render(), None


CHARTS = [("memory", chart_memory), ("domain", chart_domain), ("ingestion", chart_ingestion),
          ("depth", chart_real), ("first-token", chart_real), ("answer", chart_real)]


def main():
    ap = argparse.ArgumentParser(description="SVG charts (light and dark) of a bench/summarize.py summary.json")
    ap.add_argument("summary", nargs="?", help="summary.json written by bench/summarize.py")
    ap.add_argument("--figures", help="instead of a summary: the measured values of a release (see the top of this script)")
    ap.add_argument("--out", help="output folder (default: the folder of the input)")
    ap.add_argument("--prefix", default="chart-", help="file name prefix (default: chart-)")
    a = ap.parse_args()
    if bool(a.summary) == bool(a.figures):
        ap.error("give either a summary.json or --figures FILE")
    src = a.summary or a.figures
    with open(src, "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    if a.figures:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "published.json"), "r", encoding="utf-8") as fh:
            inputs = dict(published_charts(data, json.load(fh)["versions"]))
        inputs.update(data.get("real_use") or {})
    else:
        inputs = {key: data for key, fn in CHARTS if fn is not chart_real}
    global DECIMALS, DECIMALS_100
    out = a.out or os.path.dirname(os.path.abspath(src))
    os.makedirs(out, exist_ok=True)
    written = 0
    for key, fn in CHARTS:
        if key not in inputs:
            continue
        summary = inputs[key]
        DECIMALS = int((summary.get("plot") or {}).get("decimals", 1))
        DECIMALS_100 = int((summary.get("plot") or {}).get("decimals_100", 0))
        for theme in ("light", "dark"):
            svg, why = fn(summary, theme)
            if svg is None:
                if theme == "light":
                    print("plot: skipped %s (%s)" % (key, why))
                continue
            name = "%s%s-%s.svg" % (a.prefix, key, theme)
            with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(svg)
            print("plot: wrote %s" % name)
            written += 1
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
