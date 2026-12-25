"""The ChonkStream architecture diagram of the README, as two hand-placed SVG files (light and dark page).

    python -I make_architecture.py [--figures FILE] [--out DIR]

Writes DIR/architecture-light.svg and DIR/architecture-dark.svg (default DIR: ../docs/img next to this script).
The version, the experts in VRAM and RAM, the misses and the share of the lookups come from FILE (its layout: the top of
plot.py), by default figures.json beside this script, else from the newest version of published.json. Every other figure
comes from README.md ("Architecture") and docs/HOW-IT-WORKS.md; change it here, not in the SVG files. Python standard library only; no font, link or path is embedded.
"""
import argparse
import json
import os
import sys

W, H = 1200, 944
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

THEMES = {
    "light": {
        "bg": "#ffffff", "ink": "#1f2328", "ink2": "#59636e", "line": "#d0d7de", "arrow": "#59636e",
        "vram_f": "#dceafb", "vram_s": "#257de0",
        "ram_f": "#d2f1e9", "ram_s": "#00987a",
        "ssd_f": "#fde3d5", "ssd_s": "#d9622b",
        "dense_f": "#eaeef2", "dense_s": "#8c959f",
        "free_f": "#ffffff",
    },
    "dark": {
        "bg": "#0d1117", "ink": "#e6edf3", "ink2": "#9198a1", "line": "#30363d", "arrow": "#9198a1",
        "vram_f": "#0f2a4d", "vram_s": "#4c97ef",
        "ram_f": "#0b3a31", "ram_s": "#22b393",
        "ssd_f": "#3f2415", "ssd_s": "#ec7d45",
        "dense_f": "#21262d", "dense_s": "#6e7681",
        "free_f": "#0d1117",
    },
}

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERTS = 14336            # routed experts of the model
EXPERT_GB = 3.342e-3       # one full record, 10^9 bytes


def figures(path=None):
    """version, experts in VRAM and RAM, share of the lookups served without a demand read (%), misses per token"""
    own = os.path.join(HERE, "figures.json")
    if path or os.path.exists(own):
        with open(path or own, "r", encoding="utf-8-sig") as fh:
            return json.load(fh)
    with open(os.path.join(HERE, "published.json"), "r", encoding="utf-8") as fh:
        ver, d = next(iter(json.load(fh)["versions"].items()))
    return dict(d, version=ver)


TITLE = "ChonkStream: how a 63 GB model runs in 16 GB of VRAM and 32 GB of RAM"
DESC_TEXT = ("Diagram. Top: where the weights live. The graphics card (16 GB) holds the dense weights (6.1 GB), an expert "
        "slab of %(vram)s experts (%(slab)s GB) evaluated on the GPU, and room for the driver and the desktop, of which at least "
        "0.5 GB stays free; attention caches grow into the slab. The RAM (32 GB) holds a pinned arena of %(ram)s experts at 20 GiB, stored as compact records and evaluated "
        "by an AVX-512 kernel on the processor, and 0.2 GB of the 1.6 GB embedding table. The NVMe SSD holds the two expert files "
        "with every expert: 46.5 GB of compact records and 49.6 GB of full records. "
        "A miss reads one expert of 3.3 MB or less in about 1 ms into a free RAM slot or the slot of the least used RAM expert; between tokens "
        "the hottest RAM experts are promoted to VRAM, 2 per token or 4 when misses are many, and the coldest VRAM "
        "expert is evicted and read back from the SSD into RAM when no step waits for it. Bottom: in each of the 28 mixture-of-experts blocks, the GPU "
        "computes router scores, the processor picks 10 of 512 experts and splits them by tier, VRAM experts run on the "
        "GPU, RAM experts and misses on the processor while the GPU runs the mixer and shared expert, and one kernel "
        "adds the 10 outputs in router order. 280 experts per token, %(misses)s misses on average at a 20 GiB arena with a 256 MB "
        "VRAM reserve (version %(version)s): %(served)s %% of the expert lookups are served without a demand read from the SSD.")


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def texts(fig):
    held = 100.0 * (fig["experts_vram"] + fig["experts_ram"]) / EXPERTS
    return {"version": fig["version"], "vram": "{:,}".format(fig["experts_vram"]), "ram": "{:,}".format(fig["experts_ram"]),
            "slab": "%.1f" % (fig["experts_vram"] * EXPERT_GB), "misses": "%.2f" % fig["misses"], "served": "%.2f" % fig["served"],
            "held": "%.2f" % held}


class D:
    def __init__(self, theme, desc):
        self.c = THEMES[theme]
        self.desc = desc
        self.p = []

    def rect(self, x, y, w, h, fill, stroke=None, r=6, sw=1.5, dash=None):
        self.p.append('<rect x="%g" y="%g" width="%g" height="%g" rx="%g" fill="%s"%s%s/>' % (
            x, y, w, h, r, self.c[fill],
            ' stroke="%s" stroke-width="%g"' % (self.c[stroke], sw) if stroke else "",
            ' stroke-dasharray="%s"' % dash if dash else ""))

    def text(self, x, y, s, size=15, color="ink", anchor="start", bold=False):
        self.p.append('<text x="%g" y="%g" font-size="%g" fill="%s"%s%s>%s</text>' % (
            x, y, size, self.c[color], ' text-anchor="%s"' % anchor if anchor != "start" else "",
            ' font-weight="600"' if bold else "", esc(s)))

    def lines(self, x, y, items, size=15, color="ink", anchor="start", lh=None, bold_first=False):
        lh = lh or size * 1.35
        for i, s in enumerate(items):
            self.text(x, y + i * lh, s, size, color, anchor, bold_first and i == 0)

    def arrow(self, pts, color="arrow", dash=None, sw=2):
        d = "M" + " L".join("%g,%g" % p for p in pts)
        self.p.append('<path d="%s" fill="none" stroke="%s" stroke-width="%g" stroke-linejoin="round"%s marker-end="url(#ah)"/>' % (
            d, self.c[color], sw, ' stroke-dasharray="%s"' % dash if dash else ""))

    def svg(self):
        head = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" '
            'aria-labelledby="title desc" font-family="%s">' % (W, H, W, H, esc(FONT).replace("'", "&apos;")),
            '<title id="title">%s</title>' % esc(TITLE),
            '<desc id="desc">%s</desc>' % esc(self.desc),
            '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="%s"/></marker></defs>' % self.c["arrow"],
            '<rect width="%d" height="%d" fill="%s"/>' % (W, H, self.c["bg"]),
        ]
        return "\n".join(head + self.p + ["</svg>", ""])


def draw(theme, fig):
    v = texts(fig)
    d = D(theme, DESC_TEXT % v)
    d.text(40, 44, TITLE, 24, bold=True)
    d.text(40, 72, "Dense weights stay on the graphics card. The 14,336 routed experts are spread over three tiers, "
                   "by how often they are used.", 16, "ink2")

    BX, BW = 250, 560          # bars
    RX = 852                   # right column: movements between tiers
    N = 16                     # size of the notes
    # ---------------------------------------------------------------- VRAM row
    y = 104
    d.text(40, y + 24, "VRAM", 19, bold=True)
    d.lines(40, y + 48, ["graphics card, 16 GB", "experts run on", "the GPU"], 16, "ink2", lh=21)
    s = BW / 16.6              # GB (10^9 bytes) of the card that nvidia-smi shows as used or free
    x = BX
    d.rect(x, y, 6.1 * s, 48, "dense_f", "dense_s", r=4)
    d.text(x + 10, y + 30, "dense weights 6.1 GB", 16)
    x += 6.1 * s
    slab = float(v["slab"])
    d.rect(x + 2, y, slab * s - 2, 48, "vram_f", "vram_s", r=4)
    d.text(x + 12, y + 30, "expert slab: %s experts" % v["vram"], 16, bold=True)
    x += slab * s
    d.rect(x + 2, y, BX + BW - x - 2, 48, "free_f", "dense_s", r=4, dash="3 3")
    d.lines(BX, y + 74, ["Dense weights: 40 blocks, output head and its 1-bit copy, used",
                         "by every token. Slab: %s GB. Attention caches (FP8) grow into" % v["slab"],
                         "the slab. Dashed: driver and desktop; at least 0.5 GB stays free."], N, "ink2", lh=20)

    # ---------------------------------------------------------------- RAM row
    y = 296
    d.text(40, y + 24, "RAM", 19, bold=True)
    d.lines(40, y + 48, ["32 GB, pinned arena", "experts run on the", "CPU (AVX-512)"], 16, "ink2", lh=21)
    s = BW / 32.0
    x = BX
    arena = 20 * 1.073741824
    d.rect(x, y, arena * s, 48, "ram_f", "ram_s", r=4)
    d.text(x + 10, y + 30, "arena 20 GiB: %s experts" % v["ram"], 16, bold=True)
    x += arena * s
    d.rect(x + 2, y, 0.2 * s, 48, "dense_f", "dense_s", r=4)
    x += 0.2 * s + 2
    d.rect(x + 2, y, BX + BW - x - 2, 48, "free_f", "dense_s", r=4, dash="3 3")
    d.text(x + 14, y + 30, "Windows", 16, "ink2")
    d.lines(BX, y + 74, ["20 GiB: the headline setting; the default is the available",
                         "RAM minus 3 GiB. Grey: 0.2 GB of the embedding table. Compact",
                         "records (all-zero hidden units dropped) fit more experts."], N, "ink2", lh=20)

    # ---------------------------------------------------------------- SSD row
    y = 466
    d.text(40, y + 24, "SSD", 19, bold=True)
    d.lines(40, y + 48, ["NVMe, read on", "a miss"], 16, "ink2", lh=21)
    d.rect(BX, y, BW, 48, "ssd_f", "ssd_s", r=4)
    d.text(BX + 10, y + 30, "experts2.ncx 46.5 GB + experts.ncx 49.6 GB", 16, bold=True)
    d.lines(BX, y + 74, ["Every expert, as compact and as full (3.34 MB) records, built once",
                         "from the 63.3 GB checkpoint; without them, the checkpoint is read."], N, "ink2", lh=20)

    # ---------------------------------------------------------------- movements
    ax = RX
    d.arrow([(ax, 296 - 4), (ax, 104 + 52)], "ram_s", sw=2.5)
    d.lines(ax + 18, 196, ["promote: the hottest RAM", "experts, between tokens,", "2 per token (4 when", "misses are many)"],
            N, "ink", lh=20)
    d.arrow([(ax, 466 - 4), (ax, 296 + 52)], "ssd_s", sw=2.5)
    d.lines(ax + 18, 376, ["miss: one read of up to", "3.3 MB, about 1 ms, into", "a free RAM slot or the",
                           "least used RAM expert's"], N, "ink", lh=20)
    ex = 1160
    d.arrow([(BX + BW + 4, 104 + 24), (ex, 104 + 24), (ex, 466 + 24), (BX + BW + 4, 466 + 24)], "arrow", dash="6 4")
    # both lines of the label above the dashed line, so it does not read as split
    d.text(ex - 12, 104 - 6, "evict: the coldest VRAM expert,", N, "ink", anchor="end")
    d.text(ex - 12, 104 + 15, "read back into RAM when the SSD is idle", N, "ink", anchor="end")

    d.lines(40, 604, ["Bars are to scale within each device; the SSD bar shows the expert files only. At 20 GiB, VRAM and RAM",
                      "hold %(held)s %% of the experts and serve %(served)s %% of the expert lookups without a demand read." % v], N, "ink2", lh=20)
    d.p.append('<line x1="40" y1="642" x2="1160" y2="642" stroke="%s" stroke-width="1"/>' % d.c["line"])

    # ---------------------------------------------------------------- one token
    d.text(40, 682, "One token: in each of the 28 mixture-of-experts blocks", 20, bold=True)
    by = 716
    d.rect(40, by, 180, 112, "dense_f", "dense_s")
    d.lines(54, by + 28, ["GPU", "router scores of", "the 512 experts,", "latent input"], 16, lh=22, bold_first=True)
    d.arrow([(220, by + 56), (246, by + 56)])
    d.rect(250, by, 165, 112, "dense_f", "dense_s")
    d.lines(264, by + 28, ["CPU", "picks 10 of 512,", "splits them", "by tier"], 16, lh=22, bold_first=True)
    px, pw = 470, 322
    rows = [("vram_f", "vram_s", "in VRAM: GPU expert kernel"),
            ("ram_f", "ram_s", "in RAM: AVX-512 kernel, CPU"),
            ("ssd_f", "ssd_s", "miss: SSD read, then CPU")]
    for i, (f, st, label) in enumerate(rows):
        yy = by - 8 + i * 44
        d.rect(px, yy, pw, 36, f, st, r=5)
        d.text(px + 12, yy + 24, label, 16)
        d.arrow([(415, by + 56), (440, by + 56), (440, yy + 18), (px - 4, yy + 18)])
    d.rect(px, by + 128, pw, 36, "dense_f", "dense_s", r=5, dash="5 4")
    d.text(px + 12, by + 152, "meanwhile, GPU: mixer, shared expert", 16)
    mx = px + pw + 22
    for i in range(3):
        yy = by - 8 + i * 44 + 18
        d.p.append('<path d="M%g,%g H%g" fill="none" stroke="%s" stroke-width="2"/>' % (px + pw, yy, mx, d.c["arrow"]))
    d.p.append('<path d="M%g,%g H%g V%g" fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round"/>' % (
        px + pw, by + 146, mx, by + 10, d.c["arrow"]))
    bx4 = mx + 26
    d.arrow([(mx, by + 56), (bx4 - 4, by + 56)])
    d.rect(bx4, by, 180, 112, "dense_f", "dense_s")
    d.lines(bx4 + 14, by + 28, ["GPU", "adds the 10 outputs", "in router order:", "next block"], 16, lh=22, bold_first=True)
    d.arrow([(bx4 + 180, by + 56), (bx4 + 204, by + 56)])
    d.lines(bx4 + 210, by + 28, ["after 28", "blocks: output", "head, sampling"], 16, lh=22)

    d.lines(40, 912, ["Per token: 28 x 10 = 280 experts (0.94 GB). At a 20 GiB arena %s of them are misses on average:" % v["misses"],
                      "%(served)s %% of the lookups need no demand read from the SSD (version %(version)s)." % v], 16, "ink", lh=22)
    return d.svg()


def main():
    ap = argparse.ArgumentParser(description="write architecture-light.svg and architecture-dark.svg")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "img"))
    ap.add_argument("--figures", help="the measured values of a release (default: figures.json beside this script, else published.json)")
    a = ap.parse_args()
    fig = figures(a.figures)
    os.makedirs(a.out, exist_ok=True)
    for theme in ("light", "dark"):
        name = "architecture-%s.svg" % theme
        with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(draw(theme, fig))
        print("wrote %s" % name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
