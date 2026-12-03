"""Schematics v3: strict grid, ASCII-safe glyphs, no overlapping text."""
import os, sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Circle, Polygon,
                                Rectangle, Wedge, Ellipse)
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG

INK = "#14213D"; TEAL = "#0E7C7B"; CORAL = "#E4572E"; AMBER = "#E9A100"
LILAC = "#7B2CBF"; CREAM = "#FBF7EF"; GRAY = "#5F6673"; GREEN = "#2A9D8F"

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.4, "savefig.dpi": 600,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

def shadow(ax, xy, w, h, r=0.018):
    for i, a in enumerate([.05, .07, .09]):
        ax.add_patch(FancyBboxPatch((xy[0] + .004 * (i + 1), xy[1] - .004 * (i + 1)), w, h,
                                    boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=INK, ec="none", alpha=a, zorder=1))

def card(ax, xy, w, h, fc="white", ec="none", r=0.018, lw=.7, z=2):
    shadow(ax, xy, w, h, r)
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))

def tag(ax, s, x, y):
    ax.add_patch(FancyBboxPatch((x, y), .028, .028, boxstyle="round,pad=0.005,rounding_size=0.007",
                                fc=INK, ec="none", zorder=20))
    ax.text(x + .014, y + .014, s, color="white", fontsize=6.9, fontweight="bold",
            ha="center", va="center", zorder=21)

def sphere(ax, x, y, r, color, z=6):
    for k in range(16, 0, -1):
        ax.add_patch(Circle((x, y), r * k / 16, fc=color, ec="none",
                            alpha=.12 + .88 * (1 - k / 16) ** 2, zorder=z))
    ax.add_patch(Circle((x - r * .28, y + r * .30), r * .24, fc="white", ec="none", alpha=.5, zorder=z + 1))

def icon_db(ax, x, y, s, c):
    ax.add_patch(Rectangle((x - .42 * s, y - .42 * s), .84 * s, .62 * s, fc=c, ec="none", zorder=6))
    ax.add_patch(Ellipse((x, y - .42 * s), .84 * s, .30 * s, fc=c, ec="none", zorder=6))
    ax.add_patch(Ellipse((x, y + .20 * s), .84 * s, .30 * s, fc="white", ec=c, lw=.9, zorder=7))
    ax.add_patch(Ellipse((x, y - .02 * s), .84 * s, .30 * s, fc="none", ec="white", lw=.8, alpha=.6, zorder=7))

def icon_split(ax, x, y, s, c):
    ax.plot([x - .46 * s, x], [y, y], color=c, lw=1.8, solid_capstyle="round", zorder=6)
    ax.plot([x, x + .44 * s], [y, y + .34 * s], color=c, lw=1.8, solid_capstyle="round", zorder=6)
    ax.plot([x, x + .44 * s], [y, y - .34 * s], color=c, lw=1.8, solid_capstyle="round", zorder=6)
    for dx, dy in [(-.46, 0), (.44, .34), (.44, -.34)]:
        ax.add_patch(Circle((x + dx * s, y + dy * s), .085 * s, fc=c, ec="none", zorder=7))

def icon_gauge(ax, x, y, s, c):
    ax.add_patch(Wedge((x, y - .12 * s), .46 * s, 0, 180, width=.14 * s, fc=c, ec="none", zorder=6))
    ax.plot([x, x + .24 * s], [y - .12 * s, y + .18 * s], color=INK, lw=1.5, solid_capstyle="round", zorder=7)
    ax.add_patch(Circle((x, y - .12 * s), .06 * s, fc=INK, ec="none", zorder=8))

def icon_shield(ax, x, y, s, c):
    pts = [(x, y + .46 * s), (x + .38 * s, y + .27 * s), (x + .32 * s, y - .14 * s),
           (x, y - .46 * s), (x - .32 * s, y - .14 * s), (x - .38 * s, y + .27 * s)]
    ax.add_patch(Polygon(pts, closed=True, fc=c, ec="none", zorder=6))
    ax.plot([x - .15 * s, x - .02 * s, x + .18 * s], [y + .02 * s, y - .14 * s, y + .18 * s],
            color="white", lw=1.7, solid_capstyle="round", zorder=7)

def icon_flask(ax, x, y, s, c):
    ax.add_patch(Polygon([(x - .14 * s, y + .46 * s), (x + .14 * s, y + .46 * s),
                          (x + .14 * s, y + .10 * s), (x + .36 * s, y - .44 * s),
                          (x - .36 * s, y - .44 * s), (x - .14 * s, y + .10 * s)],
                         closed=True, fc="none", ec=c, lw=1.4, zorder=6))
    ax.add_patch(Polygon([(x - .25 * s, y - .16 * s), (x + .25 * s, y - .16 * s),
                          (x + .36 * s, y - .44 * s), (x - .36 * s, y - .44 * s)],
                         closed=True, fc=c, ec="none", alpha=.85, zorder=5))

def icon_funnel(ax, x, y, s, c):
    ax.add_patch(Polygon([(x - .40 * s, y + .40 * s), (x + .40 * s, y + .40 * s),
                          (x + .09 * s, y - .02 * s), (x - .09 * s, y - .02 * s)],
                         closed=True, fc=c, ec="none", alpha=.18, zorder=5))
    ax.add_patch(Polygon([(x - .40 * s, y + .40 * s), (x + .40 * s, y + .40 * s),
                          (x + .09 * s, y - .02 * s), (x - .09 * s, y - .02 * s)],
                         closed=True, fc="none", ec=c, lw=1.4, zorder=6))
    for k in range(3):
        ax.add_patch(Circle((x + (k - 1) * .045 * s, y - .18 * s), .026 * s, fc=c, ec="none", zorder=7))

# ---------------------------------------------------------------- Fig 1
def fig1():
    fig = plt.figure(figsize=(7.15, 5.35))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="white", ec="none", zorder=0))
    rng = np.random.RandomState(0)
    ax.scatter(rng.rand(900), rng.rand(900), s=.7, c=INK, alpha=.03, zorder=0)

    ax.text(.032, .960, "Why a random split cannot certify a new chemistry", fontsize=12.2, fontweight="bold", color=INK)
    ax.text(.032, .925, "Interpolation is measured; extrapolation is assumed.", fontsize=7.4, color=GRAY)

    # ---------------- (a) chemical space
    card(ax, (.030, .495), .490, .395)
    tag(ax, "a", .042, .848)
    ax.text(.082, .862, "Chemical space is unevenly sampled", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(.042, .828, "shaded: training density   teal: random-split test   coral: new-element queries",
            fontsize=5.5, color=GRAY)

    ox, oy, W, H, sh = .060, .575, .400, .205, .065
    ax.add_patch(Polygon([(ox, oy), (ox + W, oy), (ox + W - sh, oy + H), (ox - sh, oy + H)],
                         closed=True, fc="#F3EEE3", ec="none", zorder=3))
    for t in np.linspace(0, 1, 6):
        ax.plot([ox + t * W, ox - sh + t * W], [oy, oy + H], color="white", lw=.6, zorder=4)
        ax.plot([ox - sh * t, ox + W - sh * t], [oy + H * t, oy + H * t], color="white", lw=.6, zorder=4)

    n = 250
    gx = rng.beta(2.2, 2.6, n); gy = rng.beta(2.0, 2.8, n)
    dens = np.exp(-((gx - .38) ** 2 / .09 + (gy - .42) ** 2 / .10))
    ax.scatter(ox + gx * W - gy * sh, oy + gy * H, s=3 + 22 * dens, c=INK, alpha=.30, lw=0, zorder=5)

    th = np.linspace(0, 2 * np.pi, 200)
    hx = .40 + .15 * np.cos(th) + .03 * np.cos(3 * th)
    hy = .45 + .19 * np.sin(th) + .02 * np.sin(2 * th)
    ax.plot(ox + hx * W - hy * sh, oy + hy * H, ls=(0, (2.5, 2.5)), lw=1.35, color="#0B6E6E", zorder=6)

    inter = np.c_[.34 + .09 * rng.randn(20), .40 + .09 * rng.randn(20)]
    ax.scatter(ox + inter[:, 0] * W - inter[:, 1] * sh, oy + inter[:, 1] * H, s=8, c=TEAL,
               edgecolor="white", lw=.3, zorder=8)
    ext = np.c_[np.linspace(.88, 1.08, 6), np.linspace(.15, .48, 6)]
    ax.scatter(ox + ext[:, 0] * W - ext[:, 1] * sh, oy + ext[:, 1] * H, s=17, marker="D",
               c=CORAL, edgecolor="white", lw=.4, zorder=9)
    ax.annotate("new element\n(no support)",
                xy=(ox + .99 * W - .30 * sh, oy + .30 * H), xytext=(.428, .690),
                fontsize=5.3, color=CORAL, ha="left", va="center", zorder=10,
                arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=.8,
                                connectionstyle="arc3,rad=-0.25", shrinkB=3))

    # legend inside panel a
    l1, l2 = .552, .516
    ax.scatter([.062], [l1], s=16, c=INK, alpha=.50, lw=0)
    ax.text(.076, l1, "training", fontsize=5.2, color=GRAY, va="center")
    ax.scatter([.160], [l1], s=16, c=TEAL, edgecolor="white", lw=.3)
    ax.text(.174, l1, "random-split test", fontsize=5.2, color=GRAY, va="center")
    ax.scatter([.062], [l2], s=18, c=CORAL, marker="D", edgecolor="white", lw=.3)
    ax.text(.076, l2, "new-element query", fontsize=5.2, color=GRAY, va="center")
    ax.plot([.205, .228], [l2, l2], ls=(0, (2.5, 2.5)), lw=1.2, color="#0B6E6E")
    ax.text(.234, l2, "random-split region", fontsize=5.2, color=GRAY, va="center")

    # ---------------- (b) element cards
    card(ax, (.540, .495), .430, .395)
    tag(ax, "b", .552, .848)
    ax.text(.592, .862, "Abundance is not reliability", fontsize=8.0, fontweight="bold", color=INK)
    els = [("O", "1,090 compounds", .418, CORAL), ("Ga", "371 compounds", .935, TEAL)]
    for i, (sym, cnt, cov, col) in enumerate(els):
        y = .775 - i * .150
        ax.add_patch(Circle((.590, y), .026, fc=col, ec="none", zorder=8))
        ax.text(.590, y, sym, color="white", fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=9)
        ax.text(.632, y + .022, cnt, fontsize=6.6, color=INK, va="center")
        ax.text(.632, y - .010, "nominal 90% interval coverage", fontsize=5.4, color=GRAY, va="center")
        ax.plot([.632, .930], [y - .042, y - .042], lw=5.0, color="#ECE6D9", solid_capstyle="butt", zorder=6)
        ax.plot([.632, .632 + .298 * cov], [y - .042, y - .042], lw=5.0, color=col, solid_capstyle="butt", zorder=7)
        ax.text(.938, y - .042, f"{cov:.0%}", fontsize=6.4, color=col, fontweight="bold", va="center")
    ax.text(.560, .530, "Nearly three times the records, less than half the coverage.",
            fontsize=5.6, color=GRAY, style="italic")

    # ---------------- (c) failure tiles
    card(ax, (.030, .275), .940, .185)
    tag(ax, "c", .042, .425)
    ax.text(.082, .437, "Three consequences at query time", fontsize=8.0, fontweight="bold", color=INK)
    tiles = [("Compression", "wide gaps are pulled\ntoward the training mean", icon_funnel, CORAL),
             ("Coverage gap", "nominal 90% intervals\ncover only 68-80%", icon_shield, LILAC),
             ("No local support", "a new element has no\nneighbours to calibrate on", icon_split, AMBER)]
    for i, (name, desc, icon, col) in enumerate(tiles):
        x = .050 + i * .307
        ax.add_patch(FancyBboxPatch((x, .292), .285, .118, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc=col, ec="none", alpha=.07, zorder=5))
        ax.add_patch(FancyBboxPatch((x, .292), .285, .118, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc="none", ec=col, lw=.7, zorder=6))
        icon(ax, x + .040, .351, .042, col)
        ax.text(x + .082, .378, name, fontsize=6.4, fontweight="bold", color=col, va="center", zorder=9)
        ax.text(x + .082, .335, desc, fontsize=5.3, color=GRAY, va="center", linespacing=1.25, zorder=9)

    # ---------------- (d) workflow
    card(ax, (.030, .035), .940, .205)
    tag(ax, "d", .042, .205)
    ax.text(.082, .217, "A validation and calibration loop that ends in a decision", fontsize=8.0, fontweight="bold", color=INK)
    steps = [("Records", "experimental + DFT", icon_db, INK),
             ("Shift-aware validation", "random / element / cluster", icon_split, TEAL),
             ("Per-element diagnosis", "measure, do not count", icon_gauge, LILAC),
             ("Pilot calibration", "nine (minimum) per element", icon_flask, AMBER),
             ("Deploy or defer", "predict or flag", icon_shield, GREEN)]
    for i, (h, sub, icon, col) in enumerate(steps):
        x = .050 + i * .183
        ax.add_patch(FancyBboxPatch((x, .050), .160, .140, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc="white", ec=col, lw=.8, zorder=5))
        icon(ax, x + .080, .150, .042, col)
        ax.text(x + .080, .105, h, fontsize=5.9, fontweight="bold", color=INK, ha="center", va="center", zorder=9)
        ax.text(x + .080, .074, sub, fontsize=4.8, color=GRAY, ha="center", va="center", zorder=9)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + .162, .118), (x + .180, .118), arrowstyle="-|>",
                                         mutation_scale=7, lw=.8, color=GRAY, zorder=8))

    fig.savefig(os.path.join(FIG, "Fig1_concept.png"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "Fig1_concept.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ---------------------------------------------------------------- Fig 6
def fig6():
    fig = plt.figure(figsize=(7.15, 4.30))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="white", ec="none", zorder=0))
    rng = np.random.RandomState(1)
    ax.scatter(rng.rand(700), rng.rand(700), s=.7, c=INK, alpha=.03, zorder=0)

    ax.text(.032, .955, "A reporting protocol for chemistry-shifted deployment", fontsize=12.2, fontweight="bold", color=INK)
    ax.text(.032, .918, "Four numbers replace a single cross-validation score.", fontsize=7.4, color=GRAY)

    card(ax, (.030, .060), .370, .815)
    steps = [("Partition by chemistry", "random CV, leave-one-element-out,\ncluster holdout", TEAL, icon_split),
             ("Report the gap", "holdout score and its ratio\nto random CV", TEAL, icon_gauge),
             ("Diagnose per element", "coverage and width for every\nheld-out element", LILAC, icon_gauge),
             ("Pilot-calibrate", "ten measurements on the target\nchemistry, refit intervals", AMBER, icon_flask),
             ("Deploy with refusal", "accept calibrated chemistry,\nflag everything else", GREEN, icon_shield)]
    for i, (h, sub, col, icon) in enumerate(steps):
        y = .790 - i * .152
        ax.add_patch(Circle((.070, y), .021, fc=col, ec="white", lw=1.2, zorder=8))
        ax.text(.070, y, str(i + 1), color="white", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=9)
        if i < 4:
            ax.plot([.070, .070], [y - .023, y - .129], color="#DED7C8", lw=1.3, zorder=5)
        icon(ax, .118, y, .038, col)
        ax.text(.152, y + .022, h, fontsize=6.8, fontweight="bold", color=INK, va="center")
        ax.text(.152, y - .020, sub, fontsize=5.3, color=GRAY, va="center", linespacing=1.2)

    # benchmark card
    card(ax, (.420, .415), .550, .460)
    ax.add_patch(FancyBboxPatch((.420, .800), .550, .075, boxstyle="round,pad=0,rounding_size=0.018",
                                fc=INK, ec="none", zorder=4))
    ax.text(.440, .837, "BENCHMARK CARD", color="white", fontsize=6.4, fontweight="bold", va="center", zorder=6)
    ax.text(.952, .837, "band gap  |  n = 4,604", color="#C9D1E0", fontsize=5.2, ha="right", va="center", zorder=6)
    rows = [("Interpolation MAE", "0.41 eV", .00, TEAL),
            ("Element-holdout MAE", "0.65 eV  (1.58x)", .62, CORAL),
            ("Global 90% coverage", "0.78", .78, CORAL),
            ("Pilot-calibrated coverage", "0.91", .91, GREEN)]
    for i, (k, v, frac, col) in enumerate(rows):
        y = .748 - i * .068
        ax.text(.440, y + .014, k, fontsize=5.7, color=INK, va="center")
        ax.text(.952, y + .014, v, fontsize=5.7, color=INK, va="center", ha="right", fontweight="bold")
        ax.plot([.440, .952], [y - .014, y - .014], lw=3.4, color="#EEE9DE", solid_capstyle="butt", zorder=5)
        if frac > 0:
            ax.plot([.440, .440 + .512 * frac], [y - .014, y - .014], lw=3.4, color=col,
                    solid_capstyle="butt", zorder=6)
        ax.plot([.440, .952], [y + .034, y + .034], lw=.4, color="#F2EDE3", zorder=5)

    # gauge card
    card(ax, (.420, .060), .255, .325)
    ax.text(.5475, .352, "calibrated coverage", fontsize=5.5, color=GRAY, ha="center")
    cx, cy, r = .5475, .245, .078
    ax.add_patch(Wedge((cx, cy), r, 0, 180, width=.026, fc="#E6E1D5", ec="none", zorder=5))
    th = 180 * .91
    ax.add_patch(Wedge((cx, cy), r, 180 - th, 180, width=.026, fc=GREEN, ec="none", zorder=6))
    ax.add_patch(Circle((cx + r * np.cos(np.deg2rad(180 - th)), cy + r * np.sin(np.deg2rad(180 - th))),
                        .012, fc=GREEN, ec="white", lw=.6, zorder=7))
    ax.text(cx, cy - .015, "0.91", fontsize=9.0, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(cx, .170, "target 0.90", fontsize=5.2, color=GRAY, ha="center")
    ax.plot([.452, .492], [.132, .132], lw=1.5, color=GREEN, solid_capstyle="round")
    ax.text(.498, .132, "after 10 pilots", fontsize=5.0, color=GRAY, va="center")
    ax.plot([.452, .492], [.104, .104], lw=1.5, color=CORAL, solid_capstyle="round")
    ax.text(.498, .104, "global calibration", fontsize=5.0, color=GRAY, va="center")

    # decision card
    card(ax, (.700, .060), .270, .325)
    ax.text(.835, .352, "decision at query time", fontsize=5.5, color=GRAY, ha="center")
    ax.add_patch(Polygon([(.835, .300), (.900, .258), (.835, .216), (.770, .258)],
                         closed=True, fc="#F4EFE4", ec=INK, lw=.7, zorder=7))
    ax.text(.835, .274, "chemistry", fontsize=5.2, color=INK, ha="center", va="center", zorder=9)
    ax.text(.835, .246, "calibrated?", fontsize=5.2, color=INK, ha="center", va="center", zorder=9)
    ax.annotate("", xy=(.788, .174), xytext=(.812, .222),
                arrowprops=dict(arrowstyle="-|>", lw=.8, color=GREEN, connectionstyle="arc3,rad=0.2"))
    ax.annotate("", xy=(.882, .174), xytext=(.858, .222),
                arrowprops=dict(arrowstyle="-|>", lw=.8, color=AMBER, connectionstyle="arc3,rad=-0.2"))
    ax.add_patch(FancyBboxPatch((.708, .118), .152, .050, boxstyle="round,pad=0.004,rounding_size=0.009",
                                fc=GREEN, ec="none", alpha=.13, zorder=6))
    ax.text(.784, .143, "deploy + intervals", fontsize=5.0, color=GREEN, ha="center", fontweight="bold")
    ax.add_patch(FancyBboxPatch((.868, .118), .090, .050, boxstyle="round,pad=0.004,rounding_size=0.009",
                                fc=AMBER, ec="none", alpha=.15, zorder=6))
    ax.text(.913, .143, "run 10 pilots", fontsize=5.0, color="#9A6B00", ha="center", fontweight="bold")

    fig.savefig(os.path.join(FIG, "Fig6_protocol.png"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "Fig6_protocol.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    fig1(); fig6(); print("schematics v3 written")

