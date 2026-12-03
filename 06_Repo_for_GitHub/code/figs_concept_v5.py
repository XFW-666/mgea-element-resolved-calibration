"""Fig 6: chevron process ribbon + benchmark card + decision panel."""
import os, sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG
from figs_concept_v3 import (INK, TEAL, CORAL, AMBER, LILAC, CREAM, GRAY, GREEN,
                             card, icon_split, icon_gauge, icon_flask, icon_shield, icon_db)

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.4, "savefig.dpi": 600,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

def chevron(ax, x0, w, y0, h, fc, ec):
    m = (y0 + y0 + h) / 2; n = .030
    pts = [(x0, y0), (x0 + w - n, y0), (x0 + w, m), (x0 + w - n, y0 + h), (x0, y0 + h), (x0 + n, m)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=.9, alpha=.14, zorder=3))
    ax.add_patch(Polygon(pts, closed=True, fc="none", ec=ec, lw=.9, zorder=4))

def fig6():
    fig = plt.figure(figsize=(7.15, 4.35))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="white", ec="none", zorder=0))
    rng = np.random.RandomState(2)
    ax.scatter(rng.rand(700), rng.rand(700), s=.7, c=INK, alpha=.03, zorder=0)

    ax.text(.030, .955, "A closed-loop protocol for chemistry-shifted deployment",
            fontsize=11.8, fontweight="bold", color=INK)
    ax.text(.030, .918, "Validate by chemistry, diagnose per element, calibrate with a small pilot set, then deploy or defer.",
            fontsize=7.0, color=GRAY)

    steps = [("Partition", "random | element | cluster", TEAL, icon_split),
             ("Report", "holdout vs random", TEAL, icon_db),
             ("Diagnose", "per-element coverage", LILAC, icon_gauge),
             ("Calibrate", "nine (minimum) per element", AMBER, icon_flask),
             ("Deploy / defer", "valid intervals or flag", GREEN, icon_shield)]
    y0, h, w = .625, .235, .190
    for i, (name, sub, col, icon) in enumerate(steps):
        x0 = .028 + i * .188
        chevron(ax, x0, w, y0, h, col, col)
        ax.add_patch(Circle((x0 + .030, y0 + h - .032), .0125, fc=col, ec="none", zorder=8))
        ax.text(x0 + .030, y0 + h - .032, str(i + 1), color="white", fontsize=5.0, fontweight="bold",
                ha="center", va="center", zorder=9)
        icon(ax, x0 + .088, y0 + .150, .046, col)
        ax.text(x0 + .088, y0 + .075, name, fontsize=6.1, fontweight="bold", color=INK, ha="center", va="center", zorder=9)
        ax.text(x0 + .088, y0 + .040, sub, fontsize=4.7, color=GRAY, ha="center", va="center", zorder=9)

    # benchmark card
    card(ax, (.030, .095), .445, .455)
    ax.add_patch(FancyBboxPatch((.030, .470), .445, .080, boxstyle="round,pad=0,rounding_size=0.014",
                                fc=INK, ec="none", zorder=4))
    ax.text(.048, .510, "BENCHMARK CARD", color="white", fontsize=6.2, fontweight="bold", va="center", zorder=6)
    ax.text(.458, .510, "band gap | n = 4,604", color="#C9D1E0", fontsize=5.0, ha="right", va="center", zorder=6)
    rows = [("Interpolation MAE", "0.41 eV", .00, TEAL),
            ("Element-holdout MAE", "0.71 eV (1.72x)", .72, CORAL),
            ("Global 90% coverage", "0.78 (incidence)", .78, CORAL),
            ("Pilot-calibrated coverage", "0.94", .94, GREEN)]
    for i, (k, v, frac, col) in enumerate(rows):
        y = .415 - i * .072
        ax.text(.048, y + .014, k, fontsize=5.6, color=INK, va="center")
        ax.text(.458, y + .014, v, fontsize=5.6, color=INK, va="center", ha="right", fontweight="bold")
        ax.plot([.048, .458], [y - .016, y - .016], lw=3.4, color="#EDE8DC", solid_capstyle="butt", zorder=5)
        if frac > 0:
            ax.plot([.048, .048 + .410 * frac], [y - .016, y - .016], lw=3.4, color=col,
                    solid_capstyle="butt", zorder=6)
    ax.text(.048, .130, "ratios: record-weighted | coverage: incidence-weighted", fontsize=4.6, color=GRAY, style="italic")

    # decision panel
    card(ax, (.500, .095), .470, .455)
    ax.text(.518, .515, "At query time", fontsize=6.4, fontweight="bold", color=INK)
    ax.add_patch(Polygon([(.735, .420), (.830, .360), (.735, .300), (.640, .360)],
                         closed=True, fc="#F4EFE4", ec=INK, lw=.8, zorder=7))
    ax.text(.735, .378, "chemistry", fontsize=5.5, color=INK, ha="center", va="center", zorder=8)
    ax.text(.735, .342, "calibrated?", fontsize=5.5, color=INK, ha="center", va="center", zorder=8)
    ax.annotate("", xy=(.665, .205), xytext=(.700, .300),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=GREEN, connectionstyle="arc3,rad=0.22"))
    ax.annotate("", xy=(.805, .205), xytext=(.770, .300),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=AMBER, connectionstyle="arc3,rad=-0.22"))
    ax.add_patch(FancyBboxPatch((.520, .145), .200, .060, boxstyle="round,pad=0.004,rounding_size=0.010",
                                fc=GREEN, ec="none", alpha=.15, zorder=6))
    ax.text(.620, .175, "deploy + intervals", fontsize=5.3, color=GREEN, ha="center", fontweight="bold", zorder=8)
    ax.add_patch(FancyBboxPatch((.740, .145), .200, .060, boxstyle="round,pad=0.004,rounding_size=0.010",
                                fc=AMBER, ec="none", alpha=.17, zorder=6))
    ax.text(.840, .175, "run 9+ pilots", fontsize=5.3, color="#9A6B00", ha="center", fontweight="bold", zorder=8)
    ax.text(.735, .113, "deferral is a result, not a failure", fontsize=5.0, color=GRAY, ha="center", style="italic")

    fig.savefig(os.path.join(FIG, "Fig6_protocol.png"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "Fig6_protocol.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    fig6(); print("Fig6 chevron written")
