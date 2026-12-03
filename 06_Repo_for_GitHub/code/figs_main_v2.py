"""Merged main-text figures: Fig2-Fig5, four panels each."""
import os, sys, json, pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, FIG, TASKS

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlesize": 7.5, "axes.labelsize": 7.2,
    "legend.fontsize": 6.0, "legend.frameon": False, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
})
C = dict(blue="#2b5d8a", orange="#d9772b", gray="#9aa0a6", teal="#2a9d8f",
         red="#b5372f", purple="#6a4c93", green="#4a7c59")
NICE = {"expt_gap": "band gap", "steels": "yield strength", "phonons": "phonon peak",
        "glass": "glass former", "expt_is_metal": "metallicity"}
def J(f): return json.load(open(os.path.join(RESULTS, f), encoding="utf-8"))
def lab(ax, s, x=-0.15, y=1.05): ax.text(x, y, s, transform=ax.transAxes, fontsize=8.6, fontweight="bold", va="top")

# ---------------------------------------------------------------- Fig 2
def fig2():
    L = J("landscape.json"); S = J("support2.json")
    order = ["expt_gap", "expt_is_metal", "steels", "glass", "phonons"]
    cols = dict(zip(order, [C["blue"], C["teal"], C["purple"], C["orange"], C["red"]]))
    fig = plt.figure(figsize=(7.1, 6.35))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.38, 0.52], hspace=0.28, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    for k in order:
        c = np.array(sorted(L[k]["counts"].values(), reverse=True))
        ax.plot(np.arange(1, len(c) + 1), c, lw=1.1, color=cols[k], label=f"{NICE[k]} ({L[k]['n']:,})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("element rank"); ax.set_ylabel("compounds containing element")
    ax.set_title("Element usage is skewed", pad=2)
    ax.legend(loc="lower left", fontsize=5.0, handlelength=1.0, labelspacing=.25,
              frameon=True, facecolor="white", edgecolor="none", framealpha=.9)
    ax.grid(alpha=.15, lw=.4); lab(ax, "a", x=-0.24, y=1.10)

    ax = fig.add_subplot(gs[0, 1])
    for k in order:
        c = np.sort(np.array(list(L[k]["counts"].values()), float))
        ax.plot(np.arange(1, len(c) + 1) / len(c), np.cumsum(c) / c.sum(), lw=1.1, color=cols[k],
                label=f"Gini {L[k]['gini']:.2f}")
    ax.plot([0, 1], [0, 1], ls=":", lw=.7, color="#888888")
    ax.set_xlabel("cumulative share of elements"); ax.set_ylabel("cumulative share of records")
    ax.set_title("Concentration of chemical experience", pad=2)
    ax.legend(loc="upper left", fontsize=5.2, handlelength=1.1, labelspacing=.25); lab(ax, "b", x=-0.20)

    ax = fig.add_subplot(gs[1, :])
    from pymatgen.core import Element
    counts = L["_pooled_experimental"]["counts"]; maxc = max(counts.values())
    cmap = mpl.colormaps["YlGnBu"]
    for z in range(1, 87):
        el = Element.from_Z(z); s = el.symbol
        if 57 <= z <= 71: x, y = 3 + (z - 57) * 0.95, 8.0
        else:
            if el.group is None: continue
            x, y = el.group, el.row
        c = counts.get(s, 0)
        fc = cmap(0.15 + 0.85 * (np.log10(c + 1) / np.log10(maxc + 1))) if c else "#f2f2f2"
        ax.add_patch(Rectangle((x - .46, y - .40), .92, .80, fc=fc, ec="white", lw=.6))
        ax.text(x, y, s, ha="center", va="center", fontsize=7.2,
                color="white" if c > 0.18 * maxc else "#333333")
    ax.set_xlim(0.2, 19.6); ax.set_ylim(8.50, 0.35); ax.set_aspect("equal"); ax.axis("off")
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.LogNorm(vmin=1, vmax=maxc))
    cb = fig.colorbar(sm, ax=ax, fraction=.016, pad=.012, aspect=20)
    cb.set_label("compounds", fontsize=6.2); cb.ax.tick_params(labelsize=5.8)
    lab(ax, "c", x=-0.02, y=1.04)

    ax = fig.add_subplot(gs[2, :])
    s1 = np.array(S["expt_gap"]["s1"]); s2 = np.array(S["expt_gap"]["s2"])
    bins = np.linspace(0, 3, 34)
    ax.hist(np.log10(s1 + 1), bins=bins, color=C["blue"], alpha=.55, density=True, label="element support")
    ax.hist(np.log10(s2 + 1), bins=bins, color=C["orange"], alpha=.55, density=True, label="element-pair support")
    ax.axvline(np.log10(np.median(s1) + 1), color=C["blue"], lw=.9, ls="--")
    ax.axvline(np.log10(np.median(s2) + 1), color=C["orange"], lw=.9, ls="--")
    ax.set_xlabel("log$_{10}$(support + 1)"); ax.set_ylabel("density"); ax.set_ylim(0, 2.75)
    ax.set_title("Pairs are far rarer than elements", pad=2)
    ax.legend(loc="upper right", fontsize=5.6, handlelength=.9)
    ax.text(.02, .95, f"median support: elements {np.median(s1):.0f}  |  pairs {np.median(s2):.0f}",
            transform=ax.transAxes, fontsize=5.8, color="#333333", va="top",
            bbox=dict(fc="white", ec="none", alpha=.9, pad=1.6))
    lab(ax, "d", x=-0.055, y=1.10)
    fig.savefig(os.path.join(FIG, "Fig2_landscape.png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "Fig2_landscape.pdf"), bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- Fig 3
def fig3():
    main = {k: J(f"main_{k}.json") for k in ["expt_gap", "phonons", "steels", "glass", "expt_is_metal"]}
    mf = J("model_families.json")
    cm = J("clf_metrics.json")
    clf = ["glass", "expt_is_metal"]
    fig = plt.figure(figsize=(7.1, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.52, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    tasks = ["expt_gap", "phonons"]
    models = [("HGB", lambda k: main[k]["loeo"]["macro"] / main[k]["random"]["MAE"], C["blue"]),
              ("random forest", lambda k: mf[k]["rf"]["ratio"], C["teal"]),
              ("ridge", lambda k: mf[k]["ridge"]["ratio"], C["gray"])]
    xs = np.arange(len(tasks)); w = .24
    for j, (name, fn, col) in enumerate(models):
        vals = [fn(k) for k in tasks]
        ax.bar(xs + (j - 1) * w, vals, width=w, color=col, edgecolor="none", label=name)
        for x, v in zip(xs + (j - 1) * w, vals):
            ax.text(x, v + .04, f"{v:.2f}", ha="center", fontsize=5.6)
    ax.axhline(1, lw=.6, ls=":", color="#666666")
    ax.set_xticks(xs); ax.set_xticklabels([NICE[k] for k in tasks])
    ax.set_ylabel("holdout / random error"); ax.set_ylim(0, 2.3)
    ax.set_title("The gap survives model choice", pad=2)
    ax.legend(loc="upper left", fontsize=5.4, handlelength=.9, ncol=1)
    lab(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    w = .32
    for j, (split, col, nm) in enumerate([("random", C["blue"], "random CV"), ("loeo_macro", C["orange"], "element holdout")]):
        vals = [cm[k][split]["AUC"] for k in clf]
        ax.bar(np.arange(len(clf)) + (j - .5) * w, vals, width=w, color=col, edgecolor="none", label=nm)
        for x, v in zip(np.arange(len(clf)) + (j - .5) * w, vals):
            ax.text(x, v + .012, f"{v:.2f}", ha="center", fontsize=5.8)
    ax.set_ylim(.6, 1.16); ax.set_xticks(range(len(clf))); ax.set_xticklabels([NICE[k] for k in clf])
    ax.set_ylabel("ROC AUC"); ax.set_title("Ranking ability degrades too", pad=2)
    ax.legend(loc="upper center", ncol=2, fontsize=5.0, handlelength=.8, frameon=False)
    lab(ax, "b", x=-0.22)

    ax = fig.add_subplot(gs[1, 0])
    for k, col, mk in zip(["expt_gap", "phonons"], [C["blue"], C["teal"]], ["o", "s"]):
        pe = main[k]["loeo"]["macro_all"]; base = main[k]["random"]["MAE"]
        el = sorted(pe, key=lambda e: pe[e]["MAE"] / base)
        ratio = [pe[e]["MAE"] / base for e in el]
        ax.plot(np.arange(len(el)), ratio, marker=mk, ms=2.8, lw=.7, color=col, label=NICE[k])
        for i, e in enumerate(el):
            if ratio[i] > 3.0:
                ax.annotate(e, (i, ratio[i]), fontsize=4.8, xytext=(0, 2), textcoords="offset points", ha="center", color=col)
    ax.axhline(1, lw=.6, ls=":", color="#666666")
    ax.set_xlabel("held-out element (sorted)"); ax.set_ylabel("holdout / random MAE")
    ax.set_title("Every element is harder, unevenly", pad=2)
    ax.legend(loc="upper left", ncol=2, fontsize=5.6, handlelength=1.2)
    lab(ax, "c")

    ax = fig.add_subplot(gs[1, 1])
    lp = pickle.load(open(os.path.join(RESULTS, "loeo_pred_expt_gap.pkl"), "rb"))
    for e, col in [("O", C["red"]), ("Li", C["orange"]), ("Te", C["purple"]), ("Ga", C["blue"])]:
        idx, p = lp["preds"][e]
        ax.scatter(lp["y"][idx], p, s=4, alpha=.45, lw=0, color=col, label=f"{e}")
    lim = [0, 9]; ax.plot(lim, lim, lw=.7, ls="--", color="#444444")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("measured gap (eV)"); ax.set_ylabel("predicted gap (eV)")
    ax.set_title("Unseen chemistry is compressed", pad=2)
    ax.legend(loc="upper left", fontsize=5.0, markerscale=2.4, handletextpad=.2, ncol=2)
    lab(ax, "d", x=-0.22)
    # Figs. 3-5 are produced by figs_revision.py.
    plt.close(fig)

# ---------------------------------------------------------------- Fig 4
def fig4():
    mc = J("metacal.json"); nv = J("novelty_metrics.json")
    fig = plt.figure(figsize=(7.1, 4.9))
    gs = fig.add_gridspec(2, 2, hspace=0.50, wspace=0.30)
    ann = {"expt_gap": ["O", "Li", "S", "Se", "Ga", "Te"],
           "phonons": ["O", "F", "Li", "S", "Cs", "Te"]}
    for i, k in enumerate(["expt_gap", "phonons"]):
        ax = fig.add_subplot(gs[0, i])
        rows = mc[k]["per_element"]
        n = np.array([r["n"] for r in rows]); cov = np.array([r["cov_global"] for r in rows])
        ax.scatter(n, cov, s=46, c=C["blue"] if i == 0 else C["teal"], lw=.8,
                   edgecolor=C["blue"] if i == 0 else C["teal"], alpha=.30)
        for r in rows:
            if r["element"] in ann[k]:
                ax.annotate(r["element"], (r["n"], r["cov_global"]), fontsize=4.4, ha="center", va="center",
                            color="black", fontweight="bold")
        ax.axhline(.9, ls="--", lw=.7, color="#666666")
        ax.set_xlabel("compounds containing element")
        ax.set_ylabel("90% interval coverage" if i == 0 else "")
        rho = -0.23 if i == 0 else -0.43
        ax.set_title(f"{NICE[k]}  ($\\rho$={rho:.2f})", pad=2)
        ax.set_ylim(-.03, 1.03); ax.grid(alpha=.15, lw=.4)
        lab(ax, "ab"[i], x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[1, 0])
    for k, col, mk in zip(["expt_gap", "phonons"], [C["blue"], C["teal"]], ["o", "s"]):
        r = sorted([x["q_oracle"] / x["q_global"] for x in mc[k]["per_element"]])
        ax.plot(np.arange(len(r)), r, marker=mk, ms=2.5, lw=.7, color=col, label=NICE[k])
    ax.axhline(1, ls=":", lw=.6, color="#666666")
    ax.set_xlabel("element (sorted)"); ax.set_ylabel("required width / global width")
    ax.set_title("Calibration scale varies by element", pad=2)
    ax.legend(loc="upper left", fontsize=5.8)
    lab(ax, "c", x=-0.22)

    ax = fig.add_subplot(gs[1, 1])
    keys = [k for k in ["expt_gap", "glass", "expt_is_metal"] if k in nv]
    metrics = [("s1", "element count"), ("s2", "pair count"), ("d_frac", "composition distance"), ("d_magpie", "descriptor distance")]
    w = .19; xs = np.arange(len(keys))
    cols = [C["gray"], C["teal"], C["blue"], C["orange"]]
    for j, (m, nm) in enumerate(metrics):
        vals = [nv[k]["spearman"][m] for k in keys]
        ax.bar(xs + (j - 1.5) * w, vals, width=w, color=cols[j], edgecolor="none", label=nm)
    ax.axhline(0, lw=.6, color="#444444")
    ax.set_xticks(xs); ax.set_xticklabels(["band gap", "glass", "metallicity"], fontsize=6.0)
    ax.set_ylabel("Spearman $\\rho$ with |error|"); ax.set_ylim(-.35, .35)
    ax.set_title("Novelty scores barely track errors", pad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, fontsize=5.2, handlelength=.8, columnspacing=1.1)
    lab(ax, "d", x=-0.22)
    # Figs. 3-5 are produced by figs_revision.py.
    plt.close(fig)

# ---------------------------------------------------------------- Fig 5
def fig5():
    cf = J("conformal.json"); pi = J("pilot.json"); mc = J("metacal.json"); qa = J("qac.json"); cs = J("calib_summary.json")
    keys = ["expt_gap", "steels", "phonons"]
    fig = plt.figure(figsize=(7.1, 4.9))
    gs = fig.add_gridspec(2, 2, hspace=0.50, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0]); xs = np.arange(len(keys)); w = .26
    series = [([cf[k]["coverage_random"] for k in keys], C["blue"], "random"),
              ([cs[k]["global_micro"] for k in keys], C["orange"], "element holdout"),
              ([cs[k]["qac_micro"] for k in keys], C["gray"], "density-ratio")]
    for j, (vals, col, nm) in enumerate(series):
        ax.bar(xs + (j - 1) * w, vals, width=w, color=col, edgecolor="none", label=nm)
        for x, v in zip(xs + (j - 1) * w, vals):
            ax.text(x, v + .015, f"{v:.2f}", ha="center", fontsize=5.0, rotation=90, zorder=10,
                bbox=dict(fc="white", ec="none", alpha=.95, pad=0.4))
    ax.axhline(.9, ls="--", lw=.7, color="#555555")
    ax.set_xticks(xs); ax.set_xticklabels(["band gap", "steels", "phonon"], fontsize=5.9)
    ax.set_ylim(0, 1.12); ax.set_ylabel("coverage (nominal 90%)")
    ax.set_title("Reweighting does not help", pad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, fontsize=4.8, handlelength=.7, columnspacing=.8)
    lab(ax, "a", x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[0, 1])
    ks = [5, 10, 20, 30, 50]
    for k, col, mk in zip(keys, [C["blue"], C["purple"], C["teal"]], ["o", "s", "^"]):
        y = [pi[k]["pilot"][str(kk)]["macro"] for kk in ks]
        ax.plot(ks, y, marker=mk, ms=3.2, lw=1, color=col, label=NICE[k])
    ax.axhline(.9, ls="--", lw=.7, color="#555555")
    ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.minorticks_off(); ax.set_xlim(4, 62)
    ax.set_xlabel("pilot measurements per element"); ax.set_ylabel("coverage on the rest")
    ax.set_ylim(.75, 1.0); ax.set_title("Ten pilots restore coverage", pad=2)
    ax.legend(loc="lower right", fontsize=5.4, handlelength=1.1)
    lab(ax, "b", x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[1, 0])
    rows = mc["expt_gap"]["per_element"]
    pil = {x["element"]: x["coverage"] for x in pi["expt_gap"]["pilot"]["10"]["per_element"]}
    order = sorted(rows, key=lambda r: r["cov_global"])
    ax.plot(np.arange(len(order)), [r["cov_global"] for r in order], "o", ms=3, color=C["orange"], label="global")
    ax.plot(np.arange(len(order)), [pil.get(r["element"], np.nan) for r in order], "s", ms=3, color=C["blue"], label="10 pilots")
    ax.axhline(.9, ls="--", lw=.7, color="#555555")
    ax.set_ylim(-.03, 1.03); ax.set_xlabel("held-out element (sorted)"); ax.set_ylabel("coverage")
    ax.set_title("Uniform repair across elements", pad=2)
    ax.legend(loc="lower right", fontsize=5.4, handlelength=1.1)
    lab(ax, "c", x=-0.22)

    ax = fig.add_subplot(gs[1, 1])
    sc = J("screening.json")
    conds = [("interpolation", "random pool", sc["interpolation"]), ("element", "new-element pool", sc["element"])]
    xs = np.arange(2); w = .26
    series = [("random ranking", "random_precision", C["gray"]),
              ("model ranking", "precision", C["blue"]),
              ("oracle", "oracle_precision", C["teal"])]
    for j2, (nm, key, col) in enumerate(series):
        vals = [c[2][key] for c in conds]
        ax.bar(xs + (j2 - 1) * w, vals, width=w, color=col, edgecolor="none", label=nm)
        for x, v in zip(xs + (j2 - 1) * w, vals):
            ax.text(x, v + .02, f"{v:.2f}", ha="center", fontsize=5.2)
    for x, c in zip(xs, conds):
        ax.text(x, c[2]['precision'] + .15, f"{c[2]['lift_over_random']:.1f}x lift", ha="center", fontsize=5.4, color=C["blue"])
    ax.set_xticks(xs); ax.set_xticklabels([c[1] for c in conds], fontsize=6.0)
    ax.set_ylim(0, 1.15); ax.set_ylabel("precision in top 50")
    ax.set_title("Ranking survives the shift", pad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3, fontsize=5.2, handlelength=.8, columnspacing=1.0)
    lab(ax, "d", x=-0.22)
    # Figs. 3-5 are produced by figs_revision.py.
    plt.close(fig)

if __name__ == "__main__":
    fig2(); print("Fig2 written; Fig3-5 are produced by figs_revision.py")
