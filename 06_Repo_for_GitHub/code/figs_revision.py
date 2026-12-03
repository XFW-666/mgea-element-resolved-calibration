"""Main-text figures 3-5 generated from the revised analyses."""
import os, sys, json, pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, FIG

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
def lab(ax, s, x=-0.15, y=1.06): ax.text(x, y, s, transform=ax.transAxes, fontsize=8.6, fontweight="bold", va="top")

def fig3():
    r1 = J("revision_core.json"); meta = J("metadata.json"); clf = J("clf_metrics.json")
    fig = plt.figure(figsize=(7.1, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0]); tasks = ["expt_gap", "steels", "phonons"]; xs = np.arange(3); w = .35
    lo = [meta[k]["weighted_ratio"] for k in tasks]
    ci = np.array([meta[k]["weighted_ci"] for k in tasks]).T
    cl = [meta[k]["cluster_weighted_inflation"] for k in tasks]
    ax.bar(xs - w / 2, lo, width=w, color=C["blue"], yerr=[lo - ci[0], ci[1] - lo], capsize=2.5,
           error_kw=dict(lw=.8, capthick=.8), label="element holdout")
    ax.bar(xs + w / 2, cl, width=w, color=C["orange"], label="cluster holdout")
    for x, v in zip(xs - w / 2, lo): ax.text(x, v + .12, f"{v:.2f}", ha="center", fontsize=5.8)
    for x, v in zip(xs + w / 2, cl): ax.text(x, v + .12, f"{v:.2f}", ha="center", fontsize=5.8)
    ax.axhline(1, lw=.6, ls=":", color="#666666")
    ax.set_xticks(xs); ax.set_xticklabels([NICE[k] for k in tasks])
    ax.set_ylabel("error ratio (record-weighted)")
    ax.set_title("Both holdouts inflate error", pad=2)
    ax.set_ylim(0, 3.9); ax.legend(loc="upper left", fontsize=5.4, handlelength=.9)
    lab(ax, "a")

    ax = fig.add_subplot(gs[0, 1]); clf = J("clf_metrics.json"); w = .32
    for j, (split, col, nm) in enumerate([("random", C["blue"], "random CV"), ("loeo_macro", C["orange"], "element holdout")]):
        vals = [clf[k][split]["AUC"] for k in ["glass", "expt_is_metal"]]
        ax.bar(np.arange(2) + (j - .5) * w, vals, width=w, color=col, label=nm)
        for x, v in zip(np.arange(2) + (j - .5) * w, vals): ax.text(x, v + .012, f"{v:.2f}", ha="center", fontsize=5.8)
    ax.set_ylim(.6, 1.16); ax.set_xticks(range(2)); ax.set_xticklabels(["glass former", "metallicity"])
    ax.set_ylabel("ROC AUC"); ax.set_title("Ranking ability degrades", pad=2)
    ax.legend(loc="upper center", ncol=2, fontsize=5.0, handlelength=.8)
    lab(ax, "b", x=-0.22)

    ax = fig.add_subplot(gs[1, 0])
    for k, col, mk in zip(["expt_gap", "phonons"], [C["blue"], C["teal"]], ["o", "s"]):
        pe = r1[k]["per_element"]; els = sorted(pe, key=lambda e: pe[e]["ratio"])
        ax.plot(np.arange(len(els)), [pe[e]["ratio"] for e in els], marker=mk, ms=2.8, lw=.7, color=col, label=NICE[k])
        for i, e in enumerate(els):
            if e in ("Li", "O", "F", "N") and pe[e]["ratio"] > 1.8:
                ax.annotate(e, (i, pe[e]["ratio"]), fontsize=4.8, xytext=(0, 2), textcoords="offset points", ha="center", color=col)
    ax.axhline(1, lw=.6, ls=":", color="#666666")
    ax.set_xlabel("held-out element (sorted)"); ax.set_ylabel("LOEO / random MAE")
    ax.set_title("Element-specific difficulty", pad=2)
    ax.legend(loc="upper left", ncol=2, fontsize=5.6, handlelength=1.2)
    lab(ax, "c")

    ax = fig.add_subplot(gs[1, 1])
    lp = pickle.load(open(os.path.join(RESULTS, "loeo_pred_expt_gap.pkl"), "rb"))
    for e, col in [("O", C["red"]), ("Li", C["orange"]), ("Te", C["purple"]), ("Ga", C["blue"])]:
        idx, p = lp["preds"][e]
        ax.scatter(lp["y"][idx], p, s=4, alpha=.45, lw=0, color=col, label=e)
    lim = [0, 9]; ax.plot(lim, lim, lw=.7, ls="--", color="#444444")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("measured gap (eV)"); ax.set_ylabel("predicted gap (eV)")
    ax.set_title("Compression at large gaps", pad=2)
    ax.legend(loc="upper left", fontsize=5.0, markerscale=2.4, ncol=2, handletextpad=.2)
    lab(ax, "d", x=-0.22)
    fig.savefig(os.path.join(FIG, "Fig3_gap.png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "Fig3_gap.pdf"), bbox_inches="tight")
    plt.close(fig)

def fig4():
    r2 = J("revision_core2.json"); nv = J("revision_core3.json")["novelty_loeo"]
    fig = plt.figure(figsize=(7.1, 4.9))
    gs = fig.add_gridspec(2, 2, hspace=0.50, wspace=0.30)
    ann = {"expt_gap": ["O", "Li", "S", "Se", "Ga", "Te"],
           "phonons": ["O", "F", "Li", "S", "Cs", "Te"]}
    for i, k in enumerate(["expt_gap", "phonons"]):
        ax = fig.add_subplot(gs[0, i])
        pe = J("revision_core.json")[k]["per_element"]
        n = np.array([pe[e]["n"] for e in pe]); cov = np.array([pe[e]["cov_global"] for e in pe])
        ax.scatter(n, cov, s=46, c=C["blue"] if i == 0 else C["teal"], lw=.8,
                   edgecolor=C["blue"] if i == 0 else C["teal"], alpha=.30)
        for e in pe:
            if e in ann[k]:
                ax.annotate(e, (pe[e]["n"], pe[e]["cov_global"]), fontsize=4.4, ha="center", va="center",
                            color="black", fontweight="bold")
        ax.axhline(.9, ls="--", lw=.7, color="#666666")
        ax.set_xscale("log"); ax.set_xlabel("compounds containing element (log scale)")
        ax.set_ylabel("90% interval coverage" if i == 0 else "")
        rho, p = r2[k]["freq_rho"], r2[k]["freq_p"]
        ax.set_title(f"{NICE[k]}  ($\\rho$={rho:.2f}, p={p:.2f})", pad=2)
        ax.set_ylim(-.03, 1.03); ax.grid(alpha=.15, lw=.4)
        lab(ax, "ab"[i], x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[1, 0])
    mc = J("metacal.json")
    for k, col, mk in zip(["expt_gap", "phonons"], [C["blue"], C["teal"]], ["o", "s"]):
        q = sorted([x["q_oracle"] / x["q_global"] for x in mc[k]["per_element"]])
        ax.plot(np.arange(len(q)), q, marker=mk, ms=2.5, lw=.7, color=col, label=NICE[k])
    ax.axhline(1, ls=":", lw=.6, color="#666666")
    ax.set_xlabel("element (sorted)"); ax.set_ylabel("required width / global width")
    ax.set_title("Calibration scale varies", pad=2)
    ax.legend(loc="upper left", fontsize=5.8)
    lab(ax, "c", x=-0.22)

    ax = fig.add_subplot(gs[1, 1])
    keys = ["expt_gap", "phonons", "glass", "expt_is_metal"]
    w = .36; xs = np.arange(len(keys))
    ax.bar(xs - w / 2, [nv[k]["rho_magpie"] for k in keys], width=w, color=C["blue"], label="descriptor distance")
    ax.bar(xs + w / 2, [nv[k]["rho_frac"] for k in keys], width=w, color=C["teal"], label="composition distance")
    for j, k in enumerate(keys):
        ax.plot([xs[j]], [nv[k]["within_element_magpie_median"]], marker="_", ms=9, color=C["orange"], mew=2)
    ax.axhline(0, lw=.6, color="#444444")
    ax.set_xticks(xs); ax.set_xticklabels(["band gap", "phonon", "glass", "metallicity"], fontsize=5.8)
    ax.set_ylabel("Spearman $\\rho$ with LOEO error"); ax.set_ylim(-.1, .5)
    ax.set_title("Novelty carries weak shift signal", pad=2)
    ax.legend(loc="upper left", fontsize=5.2, handlelength=.8, ncol=2)
    ax.text(.02, .78, "orange tick: median within-element 蟻", transform=ax.transAxes, fontsize=4.6, color=C["orange"])
    lab(ax, "d", x=-0.22)
    fig.savefig(os.path.join(FIG, "Fig4_difficulty.png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "Fig4_difficulty.pdf"), bbox_inches="tight")
    plt.close(fig)

def fig5():
    meta = J("metadata.json"); cf = J("conformal.json"); pj = J("pilot.json")
    sc = J("screening_fixed.json"); mc = J("metacal.json")
    fig = plt.figure(figsize=(7.1, 4.9))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0]); keys = ["expt_gap", "steels", "phonons"]; xs = np.arange(3); w = .21
    series = [("random", [cf[k]["coverage_random"] for k in keys], C["blue"]),
              ("global", [meta[k]["coverage_macro"] for k in keys], C["orange"]),
              ("cross-element", [meta[k]["coverage_matched"] for k in keys], C["purple"]),
              ("oracle (element)", [meta[k]["coverage_oracle"] for k in keys], C["teal"])]
    for j, (nm, vals, col) in enumerate(series):
        ax.bar(xs + (j - 1.5) * w, vals, width=w, color=col, label=nm)
        for x, v in zip(xs + (j - 1.5) * w, vals): ax.text(x, v + .012, f"{v:.2f}", ha="center", fontsize=4.7, rotation=90)
    ax.axhline(.9, ls="--", lw=.7, color="#555555")
    ax.set_xticks(xs); ax.set_xticklabels(["band\ngap", "steels", "phonon"], fontsize=5.6)
    ax.set_ylim(0, 1.12); ax.set_ylabel("coverage (nominal 90%)")
    ax.set_title("Cross-element calibration isolates shift", pad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=4, fontsize=4.6, handlelength=.7, columnspacing=.8)
    lab(ax, "a", x=-0.22, y=1.12)

    ax = fig.add_subplot(gs[0, 1])
    ks = [5, 10, 20, 30, 50]
    for k, col, mk in zip(keys, [C["blue"], C["purple"], C["teal"]], ["o", "s", "^"]):
        y = [pj[k]["pilot"][str(kk)]["macro"] for kk in ks if str(kk) in pj[k]["pilot"]]
        xx = [kk for kk in ks if str(kk) in pj[k]["pilot"]]
        ax.plot(xx, y, marker=mk, ms=3.2, lw=1, color=col, label=NICE[k])
    kk2 = [10, 20, 30, 50]
    ident = [(np.ceil((k + 1) * .9)) / (k + 1) for k in kk2]
    ax.plot(kk2, ident, ls="--", lw=.9, color="#666666", label="rank/(k+1)")
    ax.axhline(.9, ls=":", lw=.7, color="#999999")
    ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.minorticks_off(); ax.set_xlim(9, 52)
    ax.set_xlabel("pilot measurements per element"); ax.set_ylabel("coverage on the rest")
    ax.set_ylim(.78, 1.0); ax.set_title("Follows the estimator, not chemistry", pad=2)
    ax.legend(loc="lower right", fontsize=5.0, handlelength=1.0)
    lab(ax, "b", x=-0.22, y=1.12)

    ax = fig.add_subplot(gs[1, 0])
    rows_g = mc["expt_gap"]["per_element"]
    order = sorted(rows_g, key=lambda r: r["cov_global"])
    ax.plot(np.arange(len(order)), [r["cov_global"] for r in order], "o", ms=3, color=C["orange"], label="global")
    ax.plot(np.arange(len(order)), [r["cov_oracle"] for r in order], "s", ms=3, color=C["teal"], label="oracle (element)")
    ax.axhline(.9, ls="--", lw=.7, color="#555555")
    ax.set_ylim(-.03, 1.03); ax.set_xlabel("held-out element (sorted)"); ax.set_ylabel("coverage")
    ax.set_title("Element-specific oracle", pad=2)
    ax.legend(loc="lower right", fontsize=5.4, handlelength=1.1)
    lab(ax, "c", x=-0.22)

    ax = fig.add_subplot(gs[1, 1])
    inter, elem = sc["interpolation"], sc["element"]
    groups = ["interpolation\npool", "element\npool"]
    vals = [[inter["base"], inter["precision"], inter["oracle"]],
            [np.mean([v["base"] for v in sc["per_element"].values()]), elem["mean_precision"],
             np.mean([v["oracle"] for v in sc["per_element"].values()])]]
    colors = [C["gray"], C["blue"], C["teal"]]
    names = ["random ranking", "model", "oracle"]
    for j in range(3):
        ax.bar(np.arange(2) + (j - 1) * .25, [vals[0][j], vals[1][j]], width=.25, color=colors[j], label=names[j])
        for x, v in zip(np.arange(2) + (j - 1) * .25, [vals[0][j], vals[1][j]]):
            ax.text(x, v + .02, f"{v:.2f}", ha="center", fontsize=5.0)
    ax.set_xticks(range(2)); ax.set_xticklabels(groups, fontsize=5.8)
    ax.set_ylim(0, 1.12); ax.set_ylabel("precision in top 50")
    ax.set_title("Ranking loss is small", pad=2)
    ax.legend(loc="upper left", fontsize=5.0, handlelength=.8, ncol=1)
    ax.text(.98, .96, f"of oracle: {inter['frac_oracle']:.2f} / {elem['mean_frac_oracle']:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color="#333333")
    lab(ax, "d", x=-0.22)
    fig.savefig(os.path.join(FIG, "Fig5_calibration.png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "Fig5_calibration.pdf"), bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    fig3(); fig4(); fig5(); print("revised figures written")

