"""Combination (element-pair) support computed on the same CV folds, and the
error-support response curve. No model refitting: uses saved OOF predictions."""
import os, sys, json, pickle, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, DATA, RESULTS
from collections import Counter
from scipy.stats import spearmanr

BINS = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 25), (26, 100), (101, 10**9)]
LABS = ["0", "1-2", "3-5", "6-10", "11-25", "26-100", ">100"]

def pairs_of(row):
    s = sorted(set(row))
    return list(itertools.combinations(s, 2)) if len(s) > 1 else [(s[0], s[0])]

def main(keys):
    out = {}
    for key in keys:
        p = os.path.join(RESULTS, f"pred_{key}.npz")
        if not os.path.exists(p): continue
        d = np.load(p); y, oof, fold = d["y"], d["oof"], d["fold"]
        elems = pickle.load(open(os.path.join(DATA, f"{key}_elems.pkl"), "rb"))
        s1 = np.zeros(len(y), int); s2 = np.zeros(len(y), int)
        for f in range(fold.max() + 1):
            tr = np.where(fold != f)[0]
            c1 = Counter(e for i in tr for e in set(elems[i]))
            c2 = Counter(p for i in tr for p in pairs_of(elems[i]))
            for i in np.where(fold == f)[0]:
                s1[i] = min(c1[e] for e in set(elems[i]))
                s2[i] = min(c2[p] for p in pairs_of(elems[i]))
        err = np.abs(y - oof)
        m = ~np.isnan(oof)
        curve = []
        for (lo, hi), lab in zip(BINS, LABS):
            mk = m & (s2 >= lo) & (s2 <= hi)
            if mk.sum() >= 25:
                curve.append({"label": lab, "n": int(mk.sum()), "mae": float(err[mk].mean()),
                              "median": float(np.median(err[mk]))})
        rho2 = float(spearmanr(s2[m], err[m]).statistic)
        rho1 = float(spearmanr(s1[m], err[m]).statistic)
        out[key] = {"n": int(m.sum()), "median_s1": float(np.median(s1[m])), "median_s2": float(np.median(s2[m])),
                    "frac_s2_lt10": float(np.mean(s2[m] < 10)), "frac_s2_lt3": float(np.mean(s2[m] < 3)),
                    "spearman_s1": rho1, "spearman_s2": rho2, "curve": curve,
                    "s1": s1.tolist(), "s2": s2.tolist()}
        print(f"{key}: median s1={np.median(s1[m]):.0f} s2={np.median(s2[m]):.0f} "
              f"frac(s2<10)={np.mean(s2[m]<10):.2f} rho1={rho1:.2f} rho2={rho2:.2f}", flush=True)
        for c in curve: print("   ", c, flush=True)
    old = {}
    op = os.path.join(RESULTS, "support2.json")
    if os.path.exists(op): old = json.load(open(op))
    old.update(out)
    json.dump(old, open(op, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1:] or ["expt_gap", "expt_is_metal", "steels", "glass", "phonons"])
