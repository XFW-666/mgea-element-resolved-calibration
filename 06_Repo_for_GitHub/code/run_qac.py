"""Query-aware weighted conformal calibration under chemical shift.

At deployment the query compositions are known, only their labels are not.
Weighted conformal prediction (Tibshirani et al., NeurIPS 2019) can in principle
restore coverage by reweighting calibration residuals with a density ratio
estimated from a domain classifier. We test whether that works when the shift is
the appearance of an element absent from calibration.
"""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, DATA, RESULTS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ALPHA = 0.10
CLIP_Q = 0.99     # percentile at which density ratios are clipped

def wquantile(r, w, alpha=ALPHA):
    """Weighted conformal quantile; returns inf if the mass is insufficient."""
    o = np.argsort(r); r = r[o]; w = w[o]
    W = np.concatenate([[0.0], np.cumsum(w)])
    total = W[-1] + 1.0                     # +1 for the point mass at +inf
    target = (1 - alpha) * total
    idx = np.searchsorted(W, target)
    if idx >= len(r):
        return float("inf")
    return float(r[min(idx, len(r) - 1)])

def main(keys):
    out = {}
    for key in keys:
        cfg = TASKS[key]
        if cfg["kind"] != "reg":
            continue
        d = np.load(os.path.join(RESULTS, f"pred_{key}.npz"))
        y, oof = d["y"], d["oof"]
        X = np.load(os.path.join(DATA, f"{key}_X.npy"))
        elems = pickle.load(open(os.path.join(DATA, f"{key}_elems.pkl"), "rb"))
        lp = pickle.load(open(os.path.join(RESULTS, f"loeo_pred_{key}.pkl"), "rb"))
        rcal = np.abs(y - oof)
        rows = []
        for e, (idx, p) in lp["preds"].items():
            Xq = X[idx]
            Xc = X
            Z = np.vstack([Xc, Xq])
            lab = np.r_[np.zeros(len(Xc)), np.ones(len(Xq))]
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced"))
            clf.fit(Z, lab)
            pq = clf.predict_proba(Xq)[:, 1]
            pc = clf.predict_proba(Xc)[:, 1]
            w = pc / np.clip(1 - pc, 1e-6, None)
            w = np.clip(w, None, np.quantile(w, CLIP_Q))
            qw = wquantile(rcal, w)
            rq = np.abs(lp["y"][idx] - p)
            rows.append({"element": e, "n": int(len(idx)), "q_weighted": qw,
                         "coverage": float(np.mean(rq <= qw)) if np.isfinite(qw) else 1.0,
                         "frac_inf": float(np.mean(lp["y"][idx] * 0 + (qw == np.inf))),
                         "w_ess": float(w.sum() ** 2 / np.sum(w ** 2))})
        out[key] = {"alpha": ALPHA, "per_element": rows,
                    "coverage_macro": float(np.mean([r["coverage"] for r in rows])),
                    "ess_median": float(np.median([r["w_ess"] for r in rows]))}
        print(f"{key}: weighted coverage macro {out[key]['coverage_macro']:.3f} "
              f"(median ESS {out[key]['ess_median']:.0f} of {len(rcal)})", flush=True)
        for r in rows[:5]:
            print("   ", r, flush=True)
    op = os.path.join(RESULTS, "qac.json")
    old = json.load(open(op)) if os.path.exists(op) else {}
    old.update(out); json.dump(old, open(op, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1:] or ["expt_gap", "steels", "phonons"])

