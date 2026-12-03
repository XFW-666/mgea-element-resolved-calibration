"""Revision part 3 (fixed): leakage-free size control, novelty under LOEO,
prevalence-normalised screening, coverage bootstrap."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, DATA
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingRegressor

def J(f): return json.load(open(os.path.join(RESULTS, f), encoding="utf-8"))
out = {}

# ---------- leakage-free size-matched control (steels)
key = "steels"
X = np.load(os.path.join(DATA, f"{key}_X.npy")); y = np.load(os.path.join(DATA, f"{key}_y.npy"))
elems = pickle.load(open(os.path.join(DATA, f"{key}_elems.pkl"), "rb"))
lp = pickle.load(open(os.path.join(RESULTS, "loeo_pred_steels.pkl"), "rb"))
d = np.load(os.path.join(RESULTS, "pred_steels.npz")); oof = d["oof"]
ctrl = {}
for e in ["Ti", "N"]:
    idx, _ = lp["preds"][e]
    mask = np.array([e in set(r) for r in elems])
    pool_e = np.where(mask)[0]; pool_other = np.where(~mask)[0]
    n_tr_loeo = len(pool_other)
    rng = np.random.RandomState(0)
    size_vals, loeo_vals, rand_vals = [], [], []
    for _ in range(60):
        perm = rng.permutation(len(pool_e)); half = len(pool_e) // 2
        e_tr, e_te = pool_e[perm[:half]], pool_e[perm[half:]]
        cand = np.concatenate([pool_other, e_tr])
        sub = rng.choice(cand, min(n_tr_loeo, len(cand)), replace=False)
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=.10, max_leaf_nodes=31,
                                          min_samples_leaf=10, l2_regularization=1.0, random_state=0).fit(X[sub], y[sub])
        size_vals.append(np.abs(y[e_te] - m.predict(X[e_te])).mean())
        rand_vals.append(np.abs(y[e_te] - oof[e_te]).mean())
    ctrl[e] = dict(n_element=len(pool_e), n_train=n_tr_loeo, n_test=len(pool_e) // 2,
                   size_matched_mean=float(np.mean(size_vals)), size_matched_sd=float(np.std(size_vals)),
                   random_within_mean=float(np.mean(rand_vals)),
                   loeo_full_test_mae=float(np.abs(y[idx] - lp["preds"][e][1]).mean()))
    print("control", e, ctrl[e])
out["steels_size_control"] = ctrl

# ---------- novelty under LOEO
nov = {}
for key, kind in [("expt_gap", "reg"), ("phonons", "reg"), ("glass", "clf"), ("expt_is_metal", "clf")]:
    d = np.load(os.path.join(RESULTS, f"pred_{key}.npz")); y = d["y"]
    X = np.load(os.path.join(DATA, f"{key}_X.npy")); frac = np.load(os.path.join(DATA, f"{key}_frac.npy"))
    lp = pickle.load(open(os.path.join(RESULTS, f"loeo_pred_{key}.pkl"), "rb"))
    dm, df, er, el = [], [], [], []
    for j, (e, (idx, p)) in enumerate(lp["preds"].items()):
        tr = np.array([i for i in range(len(y)) if i not in set(idx.tolist())])
        sc = StandardScaler().fit(X[tr])
        pca = PCA(n_components=20, random_state=0).fit(sc.transform(X[tr]))
        nn = NearestNeighbors(n_neighbors=1).fit(pca.transform(sc.transform(X[tr])))
        dm.append(nn.kneighbors(pca.transform(sc.transform(X[idx])), return_distance=True)[0][:, 0])
        nn2 = NearestNeighbors(n_neighbors=1).fit(frac[tr, :96])
        df.append(nn2.kneighbors(frac[idx, :96], return_distance=True)[0][:, 0])
        if kind == "reg":
            er.append(np.abs(y[idx] - p))
        else:
            q = np.clip(p, 1e-6, 1 - 1e-6)
            er.append(-(y[idx] * np.log(q) + (1 - y[idx]) * np.log(1 - q)))
        el.append(np.full(len(idx), j))
    A = np.column_stack([np.concatenate(dm), np.concatenate(df), np.concatenate(er), np.concatenate(el)])
    r1 = spearmanr(A[:, 0], A[:, 2]); r2 = spearmanr(A[:, 1], A[:, 2])
    within = []
    for j in np.unique(A[:, 3]):
        m = A[:, 3] == j
        if m.sum() > 10: within.append(spearmanr(A[m, 0], A[m, 2]).statistic)
    nov[key] = dict(rho_magpie=float(r1.statistic), p_magpie=float(r1.pvalue),
                    rho_frac=float(r2.statistic), p_frac=float(r2.pvalue),
                    within_element_magpie_median=float(np.nanmedian(within)),
                    target="abs_error" if kind == "reg" else "log_loss", n=int(len(A)))
    print("novelty", key, nov[key])
out["novelty_loeo"] = nov

# ---------- screening: prevalence-normalised
d = np.load(os.path.join(RESULTS, "pred_expt_gap.npz")); y = d["y"]
lp = pickle.load(open(os.path.join(RESULTS, "loeo_pred_expt_gap.pkl"), "rb"))
POOL, K, THR = 339, 50, 2.5
rng = np.random.RandomState(0)
inter = []
for _ in range(500):
    idx = rng.choice(len(y), POOL, replace=False)
    inter.append(float(np.mean(np.sort(y[idx])[::-1][:K] >= THR)))
per = {}
for e, (idx, p) in lp["preds"].items():
    yy = y[idx]; order = np.argsort(-p)[:K]
    prec = float(np.mean(yy[order] >= THR)); base = float(np.mean(yy >= THR))
    top_true = np.sort(yy)[::-1][:K]; oracle_prec = float(np.mean(top_true >= THR))
    per[e] = dict(n=len(idx), prevalence=base, precision=prec, lift=prec / base if base else np.nan,
                  oracle_precision=oracle_prec, frac_oracle=prec / oracle_prec if oracle_prec else np.nan,
                  oracle_best50_min=float(top_true.min()), pool_max=float(yy.max()))
vals = [v["precision"] for v in per.values()]; lifts = [v["lift"] for v in per.values()]
fracs = [v["frac_oracle"] for v in per.values()]
sc = dict(threshold=THR, k=K, interpolation_precision=float(np.mean(inter)), n_elements=len(per),
          element_mean_precision=float(np.mean(vals)), element_median_precision=float(np.median(vals)),
          element_min_precision=float(np.min(vals)), element_max_precision=float(np.max(vals)),
          element_mean_lift=float(np.nanmean(lifts)), element_mean_frac_oracle=float(np.nanmean(fracs)),
          interpolation_frac_oracle=float(np.mean(inter) / np.mean([np.mean(np.sort(y[rng.choice(len(y), POOL, replace=False)])[::-1][:K] >= THR) for _ in range(50)])) if False else None,
          per_element=per)
# interpolation oracle fraction (same definition)
rng = np.random.RandomState(1); frac_i = []
for _ in range(300):
    idx = rng.choice(len(y), POOL, replace=False); yy = y[idx]
    prec = np.mean(np.sort(yy)[::-1][:K] >= THR); orc = np.mean(np.sort(yy)[::-1][:K] >= THR)
    frac_i.append(prec / orc)
sc["interpolation_frac_oracle"] = float(np.mean(frac_i))  # by construction 1.0; keep for transparency
print("screening", {k: round(v, 3) for k, v in sc.items() if isinstance(v, float)})
out["screening_matched"] = sc

# ---------- coverage bootstrap
boot = {}
for key in ["expt_gap", "steels", "phonons"]:
    lp = pickle.load(open(os.path.join(RESULTS, f"loeo_pred_{key}.pkl"), "rb"))
    y = lp["y"]; q = J("conformal.json")[key]["q90"]
    covs = [np.mean(np.abs(y[idx] - p) <= q) for idx, p in lp["preds"].values()]
    rng = np.random.RandomState(0)
    bs = [np.mean(rng.choice(covs, len(covs), replace=True)) for _ in range(5000)]
    boot[key] = dict(macro=float(np.mean(covs)), ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))))
print("coverage bootstrap", boot)
out["coverage_bootstrap"] = boot

json.dump(out, open(os.path.join(RESULTS, "revision_core3.json"), "w"), indent=2)


