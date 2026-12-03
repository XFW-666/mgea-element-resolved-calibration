"""Main experiment: random CV, leave-one-element-out (LOEO), cluster holdout,
and the elemental-support response curve. Saves per-compound predictions."""
import os, sys, json, time, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, DATA, RESULTS
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, accuracy_score, roc_auc_score
from collections import Counter

MAX_LOEO = 20
MIN_GROUP = 30

def model(kind, seed=0):
    kw = dict(max_iter=200, learning_rate=0.10, max_leaf_nodes=31, min_samples_leaf=10,
              l2_regularization=1.0, random_state=seed)
    return HistGradientBoostingRegressor(**kw) if kind == "reg" else HistGradientBoostingClassifier(**kw)

def predict(m, X, kind):
    return m.predict(X) if kind == "reg" else m.predict_proba(X)[:, 1]

def score(kind, y, p):
    if kind == "reg":
        return {"MAE": float(mean_absolute_error(y, p))}
    return {"accuracy": float(accuracy_score((y > 0.5).astype(int), (p > 0.5).astype(int))),
            "AUC": float(roc_auc_score((y > 0.5).astype(int), p))}

def load(key):
    X = np.load(os.path.join(DATA, f"{key}_X.npy"))
    y = np.load(os.path.join(DATA, f"{key}_y.npy"))
    frac = np.load(os.path.join(DATA, f"{key}_frac.npy"))
    elems = pickle.load(open(os.path.join(DATA, f"{key}_elems.pkl"), "rb"))
    return X, y, frac, elems

def support_of(elems, train_idx):
    c = Counter(e for i in train_idx for e in set(elems[i]))
    sup = np.array([min([c.get(e, 0) for e in set(elems[i])]) if elems[i] else 0 for i in range(len(elems))])
    return sup, c

def run(key):
    cfg = TASKS[key]; kind = cfg["kind"]
    X, y, frac, elems = load(key)
    n = len(y); t0 = time.time()
    out = {"task": key, "kind": kind, "n": int(n), "n_features": int(X.shape[1]), "domain": cfg["domain"]}

    # ---------- A. random 5-fold OOF ----------
    oof = np.full(n, np.nan); sup_oof = np.full(n, -1, int); fold_id = np.full(n, -1, int)
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
        m = model(kind); m.fit(X[tr], y[tr])
        oof[te] = predict(m, X[te], kind)
        s, _ = support_of(elems, tr)
        sup_oof[te] = s[te]; fold_id[te] = f
    out["random"] = score(kind, y, oof)
    np.savez(os.path.join(RESULTS, f"pred_{key}.npz"), oof=oof, y=y, support=sup_oof, fold=fold_id)

    # ---------- B. LOEO ----------
    cnt = Counter(e for row in elems for e in set(row))
    cand = [e for e, c in cnt.most_common() if MIN_GROUP <= c <= 0.85 * n][:MAX_LOEO]
    loeo, preds_e = {}, {}
    for e in cand:
        mask = np.array([e in set(row) for row in elems]); tr = np.where(~mask)[0]
        if len(tr) < 100: continue
        m = model(kind); m.fit(X[tr], y[tr])
        p = predict(m, X[mask], kind)
        loeo[e] = {"n": int(mask.sum()), "freq": int(cnt[e]), **score(kind, y[mask], p)}
        preds_e[e] = (np.where(mask)[0], p)
    metric = "MAE" if kind == "reg" else "accuracy"
    macro = float(np.mean([v[metric] for v in loeo.values()]))
    idx = np.concatenate([v[0] for v in preds_e.values()]); pv = np.concatenate([v[1] for v in preds_e.values()])
    micro_scores = score(kind, y[idx], pv)
    out["loeo"] = {"macro": macro, "macro_all": loeo, "micro": micro_scores,
                   "inflation_macro": float(macro / out["random"][metric]),
                   "inflation_micro": float(micro_scores[metric] / out["random"][metric]),
                   "n_elements": len(loeo)}
    with open(os.path.join(RESULTS, f"loeo_pred_{key}.pkl"), "wb") as f:
        pickle.dump({"preds": preds_e, "y": y}, f)

    # ---------- C. cluster holdout ----------
    km = KMeans(n_clusters=8, random_state=0, n_init=10).fit(frac[:, :96])
    cl = km.labels_; cs = []
    for c in range(8):
        te = np.where(cl == c)[0]; tr = np.where(cl != c)[0]
        m = model(kind); m.fit(X[tr], y[tr]); cs.append(score(kind, y[te], predict(m, X[te], kind)))
    out["cluster"] = {"folds": cs, "macro": {k: float(np.mean([c[k] for c in cs])) for k in cs[0]},
                      "inflation": float(np.mean([c[metric] for c in cs]) / out["random"][metric])}

    # ---------- D. support response (random OOF) ----------
    bins = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 25), (26, 10**9)]
    labs = ["0", "1-2", "3-5", "6-10", "11-25", ">25"]
    out["support_curve"] = []
    for (lo, hi), lab in zip(bins, labs):
        mk = (sup_oof >= lo) & (sup_oof <= hi)
        if mk.sum() >= 20:
            out["support_curve"].append({"label": lab, "n": int(mk.sum()), **score(kind, y[mk], oof[mk])})

    print(f"{key}: random={out['random']} LOEO={macro:.4f}({out['loeo']['inflation_macro']:.2f}x,{len(loeo)} el) "
          f"cluster={out['cluster']['macro']} ({out['cluster']['inflation']:.2f}x) [{time.time()-t0:.0f}s]", flush=True)
    for c in out["support_curve"]: print("   ", c, flush=True)
    json.dump(out, open(os.path.join(RESULTS, f"main_{key}.json"), "w"), indent=2)
    return out

if __name__ == "__main__":
    keys = sys.argv[1:] or list(TASKS)
    run(keys[0])

