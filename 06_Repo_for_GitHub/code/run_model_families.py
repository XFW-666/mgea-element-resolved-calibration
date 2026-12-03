"""Model-agnosticism: does the holdout gap persist for other model families?"""
import os, sys, json, time
import numpy as np, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, DATA, RESULTS
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from collections import Counter

def mae(y, p): return float(mean_absolute_error(y, p))

def main(keys):
    out = {}
    for key in keys:
        X = np.load(os.path.join(DATA, f"{key}_X.npy")); y = np.load(os.path.join(DATA, f"{key}_y.npy"))
        elems = pickle.load(open(os.path.join(DATA, f"{key}_elems.pkl"), "rb"))
        n = len(y); cnt = Counter(e for row in elems for e in set(row))
        cand = [e for e, c in cnt.most_common() if 30 <= c <= .85 * n][:10]
        res = {}
        for name, make in [("ridge", lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                           ("rf", lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                                                n_jobs=1, random_state=0))]:
            t0 = time.time()
            oof = np.full(n, np.nan)
            for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
                m = make().fit(X[tr], y[tr]); oof[te] = m.predict(X[te])
            rnd = mae(y, oof)
            lo = []
            for e in cand:
                mask = np.array([e in set(r) for r in elems]); tr = np.where(~mask)[0]
                m = make().fit(X[tr], y[tr]); lo.append(mae(y[mask], m.predict(X[mask])))
            res[name] = {"random": rnd, "loeo_macro": float(np.mean(lo)), "ratio": float(np.mean(lo) / rnd),
                         "per_element": dict(zip(cand, [float(x) for x in lo]))}
            print(f"{key} {name}: random {rnd:.4g} loeo {res[name]['loeo_macro']:.4g} "
                  f"ratio {res[name]['ratio']:.2f} [{time.time()-t0:.0f}s]", flush=True)
        out[key] = res
    json.dump(out, open(os.path.join(RESULTS, "model_families.json"), "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1:] or ["expt_gap", "steels", "phonons"])

