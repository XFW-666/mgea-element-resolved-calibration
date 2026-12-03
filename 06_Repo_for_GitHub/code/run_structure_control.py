"""Structure-aware control: add coordination/bonding descriptors to the phonon model."""
import os, sys, json, pickle, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, DATA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from collections import Counter

def struct_features(s):
    from pymatgen.analysis.local_env import CrystalNN
    cnn = CrystalNN()
    try:
        cn = [cnn.get_cn(s, i) for i in range(len(s))]
        bl = []
        for i in range(len(s)):
            try:
                nn = cnn.get_nn_info(s, i)
                bl += [x["weight"] * s.get_distance(i, x["site_index"]) for x in nn]
            except Exception:
                pass
        cn = np.array(cn, float)
        bl = np.array(bl, float) if bl else np.array([0.0])
        return [cn.mean(), cn.std(), cn.min(), cn.max(), np.median(cn),
                bl.mean(), bl.std(), np.median(bl), len(bl) / len(s)]
    except Exception:
        return [np.nan] * 9

def main():
    df = pickle.load(open(os.path.join(DATA, "phonons.pkl"), "rb"))
    X = np.load(os.path.join(DATA, "phonons_X.npy"))
    y = np.load(os.path.join(DATA, "phonons_y.npy"))
    elems = pickle.load(open(os.path.join(DATA, "phonons_elems.pkl"), "rb"))
    p = os.path.join(DATA, "phonons_struct.npy")
    if os.path.exists(p):
        S = np.load(p)
    else:
        t0 = time.time(); S = []
        for i, s in enumerate(df["structure"]):
            S.append(struct_features(s))
            if (i + 1) % 200 == 0:
                print(i + 1, f"{time.time()-t0:.0f}s", flush=True)
        S = np.array(S, float); np.save(p, S)
    S = np.nan_to_num(S, nan=0.0)
    XS = np.hstack([X, S])
    n = len(y); cnt = Counter(e for row in elems for e in set(row))
    cand = [e for e, c in cnt.most_common() if 30 <= c <= .85 * n][:20]

    def run(Xm):
        oof = np.full(n, np.nan)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(Xm):
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=.10, max_leaf_nodes=31,
                                              min_samples_leaf=10, l2_regularization=1.0,
                                              random_state=0).fit(Xm[tr], y[tr])
            oof[te] = m.predict(Xm[te])
        rnd = mean_absolute_error(y, oof)
        lo = []
        for e in cand:
            mask = np.array([e in set(r) for r in elems]); tr = np.where(~mask)[0]
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=.10, max_leaf_nodes=31,
                                              min_samples_leaf=10, l2_regularization=1.0,
                                              random_state=0).fit(Xm[tr], y[tr])
            lo.append(mean_absolute_error(y[mask], m.predict(Xm[mask])))
        return float(rnd), float(np.mean(lo))

    r0, l0 = run(X)
    r1, l1 = run(XS)
    out = {"composition": {"random": r0, "loeo": l0, "ratio": l0 / r0},
           "composition_plus_structure": {"random": r1, "loeo": l1, "ratio": l1 / r1},
           "n_structure_features": int(S.shape[1])}
    print(out, flush=True)
    json.dump(out, open(os.path.join(RESULTS, "structure_control.json"), "w"), indent=2)

if __name__ == "__main__":
    main()
