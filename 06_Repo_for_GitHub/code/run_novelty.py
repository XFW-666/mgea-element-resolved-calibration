"""Head-to-head: which novelty metric predicts out-of-fold error?
Element support, pair support, composition-space distance, Magpie-PCA distance."""
import os, sys, json, pickle, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, DATA, RESULTS
from collections import Counter
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

def pairs_of(row):
    s = sorted(set(row)); return list(itertools.combinations(s, 2)) if len(s) > 1 else [(s[0], s[0])]

def main(keys):
    out = {}
    for key in keys:
        d = np.load(os.path.join(RESULTS, f"pred_{key}.npz"))
        y, oof, fold = d["y"], d["oof"], d["fold"]
        elems = pickle.load(open(os.path.join(DATA, f"{key}_elems.pkl"), "rb"))
        X = np.load(os.path.join(DATA, f"{key}_X.npy"))
        frac = np.load(os.path.join(DATA, f"{key}_frac.npy"))
        err = np.abs(y - oof)
        n = len(y)
        s1 = np.zeros(n, int); s2 = np.zeros(n, int)
        dfrac = np.zeros(n); dmag = np.zeros(n)
        for f in range(fold.max() + 1):
            tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
            c1 = Counter(e for i in tr for e in set(elems[i]))
            c2 = Counter(p for i in tr for p in pairs_of(elems[i]))
            for i in te:
                s1[i] = min(c1[e] for e in set(elems[i]))
                s2[i] = min(c2[p] for p in pairs_of(elems[i]))
            # composition-fraction space
            nn = NearestNeighbors(n_neighbors=1).fit(frac[tr, :96])
            dfrac[te] = nn.kneighbors(frac[te, :96], return_distance=True)[0][:, 0]
            # standardized Magpie PCA space
            sc = StandardScaler().fit(X[tr]); Ztr = sc.transform(X[tr]); Zte = sc.transform(X[te])
            p = PCA(n_components=20, random_state=0).fit(Ztr)
            nn2 = NearestNeighbors(n_neighbors=1).fit(p.transform(Ztr))
            dmag[te] = nn2.kneighbors(p.transform(Zte), return_distance=True)[0][:, 0]
        m = ~np.isnan(oof)
        corr = {k: float(spearmanr(v[m], err[m]).statistic) for k, v in
                dict(s1=s1, s2=s2, d_frac=dfrac, d_magpie=dmag).items()}
        # error by distance quintile
        q = np.quantile(dmag[m], [0, .2, .4, .6, .8, 1.0])
        bins = []
        for i in range(5):
            mk = m & (dmag >= q[i]) & (dmag <= q[i + 1] if i == 4 else dmag < q[i + 1])
            if mk.sum() > 20:
                bins.append({"q": i + 1, "n": int(mk.sum()), "mae": float(err[mk].mean()),
                             "d_lo": float(q[i]), "d_hi": float(q[i + 1])})
        out[key] = {"n": int(m.sum()), "spearman": corr, "dist_bins": bins}
        print(f"{key}: " + " ".join(f"{k}={v:+.3f}" for k, v in corr.items()), flush=True)
        for b in bins: print("   ", b, flush=True)
    op = os.path.join(RESULTS, "novelty_metrics.json")
    old = json.load(open(op)) if os.path.exists(op) else {}
    old.update(out); json.dump(old, open(op, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1:] or ["expt_gap", "steels", "glass", "expt_is_metal", "phonons"])
