"""Coverage landscape: element usage, concentration, and corpus-level support."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, DATA, RESULTS
from collections import Counter

def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.sum((np.arange(1, n + 1)) * x) / (n * x.sum())) - (n + 1) / n)

out = {}
for key, cfg in TASKS.items():
    p = os.path.join(DATA, f"{key}_elems.pkl")
    if not os.path.exists(p): continue
    elems = pickle.load(open(p, "rb"))
    c = Counter(e for row in elems for e in set(row))
    counts = np.array(list(c.values()))
    sup = np.array([min(c[e] for e in set(row)) if row else 0 for row in elems])
    out[key] = {
        "n": len(elems), "n_elements": int(len(c)), "counts": dict(c.most_common()),
        "gini": gini(counts),
        "frac_elements_ge10": float(np.mean(counts >= 10)),
        "frac_elements_ge30": float(np.mean(counts >= 30)),
        "frac_records_with_rare_element": float(np.mean(sup < 10)),
        "frac_records_support0": float(np.mean(sup == 0)),
        "top10_share": float(np.sort(counts)[::-1][:10].sum() / counts.sum()),
    }
    print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[key].items() if k != "counts"}, flush=True)

# pooled experimental
pool = Counter(); n_rec = 0
for key in ["expt_gap", "expt_is_metal", "steels", "glass"]:
    p = os.path.join(DATA, f"{key}_elems.pkl")
    if not os.path.exists(p): continue
    for row in pickle.load(open(p, "rb")):
        n_rec += 1
        for e in set(row): pool[e] += 1
out["_pooled_experimental"] = {"n_records": n_rec, "n_elements": len(pool), "counts": dict(pool.most_common()),
                               "gini": gini(list(pool.values()))}
json.dump(out, open(os.path.join(RESULTS, "landscape.json"), "w"), indent=2)
print("pooled", n_rec, len(pool), round(out["_pooled_experimental"]["gini"], 3))
