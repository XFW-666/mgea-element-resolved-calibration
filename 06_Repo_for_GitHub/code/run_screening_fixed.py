"""Screening with the interpolation pool ranked by the model (fix)."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS

THR, K, POOL = 2.5, 50, 339
d = np.load(os.path.join(RESULTS, "pred_expt_gap.npz")); y, oof = d["y"], d["oof"]
lp = pickle.load(open(os.path.join(RESULTS, "loeo_pred_expt_gap.pkl"), "rb"))
rng = np.random.RandomState(0)

def metrics(yy, pp):
    order = np.argsort(-pp)[:K]
    prec = float(np.mean(yy[order] >= THR)); base = float(np.mean(yy >= THR))
    top = np.sort(yy)[::-1][:K]
    orc = float(np.mean(top >= THR))
    return dict(precision=prec, base=base, lift=prec / base if base else np.nan,
                oracle=orc, frac_oracle=prec / orc if orc else np.nan,
                best_in_top50=float(np.max(yy[order])), oracle_best50=float(top.min()))

inter = []
for _ in range(1000):
    idx = rng.choice(len(y), POOL, replace=False)
    inter.append(metrics(y[idx], oof[idx]))
agg = {k: float(np.mean([m[k] for m in inter])) for k in inter[0]}
agg["ci_precision"] = (float(np.percentile([m["precision"] for m in inter], 2.5)),
                       float(np.percentile([m["precision"] for m in inter], 97.5)))
print("interpolation", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in agg.items()})

per = {}
for e, (idx, p) in lp["preds"].items():
    per[e] = metrics(y[idx], p); per[e]["n"] = int(len(idx))
vals = [v["precision"] for v in per.values()]; fracs = [v["frac_oracle"] for v in per.values()]
lifts = [v["lift"] for v in per.values()]
agg_e = dict(mean_precision=float(np.mean(vals)), median_precision=float(np.median(vals)),
             min_precision=float(np.min(vals)), max_precision=float(np.max(vals)),
             mean_lift=float(np.nanmean(lifts)), mean_frac_oracle=float(np.nanmean(fracs)),
             median_frac_oracle=float(np.median(fracs)), n_elements=len(per))
print("element", {k: round(v, 3) for k, v in agg_e.items()})
json.dump(dict(threshold=THR, k=K, pool_size=POOL, interpolation=agg, element=agg_e, per_element=per),
          open(os.path.join(RESULTS, "screening_fixed.json"), "w"), indent=2)
