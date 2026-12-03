"""Classification metrics for holdout protocols: AUC and balanced accuracy."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, RESULTS
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

out = {}
for key in ["glass", "expt_is_metal"]:
    d = np.load(os.path.join(RESULTS, f"pred_{key}.npz"))
    y, oof = d["y"], d["oof"]
    yb = (y > .5).astype(int)
    rnd = {"AUC": float(roc_auc_score(yb, oof)), "bACC": float(balanced_accuracy_score(yb, (oof > .5).astype(int)))}
    lp = pickle.load(open(os.path.join(RESULTS, f"loeo_pred_{key}.pkl"), "rb"))
    aucs, baccs, per = [], [], {}
    for e, (idx, p) in lp["preds"].items():
        yy = (lp["y"][idx] > .5).astype(int)
        if len(np.unique(yy)) < 2: continue
        a = float(roc_auc_score(yy, p)); b = float(balanced_accuracy_score(yy, (p > .5).astype(int)))
        aucs.append(a); baccs.append(b); per[e] = {"AUC": a, "bACC": b, "n": int(len(idx)), "pos": float(yy.mean())}
    yy = np.concatenate([(lp["y"][idx] > .5).astype(int) for idx, _ in lp["preds"].values()])
    pp = np.concatenate([p for _, p in lp["preds"].values()])
    micro = {"AUC": float(roc_auc_score(yy, pp)), "bACC": float(balanced_accuracy_score(yy, (pp > .5).astype(int)))}
    out[key] = {"random": rnd, "loeo_macro": {"AUC": float(np.mean(aucs)), "bACC": float(np.mean(baccs))},
                "loeo_micro": micro, "per_element": per}
    print(key, "random", rnd, "LOEO macro", out[key]["loeo_macro"], "micro", micro, flush=True)
json.dump(out, open(os.path.join(RESULTS, "clf_metrics.json"), "w"), indent=2)
