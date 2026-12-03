"""How many pilot measurements on a new chemistry are needed to restore 90%
interval coverage? Subsample the held-out element's residuals as a calibration set."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, RESULTS

KS = [5, 10, 20, 30, 50, 100]
REPEATS = 200
ALPHA = 0.10

def qhat(x, alpha=ALPHA):
    n = len(x); k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(x)[min(k, n) - 1])

def main(keys):
    out = {}
    for key in keys:
        if TASKS[key]["kind"] != "reg": continue
        d = np.load(os.path.join(RESULTS, f"pred_{key}.npz"))
        q_glob = qhat(np.abs(d["y"] - d["oof"]))
        lp = pickle.load(open(os.path.join(RESULTS, f"loeo_pred_{key}.pkl"), "rb"))
        rows = {}
        for k in KS:
            covs = []
            for e, (idx, p) in lp["preds"].items():
                r = np.abs(lp["y"][idx] - p)
                if len(r) < 3 * k: continue
                rng = np.random.RandomState(0)
                cs = []
                for _ in range(REPEATS):
                    perm = rng.permutation(len(r)); cal, test = r[perm[:k]], r[perm[k:]]
                    q = qhat(cal)
                    cs.append(np.mean(test <= q))
                covs.append({"element": e, "n": int(len(r)), "coverage": float(np.mean(cs))})
            rows[k] = {"macro": float(np.mean([c["coverage"] for c in covs])) if covs else None,
                       "n_elements": len(covs), "per_element": covs}
        base = float(np.mean([np.mean(np.abs(lp["y"][idx] - p) <= q_glob) for idx, p in lp["preds"].values()]))
        out[key] = {"q_global": q_glob, "coverage_global": base,
                    "pilot": {str(k): v for k, v in rows.items()}}
        print(f"{key}: global={base:.3f} | " + " ".join(f"k={k}:{v['macro']:.3f}" for k, v in rows.items() if v['macro']), flush=True)
    op = os.path.join(RESULTS, "pilot.json")
    old = json.load(open(op)) if os.path.exists(op) else {}
    old.update(out); json.dump(old, open(op, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1:] or ["expt_gap", "steels", "phonons"])
