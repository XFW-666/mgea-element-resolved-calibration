"""Meta-calibration: set interval width for a new chemistry from the leave-one-
element-out errors observed on the other elements (leave-one-element-out at the
meta level). Evaluated against global split-conformal calibration."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, RESULTS

ALPHA = 0.10

def qhat(x, alpha=ALPHA):
    n = len(x); k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(x)[min(k, n) - 1])

def main(keys):
    out = {}
    for key in keys:
        if TASKS[key]["kind"] != "reg": continue
        d = np.load(os.path.join(RESULTS, f"pred_{key}.npz"))
        y, oof = d["y"], d["oof"]
        q_glob = qhat(np.abs(y - oof))
        lp = pickle.load(open(os.path.join(RESULTS, f"loeo_pred_{key}.pkl"), "rb"))
        per = {}
        for e, (idx, p) in lp["preds"].items():
            per[e] = np.abs(lp["y"][idx] - p)
        q_e = {e: qhat(r) for e, r in per.items()}          # oracle per-element quantile
        rows = []
        for e, r in per.items():
            others = [q_e[f] for f in per if f != e]
            q_meta = float(np.median(others))                # meta-calibrated width
            rows.append({"element": e, "n": int(len(r)),
                         "cov_global": float(np.mean(r <= q_glob)),
                         "cov_meta": float(np.mean(r <= q_meta)),
                         "cov_oracle": float(np.mean(r <= q_e[e])),
                         "q_global": q_glob, "q_meta": q_meta, "q_oracle": q_e[e]})
        cov_g = float(np.mean([x["cov_global"] for x in rows]))
        cov_m = float(np.mean([x["cov_meta"] for x in rows]))
        cov_o = float(np.mean([x["cov_oracle"] for x in rows]))
        w_g = float(np.median([2 * x["q_global"] for x in rows]))
        w_m = float(np.median([2 * x["q_meta"] for x in rows]))
        out[key] = {"alpha": ALPHA, "coverage_global": cov_g, "coverage_meta": cov_m,
                    "coverage_oracle": cov_o, "width_global": w_g, "width_meta": w_m,
                    "inflation_factor_median": float(np.median([x["q_meta"] / x["q_global"] for x in rows])),
                    "per_element": rows}
        print(f"{key}: coverage global={cov_g:.3f} meta={cov_m:.3f} oracle={cov_o:.3f} | "
              f"median width {w_g:.3f} -> {w_m:.3f} (x{out[key]['inflation_factor_median']:.2f})", flush=True)
        for x in rows[:6]: print("   ", x, flush=True)
    op = os.path.join(RESULTS, "metacal.json")
    old = json.load(open(op)) if os.path.exists(op) else {}
    old.update(out); json.dump(old, open(op, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1:] or ["expt_gap", "steels", "phonons"])
