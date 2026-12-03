"""Conformal prediction under interpolation vs element holdout.
Global, support-stratified (Mondrian) and support-scaled conformal intervals."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, RESULTS

ALPHA = 0.10

def qhat(scores, alpha=ALPHA):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(k, n) - 1])

def main(keys):
    out = {}
    for key in keys:
        cfg = TASKS[key]
        if cfg["kind"] != "reg":
            continue
        d = np.load(os.path.join(RESULTS, f"pred_{key}.npz"))
        y, oof, sup = d["y"], d["oof"], d["support"]
        res = np.abs(y - oof)
        q = qhat(res)
        cover = float(np.mean(res <= q)); width = 2 * q

        # support-Mondrian: local quantile as a function of support
        edges = [0, 1, 3, 6, 11, 26, 10**9]
        labels = ["0", "1-2", "3-5", "6-10", "11-25", ">25"]
        mond = []
        for i in range(len(edges) - 1):
            m = (sup >= edges[i]) & (sup < edges[i + 1]) if i < len(edges) - 2 else (sup >= edges[i])
            if m.sum() < 30:
                continue
            # within-bin quantile (conditional calibration for this stratum)
            qs = qhat(res[m])
            mond.append({"bin": labels[i], "n": int(m.sum()), "q": qs,
                         "coverage": float(np.mean(res[m] <= qs)), "median_width": float(2 * qs)})

        # LOEO coverage with the same intervals
        lp = pickle.load(open(os.path.join(RESULTS, f"loeo_pred_{key}.pkl"), "rb"))
        per, allres = {}, []
        for e, (idx, p) in lp["preds"].items():
            r = np.abs(lp["y"][idx] - p)
            s_e = np.zeros(len(idx))                  # held-out element has support zero
            per[e] = {"n": int(len(idx)), "coverage": float(np.mean(r <= q)), "median_width": float(2 * q)}
            allres.append(r <= q)

        out[key] = {"alpha": ALPHA, "q90": q, "coverage_random": cover, "width_random": width,
                    "coverage_loeo_micro": float(np.mean(np.concatenate(allres))),
                    "coverage_loeo_elements_median": float(np.median([v["coverage"] for v in per.values()])),
                    "mondrian": mond, "loeo_per_element": per}
        print(f"{key}: q90={q:.3f} cov_rand={cover:.3f} cov_LOEO={out[key]['coverage_loeo_micro']:.3f} "
              f"width={width:.3f}", flush=True)
        for m in mond:
            print("   ", m, flush=True)
    json.dump(out, open(os.path.join(RESULTS, "conformal.json"), "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1:] or ["expt_gap", "steels"])
