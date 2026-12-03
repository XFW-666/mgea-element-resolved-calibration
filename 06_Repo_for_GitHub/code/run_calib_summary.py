"""One consistent calibration summary: micro-averaged coverage over elements."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS

def J(f): return json.load(open(os.path.join(RESULTS, f), encoding="utf-8"))

mc, pi, qa, cf = J("metacal.json"), J("pilot.json"), J("qac.json"), J("conformal.json")
out = {}
for k in ["expt_gap", "steels", "phonons"]:
    rows = mc[k]["per_element"]
    n = np.array([r["n"] for r in rows], float)
    g = np.array([r["cov_global"] for r in rows], float)
    q = np.array([r["coverage"] for r in qa[k]["per_element"]], float)
    pr = {x["element"]: x for x in pi[k]["pilot"]["10"]["per_element"]}
    idx = [i for i, r in enumerate(rows) if r["element"] in pr]
    nn = n[idx] - 10.0
    pp = np.array([pr[rows[i]["element"]]["coverage"] for i in idx])
    out[k] = {
        "global_micro": float(np.sum(n * g) / np.sum(n)),
        "qac_micro": float(np.sum(n * q) / np.sum(n)),
        "pilot10_micro": float(np.sum(nn * pp) / np.sum(nn)),
        "global_macro": float(np.mean(g)),
        "qac_macro": qa[k]["coverage_macro"],
        "pilot10_macro": pi[k]["pilot"]["10"]["macro"],
        "q90": cf[k]["q90"],
        "width_global": cf[k]["width_random"],
        "width_ratio_pilot": float(np.median([r["q_oracle"] / r["q_global"] for r in rows])),
        "n_elements": len(rows),
    }
    print(k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in out[k].items()})
json.dump(out, open(os.path.join(RESULTS, "calib_summary.json"), "w"), indent=2)
