"""Metadata for the archive + weighted-ratio bootstrap CIs."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, DATA
from sklearn.cluster import KMeans

def J(f): return json.load(open(os.path.join(RESULTS, f), encoding="utf-8"))
r1 = J("revision_core.json"); r2 = J("revision_core2.json"); meta = {}
rng = np.random.RandomState(0)
for key in ["expt_gap", "steels", "phonons"]:
    pe = r1[key]["per_element"]; els = list(pe)
    ns = np.array([pe[e]["n"] for e in els], float)
    lo = np.array([pe[e]["loeo"] for e in els]); ra = np.array([pe[e]["random_within"] for e in els])
    bs = []
    for _ in range(5000):
        s = rng.choice(len(els), len(els), replace=True)
        bs.append(np.sum(ns[s] * lo[s]) / np.sum(ns[s] * ra[s]))
    ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    frac = np.load(os.path.join(DATA, f"{key}_frac.npy"))
    lab = KMeans(n_clusters=8, random_state=0, n_init=10).fit(frac[:, :96]).labels_
    sizes = [int(np.sum(lab == c)) for c in range(8)]
    meta[key] = dict(n=J(f"main_{key}.json")["n"], n_held_out=len(els),
                     weighted_ratio=float(r1[key]["weighted_ratio"]), weighted_ci=ci,
                     compound_ratio=float(r2[key]["compound_ratio"]),
                     cluster_sizes=sizes, cluster_weighted_inflation=float(r2[key]["cluster_weighted_inflation"]),
                     coverage_macro=float(r2[key]["coverage_macro"]),
                     coverage_incidence=float(r2[key]["coverage_incidence"]),
                     coverage_median=float(r2[key]["coverage_median"]),
                     coverage_matched=float(r2[key]["coverage_meta_macro"]),
                     coverage_oracle=float(r2[key]["coverage_oracle_macro"]),
                     pilot_widths=r2[key]["pilot_widths"],
                     pilot_n_elements={k: v["n_elements"] for k, v in r2[key]["pilot"].items()})
    print(key, meta[key]["weighted_ratio"], ci)
json.dump(meta, open(os.path.join(RESULTS, "metadata.json"), "w"), indent=2)
