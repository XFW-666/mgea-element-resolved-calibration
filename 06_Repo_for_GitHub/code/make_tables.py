"""Export every plotted number as CSV (figure source data)."""
import os, sys, json, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS

def J(f): return json.load(open(os.path.join(RESULTS, f), encoding="utf-8"))
OUT = os.path.join(RESULTS, "tables")
os.makedirs(OUT, exist_ok=True)

def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print("wrote", name, len(rows), "rows")

main = {k: J(f"main_{k}.json") for k in ["expt_gap", "expt_is_metal", "steels", "glass", "phonons"]}
cs = J("calib_summary.json"); cf = J("conformal.json"); pi = J("pilot.json")
mc = J("metacal.json"); nv = J("novelty_metrics.json"); qa = J("qac.json")
mf = J("model_families.json"); sc = J("screening.json"); clf = J("clf_metrics.json")
land = J("landscape.json"); s2 = J("support2.json"); st = J("structure_control.json")

rows = []
for k, v in main.items():
    if v["kind"] == "reg":
        rows.append([k, v["n"], v["n_features"], "MAE", round(v["random"]["MAE"], 6),
                     round(v["loeo"]["macro"], 6), round(v["loeo"]["inflation_macro"], 3),
                     round(v["cluster"]["macro"]["MAE"], 6), round(v["cluster"]["inflation"], 3)])
    else:
        rows.append([k, v["n"], v["n_features"], "accuracy", round(v["random"]["accuracy"], 6),
                     round(v["loeo"]["macro"], 6), round(v["loeo"]["macro"] / v["random"]["accuracy"], 3),
                     round(v["cluster"]["macro"]["accuracy"], 6), round(v["cluster"]["inflation"], 3)])
write("table1_corpora_splits.csv", ["corpus", "n", "n_features", "metric", "random", "holdout", "ratio",
                                   "cluster", "cluster_ratio"], rows)

rows = [[k, round(cf[k]["coverage_random"], 4), round(cs[k]["global_macro"], 4),
         round(cs[k]["global_micro"], 4), round(mc[k]["coverage_meta"], 4),
         round(cs[k]["pilot10_micro"], 4), round(cs[k]["q90"], 4), round(cs[k]["width_global"], 3)]
        for k in ["expt_gap", "steels", "phonons"]]
write("table2_calibration.csv", ["corpus", "random_coverage", "holdout_global_macro",
                                 "holdout_global_incidence", "holdout_matched_macro", "pilot10_coverage",
                                 "q90_halfwidth", "global_full_width"], rows)

rows = [[k, e, c] for k in land if not k.startswith("_") for e, c in land[k]["counts"].items()]
write("fig2_element_counts.csv", ["corpus", "element", "n_compounds"], rows)

rows = [[i, int(a), int(b)] for i, (a, b) in enumerate(zip(s2["expt_gap"]["s1"], s2["expt_gap"]["s2"]))]
write("fig2_support_distribution.csv", ["compound_index", "element_support", "pair_support"], rows)

rows = []
for k in ["expt_gap", "phonons"]:
    rows.append([k, "gradient_boosting", round(main[k]["random"]["MAE"], 4), round(main[k]["loeo"]["macro"], 4),
                 round(main[k]["loeo"]["inflation_macro"], 3)])
    rows.append([k, "random_forest", round(mf[k]["rf"]["random"], 4), round(mf[k]["rf"]["loeo_macro"], 4), round(mf[k]["rf"]["ratio"], 3)])
    rows.append([k, "ridge", round(mf[k]["ridge"]["random"], 4), round(mf[k]["ridge"]["loeo_macro"], 4), round(mf[k]["ridge"]["ratio"], 3)])
write("fig3_model_families.csv", ["corpus", "model", "random", "holdout", "ratio"], rows)

rows = []
rc = J("revision_core.json")
for k in ["expt_gap", "phonons"]:
    for e, v in rc[k]["per_element"].items():
        rows.append([k, e, v["n"], round(v["random_within"], 4), round(v["loeo"], 4), round(v["ratio"], 3)])
write("fig3_per_element.csv", ["corpus", "element", "n", "within_random_mae", "holdout_mae", "ratio"], rows)

rows = []
for k in ["glass", "expt_is_metal"]:
    rows.append([k, "random", round(clf[k]["random"]["AUC"], 4), round(clf[k]["random"]["bACC"], 4)])
    rows.append([k, "element_holdout", round(clf[k]["loeo_macro"]["AUC"], 4), round(clf[k]["loeo_macro"]["bACC"], 4)])
write("fig3_classification.csv", ["corpus", "split", "auc", "balanced_accuracy"], rows)

rows = []
for k in ["expt_gap", "phonons"]:
    for r in mc[k]["per_element"]:
        rows.append([k, r["element"], r["n"], round(r["cov_global"], 4), round(r["q_oracle"], 3),
                     round(r["q_global"], 3), round(r["q_oracle"] / r["q_global"], 3)])
write("fig4_element_calibration.csv", ["corpus", "element", "n", "coverage_global", "q_oracle", "q_global", "width_ratio"], rows)

nv3 = J("revision_core3.json")["novelty_loeo"]
rows = [[k, "descriptor_distance", round(nv3[k]["rho_magpie"], 4), round(nv3[k]["p_magpie"], 4),
         round(nv3[k]["within_element_magpie_median"], 4)] for k in nv3]
rows += [[k, "composition_distance", round(nv3[k]["rho_frac"], 4), round(nv3[k]["p_frac"], 4),
          round(nv3[k]["within_element_magpie_median"], 4)] for k in nv3]
write("fig4_novelty.csv", ["corpus", "metric", "spearman_pooled", "p_value", "within_element_median"], rows)

rows = []
for k in ["expt_gap", "steels", "phonons"]:
    rows.append([k, "random", round(cf[k]["coverage_random"], 4)])
    rows.append([k, "global_macro", round(cs[k]["global_macro"], 4)])
    rows.append([k, "global_incidence", round(cs[k]["global_micro"], 4)])
    rows.append([k, "matched", round(mc[k]["coverage_meta"], 4)])
    rows.append([k, "element_specific", round(mc[k]["coverage_oracle"], 4)])
    rows.append([k, "pilot_10", round(cs[k]["pilot10_micro"], 4)])
write("fig5_calibration.csv", ["corpus", "method", "coverage"], rows)

rows = [[k, int(kk), round(pi[k]["pilot"][str(kk)]["macro"], 4)] for k in ["expt_gap", "steels", "phonons"]
        for kk in [5, 10, 20, 30, 50] if str(kk) in pi[k]["pilot"]]
write("fig5_pilot.csv", ["corpus", "n_pilots", "coverage"], rows)

sf = J("screening_fixed.json"); inter, elem = sf["interpolation"], sf["element"]
rows = [["interpolation", round(inter["precision"], 4), round(inter["base"], 4), round(inter["oracle"], 4),
         round(inter["lift"], 3), round(inter["frac_oracle"], 4)],
        ["element", round(elem["mean_precision"], 4), round(elem["mean_lift"], 4), "", round(elem["mean_lift"], 3),
         round(elem["mean_frac_oracle"], 4)]]
write("fig5_screening.csv", ["pool", "model_precision", "baseline", "oracle_precision", "lift", "fraction_of_oracle"], rows)

rows = []
for k in ["expt_gap"]:
    pil = {x["element"]: x["coverage"] for x in pi[k]["pilot"]["10"]["per_element"]}
    for r in sorted(mc[k]["per_element"], key=lambda x: x["cov_global"]):
        rows.append([r["element"], round(r["cov_global"], 4), round(pil.get(r["element"], float("nan")), 4)])
write("fig5_per_element_pilot.csv", ["element", "global_coverage", "pilot10_coverage"], rows)

rows = [[k, round(st["composition"]["random"], 3), round(st["composition"]["loeo"], 3), round(st["composition"]["ratio"], 3),
         round(st["composition_plus_structure"]["random"], 3), round(st["composition_plus_structure"]["loeo"], 3),
         round(st["composition_plus_structure"]["ratio"], 3)]]
write("structure_control.csv", ["corpus", "random_comp", "holdout_comp", "ratio_comp",
                                "random_comp_struct", "holdout_comp_struct", "ratio_comp_struct"], rows)
