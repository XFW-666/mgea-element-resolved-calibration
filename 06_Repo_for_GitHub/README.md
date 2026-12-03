# Data and code for "Random splits do not certify new chemistry: element-resolved calibration and its limits in materials property models"

This archive contains the derived data, per-record predictions, analysis code and figure source data
for the manuscript. Every number in the paper and in the figures can be regenerated from these files.

Authors: Fangwei Xue, Shengran Zhao, Qingyu Zhang, Shiguan Xu, Minghui Gao, Peilin Han.
Corresponding author: Peilin Han (4124640044@email.sdfmu.edu.cn).
Funding: none. Conflict of interest: none.

## 1. What the study does

The study asks how far random-split cross-validation transfers to new chemistry. It uses five public
Matbench v0.1 corpora (experimental band gap, experimental metallicity, steel yield strength,
glass-forming ability, and a DFT phonon benchmark), evaluates models under random, leave-one-element-out
and cluster-holdout splits, and studies the coverage of conformal prediction intervals. It also reports a
model-based wide-gap screening campaign and a structure-augmented control on the phonon corpus.

## 2. Data provenance

- All five corpora are Matbench v0.1 benchmarks, obtained through matminer (`matminer.datasets.load_dataset`).
- Matbench: Dunn et al., *npj Computational Materials* 6, 138 (2020), DOI 10.1038/s41524-020-00406-3.
- matminer: Ward et al., *Computational Materials Science* 152, 60-69 (2018), DOI 10.1016/j.commatsci.2018.05.018.
- The underlying records originate from the Materials Project and from curated experimental compilations;
  see the Matbench paper for the original sources.
- No records were added, removed or relabelled. The raw cached dataframes are provided in `data/`.

## 3. Contents

```
data/                  cached Matbench dataframes, featurized matrices, targets, element lists
results/               all metrics (JSON) and per-record predictions (NPZ/PKL)
results/tables/        figure source data (CSV, one file per panel)
code/                  analysis pipeline (Python)
figures/               the six main-text figures (PNG, 600 dpi)
requirements.txt       pinned Python dependencies
```

### Figure source data

| Figure | File |
|---|---|
| Fig. 2a-c | `results/tables/fig2_element_counts.csv` |
| Fig. 2d | `results/tables/fig2_support_distribution.csv` |
| Fig. 3a | `results/tables/fig3_model_families.csv` |
| Fig. 3b | `results/tables/fig3_classification.csv` |
| Fig. 3c | `results/tables/fig3_per_element.csv` |
| Fig. 3d | `results/loeo_pred_expt_gap.pkl` |
| Fig. 4a-c | `results/tables/fig4_element_calibration.csv` |
| Fig. 4d | `results/tables/fig4_novelty.csv` (LOEO novelty) |
| Fig. 5a | `results/tables/fig5_calibration.csv` |
| Fig. 5b | `results/tables/fig5_pilot.csv` |
| Fig. 5c | `results/tables/fig5_per_element_pilot.csv` |
| Fig. 5d | `results/tables/fig5_screening.csv` |
| Table 1 | `results/tables/table1_corpora_splits.csv` |
| Table 2 | `results/tables/table2_calibration.csv` |
| Structure control | `results/tables/structure_control.csv` |

Figures 1 and 6 are schematic illustrations and have no underlying measurements.

## 4. Reproducing the results

```bash
pip install -r requirements.txt

# 1. featurize (writes data/features/)
python code/featurize.py expt_gap expt_is_metal steels glass phonons

# 2. main splits (one corpus per call; ~1-3 min each)
python code/run_main.py expt_gap
python code/run_main.py expt_is_metal
python code/run_main.py steels
python code/run_main.py glass
python code/run_main.py phonons

# 3. derived analyses
python code/run_landscape.py
python code/run_support2.py
python code/run_conformal.py
python code/run_pilot.py
python code/run_metacal.py
python code/run_qac.py
python code/run_model_families.py
python code/run_structure_control.py
python code/run_clf_metrics.py
python code/run_calib_summary.py
python code/run_screening_fixed.py
python code/revision_part3.py
python code/make_metadata.py
python code/make_tables.py

# 4. figures
python code/figs_main_v2.py      # Fig. 2
python code/figs_revision.py     # Figs. 3-5
python code/figs_concept_v3.py   # Fig. 1
python code/figs_concept_v5.py   # Fig. 6
```

All random seeds are fixed at zero. The models are histogram-based gradient-boosted trees
(scikit-learn) with 200 iterations, learning rate 0.10 and 31 leaves. The random-forest control uses
150 trees. The leave-one-element-out protocol holds out every compound containing a given element.

Typical runtime on a single workstation: about 25 minutes for the full pipeline, dominated by
featurization and the leave-one-element-out fits.

## 5. License

- Code: MIT (`LICENSE`).
- Derived data, predictions and tables: CC BY 4.0 (`LICENSE-DATA`).
- The underlying Matbench datasets are distributed under CC BY 4.0; please cite Matbench in addition
  to this archive.

## 6. Citation

If you use these files, please cite the article and this archive:

- Article: [authors, title, journal, year, DOI]
- Archive: [authors], Zenodo, DOI 10.5281/zenodo.XXXXXXX

See `CITATION.cff` for machine-readable metadata.

## 7. Data availability statement (for the manuscript)

> All datasets are public Matbench v0.1 benchmarks. Derived features, per-record predictions, all
> metrics and figure source data are archived at Zenodo (DOI: 10.5281/zenodo.XXXXXXX). The analysis
> code is available at GitHub (URL) and in the same archive.
