"""Shared utilities: data loading, featurization, models, splits."""
import os, json, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
for d in (DATA, RESULTS, FIG):
    os.makedirs(d, exist_ok=True)

TASKS = {
    "expt_gap":        dict(dataset="matbench_expt_gap",      target="gap expt",    kind="reg",  domain="experimental", struct=False),
    "expt_is_metal":   dict(dataset="matbench_expt_is_metal", target="is_metal",    kind="clf",  domain="experimental", struct=False),
    "steels":          dict(dataset="matbench_steels",        target="yield strength", kind="reg", domain="experimental", struct=False),
    "glass":           dict(dataset="matbench_glass",         target="gfa",         kind="clf",  domain="experimental", struct=False),
    "dielectric":      dict(dataset="matbench_dielectric",    target="n",           kind="reg",  domain="DFT",          struct=True),
    "phonons":         dict(dataset="matbench_phonons",       target="last phdos peak", kind="reg", domain="DFT",      struct=True),
}

def load_task(key, cache=True):
    """Load a task, cache as parquet/pickle in data/."""
    import pickle
    p = os.path.join(DATA, f"{key}.pkl")
    if cache and os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    from matminer.datasets import load_dataset
    cfg = TASKS[key]
    df = load_dataset(cfg["dataset"])
    df = df.rename(columns={cfg["target"]: "y"})
    if "composition" not in df.columns and "structure" in df.columns:
        df["composition"] = [s.composition for s in df["structure"]]
    keep = ["composition", "y"] + (["structure"] if cfg["struct"] else [])
    df = df[keep].copy()
    df["y"] = pd.to_numeric(df["y"], errors="coerce").astype(float)
    df = df.dropna(subset=["y"]).reset_index(drop=True)
    with open(p, "wb") as f:
        pickle.dump(df, f)
    return df
