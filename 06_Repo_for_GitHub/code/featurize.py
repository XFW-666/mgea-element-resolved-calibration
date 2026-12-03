"""Featurize all tasks once; cache X, y, element lists. Structure tasks get cell descriptors."""
import os, sys, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_task, TASKS, DATA
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty, Stoichiometry

def struct_feats(structure):
    lat = structure.lattice
    a, b, c = lat.abc
    al, be, ga = lat.angles
    return [len(structure), structure.volume, structure.volume / len(structure),
            structure.density, a, b, c, al, be, ga, lat.volume,
            len(set(str(s.specie) for s in structure))]

def main(keys):
    ep = ElementProperty.from_preset("magpie")
    st = Stoichiometry()
    for key in keys:
        t0 = time.time()
        df = load_task(key)
        comps = [Composition(str(x)) for x in df["composition"]]
        X1 = np.asarray(ep.featurize_many(comps, ignore_errors=True, pbar=False), float)
        X2 = np.asarray(st.featurize_many(comps, ignore_errors=True, pbar=False), float)
        blocks = [X1, X2]
        if TASKS[key]["struct"]:
            S = np.asarray([struct_feats(s) for s in df["structure"]], float)
            blocks.append(S)
        X = np.hstack(blocks)
        y = df["y"].values.astype(float)
        elems = [[el.symbol for el in comps[i].elements] for i in range(len(comps))]
        fracs = np.zeros((len(comps), 96), float)
        Z = {el.symbol: el.Z for el in comps[0].elements}
        for i, comp in enumerate(comps):
            for el, amt in comp.items():
                fracs[i, el.Z - 1] += amt / comp.num_atoms
        np.save(os.path.join(DATA, f"{key}_X.npy"), X)
        np.save(os.path.join(DATA, f"{key}_y.npy"), y)
        np.save(os.path.join(DATA, f"{key}_frac.npy"), fracs)
        with open(os.path.join(DATA, f"{key}_elems.pkl"), "wb") as f:
            pickle.dump(elems, f)
        print(f"{key}: X={X.shape} y={y.shape} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    keys = sys.argv[1:] or list(TASKS)
    main(keys)
