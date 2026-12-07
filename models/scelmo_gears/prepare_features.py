"""Align the published scELMo gene vectors and GEARS GO graph to the frozen panel."""
import argparse
import hashlib
import pickle
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["view","features","gears","output"]:
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    with args.features.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == "5ae51808e26d33f8a4bce5e48e05e2e733c21ee3b38f733d68816b8709267f36"
        f.seek(0)
        table = pickle.load(f)
    with h5py.File(args.view) as f:
        genes = f["var/gene_name"].asstr()[:].astype(str)
    emb = np.zeros((len(genes),1536),dtype=np.float32)
    for i,g in enumerate(genes):
        if g in table:
            emb[i] = np.asarray(table[g]).reshape(1536)
    if np.count_nonzero(emb.any(axis=1)) != 8276 or not np.isfinite(emb).all():
        raise ValueError("Unexpected external gene coverage")
    with (args.gears/"gene2go_all.pkl").open("rb") as f:
        go = pickle.load(f)
    with (args.gears/"essential_all_data_pert_genes.pkl").open("rb") as f:
        names = np.unique([g for g in pickle.load(f) if g in go])
    frame = pd.read_csv(args.gears/"go_essential_all/go_essential_all.csv")
    frame = frame.sort_values("importance",ascending=False,kind="stable").groupby("target",sort=False).head(21)
    idx = pd.Index(names)
    si, ti = idx.get_indexer(frame.source),idx.get_indexer(frame.target)
    keep = (si>=0)&(ti>=0)
    np.savez(args.output,genes=genes,emb=emb,pert_names=names,
             edges=np.stack([si[keep],ti[keep]]),weights=frame.importance.to_numpy(np.float32)[keep])
    print("scELMo coverage",emb.shape,len(names),sum(keep))


if __name__ == "__main__":
    main()
