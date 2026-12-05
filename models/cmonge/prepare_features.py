"""Reproduce the upstream RDKit standardization over the complete reference SMILES table."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from cmonge.models.rdkit import rdkit_feats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    reference = pd.read_csv(args.upstream / "data/lincs_trapnell.smiles")
    drugs = pd.read_csv(args.upstream / "data/trapnell_drugs_smiles.csv").set_index("drug")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        descriptors = list(pool.map(rdkit_feats, reference["smiles"], chunksize=16))
    values = np.asarray(descriptors, dtype=np.float64)[:, 1:]
    values[~np.isfinite(values)] = 0
    std = values.std(axis=0, ddof=1)
    keep = std > 0.01
    normalized = (values[:, keep] - values[:, keep].mean(axis=0)) / std[keep]
    lookup = pd.DataFrame(normalized, index=reference["smiles"],
                          columns=[f"latent_{i+1}" for i in np.flatnonzero(keep)])
    names = {drug["canonical_label"]: ("TAK-901" if drug["label"] == "TAK901" else drug["label"])
             for drug in split["drugs"]}
    table = lookup.loc[drugs.loc[list(names.values()), "smile"]].copy()
    table.index = pd.Index(names, name="drug")
    if len(table) != 9 or not np.isfinite(table.values).all():
        raise ValueError("Missing or non-finite chemical descriptors")
    tmp = args.output.with_suffix(".tmp")
    table.to_csv(tmp)
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
