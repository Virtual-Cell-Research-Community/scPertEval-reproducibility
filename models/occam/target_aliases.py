"""Resolve uncovered frozen target proteins by Ensembl ID and an approved historical symbol."""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("view", "split", "hgnc", "base", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    targets = {p for fold in split["folds"] for p in fold["test"]}
    with np.load(args.base, allow_pickle=False) as base:
        missing = targets - set(base["genes"])
    data = ad.read_h5ad(args.view, backed="r")
    try:
        frozen = data.var.loc[sorted(missing), "ensembl_id"].astype(str)
    finally:
        data.file.close()
    hgnc = pd.read_csv(args.hgnc, sep="\t", dtype=str).fillna("")
    rows, current = {}, []
    for symbol, ensembl in frozen.items():
        hit = hgnc[hgnc.ensembl_gene_id == ensembl]
        if len(hit) != 1 or symbol not in hit.iloc[0].prev_symbol.split("|"):
            raise ValueError(f"No unique historical-symbol match for {symbol}, {ensembl}")
        current.append(hit.iloc[0].symbol)
        rows[symbol] = {"ensembl": ensembl}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "identities.json").write_text(json.dumps(rows, indent=2) + "\n")
    pd.DataFrame({"gene_name": current}).to_csv(args.out / "approved.csv", index=False)


if __name__ == "__main__":
    main()
