"""Append independently embedded, accession-verified proteins to the Track 2 ESM2 table."""
import argparse
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from feature_tables import checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "extra", "graph-extension", "hgnc", "fasta", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    graph = json.loads(args.graph_extension.read_text())
    hgnc = pd.read_csv(args.hgnc, sep="\t", dtype=str).fillna("")
    proteins = {}
    with args.fasta.open() as stream:
        for line in stream:
            if line.startswith(">sp|") and (match := re.search(r"\bGN=(\S+)", line)):
                proteins.setdefault(match.group(1), set()).add(line.split("|")[1])
    provenance = {}
    for target, row in graph.items():
        if target == "outputs":
            continue
        matches = hgnc.loc[hgnc.ensembl_gene_id == row["ensembl"]]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous HGNC match for {target}")
        hit = matches.iloc[0]
        if target not in {hit.symbol, *hit.prev_symbol.split("|")}:
            raise ValueError(f"Ambiguous target symbol for {target}")
        accessions = set(hit.uniprot_ids.split("|")) - {""}
        if not accessions:
            continue
        if len(accessions) != 1 or proteins.get(hit.symbol) != accessions:
            raise ValueError(f"FASTA and HGNC accessions disagree for {target}")
        provenance[target] = {"ensembl": row["ensembl"], "symbol": hit.symbol, "accession": accessions.pop()}
    base_meta = json.loads(Path(str(args.base) + ".json").read_text())
    extra_meta = json.loads(Path(str(args.extra) + ".json").read_text())
    if base_meta["sha256"] != checksum(args.base) or extra_meta["sha256"] != checksum(args.extra):
        raise ValueError("An ESM2 table checksum differs from its manifest")
    sources = [extra_meta]
    parent = base_meta
    while "base" in parent:
        sources.append(parent["extra"])
        parent = parent["base"]
    sources.append(parent["esm2_provenance"])
    fasta_sha = checksum(args.fasta)
    for source in sources:
        if (source["source"], source["model"], source["fasta_sha256"]) != (
            "compute", "esm2_t33_650M_UR50D", fasta_sha
        ):
            raise ValueError("ESM2 input, model, or origin differs between the two tables")
    with args.extra.open("rb") as stream:
        extra = pickle.load(stream)
    if set(extra) != {record["symbol"] for record in provenance.values()}:
        raise ValueError("Unexpected symbols in the independently computed extension")
    with np.load(args.base, allow_pickle=False) as base:
        names = base["genes"].tolist()
        vectors = base["embeddings"]
    if set(names) & set(provenance):
        raise ValueError("Extension would overwrite a base ESM2 entry")
    addition = np.stack([extra[record["symbol"]] for record in provenance.values()]).astype(np.float32)
    if addition.shape != (len(provenance), 1280) or not np.isfinite(addition).all() or not addition.any(axis=1).all():
        raise ValueError("Invalid ESM2 extension vector")
    tmp = args.output.with_suffix(".tmp.npz")
    np.savez(tmp, genes=np.array(names + list(provenance)), embeddings=np.concatenate((vectors, addition)))
    os.replace(tmp, args.output)
    manifest = {"sha256": checksum(args.output), "genes": len(names) + len(provenance), "width": 1280,
                "added": provenance, "base": base_meta, "extra": extra_meta,
                "graph_extension_sha256": checksum(args.graph_extension), "hgnc_sha256": checksum(args.hgnc)}
    Path(str(args.output) + ".json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
