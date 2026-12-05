"""Append verified STRING 11.5 features for three Track 2 perturbations."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlencode

import anndata as ad
import pandas as pd
import requests

from audit_assets import GRAPH_SHA256, checksum

# Verified targets in all four screens, identified by stable IDs rather than synonyms.
TARGETS = {
    "ALG1L": ("ENSG00000189366", "9606.ENSP00000482705", "854e546a15f7012ad6a0a4c6c7b60e1f87671ff491ebbf856b3545611afc81dc"),
    "C14orf178": ("ENSG00000197734", "9606.ENSP00000348145", "047a1c5687ed10149e3ecad91272647372d5f1ab5b32be4aca759c889133d11e"),
    "CCDC144NL": ("ENSG00000205212", "9606.ENSP00000328054", "1cb29ce5e6da527e6ff4e2a68193216101ab4884517ab04641e27fee686eb291"),
}


def extend_graph(source, view, output):
    master_path = source / "master_gene_set_sorted.csv"
    graph_path = source / "string/v11.5.parquet"
    for path in (master_path, graph_path):
        if checksum(path) != GRAPH_SHA256[str(path.relative_to(source))]:
            raise ValueError(f"Unexpected Occam input {path}")
    master = pd.read_csv(master_path)
    graph = pd.read_parquet(graph_path)
    if set(master.gene_id) != set(range(len(master))):
        raise ValueError("Expected contiguous, zero-based master gene IDs")
    data = ad.read_h5ad(view, backed="r")
    try:
        labels = data.obs[["model_perturbation", "context", "target_gene_ensembl"]].drop_duplicates()
    finally:
        data.file.close()
    vocabulary = set(master.gene_name)
    missing = set(labels.model_perturbation) - vocabulary - {"control"}
    if missing != set(TARGETS):
        raise ValueError(f"Unexpected missing frozen targets: {missing}")
    edges = []
    audit = {}
    for symbol, (gene_id, protein_id, expected_sha) in TARGETS.items():
        rows = labels[labels.model_perturbation == symbol]
        if rows.context.nunique() != 4 or set(rows.target_gene_ensembl) != {gene_id}:
            raise ValueError(f"Inconsistent guide target for {symbol}")
        params = dict(identifiers=gene_id, species=9606, required_score=0, limit=20000, network_type="functional")
        url = "https://version-11-5.string-db.org/api/tsv/interaction_partners?" + urlencode(params)
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected_sha:
            raise ValueError(f"Changed STRING 11.5 response for {symbol}")
        partners = pd.read_csv(io.BytesIO(response.content), sep="\t")
        if set(partners.stringId_A) != {protein_id} or set(partners.preferredName_A) != {symbol}:
            raise ValueError(f"STRING identity mismatch for {symbol}")
        weights = partners[partners.preferredName_B.isin(vocabulary)].groupby("preferredName_B").score.max()
        if weights.empty or not weights.between(0, 1, inclusive="right").all():
            raise ValueError(f"Missing positive interaction weights for {symbol}")
        for partner, score in weights.items():
            weight = int(round(1000 * score))
            edges.extend([(partner, symbol, weight), (symbol, partner, weight)])
        audit[symbol] = {"ensembl": gene_id, "string_id": protein_id, "neighbors": len(weights),
                         "sha256": expected_sha, "url": url}
    output.mkdir(parents=True, exist_ok=True)
    (output / "string").mkdir(exist_ok=True)
    updated = pd.concat([master, pd.DataFrame({"gene_id": range(len(master), len(master) + len(TARGETS)),
                                               "gene_name": list(TARGETS)})], ignore_index=True)
    updated.to_csv(output / master_path.name, index=False)
    extended = pd.concat([graph, pd.DataFrame(edges, columns=["regulator", "target", "weight"])], ignore_index=True)
    extended.to_parquet(output / "string/v11.5.parquet", index=False)
    go = output / "go"
    if not go.exists():
        go.symlink_to((source / "go").resolve(), target_is_directory=True)
    audit["outputs"] = {name: checksum(output / name) for name in (master_path.name, "string/v11.5.parquet")}
    (output / "extension.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", required=True, type=Path)
    parser.add_argument("--view", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    extend_graph(args.graphs, args.view, args.output)
