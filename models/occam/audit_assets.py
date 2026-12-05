"""Check the exact knowledge tables and output axes used by scratch Occam."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

GRAPH_SHA256 = {
    "master_gene_set_sorted.csv": "c62e4648a2a2e88d49b7d602a8a4147586dc7916b4f27df243e2903e2eb9533b",
    "go/go_essential_all.csv": "99622d9215462e7bbea99a5f6c0b1e86febfef9f57226269418053484fcb3f9f",
    "string/v11.5.parquet": "55d312f8d6186078eb00a7caf108ef731cd27aa08a5b48de59cd0333f0206404",
}
FEATURES = {
    "genept_full_occam_rhj_fewshot.pkl": (3072, "a93e1131beb9722228e32d847ebc6f19b0e6d77c3a0a8374b0552320624181c8"),
    "esm2_t33_650M_UR50D_occam_rhj_fewshot.pkl": (1280, "cb551710feaca63c77f4e0e008064a3f7a9e645a8900c45c082ab81867ed6a16"),
}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def graph_members(frame, master):
    source, target = next((a, b) for a, b in [("regulator", "target"), ("source", "target"),
                                               ("gene1", "gene2")] if a in frame and b in frame)
    weights = next(w for w in ["weight", "similarity", "importance", "normalized_iptm_conf", "iptm"] if w in frame)
    rows = frame[frame[source].isin(master) & frame[target].isin(master)]
    # Stable ties match upstream nlargest(20) per target. Self edges are
    # excluded from this coverage statistic after selecting neighbors.
    rows = rows.sort_values(weights, ascending=False, kind="stable").groupby(target).head(20)
    rows = rows[(rows[source] != rows[target]) & np.isfinite(rows[weights]) & (rows[weights] != 0)]
    return set(rows[source]) | set(rows[target])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--training-features", action="store_true",
                        help="Audit the independently sourced NPZ tables used for fitting")
    parser.add_argument("--view", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    if "test_context" in split["folds"][0]:
        targets = set(split["perturbations"])
        expected = 480, 6640
    else:
        targets = {g for f in split["folds"] for g in f["test"]}
        expected = 1352, 8563
    view = ad.read_h5ad(args.view, backed="r")
    try:
        if (len(targets), view.n_vars) != expected or not view.var_names.is_unique:
            raise ValueError(f"Expected {expected} unique targets and output genes")
        axis = list(view.var_names.astype(str))
    finally:
        view.file.close()
    graph_dir = args.assets / "graphs"
    checksums = {}
    for filename, reference in GRAPH_SHA256.items():
        checksums[filename] = checksum(graph_dir / filename)
        if checksums[filename] != reference:
            raise ValueError(f"Graph checksum mismatch for {filename}")
    master = set(pd.read_csv(graph_dir / "master_gene_set_sorted.csv").gene_name)
    coverage = {"master": master}
    coverage["GO"] = graph_members(pd.read_csv(graph_dir / "go/go_essential_all.csv"), master)
    coverage["STRING"] = graph_members(pd.read_parquet(graph_dir / "string/v11.5.parquet"), master)
    tables = FEATURES.copy()
    if args.training_features:
        tables = {}
        for filename, width in [("genept_v2_hgnc.npz", 3072), ("esm2_t33_650M_UR50D_track1.npz" if expected[0] == 1352 else "esm2_t33_650M_UR50D_uniprot.npz", 1280)]:
            sidecar = json.loads((args.assets / "assets" / (filename + ".json")).read_text())
            tables[filename] = (width, sidecar["sha256"])
    for filename, (width, reference) in tables.items():
        path = args.assets / "assets" / filename
        checksums[filename] = checksum(path)
        if checksums[filename] != reference:
            raise ValueError(f"Feature checksum mismatch for {filename}")
        if filename.endswith(".npz"):
            with np.load(path, allow_pickle=False) as data:
                genes, rows = data["genes"], data["embeddings"]
            if len(set(genes)) != len(genes) or rows.shape != (len(genes), width):
                raise ValueError(f"Malformed feature table {filename}")
            table = dict(zip(genes, rows))
        else:
            with path.open("rb") as stream:
                table = pickle.load(stream)
        coverage[filename] = {g for g in targets.intersection(table)
                              if np.shape(table[g]) == (width,) and np.all(np.isfinite(table[g]))
                              and np.any(table[g])}
    genuine = set().union(*(value for key, value in coverage.items() if key != "master"))
    coverage["usable_target"] = genuine & master
    report = {
        "output_gene_count": len(axis), "gene_axis_sha256": hashlib.sha256("\n".join(axis).encode()).hexdigest(),
        "target_count": len(targets), "sha256": checksums,
        "coverage": {k: {"present": len(targets & v), "missing": sorted(targets - v)} for k, v in coverage.items()},
    }
    print(json.dumps(report, indent=2))
    if targets - coverage["usable_target"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
