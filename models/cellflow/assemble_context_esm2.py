"""Assemble the Track 2 target table from the pinned ESM2 archive and verified extensions."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from Bio import SeqIO


BASE = "875c4597e52b1d8a61c4127567cf7065ccd08a56b6cdedcde2d3221b0cf8a98e"
WEIGHTS = "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"
REFERENCE = "ec6dd87a301181dc6783895b33bd8e3bc7cbe239426d7da4bfd2ededa63bff31"
HISTORICAL = "c7df0366dde8a1ec130208bc4fed73bb1dbc2ffd5bf02d8fb6a4f17fbdb9336d"
MODEL = "esm2_t33_650M_UR50D"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_extraction(path, fasta):
    info = json.loads(Path(str(path) + ".json").read_text())
    if (info["model"], info["source"], info["fasta_sha256"], info["sha256"]) != (
        MODEL, "compute", checksum(fasta), checksum(path)
    ):
        raise ValueError(f"Unexpected extraction provenance for {path.name}")
    with path.open("rb") as stream:
        return pickle.load(stream)


def protein_index(fasta):
    # Same per-symbol selection rule as the pinned ESM2 builder.
    by_symbol = {}
    reviewed_by_accession = {}
    for entry in SeqIO.parse(fasta, "fasta"):
        names = [x[3:] for x in entry.description.split() if x.startswith("GN=")]
        if len(names) != 1:
            continue
        name = names[0]
        database, accession, _ = entry.id.split("|")
        sequence = str(entry.seq)
        rank = (database == "sp", len(sequence))
        if name not in by_symbol or rank > by_symbol[name][0]:
            by_symbol[name] = (rank, accession, sequence)
        if database == "sp":
            reviewed_by_accession[accession] = name
    return by_symbol, reviewed_by_accession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("split", "view", "hgnc", "base", "reference", "extra", "historical", "weights", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if checksum(args.base) != BASE or checksum(args.weights) != WEIGHTS or checksum(args.reference) != REFERENCE:
        raise ValueError("Reference asset checksum mismatch")
    records, result = {}, {}
    targets = sorted(json.loads(args.split.read_text())["perturbations"])
    truth = ad.read_h5ad(args.view, backed="r")
    try:
        labels = truth.obs[["model_perturbation", "target_gene_ensembl"]].drop_duplicates()
    finally:
        truth.file.close()
    hgnc = pd.read_csv(args.hgnc, sep="\t", dtype=str).fillna("")
    proteins, accessions = protein_index(args.reference)
    with np.load(args.base, allow_pickle=False) as archive:
        base = dict(zip(archive["genes"], archive["embeddings"], strict=True))
    aliases = {}
    meta = json.loads(Path(str(args.base) + ".json").read_text())
    while "base" in meta:
        aliases.update(meta["added"])
        meta = meta["base"]
    extra = read_extraction(args.extra, args.reference)
    historical = args.historical
    sequence = str(SeqIO.read(historical / "ALG1L.fasta", "fasta").seq)
    ensembl = json.loads((historical / "ENSP00000340009.json").read_text())
    locus = json.loads((historical / "ENSG00000189366.json").read_text())
    swiss = (historical / "Q6GMV1.117.txt").read_text()
    old_translations = [entry.get("Translation", {}) for entry in locus["Transcript"]]
    if (len(sequence) != 187 or hashlib.sha256(sequence.encode()).hexdigest() != HISTORICAL
            or sequence != ensembl["seq"] or ensembl["id"] != "ENSP00000340009"
            or locus["id"] != "ENSG00000189366" or locus["display_name"] != "ALG1L"
            or not any(t.get("id") == ensembl["id"] and t["version"] == 3 for t in old_translations)
            or "entry version 117." not in swiss or "Q6GMV1;" not in swiss
            or sequence != "".join(swiss.split(" CRC64;")[-1].split("//")[0].split())):
        raise ValueError("Archived Ensembl and UniProt ALG1L sequences must agree")
    old_vector = read_extraction(historical / "ALG1L.pkl", historical / "ALG1L.fasta")["ALG1L"]
    for target in targets:
        ids = labels.loc[labels.model_perturbation == target, "target_gene_ensembl"].astype(str).unique()
        if len(ids) != 1:
            raise ValueError(f"Ambiguous frozen Ensembl ID for {target}")
        record = {"ensembl": str(ids[0])}
        if target == "ALG1L":
            if record["ensembl"] != locus["id"]:
                raise ValueError("Frozen ALG1L locus differs from the archived sequence")
            record.update(accession="Q6GMV1", sequence_sha256=HISTORICAL, length=187,
                          uniprot_entry_version=117, uniprot_sequence_version=2,
                          ensembl_protein="ENSP00000340009.3", status="historical coding annotation",
                          current_symbol="ALG1L1P")
            vector = old_vector
        else:
            if target in base:
                alias = aliases.get(target, {})
                name = alias.get("symbol", target)
                vector = base[target]
            else:
                hit = hgnc.loc[hgnc.ensembl_gene_id == ids[0]]
                if len(hit) != 1 or hit.iloc[0].uniprot_ids not in accessions:
                    raise ValueError(f"No unique reviewed accession for {target}")
                name = accessions[hit.iloc[0].uniprot_ids]
                vector = extra[name]
            _, accession, seq = proteins[name]
            if target in aliases and (accession, ids[0]) != (aliases[target]["accession"], aliases[target]["ensembl"]):
                raise ValueError(f"Archived alias mismatch for {target}")
            record.update(accession=accession, fasta_symbol=name, length=len(seq),
                          sequence_sha256=hashlib.sha256(seq.encode()).hexdigest())
        records[target] = record
        result[target] = vector
    vectors = np.stack([result[t] for t in targets]).astype(np.float32)
    if len(set(targets)) != 480 or vectors.shape != (480, 1280) or not np.isfinite(vectors).all() or not vectors.any(1).all():
        raise ValueError("Incomplete ESM2 feature table")
    np.savez(args.output, genes=targets, embeddings=vectors)
    manifest = dict(model=MODEL, weights_sha256=WEIGHTS, model_revision="08e4846e537177426273712802403f7ba8261b6c",
                    sha256=checksum(args.output), targets=records, inputs={k: checksum(getattr(args, k))
                        for k in ("split", "hgnc", "base", "reference", "extra")},
                    historical_input_hashes={p.name: checksum(p) for p in historical.iterdir()
                        if p.suffix in {".txt", ".json", ".fasta", ".pkl"}})
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{vectors.shape} {manifest['sha256']}")


if __name__ == "__main__":
    main()
