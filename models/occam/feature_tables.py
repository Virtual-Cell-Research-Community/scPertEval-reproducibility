"""Build fold-independent Occam feature tables from their primary data sources."""
import argparse
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


GENEPT_SHA256 = "cd64611edab310b517cbb461295605a37821f6cd4f8ddae90ba18a2f861a6618"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def genept_table(vocabulary, released, hgnc):
    """Match directly, then use an unambiguous HGNC-approved or previous symbol."""
    names = pd.read_csv(hgnc, sep="\t", usecols=["symbol", "prev_symbol"], dtype=str).fillna("")
    previous = {row.symbol: [s for s in row.prev_symbol.split("|") if s]
                for row in names.itertuples(index=False)}
    owners = defaultdict(set)
    for symbol, aliases in previous.items():
        for name in [symbol] + aliases:
            owners[name].add(symbol)

    table, matches = {}, {}
    for symbol in vocabulary:
        if symbol in released:
            table[symbol] = released[symbol]
            continue
        if len(owners[symbol]) != 1:
            continue
        current = next(iter(owners[symbol]))
        candidates = [s for s in [current] + previous[current]
                      if s in released and owners[s] == {current}]
        if candidates:
            matches[symbol] = candidates[0]
            table[symbol] = released[candidates[0]]
    return table, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab", type=Path)
    parser.add_argument("--hgnc", type=Path)
    parser.add_argument("--esm2-weights", type=Path)
    args = parser.parse_args()
    digest = checksum(args.source)
    metadata = {"source_sha256": digest, "source": str(args.source)}
    if args.hgnc and (not args.vocab or digest != GENEPT_SHA256):
        raise ValueError("GenePT requires the verified v2 release and Occam vocabulary")
    with args.source.open("rb") as stream:
        raw = pickle.load(stream)
    if args.hgnc:
        hgnc_digest = checksum(args.hgnc)
        if hgnc_digest != "e6f1e245ac6bf195bb71f5b7f0f19f0eff29aebb566efa93a75caae8d0d90526":
            raise ValueError("Unexpected HGNC symbol table")
        vocab = pd.read_csv(args.vocab).gene_name.astype(str)
        table, aliases = genept_table(vocab, raw, args.hgnc)
        width = 3072
        metadata.update(hgnc_sha256=hgnc_digest, vocabulary_sha256=checksum(args.vocab),
                        hgnc_aliases=aliases)
    else:
        sidecar = json.loads(Path(str(args.source) + ".json").read_text())
        if sidecar["sha256"] != digest or sidecar["source"] != "compute":
            raise ValueError("Expected the independently computed upstream ESM2 asset and checksum")
        weights_sha256 = checksum(args.esm2_weights) if args.esm2_weights else None
        if weights_sha256 != "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0":
            raise ValueError("Unexpected ESM2 model weights")
        if sidecar["fasta_sha256"] != "ec6dd87a301181dc6783895b33bd8e3bc7cbe239426d7da4bfd2ededa63bff31":
            raise ValueError("Unexpected UniProt human reference proteome")
        metadata.update(esm2_revision="08e4846e537177426273712802403f7ba8261b6c",
                        weights_sha256=weights_sha256)
        table = raw
        width = 1280
        metadata["esm2_provenance"] = sidecar

    genes = sorted(table)
    vectors = np.stack([np.asarray(table[g], dtype=np.float32).reshape(-1) for g in genes])
    if vectors.shape != (len(genes), width) or not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all():
        raise ValueError("Invalid feature vector")
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez(temporary, genes=np.array(genes), embeddings=vectors)
    temporary.replace(args.output)
    metadata.update(genes=len(genes), width=width, sha256=checksum(args.output))
    Path(str(args.output) + ".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
