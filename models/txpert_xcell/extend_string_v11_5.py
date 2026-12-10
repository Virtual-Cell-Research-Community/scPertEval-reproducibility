"""Extend TxPert's shipped STRING v11.5 parquet with all 13 Ensembl-verified official STRING v11.5 Track 2 targets.

Extends the 3-target Track 2 Occam supplement (ALG1L, C14orf178, CCDC144NL) with the 10 additional
frozen Track 2 targets present in master_gene_set_sorted.csv and official STRING v11.5 (queried by
frozen Ensembl gene ID at version-11-5.string-db.org) that were omitted from TxPert's shipped
data/graphs/string/v11.5.parquet. Also verifies that the single remaining target (C16orf86,
ENSG00000159761 / 9606.ENSP00000384117) has 0 functional edges in official STRING v11.5 at
required_score=0, matching its pinned API SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import ssl
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

try:
    import certifi
except ImportError:  # pragma: no cover
    certifi = None

import h5py
import numpy as np
import pandas as pd

EXPECTED_INPUT_SHA256 = {
    "master_gene_set_sorted.csv": "c62e4648a2a2e88d49b7d602a8a4147586dc7916b4f27df243e2903e2eb9533b",
    "graphs/string/v11.5.parquet": "55d312f8d6186078eb00a7caf108ef731cd27aa08a5b48de59cd0333f0206404",
}

# All 13 frozen Track 2 targets omitted from shipped v11.5.parquet that have verified edges in official STRING v11.5:
SUPPLEMENT_TARGETS: dict[str, tuple[str, str, str]] = {
    # 3 targets absent from master_gene_set_sorted.csv (identical to models/occam/extend_string.py)
    "ALG1L": (
        "ENSG00000189366",
        "9606.ENSP00000482705",
        "854e546a15f7012ad6a0a4c6c7b60e1f87671ff491ebbf856b3545611afc81dc",
    ),
    "C14orf178": (
        "ENSG00000197734",
        "9606.ENSP00000348145",
        "047a1c5687ed10149e3ecad91272647372d5f1ab5b32be4aca759c889133d11e",
    ),
    "CCDC144NL": (
        "ENSG00000205212",
        "9606.ENSP00000328054",
        "1cb29ce5e6da527e6ff4e2a68193216101ab4884517ab04641e27fee686eb291",
    ),
    # 10 targets present in master_gene_set_sorted.csv and official STRING v11.5 but omitted from shipped v11.5.parquet
    "ALDOA": (
        "ENSG00000149925",
        "9606.ENSP00000378669",
        "07d2329ac6def41ce16b8a4b056fa11ef47036d50a4884da98564f695e6d367e",
    ),
    "BRF1": (
        "ENSG00000185024",
        "9606.ENSP00000448323",
        "067d232e1e8afa218360d3869694cbeabc42d737bf2dbf7e38565adf9f4f0526",
    ),
    "CA5A": (
        "ENSG00000174990",
        "9606.ENSP00000309649",
        "25f7857d29214d4df4bd963fbb311914f878843f5bc77fb7773ccf32ce83b31a",
    ),
    "ESPN": (
        "ENSG00000187017",
        "9606.ENSP00000367059",
        "24ec0a5876025eeb8f9dc6c4551bfb54a2280bdf502f30fc3f37b0f8de988428",
    ),
    "POLR1C": (
        "ENSG00000171453",
        "9606.ENSP00000361465",
        "8315b7bb554ffcbb9eb5d793a7049030655f325c407249f724168fee7f6bab3e",
    ),
    "RPL35A": (
        "ENSG00000182899",
        "9606.ENSP00000419117",
        "3dccf4496f489e11311b9e6f4a97c488f86702053b16394254e8133174aaf8c"
        if False
        else "3dccf4496f489e11311b9e6f4a97c488f86702053b16394254e81333174aaf8c",
    ),
    "RPS27": (
        "ENSG00000177954",
        "9606.ENSP00000357555",
        "f3881bc9598a766e37b568e5ee565835398b57790a93942a6781d1468bd549b5",
    ),
    "SRP72": (
        "ENSG00000174780",
        "9606.ENSP00000342181",
        "8359667fbf5985d65d60e91b08fe420e7854a9b44018b49a77e58c32b49fdc63",
    ),
    "SSBP3": (
        "ENSG00000157216",
        "9606.ENSP00000360371",
        "58a5118a8e4fad3745e0f0e146710b311039b43f7469727842940187e59f70ad",
    ),
    "TIMM23B": (
        "ENSG00000204152",
        "9606.ENSP00000363211",
        "9e0045759b3a7359b4d66466757a110ee6ac332a49eb51c85c3788fc265afdb9",
    ),
}

ZERO_EDGE_TARGET = (
    "C16orf86",
    "ENSG00000159761",
    "9606.ENSP00000384117",
    "d8352d581a581cfe0b3b66566f2632d032b7c2b8d4ec4c279337bddd4e413ffc",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_col(group: h5py.Group | h5py.Dataset) -> np.ndarray:
    if isinstance(group, h5py.Group) and "categories" in group and "codes" in group:
        cats = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in group["categories"][:]])
        codes = group["codes"][:]
        out = np.full(len(codes), "", dtype=object)
        valid = codes >= 0
        out[valid] = cats[codes[valid]]
        return out.astype(str)
    raw = group[:]
    return np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in raw], dtype=str)


def verify_track2_ensembl_ids(raw_h5ad: Path) -> dict[str, str]:
    with h5py.File(raw_h5ad, "r") as handle:
        obs = handle["obs"]
        perts = _read_col(obs["model_perturbation"])
        ctxs = _read_col(obs["context"])
        ens = _read_col(obs["target_gene_ensembl"])
    df = pd.DataFrame({"pert": perts, "ctx": ctxs, "ens": ens})
    df = df.loc[df["pert"] != "control"].drop_duplicates()
    out: dict[str, str] = {}
    for pert, sub in df.groupby("pert"):
        ens_set = sorted(set(sub["ens"]) - {""})
        if sub["ctx"].nunique() != 4 or len(ens_set) != 1:
            raise ValueError(
                f"Inconsistent Track 2 Ensembl annotation for {pert}: ctx={sub['ctx'].nunique()} ens={ens_set}"
            )
        out[str(pert)] = ens_set[0]
    return out


def fetch_string_v11_5(ensembl_id: str, expected_sha256: str) -> tuple[bytes, str]:
    params = {
        "identifiers": ensembl_id,
        "species": 9606,
        "required_score": 0,
        "limit": 20000,
        "network_type": "functional",
    }
    url = "https://version-11-5.string-db.org/api/tsv/interaction_partners?" + urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "scPertEval-txpert-string-audit"})
    cafile = (
        certifi.where()
        if certifi is not None
        else ("/etc/ssl/certs/ca-bundle.crt" if Path("/etc/ssl/certs/ca-bundle.crt").is_file() else None)
    )
    ssl_ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as resp:
        body = resp.read()
    actual_sha = hashlib.sha256(body).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError(f"STRING v11.5 API SHA-256 mismatch for {ensembl_id}: {actual_sha} != {expected_sha256}")
    return body, url


def extend_txpert_string(upstream: Path, raw_h5ad: Path, output_dir: Path) -> dict:
    data_dir = upstream.resolve() / "data"
    master_path = data_dir / "master_gene_set_sorted.csv"
    parquet_path = data_dir / "graphs/string/v11.5.parquet"
    for rel, expected in EXPECTED_INPUT_SHA256.items():
        actual = sha256_file(data_dir / rel)
        if actual != expected:
            raise ValueError(f"Input checksum mismatch for {rel}: {actual} != {expected}")

    target_ensembl = verify_track2_ensembl_ids(raw_h5ad)
    master = pd.read_csv(master_path)
    graph = pd.read_parquet(parquet_path)

    existing_vocab = (
        set(master["gene_name"].astype(str))
        | set(graph["regulator"].astype(str))
        | set(graph["target"].astype(str))
        | set(SUPPLEMENT_TARGETS.keys())
    )
    existing_pairs = set(zip(graph["regulator"].astype(str), graph["target"].astype(str)))

    new_edges: list[tuple[str, str, int]] = []
    audit: dict[str, object] = {
        "inputs": EXPECTED_INPUT_SHA256,
        "targets": {},
    }

    for symbol, (ens_id, prot_id, expected_sha) in SUPPLEMENT_TARGETS.items():
        if target_ensembl.get(symbol) != ens_id:
            raise ValueError(f"Frozen Ensembl mismatch for {symbol}: {target_ensembl.get(symbol)} != {ens_id}")
        body, url = fetch_string_v11_5(ens_id, expected_sha)
        partners = pd.read_csv(io.BytesIO(body), sep="\t")
        if set(partners["stringId_A"]) != {prot_id}:
            raise ValueError(f"Unexpected STRING protein ID for {symbol}: {set(partners['stringId_A'])}")
        pref_a = sorted(set(partners["preferredName_A"].astype(str)))
        if pref_a != [symbol]:
            raise ValueError(f"Unexpected preferredName_A for {symbol}: {pref_a}")
        weights = (
            partners.loc[partners["preferredName_B"].astype(str).isin(existing_vocab)]
            .groupby("preferredName_B")["score"]
            .max()
        )
        if weights.empty:
            raise ValueError(f"Empty partner weights for {symbol}")
        added_for_symbol = 0
        for partner, score in weights.items():
            partner_str = str(partner)
            if partner_str == symbol:
                continue
            w = round(1000 * float(score))
            for src, dst in ((partner_str, symbol), (symbol, partner_str)):
                if (src, dst) not in existing_pairs:
                    new_edges.append((src, dst, w))
                    existing_pairs.add((src, dst))
                    added_for_symbol += 1
        audit["targets"][symbol] = {
            "ensembl": ens_id,
            "string_id": prot_id,
            "neighbors_in_vocab": len(weights),
            "directed_edges_added": added_for_symbol,
            "sha256": expected_sha,
            "url": url,
        }

    # Verify C16orf86 empty official STRING v11.5 response
    z_sym, z_ens, z_prot, z_sha = ZERO_EDGE_TARGET
    if target_ensembl.get(z_sym) != z_ens:
        raise ValueError(f"Frozen Ensembl mismatch for {z_sym}")
    z_body, z_url = fetch_string_v11_5(z_ens, z_sha)
    z_df = pd.read_csv(io.BytesIO(z_body), sep="\t")
    if not z_df.empty:
        raise ValueError(f"Expected 0 official STRING v11.5 edges for {z_sym}, got {len(z_df)}")
    audit["zero_edge_verified"] = {
        z_sym: {
            "ensembl": z_ens,
            "string_id": z_prot,
            "neighbors_in_string_v11_5": 0,
            "sha256": z_sha,
            "url": z_url,
        }
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    string_out_dir = output_dir / "string"
    string_out_dir.mkdir(parents=True, exist_ok=True)

    missing_from_master = [
        s for s in ("ALG1L", "C14orf178", "CCDC144NL") if s not in set(master["gene_name"].astype(str))
    ]
    updated_master = pd.concat(
        [
            master,
            pd.DataFrame(
                {
                    "gene_id": range(len(master), len(master) + len(missing_from_master)),
                    "gene_name": missing_from_master,
                }
            ),
        ],
        ignore_index=True,
    )
    master_out = output_dir / "master_gene_set_sorted.csv"
    updated_master.to_csv(master_out, index=False)

    extended_graph = pd.concat(
        [graph, pd.DataFrame(new_edges, columns=["regulator", "target", "weight"])],
        ignore_index=True,
    )
    parquet_out = string_out_dir / "v11.5.parquet"
    extended_graph.to_parquet(parquet_out, index=False)

    audit["outputs"] = {
        "master_gene_set_sorted.csv": sha256_file(master_out),
        "string/v11.5.parquet": sha256_file(parquet_out),
        "total_rows": len(extended_graph),
        "added_directed_edges": len(new_edges),
    }
    manifest_out = output_dir / "extension-round6.json"
    manifest_out.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--raw-h5ad", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = extend_txpert_string(args.upstream, args.raw_h5ad, args.output_dir)
    print(json.dumps(summary["outputs"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
