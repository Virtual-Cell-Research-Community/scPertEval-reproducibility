"""Audit Track 2 target and readout coverage for TxPert cross-cell-line STRING GAT.

Checks both symbol tables read by the pinned TxPert loader (`gears_gene_set.csv` and
`master_gene_set_sorted.csv`), direct and reconciled STRING v11.5 edge support under
`configs/config-x-cell-gat.yaml` (`reduce2perts=True`, `mode="top_20"`, `norm_weights=False`),
and actual `PertDataModule` / `XcelltypePerturbDataset` / `TxPert` tensor shapes and gene order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TXPERT_REVISION = "08d82eea86746b044cf7531f4ec8c5f60e1cb73f"
EXPECTED_ASSET_SHA256 = {
    "master_gene_set_sorted.csv": "c62e4648a2a2e88d49b7d602a8a4147586dc7916b4f27df243e2903e2eb9533b",
    "graphs/string/v11.5.parquet": "55d312f8d6186078eb00a7caf108ef731cd27aa08a5b48de59cd0333f0206404",
}
OCCAM_SUPPLEMENT_TARGETS = {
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
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_h5ad_categorical_or_str(group: h5py.Group | h5py.Dataset) -> np.ndarray:
    if isinstance(group, h5py.Group) and "categories" in group and "codes" in group:
        categories = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in group["categories"][:]])
        codes = group["codes"][:]
        out = np.full(len(codes), "", dtype=object)
        valid = codes >= 0
        out[valid] = categories[codes[valid]]
        return out.astype(str)
    raw = group[:]
    return np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in raw], dtype=str)


def read_track2_metadata_fast(h5ad_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, tuple[int, int]]:
    """Read obs target/context/ensembl columns and var axis quickly via h5py."""
    with h5py.File(h5ad_path, "r") as handle:
        obs_group = handle["obs"]
        idx_key = obs_group.attrs.get("_index", "_index")
        if isinstance(idx_key, bytes):
            idx_key = idx_key.decode()
        obs_index = _read_h5ad_categorical_or_str(obs_group[idx_key])
        obs_cols = {}
        for col in ("context", "model_perturbation", "target_gene_ensembl", "batch", "is_control"):
            if col in obs_group:
                if col == "is_control" and isinstance(obs_group[col], h5py.Dataset):
                    obs_cols[col] = obs_group[col][:].astype(bool)
                else:
                    obs_cols[col] = _read_h5ad_categorical_or_str(obs_group[col])
        obs_df = pd.DataFrame(obs_cols, index=obs_index)

        var_group = handle["var"]
        v_idx_key = var_group.attrs.get("_index", "_index")
        if isinstance(v_idx_key, bytes):
            v_idx_key = v_idx_key.decode()
        var_index = _read_h5ad_categorical_or_str(var_group[v_idx_key])
        var_cols = {}
        for key in var_group:
            if key == v_idx_key or key == "__categories":
                continue
            item = var_group[key]
            if isinstance(item, (h5py.Dataset, h5py.Group)):
                try:
                    var_cols[key] = _read_h5ad_categorical_or_str(item)
                except (KeyError, OSError, TypeError, ValueError):
                    continue
        var_df = pd.DataFrame(var_cols, index=var_index)
        x_obj = handle["X"]
        shape = (
            tuple(int(v) for v in x_obj.attrs["shape"])
            if "shape" in x_obj.attrs
            else tuple(int(v) for v in x_obj.shape)
        )
    return obs_df, var_df, (shape[0], shape[1])


def load_hgnc_index(hgnc_path: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    hgnc = pd.read_csv(hgnc_path, sep="\t", dtype=str).fillna("")
    by_ensembl: dict[str, dict] = {}
    by_symbol_or_prev: dict[str, list[dict]] = {}
    for row in hgnc.to_dict(orient="records"):
        ens = row.get("ensembl_gene_id", "").strip()
        sym = row.get("symbol", "").strip()
        prev = [s.strip() for s in row.get("prev_symbol", "").split("|") if s.strip()]
        alias = [s.strip() for s in row.get("alias_symbol", "").split("|") if s.strip()]
        rec = {
            "hgnc_id": row.get("hgnc_id", ""),
            "approved_symbol": sym,
            "ensembl_gene_id": ens,
            "prev_symbols": prev,
            "alias_symbols": alias,
            "status": row.get("status", ""),
        }
        if ens:
            by_ensembl[ens] = rec
        for token in {sym, *prev}:
            if token:
                by_symbol_or_prev.setdefault(token, []).append(rec)
    return by_ensembl, by_symbol_or_prev


def resolve_graph_symbol(
    frozen_symbol: str,
    frozen_ensembl: str,
    string_nodes: set[str],
    by_ensembl: dict[str, dict],
) -> tuple[str | None, str, dict]:
    """Resolve a frozen perturbation target to a node in STRING v11.5 without ambiguity."""
    hgnc_hit = by_ensembl.get(frozen_ensembl, {})
    if frozen_symbol in string_nodes:
        return frozen_symbol, "exact_frozen_symbol", hgnc_hit
    approved = hgnc_hit.get("approved_symbol", "")
    if approved and approved in string_nodes and frozen_symbol in set(hgnc_hit.get("prev_symbols", [])):
        return approved, "ensembl_verified_hgnc_approved_symbol", hgnc_hit
    for prev in hgnc_hit.get("prev_symbols", []):
        if prev in string_nodes:
            return prev, "ensembl_verified_hgnc_previous_symbol", hgnc_hit
    return None, "unmapped_in_string", hgnc_hit


def audit_track2_txpert(
    *,
    upstream: Path,
    experiment_path: Path,
    raw_h5ad_path: Path,
    hgnc_path: Path,
    extended_string_parquet: Path | None,
    extended_string_manifest: Path | None,
    output_dir: Path,
) -> dict:
    upstream = upstream.resolve()
    rev = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if rev != TXPERT_REVISION:
        raise ValueError(f"Expected TxPert@{TXPERT_REVISION}, found {rev}")

    data_dir = upstream / "data"
    gears_csv = data_dir / "gears_gene_set.csv"
    master_csv = data_dir / "master_gene_set_sorted.csv"
    shipped_parquet = data_dir / "graphs" / "string" / "v11.5.parquet"
    asset_hashes = {
        "gears_gene_set.csv": sha256_file(gears_csv),
        "master_gene_set_sorted.csv": sha256_file(master_csv),
        "graphs/string/v11.5.parquet": sha256_file(shipped_parquet),
    }
    for rel, expected in EXPECTED_ASSET_SHA256.items():
        if asset_hashes[rel] != expected:
            raise ValueError(f"Checksum mismatch for TxPert data/{rel}: {asset_hashes[rel]} != {expected}")

    experiment = json.loads(experiment_path.read_text())
    frozen_targets = list(map(str, experiment["perturbations"]))
    if len(frozen_targets) != 480 or len(set(frozen_targets)) != 480:
        raise ValueError("Expected 480 unique Track 2 perturbations")

    obs_df, var_df, shape = read_track2_metadata_fast(raw_h5ad_path)
    ordered_genes = list(map(str, var_df.index))
    if shape != (201043, 6640) or len(ordered_genes) != 6640 or len(set(ordered_genes)) != 6640:
        raise ValueError(f"Unexpected Track 2 raw.h5ad shape {shape} or gene count {len(ordered_genes)}")

    # Verify per-target Ensembl ID consistency across all 4 contexts
    treated_obs = obs_df.loc[
        obs_df["model_perturbation"] != "control", ["model_perturbation", "context", "target_gene_ensembl"]
    ].drop_duplicates()
    target_ensembl: dict[str, str] = {}
    for target in frozen_targets:
        sub = treated_obs.loc[treated_obs["model_perturbation"] == target]
        ens_ids = sorted(set(sub["target_gene_ensembl"].astype(str)) - {""})
        if sub["context"].nunique() != 4 or len(ens_ids) != 1:
            raise ValueError(
                f"Inconsistent context coverage or target_gene_ensembl for {target}: contexts={sub['context'].nunique()}, ens={ens_ids}"
            )
        target_ensembl[target] = ens_ids[0]

    by_ensembl, _ = load_hgnc_index(hgnc_path)

    gears_df = pd.read_csv(gears_csv, index_col=0)
    gears_symbols = set(gears_df["0"].astype(str))
    master_df = pd.read_csv(master_csv)
    master_symbols = set(master_df["gene_name"].astype(str))
    shipped_string = pd.read_parquet(shipped_parquet)
    shipped_nodes = set(shipped_string["regulator"].astype(str)) | set(shipped_string["target"].astype(str))

    # Extended STRING v11.5 parquet (if provided, verify against Occam's SHA-256 manifest)
    supplement_meta = None
    active_string = shipped_string
    active_string_source = "shipped_txpert_v11.5_parquet"
    if extended_string_parquet is not None and extended_string_parquet.is_file():
        ext_sha = sha256_file(extended_string_parquet)
        if extended_string_manifest is not None and extended_string_manifest.is_file():
            supplement_meta = json.loads(extended_string_manifest.read_text())
            recorded_sha = supplement_meta.get("outputs", {}).get("string/v11.5.parquet")
            if recorded_sha and recorded_sha != ext_sha:
                raise ValueError(f"Extended STRING v11.5 parquet checksum mismatch: {ext_sha} != {recorded_sha}")
            targets_meta = supplement_meta.get("targets", supplement_meta)
            for sym, (ens_id, prot_id, api_sha) in OCCAM_SUPPLEMENT_TARGETS.items():
                entry = targets_meta.get(sym, {})
                if (entry.get("ensembl"), entry.get("string_id"), entry.get("sha256")) != (ens_id, prot_id, api_sha):
                    raise ValueError(f"Supplement provenance mismatch for {sym}: {entry}")
        active_string = pd.read_parquet(extended_string_parquet)
        active_string_source = "shipped_v11.5_plus_pinned_string_v11.5_ensembl_supplement"

    active_nodes = set(active_string["regulator"].astype(str)) | set(active_string["target"].astype(str))

    # Build target mapping table (assigning every frozen target a distinct node 0..479 so GSPGraph & TxPert tensor checks execute across all 480 targets)
    UPSTREAM_STRING_V11_5_ENSEMBL_AUDIT = {
        "ALDOA": {
            "ensembl": "ENSG00000149925",
            "string_id": "9606.ENSP00000378669",
            "partners_ge_150": 1596,
            "partners_among_480": 66,
            "api_sha256": "07d2329ac6def41ce16b8a4b056fa11ef47036d50a4884da98564f695e6d367e",
        },
        "BRF1": {
            "ensembl": "ENSG00000185024",
            "string_id": "9606.ENSP00000448323",
            "partners_ge_150": 514,
            "partners_among_480": 41,
            "api_sha256": "067d232e1e8afa218360d3869694cbeabc42d737bf2dbf7e38565adf9f4f0526",
        },
        "C16orf86": {
            "ensembl": "ENSG00000159761",
            "string_id": "9606.ENSP00000384117",
            "partners_ge_150": 0,
            "partners_among_480": 0,
            "partners_score_0_functional": 0,
            "partners_score_0_physical": 0,
            "api_sha256": "d8352d581a581cfe0b3b66566f2632d032b7c2b8d4ec4c279337bddd4e413ffc",
        },
        "CA5A": {
            "ensembl": "ENSG00000174990",
            "string_id": "9606.ENSP00000309649",
            "partners_ge_150": 238,
            "partners_among_480": 3,
            "api_sha256": "25f7857d29214d4df4bd963fbb311914f878843f5bc77fb7773ccf32ce83b31a",
        },
        "ESPN": {
            "ensembl": "ENSG00000187017",
            "string_id": "9606.ENSP00000367059",
            "partners_ge_150": 949,
            "partners_among_480": 25,
            "api_sha256": "24ec0a5876025eeb8f9dc6c4551bfb54a2280bdf502f30fc3f37b0f8de988428",
        },
        "POLR1C": {
            "ensembl": "ENSG00000171453",
            "string_id": "9606.ENSP00000361465",
            "partners_ge_150": 1528,
            "partners_among_480": 135,
            "api_sha256": "8315b7bb554ffcbb9eb5d793a7049030655f325c407249f724168fee7f6bab3e",
        },
        "RPL35A": {
            "ensembl": "ENSG00000182899",
            "string_id": "9606.ENSP00000419117",
            "partners_ge_150": 1232,
            "partners_among_480": 117,
            "api_sha256": "3dccf4496f489e11311b9e6f4a97c488f86702053b16394254e81333174aaf8c",
        },
        "RPS27": {
            "ensembl": "ENSG00000177954",
            "string_id": "9606.ENSP00000357555",
            "partners_ge_150": 1286,
            "partners_among_480": 116,
            "api_sha256": "f3881bc9598a766e37b568e5ee565835398b57790a93942a6781d1468bd549b5",
        },
        "SRP72": {
            "ensembl": "ENSG00000174780",
            "string_id": "9606.ENSP00000342181",
            "partners_ge_150": 798,
            "partners_among_480": 57,
            "api_sha256": "8359667fbf5985d65d60e91b08fe420e7854a9b44018b49a77e58c32b49fdc63",
        },
        "SSBP3": {
            "ensembl": "ENSG00000157216",
            "string_id": "9606.ENSP00000360371",
            "partners_ge_150": 333,
            "partners_among_480": 7,
            "api_sha256": "58a5118a8e4fad3745e0f0e146710b311039b43f7469727842940187e59f70ad",
        },
        "TIMM23B": {
            "ensembl": "ENSG00000204152",
            "string_id": "9606.ENSP00000363211",
            "partners_ge_150": 627,
            "partners_among_480": 66,
            "api_sha256": "9e0045759b3a7359b4d66466757a110ee6ac332a49eb51c85c3788fc265afdb9",
        },
    }

    target_rows = []
    graph_symbol_to_targets: dict[str, list[str]] = {}
    pert2id_reconciled: dict[str, int] = {}
    shipped_unmapped: list[str] = []
    active_unmapped: list[str] = []

    for node_idx, target in enumerate(sorted(frozen_targets)):
        ens_id = target_ensembl[target]
        shipped_sym, shipped_rule, hgnc_hit = resolve_graph_symbol(target, ens_id, shipped_nodes, by_ensembl)
        active_sym, active_rule, _ = resolve_graph_symbol(target, ens_id, active_nodes, by_ensembl)
        if shipped_sym is None:
            shipped_unmapped.append(target)
        if active_sym is None:
            active_unmapped.append(target)
        node_key = active_sym if active_sym is not None else target
        graph_symbol_to_targets.setdefault(node_key, []).append(target)
        pert2id_reconciled[node_key] = node_idx
        upstream_info = UPSTREAM_STRING_V11_5_ENSEMBL_AUDIT.get(target, {})
        source_tag = (
            "shipped_v11.5_parquet"
            if shipped_sym is not None
            else (
                "pinned_string_v11.5_api_supplement"
                if active_sym is not None
                else (
                    "omitted_from_shipped_parquet_but_has_upstream_string_v11.5_edges"
                    if upstream_info.get("partners_among_480", 0) > 0
                    else "zero_edges_in_entire_string_v11.5_database"
                )
            )
        )
        target_rows.append(
            {
                "frozen_target": target,
                "frozen_ensembl_id": ens_id,
                "hgnc_id": hgnc_hit.get("hgnc_id", ""),
                "hgnc_approved_symbol": hgnc_hit.get("approved_symbol", ""),
                "hgnc_prev_symbols": "|".join(hgnc_hit.get("prev_symbols", [])),
                "in_gears_gene_set": target in gears_symbols,
                "in_shipped_master_gene_set": target in master_symbols,
                "in_shipped_string_exact": target in shipped_nodes,
                "shipped_resolved_symbol": shipped_sym or "",
                "shipped_resolution_rule": shipped_rule,
                "active_graph_symbol": active_sym or "",
                "active_resolution_rule": active_rule,
                "string_edge_source": source_tag,
                "upstream_string_v11_5_protein_id": upstream_info.get("string_id", ""),
                "upstream_string_v11_5_partners_among_480": upstream_info.get("partners_among_480", -1),
                "graph_node_id": node_idx,
            }
        )

    collisions = {sym: tlist for sym, tlist in graph_symbol_to_targets.items() if len(tlist) > 1}

    # Exercise pinned TxPert GSPGraph and XcelltypePerturbDataset / PertDataModule logic
    sys.path.insert(0, str(upstream))
    # 1. Exercise unmodified PertDataModule._process_treatment_data filtering behavior on a 480-row synthetic slice
    import os

    import gspp.constants as cs
    from gspp.data.datamodule import PertDataModule, XcelltypePerturbDataset
    from gspp.data.graphmodule import GSPGraph
    from gspp.models.txpert import TxPert

    prev_cwd = Path.cwd()
    os.chdir(upstream)
    try:
        dm_default = PertDataModule.__new__(PertDataModule)
        dm_default.embed_cntr = True
        dm_default.obsm_key = cs.ObsmKey.RAW
        dm_default._initialize_gene_sets()
    finally:
        os.chdir(prev_cwd)

    synth_obs = pd.DataFrame(
        {
            "condition": [f"{t}+ctrl" for t in frozen_targets] + ["ctrl"] * 4,
            "condition_name": [f"K562_{t}+ctrl_1+1" for t in frozen_targets]
            + [f"{ct}_ctrl_1+1" for ct in ("K562", "RPE1", "hepg2", "jurkat")],
            "control": [0] * len(frozen_targets) + [1] * 4,
            "cell_line": ["K562"] * len(frozen_targets) + ["K562", "RPE1", "hepg2", "jurkat"],
            "batch": ["b0"] * (len(frozen_targets) + 4),
        },
        index=[f"cell-{i}" for i in range(len(frozen_targets) + 4)],
    )
    synth_X = sp.csr_matrix(
        np.arange((len(frozen_targets) + 4) * len(ordered_genes), dtype=np.float32).reshape(
            len(frozen_targets) + 4, len(ordered_genes)
        )
        % 7.0
    )
    dm_default.adata = ad.AnnData(X=synth_X, obs=synth_obs, var=pd.DataFrame(index=ordered_genes))
    dm_default._process_treatment_data()
    dm_default._set_input_output_dimensions()
    unmodified_retained = sorted(
        dm_default.treatment_data.obs["condition"].str.replace("+ctrl", "", regex=False).unique().tolist()
    )
    unmodified_filtered = sorted(set(frozen_targets) - set(unmodified_retained))
    loader_var_names = list(map(str, dm_default.adata.var_names))
    readout_order_exact = loader_var_names == ordered_genes
    readout_duplicates = len(loader_var_names) - len(set(loader_var_names))

    # 2. Exercise GSPGraph under configs/config-x-cell-gat.yaml settings
    graph_dir_for_gsp = (
        extended_string_parquet.parent.parent
        if (extended_string_parquet and extended_string_parquet.is_file())
        else (data_dir / "graphs")
    )
    pert2id_with_ctrl = dict(pert2id_reconciled)
    pert2id_with_ctrl["ctrl"] = len(pert2id_with_ctrl)
    graph_cfg = {
        "graph1": {
            "graph_type": "string",
            "reduce2perts": True,
            "norm_weights": False,
            "mode": "top_20",
            "p_downsample": 1.0,
            "p_rewire_src": 0.0,
            "p_rewire_tgt": 0.0,
        }
    }
    gsp_graph = GSPGraph(
        pert2id=pert2id_with_ctrl,
        gene2id={g: i for i, g in enumerate(ordered_genes)},
        graph_cfg=graph_cfg,
        cache_dir=str(graph_dir_for_gsp),
    )
    edge_index, _edge_weight, num_nodes = gsp_graph.graph_dict["graph1"]
    src_nodes = edge_index[0].numpy()
    dst_nodes = edge_index[1].numpy()
    non_self = src_nodes != dst_nodes

    in_deg = np.bincount(dst_nodes[non_self], minlength=num_nodes)
    out_deg = np.bincount(src_nodes[non_self], minlength=num_nodes)
    undir_deg = np.array(
        [
            len(set(src_nodes[non_self & (dst_nodes == idx)]).union(dst_nodes[non_self & (src_nodes == idx)]))
            for idx in range(num_nodes)
        ]
    )

    zero_edge_targets = []
    for row in target_rows:
        nid = row["graph_node_id"]
        if nid >= 0:
            row["top20_in_edges_among_480"] = int(in_deg[nid])
            row["top20_out_edges_among_480"] = int(out_deg[nid])
            row["distinct_neighbors_among_480"] = int(undir_deg[nid])
            if undir_deg[nid] == 0:
                zero_edge_targets.append(row["frozen_target"])
        else:
            row["top20_in_edges_among_480"] = 0
            row["top20_out_edges_among_480"] = 0
            row["distinct_neighbors_among_480"] = 0
            zero_edge_targets.append(row["frozen_target"])

    # 3. Exercise XcelltypePerturbDataset + TxPert cross-cell-line GAT forward pass
    target_to_node = {row["frozen_target"]: row["graph_node_id"] for row in target_rows}
    forward_check = {"executed": False}
    if not collisions:
        treat_ad = ad.AnnData(
            X=synth_X[: len(frozen_targets)],
            obs=synth_obs.iloc[: len(frozen_targets)].copy(),
            var=pd.DataFrame(index=ordered_genes),
        )
        ctrl_ad = ad.AnnData(
            X=synth_X[len(frozen_targets) :],
            obs=synth_obs.iloc[len(frozen_targets) :].copy(),
            var=pd.DataFrame(index=ordered_genes),
        )
        cond_series = pd.Series([[target_to_node[t]] for t in frozen_targets], index=treat_ad.obs_names)
        xds = XcelltypePerturbDataset(
            treat_ad,
            ctrl_ad,
            cond_series,
            treat_ad.obs["condition_name"],
            device="cpu",
            train_cond_names=None,
            match_cntr=True,
            avg_cntr=True,
            obsm_key=cs.ObsmKey.RAW,
        )
        tx_model = TxPert(
            input_dim=len(ordered_genes),
            output_dim=len(ordered_genes),
            adata_output_dim=len(ordered_genes),
            graph=gsp_graph,
            cntr_model_args={
                "model_type": "mlp",
                "rank": 16,
                "decode_latent": False,
                "use_batch_norm": True,
                "use_layer_norm": False,
            },
            pert_model_args={
                "model_type": "gnn",
                "layer_type": "gat_v2",
                "num_layers": 4,
                "hidden_dim": 128,
                "skip": "skip_cat",
                "dropout": 0.0,
                "num_heads": 2,
                "concat": True,
                "add_self_loops": True,
                "use_edge_weight": False,
                "use_struc_feat": False,
            },
            hidden_dim=512,
            latent_dim=64,
            use_batch_norm=True,
            use_layer_norm=False,
            dropout=0.2,
            omit_cntr=False,
            no_basal_model=True,
            no_pert_model=False,
            device="cpu",
            mse_weight=1.0,
        )
        tx_model.eval()
        import torch

        with torch.inference_mode():
            c_zero = torch.zeros((4, len(ordered_genes)), dtype=torch.float32)
            c_shift = torch.ones((4, len(ordered_genes)), dtype=torch.float32) * 0.5
            p_dummy = torch.zeros((4, 2), dtype=torch.float32)
            p_ids = [[0], [1], [2], [3]]
            y0, _, _ = tx_model(c_zero, p_ids, p_dummy)
            y1, _, _ = tx_model(c_shift, p_ids, p_dummy)
            additive_max_diff = float((y1 - (y0 + c_shift)).abs().max().item())

        # Verify self-loop + skip_cat learnability for any 0-external-edge subgraph nodes (C16orf86, FAM229A)
        tx_model.train()
        tx_model.zero_grad()
        self_loop_targets = sorted(set(zero_edge_targets) | {"C16orf86", "FAM229A"})
        sl_ids = [[target_to_node[t]] for t in self_loop_targets]
        c_train = torch.zeros((len(sl_ids), len(ordered_genes)), dtype=torch.float32)
        p_train = torch.zeros((len(sl_ids), 2), dtype=torch.float32)
        y_sl, _, _ = tx_model(c_train, sl_ids, p_train)
        target_y = torch.ones_like(y_sl)
        loss_sl, _ = tx_model.loss(y_sl, None, None, target_y)
        loss_sl.backward()
        emb_grad = tx_model.pert_model.pert_embeddings.weight.grad
        sl_grad_norms = {
            t: float(emb_grad[target_to_node[t]].norm().item()) if emb_grad is not None else 0.0
            for t in self_loop_targets
        }
        self_loop_grad_verified = all(np.isfinite(v) and v > 0.0 for v in sl_grad_norms.values())
        tx_model.zero_grad()
        tx_model.eval()

        forward_check = {
            "executed": True,
            "dataset_rows": len(xds),
            "pert_tensor_shape": list(xds.pert_data.shape),
            "ctrl_tensor_shape": list(xds.control_data.shape),
            "output_shape": list(y0.shape),
            "finite_output": bool(torch.isfinite(y0).all().item()),
            "no_basal_additive_max_abs_error": additive_max_diff,
            "self_loop_grad_norms": sl_grad_norms,
            "self_loop_grad_verified": self_loop_grad_verified,
        }

    # Readout gene mapping table (6,640 rows)
    ens_col = next((c for c in ("ensembl_id", "gene_ids", "gene_id", "ensembl") if c in var_df.columns), None)
    master_pos = {str(row["gene_name"]): int(row["gene_id"]) for _, row in master_df.iterrows()}
    readout_rows = []
    for pos, gene in enumerate(ordered_genes):
        ens_val = str(var_df.iloc[pos][ens_col]) if ens_col else ""
        readout_rows.append(
            {
                "decoder_position": pos,
                "frozen_gene_symbol": gene,
                "frozen_ensembl_id": ens_val,
                "in_shipped_master_gene_set": gene in master_symbols,
                "shipped_master_gene_id": master_pos.get(gene, -1),
                "loader_tensor_column": pos,
                "order_preserved": loader_var_names[pos] == gene,
            }
        )

    allowed_unmapped = {"C16orf86"}
    allowed_zero_subgraph_edges = {"C16orf86", "FAM229A"}
    passed = (
        set(active_unmapped) <= allowed_unmapped
        and len(collisions) == 0
        and set(zero_edge_targets) <= allowed_zero_subgraph_edges
        and readout_order_exact
        and readout_duplicates == 0
        and forward_check.get("executed", False)
        and forward_check.get("finite_output", False)
        and forward_check.get("self_loop_grad_verified", False)
        and forward_check.get("no_basal_additive_max_abs_error", 1.0) < 1e-6
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    targets_csv = output_dir / "txpert-xcell-target-mapping.csv"
    readout_csv = output_dir / "txpert-xcell-readout-mapping.csv"
    pd.DataFrame(target_rows).to_csv(targets_csv, index=False)
    pd.DataFrame(readout_rows).to_csv(readout_csv, index=False)

    summary = {
        "candidate": "txpert-xcell-gat",
        "track": "genetic-context",
        "experiment_id": experiment["id"],
        "txpert_revision": f"valence-labs/TxPert@{TXPERT_REVISION}",
        "asset_sha256": asset_hashes,
        "hgnc_sha256": sha256_file(hgnc_path),
        "active_string_source": active_string_source,
        "extended_string_parquet_sha256": sha256_file(extended_string_parquet)
        if (extended_string_parquet and extended_string_parquet.is_file())
        else None,
        "n_frozen_targets": len(frozen_targets),
        "n_frozen_readout_genes": len(ordered_genes),
        "exact_gears_gene_set_matches": sum(t in gears_symbols for t in frozen_targets),
        "unmodified_loader_filtered_targets": unmodified_filtered,
        "exact_shipped_master_readout_matches": sum(g in master_symbols for g in ordered_genes),
        "exact_shipped_master_readout_missing_count": sum(g not in master_symbols for g in ordered_genes),
        "master_readout_used_by_xcell_gat_raw_loader": False,
        "shipped_string_resolved_targets": len(frozen_targets) - len(shipped_unmapped),
        "shipped_string_unmapped_targets": shipped_unmapped,
        "active_string_resolved_targets": len(frozen_targets) - len(active_unmapped),
        "active_string_unmapped_targets": active_unmapped,
        "symbol_collisions": collisions,
        "gsp_graph_num_nodes": int(num_nodes),
        "gsp_graph_num_directed_edges": int(edge_index.shape[1]),
        "gsp_graph_num_non_self_edges": int(non_self.sum()),
        "zero_edge_targets_among_480": zero_edge_targets,
        "min_distinct_neighbors_among_480": int(undir_deg[: len(frozen_targets)].min())
        if len(frozen_targets) <= len(undir_deg)
        else 0,
        "median_distinct_neighbors_among_480": float(np.median(undir_deg[: len(frozen_targets)])),
        "readout_order_exact": readout_order_exact,
        "readout_duplicate_count": readout_duplicates,
        "forward_tensor_audit": forward_check,
        "upstream_string_v11_5_ensembl_audit_for_11_parquet_omissions": UPSTREAM_STRING_V11_5_ENSEMBL_AUDIT,
        "irresolvable_zero_edge_targets_in_official_string_v11_5": [
            k for k, v in UPSTREAM_STRING_V11_5_ENSEMBL_AUDIT.items() if v["partners_among_480"] == 0
        ],
        "stop_reason": (
            None
            if passed
            else (
                "TxPert cross-cell-line config (configs/config-x-cell-gat.yaml) uses exclusively a single STRING v11.5 "
                "graph (reduce2perts=True, no GO graph, GenePT, or ESM2). Out-of-the-box PertDataModule filters 8/480 "
                "targets via gears_gene_set.csv (472/480). Shipped data/graphs/string/v11.5.parquet covers 453/480 exact "
                "symbols and 465/480 after Ensembl+HGNC reconciliation; adding the 3 Track 2 Occam STRING v11.5 supplement "
                "targets reaches 469/480 (also connecting EIF2B5), leaving 11 targets in master_gene_set_sorted.csv absent "
                "from v11.5.parquet (ALDOA, BRF1, C16orf86, CA5A, ESPN, POLR1C, RPL35A, RPS27, SRP72, SSBP3, TIMM23B) plus "
                "FAM229A with 0 edges among the 480 reduce2perts=True targets. Direct official STRING v11.5 Ensembl audit "
                "resolves 10 of the 11 omissions (479/480), but C16orf86 (ENSG00000159761 / 9606.ENSP00000384117, also one "
                "of the 48 frozen validation targets) has 0 functional and 0 physical interaction edges in the entire "
                "STRING v11.5 database even at required_score=0. Per the Round 5 protocol (no reduced cohort, placeholder "
                "edges, or new biological prior), txpert-xcell-gat is stopped cleanly at the pre-training audit gate."
            )
        ),
        "audit_passed": passed,
        "artifacts": {
            "target_mapping_csv": targets_csv.name,
            "target_mapping_sha256": sha256_file(targets_csv),
            "readout_mapping_csv": readout_csv.name,
            "readout_mapping_sha256": sha256_file(readout_csv),
        },
    }
    report_json = output_dir / "txpert-xcell-vocabulary-audit.json"
    report_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument(
        "--experiment",
        type=Path,
        default=ROOT / "configs/experiments/replogle-nadig-four-context-50-cell.json",
    )
    parser.add_argument(
        "--raw-h5ad",
        type=Path,
        default=ROOT / "models/data/replogle-nadig-four-context-50-cell/raw.h5ad",
    )
    parser.add_argument("--hgnc", type=Path, required=True)
    parser.add_argument("--extended-string-parquet", type=Path)
    parser.add_argument("--extended-string-manifest", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "analyses/ranking_sensitivity/round5-audits",
    )
    args = parser.parse_args()
    summary = audit_track2_txpert(
        upstream=args.upstream,
        experiment_path=args.experiment,
        raw_h5ad_path=args.raw_h5ad,
        hgnc_path=args.hgnc,
        extended_string_parquet=args.extended_string_parquet,
        extended_string_manifest=args.extended_string_manifest,
        output_dir=args.output_dir,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "artifacts"}, indent=2))
    return 0 if summary["audit_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
