"""Regression tests for STATE constant ``obs['gem_group'] = '1'`` dataset preparation (A6.1)."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from models.state.train_predict import (
    PLACEHOLDER_GEM_GROUP,
    _has_placeholder_gem_group,
    prepare_context_dataset,
    prepare_dataset,
)


def _toy_normalized_adata(
    *,
    contexts: list[str],
    batches_per_context: int = 8,
    cells_per_bucket: int = 3,
    n_genes: int = 12,
) -> ad.AnnData:
    rng = np.random.default_rng(42)
    obs_rows: list[dict[str, str]] = []
    for context in contexts:
        for pert in ["control", "G1", "G2"]:
            for batch_idx in range(batches_per_context):
                for _ in range(cells_per_bucket):
                    obs_rows.append(
                        {
                            "cell_type": context,
                            "context": context,
                            "perturbation": pert,
                            "model_perturbation": pert,
                            "batch": f"{context}-lane-{batch_idx}",
                        }
                    )
    obs = pd.DataFrame(obs_rows, index=[f"cell-{i}" for i in range(len(obs_rows))])
    obs["batch"] = obs["batch"].astype("category")
    # Smoothly varying log1p-like nonnegative expression so Scanpy HVG selection is deterministic.
    matrix = np.log1p(rng.poisson(lam=np.linspace(0.5, 8.0, n_genes), size=(len(obs_rows), n_genes))).astype(np.float32)
    return ad.AnnData(
        X=sp.csr_matrix(matrix),
        obs=obs,
        var=pd.DataFrame(index=[f"gene-{j}" for j in range(n_genes)]),
    )


def test_prepare_dataset_ignores_obs_batch_and_rebuilds_stale_gem_group_cache(tmp_path: Path) -> None:
    raw_adata = _toy_normalized_adata(contexts=["K562"], batches_per_context=12, cells_per_bucket=2, n_genes=40)
    raw_path = tmp_path / "raw.h5ad"
    raw_adata.write_h5ad(raw_path)

    dataset_dir = tmp_path / "pert_data" / "toy_k562"
    dataset_dir.mkdir(parents=True)
    stale_out = dataset_dir / "K562.h5ad"

    # Simulate a stale cache produced by the prior bug (`gem_group = obs['batch']`).
    stale = raw_adata.copy()
    stale.obs["gem_group"] = stale.obs["batch"].astype(str).to_numpy()
    stale.write_h5ad(stale_out)
    assert not _has_placeholder_gem_group(stale_out)

    rebuilt_path = prepare_dataset(raw_path, dataset_dir, "K562", num_hvgs=10)
    assert rebuilt_path == stale_out
    assert _has_placeholder_gem_group(rebuilt_path)

    rebuilt = ad.read_h5ad(rebuilt_path)
    assert set(rebuilt.obs["gem_group"].astype(str).unique()) == {PLACEHOLDER_GEM_GROUP}
    assert rebuilt.obs["batch"].nunique() == 12
    assert rebuilt.obsm["X_hvg"].shape[0] == raw_adata.n_obs
    assert rebuilt.obsm["X_hvg"].shape[1] >= 10

    # Subsequent calls with valid placeholder gem_group skip rebuilding.
    mtime_ns = rebuilt_path.stat().st_mtime_ns
    again_path = prepare_dataset(raw_path, dataset_dir, "K562", num_hvgs=10)
    assert again_path == rebuilt_path
    assert rebuilt_path.stat().st_mtime_ns == mtime_ns


def test_prepare_context_dataset_sets_placeholder_gem_group_and_regenerates_stale_contexts(
    tmp_path: Path,
) -> None:
    contexts = ["A549", "K562", "MCF7"]
    raw_adata = _toy_normalized_adata(contexts=contexts, batches_per_context=4, cells_per_bucket=5, n_genes=40)
    raw_path = tmp_path / "context_raw.h5ad"
    raw_adata.write_h5ad(raw_path)

    dataset_dir = tmp_path / "pert_data" / "toy_sciplex"
    dataset_dir.mkdir(parents=True)

    # Seed one context with a stale plate-level gem_group cache and ensure it gets rebuilt.
    stale_k562 = raw_adata[raw_adata.obs["cell_type"].astype(str) == "K562"].copy()
    stale_k562.obs["gem_group"] = stale_k562.obs["batch"].astype(str).to_numpy()
    stale_k562.obsm["X_hvg"] = np.zeros((stale_k562.n_obs, 2), dtype=np.float32)
    stale_k562.write_h5ad(dataset_dir / "K562.h5ad")
    assert not _has_placeholder_gem_group(dataset_dir / "K562.h5ad")

    outputs = prepare_context_dataset(raw_path, dataset_dir, contexts, num_hvgs=12)
    assert [path.name for path in outputs] == ["A549.h5ad", "K562.h5ad", "MCF7.h5ad"]

    hvg_widths: set[int] = set()
    for context, out_path in zip(contexts, outputs, strict=True):
        assert _has_placeholder_gem_group(out_path)
        context_adata = ad.read_h5ad(out_path)
        assert set(context_adata.obs["cell_type"].astype(str).unique()) == {context}
        assert set(context_adata.obs["gem_group"].astype(str).unique()) == {PLACEHOLDER_GEM_GROUP}
        assert context_adata.obs["batch"].nunique() == 4
        assert context_adata.obsm["X_hvg"].shape[0] == context_adata.n_obs
        assert context_adata.obsm["X_hvg"].shape[1] >= 12
        hvg_widths.add(int(context_adata.obsm["X_hvg"].shape[1]))
    assert len(hvg_widths) == 1

    # Non-HDF5 CLI test stubs remain fast-path compatible.
    stub_path = tmp_path / "stub.h5ad"
    stub_path.write_text("placeholder")
    assert _has_placeholder_gem_group(stub_path)


def test_placeholder_gem_group_prevents_lane_level_sentence_fragmentation() -> None:
    # 80 cells of one condition distributed across 40 sequencing lanes (2 cells/lane) at cell_set_len=64:
    # grouping by `(cell_type, batch, pert)` creates 40 padded 64-cell sentences instead of 2.
    cell_set_len = 64
    obs = pd.DataFrame(
        {
            "cell_type": ["K562"] * 80,
            "batch": [f"lane-{i % 40}" for i in range(80)],
            "gem_group": [PLACEHOLDER_GEM_GROUP] * 80,
            "perturbation": ["GENE_A"] * 80,
        }
    )
    fragmented_sizes = obs.groupby(["cell_type", "batch", "perturbation"], observed=True).size().to_numpy()
    pooled_sizes = obs.groupby(["cell_type", "gem_group", "perturbation"], observed=True).size().to_numpy()

    fragmented_sentences = int(np.sum((fragmented_sizes + cell_set_len - 1) // cell_set_len))
    pooled_sentences = int(np.sum((pooled_sizes + cell_set_len - 1) // cell_set_len))
    assert fragmented_sentences == 40
    assert pooled_sentences == 2
