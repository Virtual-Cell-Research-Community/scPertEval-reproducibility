"""Unit tests for Round 6 model adapters (Track 1 scGenePT, Track 2 TxPert & VCI, Track 3 cycleCDR & PrePR-CT)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

from models.cyclecdr.train_predict import parse_drug_and_scaled_log_dose as cycle_parse_dose
from models.prepr_ct.train_predict import build_control_coexpression_graphs
from models.scgenept.train_predict import GenePTEncoder, build_safe_genept_embedding_matrix
from models.state.context_config import validation_context_pairs
from models.txpert_xcell.extend_string_v11_5 import SUPPLEMENT_TARGETS, ZERO_EDGE_TARGET
from models.vci.train_genetic_context import (
    GPUResidentVCIGeneticBatcher,
    build_genetic_treatment_catalog,
)
from scripts.evaluate_atlas_production_benchmark import EXPANSION_CANDIDATES

ROOT = Path(__file__).resolve().parents[1]


def test_round6_candidates_registered_and_declarations_valid() -> None:
    assert "txpert-xcell-gat" in EXPANSION_CANDIDATES["genetic-context"]
    assert "vci" in EXPANSION_CANDIDATES["genetic-context"]
    assert "cyclecdr" in EXPANSION_CANDIDATES["chemical-context"]
    assert "prepr-ct" in EXPANSION_CANDIDATES["chemical-context"]
    assert "scgenept" in EXPANSION_CANDIDATES["essential"]

    expected = {
        "vci.toml": ("vci", "population", "e1983cacab8495c7c387d77ae604ff67cfd67720"),
        "txpert-xcell-gat.toml": ("txpert-xcell-gat", "point", "08d82eea86746b044cf7531f4ec8c5f60e1cb73f"),
        "cyclecdr.toml": ("cyclecdr", "population", "0e4db79469882c898410a1111f9ce229a9f1ef4b"),
        "prepr-ct.toml": ("prepr-ct", "population", "85bed3085cc1e1385a0e9675468b5527413b8d81"),
        "scgenept.toml": ("scgenept", "point", "5847c57e4ccc897476d8458734d5f5b3a845816c"),
    }
    for filename, (model_id, capability, rev) in expected.items():
        conf = tomllib.loads((ROOT / "configs/models" / filename).read_text())
        assert conf["id"] == model_id
        assert conf["capability"] == capability
        assert conf["implementation"]["revision"] == rev
        assert conf["training"]["seed"] == 42
        assert (ROOT / conf["adapter"]["path"]).is_file()
        if filename == "vci.toml":
            assert conf["modalities"] == ["genetic", "chemical"]
            assert (ROOT / conf["adapter"]["genetic_context_path"]).is_file()


def test_txpert_string_v11_5_supplement_covers_all_13_official_targets() -> None:
    assert len(SUPPLEMENT_TARGETS) == 13
    assert {"ALG1L", "C14orf178", "CCDC144NL", "ALDOA", "TIMM23B"} <= set(SUPPLEMENT_TARGETS)
    assert ZERO_EDGE_TARGET[0] == "C16orf86"
    assert ZERO_EDGE_TARGET[1] == "ENSG00000159761"


def test_vci_genetic_treatment_catalog_and_gpu_resident_batcher() -> None:
    split = json.loads((ROOT / "configs/experiments/replogle-nadig-four-context-50-cell.json").read_text())
    categories, label_to_idx, eye = build_genetic_treatment_catalog(split)
    assert len(categories) == 481
    assert categories[0] == "control"
    assert eye.shape == (481, 481)
    assert torch.allclose(eye.sum(dim=1), torch.ones(481))

    val_pairs = validation_context_pairs(split, 0)
    held = split["folds"][0]["test_context"]
    train_ctxs = split["folds"][0]["train_contexts"]
    targets = categories[1:8]

    rows_ctx: list[str] = []
    rows_lbl: list[str] = []
    for ctx in train_ctxs[:2]:
        rows_ctx.extend([ctx] * 3)
        rows_lbl.extend(["control"] * 3)
        for t in targets:
            if (ctx, t) in val_pairs:
                continue
            rows_ctx.extend([ctx] * 4)
            rows_lbl.extend([t] * 4)
    # Add marginal held-out controls ONLY
    rows_ctx.extend([held] * 6)
    rows_lbl.extend(["control"] * 6)

    n = len(rows_ctx)
    genes_cpu = np.arange(n * 12, dtype=np.float32).reshape(n, 12)
    tidx = np.array([label_to_idx[lbl] for lbl in rows_lbl], dtype=np.int64)
    covs = np.zeros((n, 4), dtype=np.float32)

    batcher = GPUResidentVCIGeneticBatcher(
        genes_cpu=genes_cpu,
        treatment_indices=tidx,
        treatment_eye=eye,
        covariate_onehot=covs,
        contexts=np.asarray(rows_ctx),
        batch_size=8,
        device="cpu",
        cf_samples=3,
    )
    for ctx, t_i in batcher.pools:
        assert ctx != held
        assert t_i != 0
        assert (ctx, categories[t_i]) not in val_pairs

    batches = list(batcher.iter_epoch())
    assert len(batches) == n // 8
    g_b, p_b, c_b, cf_p_b, cf_out_b = batches[0]
    assert g_b.shape == (8, 12)
    assert p_b.shape == (8, 481)
    assert c_b[0].shape == (8, 4)
    assert cf_p_b.shape == (8, 481)
    assert len(cf_out_b) == 8
    for item in cf_out_b:
        if item is not None:
            assert item.shape == (3, 12)


def test_cyclecdr_log_dose_scaling_and_prepr_ct_control_graphs() -> None:
    d1, s1 = cycle_parse_dose("Belinostat (PXD101)::10nM")
    d2, s2 = cycle_parse_dose("Belinostat (PXD101)::100nM")
    d3, s3 = cycle_parse_dose("Belinostat (PXD101)::1000nM")
    d4, s4 = cycle_parse_dose("Belinostat (PXD101)::10000nM")
    assert d1 == d2 == d3 == d4 == "Belinostat (PXD101)"
    assert (s1, s2, s3, s4) == pytest.approx((0.25, 0.50, 0.75, 1.00))

    rng = np.random.default_rng(42)
    # 30 control cells + 10 treated cells (with huge spike) across 2 contexts and 6 genes
    X_ctrl = rng.normal(size=(30, 6)).astype(np.float32)
    X_treat = np.full((10, 6), 999.0, dtype=np.float32)
    X = np.vstack([X_ctrl, X_treat])
    ctxs = np.array(["A549"] * 15 + ["K562"] * 15 + ["A549"] * 5 + ["K562"] * 5)
    lbls = np.array(["control"] * 30 + ["Hesperadin::100nM"] * 10)

    graphs = build_control_coexpression_graphs(X, ctxs, lbls, all_contexts=["A549", "K562"], top_directed_edges=10)
    for ctx in ("A549", "K562"):
        gx, ge = graphs[ctx]
        assert gx.shape == (6, 2)
        # Verify treated 999.0 rows never entered control node features!
        assert float(gx[:, 0].abs().max()) < 5.0
        assert ge.shape[0] == 2
        assert ge.shape[1] <= 10
        # Zero self-loops
        assert not bool((ge[0] == ge[1]).any())


def test_scgenept_safe_embedding_matrix_preserves_pad_and_encoder_trains() -> None:
    class DummyVocab:
        def __init__(self) -> None:
            self._idx = {"<pad>": 0, "<cls>": 1, "TP53": 2, "MYC": 3}

        def __len__(self) -> int:
            return len(self._idx)

        def __contains__(self, key: str) -> bool:
            return key in self._idx

        def __getitem__(self, key: str) -> int:
            # Mirrors GeneVocab after set_default_index(vocab["<pad>"])
            return self._idx.get(key, 0)

    vocab = DummyVocab()
    gene_embs = {
        "TP53": np.full(16, 3.5, dtype=np.float32),
        "NOT_IN_VOCAB_GENE": np.full(16, 99.0, dtype=np.float32),
        "<pad>": np.full(16, -42.0, dtype=np.float32),
    }
    mat, mapped, skipped = build_safe_genept_embedding_matrix(
        ["TP53", "MYC", "NOT_IN_VOCAB_GENE", "<pad>"],
        vocab,
        gene_embs,
        embed_dim=16,
        seed=42,
    )
    assert mat.shape == (4, 16)
    assert mapped == ["TP53"]
    assert skipped == ["NOT_IN_VOCAB_GENE", "<pad>"]
    # <pad> row must stay strictly 0.0 (never overwritten by NOT_IN_VOCAB_GENE!)
    assert np.all(mat[0] == 0.0)
    assert np.allclose(mat[2], 3.5)

    enc = GenePTEncoder(4, 8, padding_idx=0, genept_lookup_embed=mat, genept_embs_size=16)
    tokens = torch.tensor([[0, 2, 3]], dtype=torch.long)
    out = enc(tokens)
    assert out.shape == (1, 3, 8)
    (out * torch.arange(1, 9, dtype=torch.float32)).sum().backward()
    assert enc.embedding.weight.grad is not None
    assert float(enc.embedding.weight.grad[0].abs().max()) == 0.0
    assert float(enc.embedding.weight.grad[2].abs().max()) > 0.0
