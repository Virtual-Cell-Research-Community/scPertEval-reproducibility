"""Unit tests for Round 6 model adapters (Track 1 scGenePT, Track 2 TxPert & VCI, Track 3 cycleCDR & PrePR-CT)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

from models.cyclecdr.train_predict import EXPR_SCALE as CYCLECDR_EXPR_SCALE
from models.cyclecdr.train_predict import evaluate_validation as cyclecdr_evaluate_validation
from models.cyclecdr.train_predict import parse_drug_and_scaled_log_dose as cycle_parse_dose
from models.gperturb.train_predict import cell_covariates as gperturb_cell_covariates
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
        "scgenept.toml": ("scgenept", "point", "5847c57e4cccd9949a7f0b5f3775d5dcae5a5eac"),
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
            vci_genetic_src = (ROOT / conf["adapter"]["genetic_context_path"]).read_text()
            assert 'configs/models/vci.toml' in vci_genetic_src
            assert 'vci-genetic-context.toml' not in vci_genetic_src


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


def test_cyclecdr_unscaled_log1p_and_clamped_validation_r2() -> None:
    assert CYCLECDR_EXPR_SCALE == 1.0

    class DummyCycleModel:
        def eval(self) -> None:
            pass

        def train(self) -> None:
            pass

        def predict_treated(self, c_b: torch.Tensor, unique_drug_batch, inv_b: torch.Tensor, dose_b: torch.Tensor) -> torch.Tensor:
            # Predict control + 0.5 on gene 0..3, creating large error relative to zero-variance validation DE genes 2..3
            out = c_b.clone()
            out[:, 2:4] = 2.0
            return out

    dev_X = np.array(
        [
            [1.0, 2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0, 0.0],
            [1.5, 2.5, 0.0, 1e-4],
            [1.5, 2.5, 0.0, 0.0],
            [1.0, 2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0, 0.0],
            [1.1, 2.1, 0.5, 0.8],
            [0.9, 1.9, 0.4, 0.9],
        ],
        dtype=np.float32,
    )
    dev_contexts = np.array(["MCF7", "MCF7", "MCF7", "MCF7", "K562", "K562", "K562", "K562"])
    dev_labels = np.array(
        [
            "control",
            "control",
            "Flavopiridol HCl::10nM",
            "Flavopiridol HCl::10nM",
            "control",
            "control",
            "Belinostat (PXD101)::100nM",
            "Belinostat (PXD101)::100nM",
        ]
    )
    val_pairs = {("MCF7", "Flavopiridol HCl::10nM"), ("K562", "Belinostat (PXD101)::100nM")}
    val_de_indices = {
        ("MCF7", "Flavopiridol HCl::10nM"): np.array([2, 3], dtype=np.int64),
        ("K562", "Belinostat (PXD101)::100nM"): np.array([0, 1], dtype=np.int64),
    }
    metrics = cyclecdr_evaluate_validation(
        DummyCycleModel(),
        dev_X=dev_X,
        dev_contexts=dev_contexts,
        dev_labels=dev_labels,
        val_pairs=val_pairs,
        drug_to_idx={"Flavopiridol HCl": 0, "Belinostat (PXD101)": 1},
        unique_drug_batch=None,
        val_de_indices=val_de_indices,
        device="cpu",
    )
    assert metrics["val_r2_de50_unclamped"] < -1000.0
    assert metrics["val_r2_de50"] >= 0.0
    assert metrics["val_r2_all"] >= 0.0
    assert metrics["val_score"] == pytest.approx(0.5 * (metrics["val_r2_all"] + metrics["val_r2_de50"]))


def test_latent_additive_and_squidiff_bugfix_contracts() -> None:
    import ast

    import anndata as ad
    import pandas as pd

    from models.sams_vae_s.train_predict import context_split_masks

    la_conf = tomllib.loads((ROOT / "configs/models/latent-additive.toml").read_text())
    assert la_conf["training"]["max_epochs"] == 500
    assert la_conf["training"]["min_epochs"] == 5
    assert la_conf["training"]["patience"] == 50

    la_src = (ROOT / "models/latent_additive/train_predict.py").read_text()
    ast.parse(la_src)
    assert "train_targets = np.flatnonzero(train & is_treated)" in la_src
    assert "val_targets = np.flatnonzero(val & is_treated)" in la_src

    split = json.loads((ROOT / "configs/experiments/sciplex3-nine-drug-context-transfer.json").read_text())
    fold_spec = split["folds"][0]
    held = fold_spec["test_context"]
    train_ctxs = fold_spec["train_contexts"]
    val_ctx, val_pert = min(validation_context_pairs(split, 0))
    other_ctx = next(c for c in train_ctxs if c != val_ctx)
    obs = pd.DataFrame(
        {
            "context": [held, held, val_ctx, val_ctx, other_ctx, other_ctx],
            "model_perturbation": [
                "control",
                val_pert,
                "control",
                val_pert,
                "control",
                val_pert,
            ],
        },
        index=[f"c{i}" for i in range(6)],
    )
    dummy = ad.AnnData(X=np.zeros((6, 3), dtype=np.float32), obs=obs)
    train, val = context_split_masks(dummy, split, 0)
    permitted = train | val
    data = dummy[permitted].copy()
    train_p, val_p = train[permitted], val[permitted]
    is_treated = data.obs.model_perturbation.astype(str).to_numpy() != "control"
    train_targets = np.flatnonzero(train_p & is_treated)
    val_targets = np.flatnonzero(val_p & is_treated)
    # Only other_ctx treated cell c5 enters train_targets; zero controls (c0,c2,c4) and zero held-out cells (c0,c1)!
    assert list(data.obs_names[train_targets]) == ["c5"]
    assert list(data.obs_names[val_targets]) == ["c3"]

    sq_conf = tomllib.loads((ROOT / "configs/models/squidiff.toml").read_text())
    assert "0.9999 EMA" in sq_conf["training"]["checkpoint_selection"]
    sq_src = (ROOT / "models/squidiff/train_context.py").read_text()
    ast.parse(sq_src)
    assert 'ckpt = handle.directory/"checkpoints/ema_0.9999.pt"' in sq_src
    assert "param.copy_(ema_param)" in sq_src
    assert "idx = rng.choice(treated, size=BATCH, replace=False)" in sq_src


def test_gperturb_cell_covariates_includes_qc_and_onehot_context() -> None:
    import pandas as pd

    contexts = ["hepg2", "jurkat", "k562", "rpe1"]
    obs = pd.DataFrame(
        {
            "total_counts": [1000.0, 2000.0, 4000.0, 500.0],
            "n_genes_by_counts": [250.0, 600.0, 800.0, 200.0],
            "context": ["k562", "hepg2", "rpe1", "jurkat"],
        }
    )
    cov = gperturb_cell_covariates(obs, contexts)
    assert cov.shape == (4, 6)
    assert np.allclose(cov[:, 0].numpy(), np.log([1000.0, 2000.0, 4000.0, 500.0]))
    assert np.allclose(cov[:, 1].numpy(), [0.25, 0.30, 0.20, 0.40])
    expected_onehot = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert np.allclose(cov[:, 2:].numpy(), expected_onehot)

    bad_obs = obs.copy()
    bad_obs.loc[0, "context"] = "unknown_line"
    with pytest.raises(ValueError, match="Unknown cell-line context"):
        gperturb_cell_covariates(bad_obs, contexts)
