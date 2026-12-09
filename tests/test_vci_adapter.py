"""Unit tests for the Track 3 VCI chemical context-transfer adapter."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

from models.state.context_config import validation_context_pairs
from models.vci.train_predict import (
    FoldVCIFitDataset,
    build_treatment_lookup,
    parse_drug_and_scaled_dose,
)
from scripts.evaluate_atlas_production_benchmark import EXPANSION_CANDIDATES

ROOT = Path(__file__).resolve().parents[1]


def test_vci_registered_in_evaluator_and_declaration() -> None:
    assert "vci" in EXPANSION_CANDIDATES["chemical-context"]
    conf = tomllib.loads((ROOT / "configs/models/vci.toml").read_text())
    assert conf["id"] == "vci"
    assert conf["capability"] == "population"
    assert conf["implementation"]["revision"] == "e1983cacab8495c7c387d77ae604ff67cfd67720"
    assert conf["training"]["seed"] == 42


def test_vci_dose_scaling_and_distinct_drug_dose_encodings() -> None:
    split = json.loads((ROOT / "configs/experiments/sciplex3-nine-drug-context-transfer.json").read_text())
    categories, lookup = build_treatment_lookup(split)
    assert len(categories) == 10
    assert categories[0] == "control"
    assert len(lookup) == 37
    assert np.allclose(lookup["control"], np.zeros(10, dtype=np.float32))

    drug, scaled = parse_drug_and_scaled_dose("Hesperadin::100nM")
    assert drug == "Hesperadin"
    assert scaled == pytest.approx(0.01)
    _, scaled_max = parse_drug_and_scaled_dose("Hesperadin::10000nM")
    assert scaled_max == pytest.approx(1.0)


def test_vci_fit_dataset_excludes_validation_and_heldout_from_counterfactual_pools() -> None:
    split = json.loads((ROOT / "configs/experiments/sciplex3-nine-drug-context-transfer.json").read_text())
    _, lookup = build_treatment_lookup(split)
    val_pairs = validation_context_pairs(split, 0)
    held = split["folds"][0]["test_context"]
    assert held == "A549"
    assert len(val_pairs) == 4

    treated_labels = sorted(k for k in lookup if k != "control")
    rows_ctx: list[str] = []
    rows_lbl: list[str] = []
    for ctx in ("K562", "MCF7"):
        rows_ctx.extend([ctx] * 3)
        rows_lbl.extend(["control"] * 3)
        for lbl in treated_labels[:6]:
            if (ctx, lbl) in val_pairs:
                continue
            rows_ctx.extend([ctx] * 4)
            rows_lbl.extend([lbl] * 4)
    rows_ctx.extend(["A549"] * 5)
    rows_lbl.extend(["control"] * 5)

    n = len(rows_ctx)
    ds = FoldVCIFitDataset(
        genes=torch.arange(n * 8, dtype=torch.float32).reshape(n, 8),
        treatments=torch.stack([torch.from_numpy(lookup[lbl]) for lbl in rows_lbl]),
        covariate_onehot=torch.zeros((n, 3), dtype=torch.float32),
        contexts=np.asarray(rows_ctx),
        labels=np.asarray(rows_lbl),
        treated_treatment_catalog=torch.stack([torch.from_numpy(lookup[lbl]) for lbl in treated_labels]),
        treated_label_catalog=treated_labels,
        cf_samples=2,
    )

    for key in ds.pools:
        assert key not in val_pairs
        assert key[0] != "A549"
        assert key[1] != "control"

    a549_idx = rows_ctx.index("A549")
    _, _, _, _, cf_genes = ds[a549_idx]
    assert cf_genes is None

    k562_idx = rows_ctx.index("K562")
    _, _, _, _, cf_genes_k562 = ds[k562_idx]
    assert cf_genes_k562 is not None
    assert cf_genes_k562.shape == (2, 8)
