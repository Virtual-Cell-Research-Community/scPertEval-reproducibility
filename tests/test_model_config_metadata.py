"""Regression checks for model declaration TOMLs and archival output contracts."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import anndata as ad
import numpy as np

from workflows.evaluate import apply_prediction_evaluation_transform

ROOT = Path(__file__).resolve().parents[1]


def test_every_model_toml_declares_a_supported_evaluation_transform() -> None:
    sample = ad.AnnData(X=np.array([[1.0, 2.0], [0.5, 1.5]], dtype=np.float32))
    for path in sorted((ROOT / "configs" / "models").glob("*.toml")):
        config = tomllib.loads(path.read_text())
        transform = config.get("output", {}).get("evaluation_transform")
        assert transform is not None, f"{path.name} is missing [output].evaluation_transform"
        transformed = apply_prediction_evaluation_transform(sample, str(transform))
        assert transformed.shape == sample.shape, f"{path.name} failed transform {transform!r}"


def test_txpert_presage_and_tabicl_output_declarations_match_archival_contract() -> None:
    experiment = json.loads(
        (
            ROOT / "configs" / "experiments" / "replogle-weissman-2022-k562-essential-perturbation-generalization.json"
        ).read_text()
    )
    fold0_targets = experiment["split"]["test_targets_per_fold"][0]
    n_genes = experiment["gene_panel"]["n_genes"]

    txpert = tomllib.loads((ROOT / "configs" / "models" / "txpert-public.toml").read_text())
    assert txpert["capability"] == "point"
    assert txpert["output"]["space"] == "normalize_total_10000_log1p"
    assert txpert["output"]["evaluation_transform"] == "identity"
    assert txpert["validation"]["prediction_shape"] == [fold0_targets, n_genes]

    for name in ("presage.toml", "tabicl.toml"):
        cfg = tomllib.loads((ROOT / "configs" / "models" / name).read_text())
        assert cfg["output"]["native_prediction_space"] == "control-centered log1p delta"
        assert cfg["output"]["adapter_postprocess"] == "add_control_mean"
        assert cfg["output"]["space"] == "normalize_total_10000_log1p"
        assert cfg["output"]["evaluation_transform"] == "identity"


def test_ranked_baseline_tomls_declare_unified_point_capability_and_output_space() -> None:
    for name in ("no-change.toml", "fold-mean.toml", "linear.toml"):
        cfg = tomllib.loads((ROOT / "configs" / "models" / name).read_text())
        assert cfg["capability"] == "point"
        assert "models/baselines/baselines.py" in cfg["adapter"]["path"]
        assert "models/baselines/context_baselines.py" in cfg["adapter"]["path"]
        assert cfg["output"]["space"] == "normalize_total_10000_log1p"
        assert cfg["output"]["evaluation_transform"] == "identity"
        by_task = cfg.get("capability_by_task")
        if by_task is not None:
            assert by_task == {"unseen-perturbation": "point", "leave-one-context-out": "point"}


def test_crispr_mean_weights_treated_cells_and_excludes_controls_and_test():
    from scipy.sparse import csr_matrix

    from models.baselines.perturbation_baselines import predict_perturbation_baseline

    data = ad.AnnData(csr_matrix([[1.0, 2.0], [3.0, 4.0], [8.0, 9.0], [99.0, 99.0], [77.0, 77.0]]))
    data.var_names = ["A", "C"]
    data.obs["perturbation"] = ["A", "A", "B", "C", "control"]
    fold = {"train": ["ctrl", "A+ctrl"], "val": ["B+ctrl"], "test": ["C+ctrl"]}
    result = predict_perturbation_baseline("crispr-informed-mean", data, fold)
    np.testing.assert_allclose(result.X, [[4.0, 0.0]])
    assert result.obs["perturbation"].tolist() == ["C"]


def test_every_ranked_and_expansion_model_has_figure_label_and_color() -> None:
    import hashlib

    import pandas as pd

    from analyses.ranking_sensitivity.atlas_figures import BASELINES, MODEL_COLORS, MODEL_LABELS
    from scripts.evaluate_atlas_production_benchmark import EXPANSION_CANDIDATES, tracks

    all_models = {
        model for track in tracks(ROOT).values() for model in (*track.models, *EXPANSION_CANDIDATES.get(track.key, ()))
    }
    assert all_models <= set(MODEL_LABELS)
    assert all_models <= set(MODEL_COLORS)
    assert {"no-change", "fold-mean", "crispr-informed-mean", "linear"} == BASELINES
    declared_tomls = {path.stem for path in (ROOT / "configs" / "models").glob("*.toml")}
    assert all_models <= declared_tomls

    expansion_dir = ROOT / "analyses" / "ranking_sensitivity" / "model-expansion-6ecd92a-a957c57"
    provenance = json.loads((expansion_dir / "provenance.json").read_text())
    assert provenance["atlas_revision"] == "6ecd92a"
    assert provenance["n_detail_bundles"] == 222
    for filename, expected_sha in provenance["source_data_sha256"].items():
        actual_sha = hashlib.sha256((expansion_dir / filename).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"{filename} SHA-256 mismatch"
    winner_models = set(pd.read_csv(expansion_dir / "winner-shares.csv")["model"])
    assert "squidiff" not in winner_models
    assert winner_models <= all_models
