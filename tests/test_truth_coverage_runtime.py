from __future__ import annotations

import anndata as ad
import numpy as np
from scperteval.blocks import spaces
from scperteval.protocols import metrics
from scperteval.types import Protocol

from analyses.ranking_sensitivity.truth_coverage_runtime import REASON_MAP, evaluate_fold


def test_current_empty_gene_space_reason_maps_to_frozen_analysis_vocabulary():
    assert REASON_MAP["empty_gene_space"] == "empty_feature_set"


def test_evaluate_fold_emits_ground_truth_only_availability(monkeypatch):
    rng = np.random.default_rng(1)
    labels = ["control"] * 60
    parts = [rng.poisson(1, size=(60, 20)).astype(np.float32)]
    for index, perturbation in enumerate(["pertA", "pertB", "pertC", "pertD"]):
        values = rng.poisson(1, size=(20, 20)).astype(np.float32)
        values[:, index : index + 3] += 5
        parts.append(values)
        labels.extend([perturbation] * 20)
    dataset_adata = ad.AnnData(np.vstack(parts))
    dataset_adata.var_names = [f"g{i}" for i in range(20)]
    dataset_adata.obs["perturbation"] = labels
    protocols = [
        Protocol("atlas-a", metrics.mse, representation="centroid", better="lower", perfect=0.0),
        Protocol("atlas-b", metrics.pearson, representation="centroid", space=spaces.full()),
    ]
    monkeypatch.setattr(
        "analyses.ranking_sensitivity.truth_coverage_runtime.applicable_protocol_ids",
        lambda task, path=None: {protocol.name for protocol in protocols},
    )
    monkeypatch.setattr(
        "analyses.ranking_sensitivity.truth_coverage_runtime.build_protocols",
        lambda path=None: protocols,
    )
    result = evaluate_fold(
        dataset_adata,
        task="synthetic",
        fold_label="fold-0",
        expected_units=["pertA", "pertB", "pertC", "pertD"],
        minimum_cells=10,
        workers=1,
    )
    assert len(result) == 8
    assert result["ground_truth_defined"].all()
    assert set(result.columns) == {
        "task",
        "fold",
        "protocol_id",
        "evaluation_unit",
        "ground_truth_defined",
        "undefined_reason",
        "self_score",
    }
    assert not np.isnan(result["self_score"]).any()


def test_task_protocols_follow_the_task_manifest():
    from analyses.ranking_sensitivity.truth_coverage_runtime import task_protocols

    counts = {
        "essential_perturbation_generalization": (122, 14),
        "genetic_context_transfer": (122, 14),
        "chemical_context_transfer": (108, 7),
    }
    for task, (total, retrieval) in counts.items():
        protocols = task_protocols(task)
        assert len(protocols) == total
        assert sum(protocol.group == "atlas-retrieval" for protocol in protocols) == retrieval


def test_constant_zero_deg_panel_marks_r2_undefined_in_coverage_and_prediction(monkeypatch):
    from analyses.ranking_sensitivity.atlas_runtime import build_protocols
    from analyses.ranking_sensitivity.prediction_runtime import evaluate_prediction, prepare_prediction_fold

    rng = np.random.default_rng(11)
    # 60 genes: control expresses all 60; pertZero has zero counts across the first 55 strongly
    # expressed control genes so Top-50 DEGs (by Welch t-test significance) are all zero in pertZero.
    ctrl = rng.uniform(2.0, 4.0, size=(120, 60)).astype(np.float32)
    pert_zero = np.zeros((30, 60), dtype=np.float32)
    pert_vary = ctrl[:30].copy()
    pert_vary[:, :50] += np.linspace(1.0, 5.0, 50, dtype=np.float32)

    truth = ad.AnnData(np.vstack([ctrl, pert_zero, pert_vary]))
    truth.var_names = [f"g{i}" for i in range(60)]
    truth.obs["perturbation"] = ["control"] * 120 + ["pertZero"] * 30 + ["pertVary"] * 30

    pred_cells = rng.uniform(0.5, 2.5, size=(60, 60)).astype(np.float32)
    prediction = ad.AnnData(pred_cells)
    prediction.var_names = truth.var_names.copy()
    prediction.obs["perturbation"] = ["pertZero"] * 30 + ["pertVary"] * 30

    by_name = {protocol.name: protocol for protocol in build_protocols()}
    selected = [
        by_name["atlas-9d5a81b78415"],  # R², pseudobulk, uncentered, Top-50 DEGs
        by_name["atlas-dc86e02d8006"],  # Pearson, pseudobulk, uncentered, Top-50 DEGs
    ]
    monkeypatch.setattr(
        "analyses.ranking_sensitivity.truth_coverage_runtime.applicable_protocol_ids",
        lambda task, path=None: {protocol.name for protocol in selected},
    )
    monkeypatch.setattr(
        "analyses.ranking_sensitivity.truth_coverage_runtime.build_protocols",
        lambda path=None: selected,
    )

    avail = evaluate_fold(
        truth,
        task="chemical_context_transfer",
        fold_label="holdout-a549",
        expected_units=["pertVary", "pertZero"],
        minimum_cells=10,
        workers=1,
    ).set_index(["protocol_id", "evaluation_unit"])

    for pid in ("atlas-9d5a81b78415", "atlas-dc86e02d8006"):
        assert not bool(avail.loc[(pid, "pertZero"), "ground_truth_defined"])
        assert avail.loc[(pid, "pertZero"), "undefined_reason"] == "constant_truth"
        assert np.isnan(avail.loc[(pid, "pertZero"), "self_score"])
        assert bool(avail.loc[(pid, "pertVary"), "ground_truth_defined"])

    prepared = prepare_prediction_fold(
        truth,
        task="chemical_context_transfer",
        fold_label="holdout-a549",
        protocols=selected,
        minimum_cells=10,
        workers=1,
    )
    scored = evaluate_prediction(
        prepared,
        prediction,
        task="chemical_context_transfer",
        fold_label="holdout-a549",
        model="linear",
        training_seed=42,
        expected_units=["pertVary", "pertZero"],
        protocols=selected,
        held_out_context="A549",
    ).set_index(["protocol_id", "evaluation_unit"])

    for pid in ("atlas-9d5a81b78415", "atlas-dc86e02d8006"):
        assert np.isnan(scored.loc[(pid, "pertZero"), "score"])
        assert not bool(scored.loc[(pid, "pertZero"), "score_defined"])
        assert scored.loc[(pid, "pertZero"), "undefined_reason"] == "constant_truth"
        assert bool(scored.loc[(pid, "pertVary"), "score_defined"])
