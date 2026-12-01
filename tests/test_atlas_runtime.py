from __future__ import annotations

from functools import partial

import numpy as np
import pytest
from scperteval.blocks import spaces
from scperteval.protocols import metrics
from scperteval.types import PerturbationDEResult

from analyses.ranking_sensitivity.atlas_runtime import (
    PROFILE_METRICS,
    build_protocols,
    cosine,
    de_f1,
    de_jaccard,
    de_overlap,
    de_overlap_at_truth_size,
    de_precision,
    de_recall,
    load_eligible_families,
    pearson,
    spearman,
    squared_pearson,
    target_key_for_task,
    weighted_pearson,
)


def test_every_eligible_family_resolves_to_one_concrete_protocol():
    families = load_eligible_families()
    protocols = build_protocols()
    assert len(protocols) == 115
    assert [protocol.name for protocol in protocols] == families["family_id"].tolist()
    assert len({protocol.name for protocol in protocols}) == 115
    assert all(not protocol.parameterised for protocol in protocols)


def test_resolved_protocol_representations_match_the_frozen_manifest():
    families = load_eligible_families().set_index("family_id")
    expected = {"PBULK": "centroid", "SC": "population", "DE": "de"}
    for protocol in build_protocols():
        row = families.loc[protocol.name]
        assert protocol.representation == expected[row["population"]]
        if protocol.representation == "de":
            assert isinstance(protocol.metric, partial)


def test_target_policy_is_part_of_the_executable_panel():
    families = load_eligible_families().set_index("family_id")
    protocols = {protocol.name: protocol for protocol in build_protocols()}
    # Retrieval families resolve target policies on the shared gene axis (tests/test_retrieval.py).
    direct = families[families["cross_perturbation_group"] == ""]
    target_rows = direct[direct["target_operation"] != "no_target_operation"]
    assert len(target_rows) == 5
    for family_id, row in target_rows.iterrows():
        protocol = protocols[family_id]
        operation = row["target_operation"]
        cache_key = protocol.space.cache_key
        assert cache_key[0:2] == ("combine", "union" if operation == "force_include_target" else "difference")
        assert cache_key[-1] == spaces.own_target().cache_key


def test_de_metric_parameters_preserve_the_frozen_family_semantics():
    families = load_eligible_families().set_index("family_id")
    protocols = {protocol.name: protocol for protocol in build_protocols()}

    auroc = protocols["atlas-536de444734a"]
    assert auroc.metric.func is metrics.de_auroc
    assert auroc.metric.keywords == {"padj": 0.05, "top_k": 50, "rank_by": "significance"}
    # A classifier needs both positive and negative genes; the DEG selector therefore belongs to
    # the pure metric rather than pre-filtering its universe to positives only.
    assert auroc.space.cache_key == spaces.full().cache_key

    spearman = protocols["atlas-aa0897b93146"]
    assert spearman.metric.func is metrics.de_spearman
    assert spearman.metric.keywords["degs_only"] is True
    assert spearman.metric.keywords["top_k"] == 2000
    assert families.loc[spearman.name, "feature_set"] == "DEG"


def test_namespaced_genetic_context_uses_the_bare_model_target_column():
    assert (
        target_key_for_task(
            "genetic_context_transfer",
            ["perturbation", "evaluation_condition", "model_perturbation"],
        )
        == "model_perturbation"
    )
    assert target_key_for_task("essential_perturbation_generalization", ["perturbation"]) is None


@pytest.mark.parametrize("metric_name", ["r2", "clipped-r2", "explained-variance"])
def test_variance_normalized_profile_metrics_return_nan_on_constant_or_singleton_truth(metric_name: str):
    metric = PROFILE_METRICS[metric_name]
    for gt in (np.zeros(50), np.full(50, 2.5)):
        assert np.isnan(metric(gt, gt.copy(), None))
        assert np.isnan(metric(gt, np.ones(50), None))
        assert np.isnan(metric(gt, np.linspace(0.0, 1.0, 50), None))
    assert np.isnan(metric(np.array([2.0]), np.array([2.0]), None))
    assert np.isnan(metric(np.array([2.0]), np.array([0.5]), None))
    assert np.isnan(metric(np.array([]), np.array([]), None))


def test_variance_normalized_profile_metrics_preserve_finite_scores_on_varying_truth():
    gt = np.array([2.0, 4.0, 6.0, 8.0])
    mean_pred = np.full_like(gt, gt.mean())
    off_scale = 3.0 * gt - 10.0
    assert PROFILE_METRICS["r2"](gt, gt.copy(), None) == pytest.approx(1.0)
    assert PROFILE_METRICS["r2"](gt, mean_pred, None) == pytest.approx(0.0)
    assert PROFILE_METRICS["r2"](gt, off_scale, None) == pytest.approx(-3.0)
    assert PROFILE_METRICS["clipped-r2"](gt, off_scale, None) == pytest.approx(0.0)
    assert PROFILE_METRICS["explained-variance"](gt, gt + 5.0, None) == pytest.approx(1.0)


class _WeightCtx:
    current_pert = "p"

    class cfg:
        truth = "truth"

    def __init__(self, statistic):
        self.statistic = np.asarray(statistic, dtype=float)

    def de(self, pert, truth, ref):
        return type("_DE", (), {"statistic": self.statistic})()


def test_constant_prediction_scores_zero_while_constant_truth_remains_nan():
    varying = np.array([0.0, 1.0, 2.0, -0.5, 3.0, 1.5, 0.2])
    zeros = np.zeros_like(varying)
    constant = np.full_like(varying, 0.1)

    for metric in (pearson, spearman, squared_pearson):
        assert metric(varying, zeros, None) == 0.0
        assert metric(varying, constant, None) == 0.0
        assert np.isnan(metric(zeros, varying, None))
        assert np.isnan(metric(constant, varying, None))
        assert np.isnan(metric(constant, constant, None))
        assert np.isnan(metric(np.array([1.0]), np.array([2.0]), None))

    assert cosine(varying, zeros, None) == 0.0
    assert cosine(constant, constant, None) == pytest.approx(1.0)
    assert np.isnan(cosine(zeros, varying, None))
    assert np.isnan(cosine(zeros, zeros, None))
    assert np.isnan(cosine(np.array([]), np.array([]), None))

    ctx = _WeightCtx([5.0, 2.0, 1.0, 3.0, 0.5, 1.5, 4.0])
    assert weighted_pearson(varying, zeros, ctx) == 0.0
    assert weighted_pearson(varying, constant, ctx) == 0.0
    assert np.isnan(weighted_pearson(zeros, varying, ctx))
    assert np.isnan(weighted_pearson(constant, varying, ctx))
    assert np.isnan(weighted_pearson(constant, constant, ctx))

    # Subset-space slicing aligns full-panel DE statistics with subsetted gt/prediction profiles.
    class _FixedSubsetSpace(spaces.SubsetSpace):
        per_pert = False
        cache_key = ("fixed", 0, 2, 4)

        def select(self, _ctx, _pert):
            return np.array([0, 2, 4])

    class _SubsetWeightCtx(_WeightCtx):
        current_space = _FixedSubsetSpace()

    sub_ctx = _SubsetWeightCtx([5.0, 99.0, 1.0, 99.0, 0.5, 99.0, 99.0])
    sub_gt = np.array([1.0, 2.0, 4.0])
    sub_pred = np.array([1.0, 2.0, 4.0])
    assert weighted_pearson(sub_gt, sub_pred, sub_ctx) == pytest.approx(1.0)


@pytest.mark.parametrize("rank_by", ["absolute_effect", "significance"])
def test_zero_and_constant_de_predictions_score_zero_independent_of_gene_order(rank_by: str):
    gt = PerturbationDEResult(
        np.array([6.0, -5.0, 0.1, -0.2, 0.05, 0.0]),
        np.array([1e-4, 2e-4, 0.8, 0.7, 0.9, 1.0]),
        np.array([1e-3, 2e-3, 0.9, 0.9, 0.95, 1.0]),
    )
    zero_pred = PerturbationDEResult(np.zeros(6), np.ones(6), np.ones(6))
    const_pred = PerturbationDEResult(np.full(6, 2.0), np.full(6, 0.2), np.full(6, 0.2))

    for pred in (zero_pred, const_pred):
        assert de_overlap(gt, pred, None, k=2, rank_by=rank_by) == 0.0
        assert de_overlap_at_truth_size(gt, pred, None, rank_by=rank_by) == 0.0
        assert de_precision(gt, pred, None, top_k=2, rank_by=rank_by) == 0.0
        assert de_recall(gt, pred, None, top_k=2, rank_by=rank_by) == 0.0
        assert de_f1(gt, pred, None, top_k=2, rank_by=rank_by) == 0.0
        assert de_jaccard(gt, pred, None, top_k=2, rank_by=rank_by) == 0.0

    # When 0 < n_pos < top_k, precision@k divides by k (not n_pos).
    one_pos_pred = PerturbationDEResult(
        np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.01, 1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([0.01, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    assert de_precision(gt, one_pos_pred, None, top_k=2, rank_by=rank_by) == pytest.approx(0.5)


@pytest.mark.parametrize("rank_by", ["absolute_effect", "significance"])
def test_de_topk_boundary_ties_are_permutation_invariant_and_mathematically_consistent(rank_by: str):
    gt = PerturbationDEResult(
        np.array([5.0, -4.0, 0.1, 0.0]),
        np.array([0.001, 0.005, 0.9, 1.0]),
        np.array([0.001, 0.005, 0.9, 1.0]),
    )
    pred = PerturbationDEResult(
        np.array([5.0, -3.0, 3.0, 0.0]),
        np.array([0.001, 0.01, 0.01, 1.0]),
        np.array([0.001, 0.01, 0.01, 1.0]),
    )
    assert de_overlap(gt, pred, None, k=2, rank_by=rank_by) == pytest.approx(0.75)
    assert de_overlap_at_truth_size(gt, pred, None, rank_by=rank_by) == pytest.approx(0.75)
    assert de_precision(gt, pred, None, top_k=2, rank_by=rank_by) == pytest.approx(0.75)
    assert de_recall(gt, pred, None, top_k=2, rank_by=rank_by) == pytest.approx(0.75)
    assert de_f1(gt, pred, None, top_k=2, rank_by=rank_by) == pytest.approx(0.75)
    assert de_jaccard(gt, pred, None, top_k=2, rank_by=rank_by) == pytest.approx(2.0 / 3.0)

    rng = np.random.default_rng(12)
    for _ in range(8):
        perm = rng.permutation(4)
        gt_p = PerturbationDEResult(gt.statistic[perm], gt.pvalue[perm], gt.pvalue_adj[perm])
        pred_p = PerturbationDEResult(pred.statistic[perm], pred.pvalue[perm], pred.pvalue_adj[perm])
        assert de_overlap(gt_p, pred_p, None, k=2, rank_by=rank_by) == pytest.approx(0.75)
        assert de_f1(gt_p, pred_p, None, top_k=2, rank_by=rank_by) == pytest.approx(0.75)
        assert de_jaccard(gt_p, pred_p, None, top_k=2, rank_by=rank_by) == pytest.approx(2.0 / 3.0)
