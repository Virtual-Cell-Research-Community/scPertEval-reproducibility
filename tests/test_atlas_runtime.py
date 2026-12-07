from __future__ import annotations

from functools import partial

import numpy as np
import pytest
from scperteval.blocks import spaces
from scperteval.protocols import metrics
from scperteval.types import PerturbationDEResult

from analyses.ranking_sensitivity.atlas_runtime import (
    PROFILE_METRICS,
    _de_signed_macro_f1,
    _guarded_sinkhorn_w2,
    _guarded_weighted_r2,
    build_protocol,
    build_protocols,
    cosine,
    de_auprc,
    de_auroc,
    de_direction_concordance,
    de_f1,
    de_jaccard,
    de_overlap,
    de_overlap_at_truth_size,
    de_precision,
    de_recall,
    de_spearman,
    direction_concordance,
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
    assert len(protocols) == 124
    assert [protocol.name for protocol in protocols] == families["family_id"].tolist()
    assert len({protocol.name for protocol in protocols}) == 124
    assert all(not protocol.parameterised for protocol in protocols)


def test_resolved_protocol_representations_match_the_frozen_manifest():
    families = load_eligible_families().set_index("family_id")
    expected = {
        "pseudobulk": "centroid",
        "single_cell": "population",
        "differential_expression": "de",
    }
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
    assert len(target_rows) == 8
    for family_id, row in target_rows.iterrows():
        protocol = protocols[family_id]
        operation = row["target_operation"]
        cache_key = protocol.space.cache_key
        assert cache_key[0:2] == ("combine", "union" if operation == "force_include_target" else "difference")
        assert cache_key[-1] == spaces.own_target().cache_key


def test_de_metric_parameters_preserve_the_frozen_family_semantics():
    families = load_eligible_families().set_index("family_id")
    protocols = {protocol.name: protocol for protocol in build_protocols()}

    auprc = protocols["atlas-874e5f02757b"]
    assert auprc.metric.func is de_auprc
    assert auprc.metric.keywords == {"padj": 0.05, "top_k": 100, "rank_by": "absolute_effect"}
    # A classifier needs both positive and negative genes; the DEG selector therefore belongs to
    # the pure metric rather than pre-filtering its universe to positives only.
    assert auprc.space.cache_key == spaces.full().cache_key

    auroc_all = protocols["atlas-c02666426c10"]
    assert auroc_all.metric.func is de_auroc
    assert auroc_all.metric.keywords == {"padj": 0.05, "top_k": None, "rank_by": "significance"}

    spearman_deg = protocols["atlas-660800d728a2"]
    assert spearman_deg.metric.func is de_spearman
    assert spearman_deg.metric.keywords["degs_only"] is True
    assert spearman_deg.metric.keywords["top_k"] is None
    assert families.loc[spearman_deg.name, "feature_set"] == "deg"

    recall_all = protocols["atlas-f5da56752cea"]
    assert recall_all.metric.func is de_recall
    assert recall_all.metric.keywords == {"padj": 0.05, "top_k": None, "rank_by": "significance"}

    wmse = protocols["atlas-a73f96af6466"]
    assert wmse.metric.func is metrics.weighted_mse
    wr2_row = families.loc["atlas-a73f96af6466"].copy()
    wr2_row["family_id"] = "synthetic-weighted-r2"
    wr2_row["centering"] = "control-centered"
    wr2_row["reference_population"] = "control"
    wr2_row["metric_family"] = "r2"
    wr2 = build_protocol(wr2_row)
    assert wr2.metric.func is _guarded_weighted_r2

    sc_row = families[families["population"] == "single_cell"].iloc[0].copy()
    sc_row["family_id"] = "synthetic-marginal-sc"
    sc_row["single_cell_comparison"] = "marginal_distribution"
    with pytest.raises(ValueError, match="unsupported single-cell comparison"):
        build_protocol(sc_row)

    signed_f1 = families.loc["atlas-f5da56752cea"].copy()
    signed_f1["family_id"] = "synthetic-signed-de"
    signed_f1["de_polarity"] = "signed_classes:up"
    with pytest.raises(ValueError, match="signed per-class DE polarity"):
        build_protocol(signed_f1)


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
def test_zero_and_constant_de_predictions_match_scperteval_analytical_ties_and_empty_set_guards(rank_by: str):
    gt = PerturbationDEResult(
        np.array([6.0, -5.0, 0.1, -0.2, 0.05, 0.0]),
        np.array([1e-4, 2e-4, 0.8, 0.7, 0.9, 1.0]),
        np.array([1e-3, 2e-3, 0.9, 0.9, 0.95, 1.0]),
    )
    zero_pred = PerturbationDEResult(np.zeros(6), np.ones(6), np.ones(6))
    const_pred = PerturbationDEResult(np.full(6, 2.0), np.full(6, 0.2), np.full(6, 0.2))

    # Thresholded set metrics (top_k=None, padj=0.05) yield empty predicted sets -> 0.0.
    for pred in (zero_pred, const_pred):
        assert de_precision(gt, pred, None, rank_by=rank_by) == 0.0
        assert de_recall(gt, pred, None, rank_by=rank_by) == 0.0
        assert de_f1(gt, pred, None, rank_by=rank_by) == 0.0
        assert de_jaccard(gt, pred, None, rank_by=rank_by) == 0.0

    # Top-k selectors share all 6 tied slots analytically -> exact chance (2/6 = 1/3; Jaccard 11/45).
    for pred in (zero_pred, const_pred):
        assert de_overlap(gt, pred, None, k=2, rank_by=rank_by) == pytest.approx(1.0 / 3.0)
        assert de_overlap_at_truth_size(gt, pred, None, rank_by=rank_by) == pytest.approx(1.0 / 3.0)
        assert de_precision(gt, pred, None, top_k=2, rank_by=rank_by) == pytest.approx(1.0 / 3.0)
        assert de_recall(gt, pred, None, top_k=2, rank_by=rank_by) == pytest.approx(1.0 / 3.0)
        assert de_f1(gt, pred, None, top_k=2, rank_by=rank_by) == pytest.approx(1.0 / 3.0)
        assert de_jaccard(gt, pred, None, top_k=2, rank_by=rank_by) == pytest.approx(11.0 / 45.0)

    # 1 strict positive at index 0 + 1 slot split across 5 tied zero genes (including index 1) -> (1 + 0.2)/2 = 0.6.
    one_pos_pred = PerturbationDEResult(
        np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.01, 1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([0.01, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    assert de_precision(gt, one_pos_pred, None, top_k=2, rank_by=rank_by) == pytest.approx(0.6)

    # When ground truth has 0 significant DEGs, de_jaccard returns NaN for both thresholded and top_k variants.
    empty_gt = PerturbationDEResult(
        np.array([0.2, -0.1, 0.05, 0.0, 0.0, 0.0]),
        np.full(6, 0.9),
        np.full(6, 0.95),
    )
    for pred in (zero_pred, one_pos_pred):
        for tk in (None, 2):
            outcome = de_jaccard(empty_gt, pred, None, top_k=tk, rank_by=rank_by)
            assert np.isnan(outcome.value) and outcome.undefined_reason == "no_ground_truth_positive_degs"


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


def test_signed_macro_f1_direction_concordance_and_weighted_r2():
    signed_gt = PerturbationDEResult(
        np.array([5.0, -5.0, 0.1, -0.1]),
        np.array([0.001, 0.001, 0.8, 0.8]),
        np.array([0.001, 0.001, 0.8, 0.8]),
    )
    flipped_pred = PerturbationDEResult(
        np.array([-5.0, 5.0, 0.1, -0.1]),
        np.array([0.001, 0.001, 0.8, 0.8]),
        np.array([0.001, 0.001, 0.8, 0.8]),
    )
    assert _de_signed_macro_f1(signed_gt, signed_gt, None, padj=0.05) == pytest.approx(1.0)
    assert _de_signed_macro_f1(signed_gt, flipped_pred, None, padj=0.05) == pytest.approx(1.0 / 3.0)

    assert direction_concordance(np.array([1.0, -2.0, 0.0]), np.array([0.5, -1.0, 4.0]), None) == pytest.approx(1.0)
    assert direction_concordance(np.array([1.0, -2.0]), np.array([-0.5, 0.0]), None) == pytest.approx(0.0)
    assert np.isnan(direction_concordance(np.zeros(4), np.ones(4), None))

    assert np.isnan(_guarded_weighted_r2(np.zeros(4), np.ones(4), None))
    # Identical zero-diameter point-mass populations return exact 0.0 instead of crashing geomloss log(0).
    assert _guarded_sinkhorn_w2(np.zeros((25, 1), dtype=np.float32), np.zeros((25, 1), dtype=np.float32), None) == 0.0

    # Float32 serialization noise on evidence-free DE results (padj == 1.0, |eff| <= 1e-5)
    # canonicalizes to exact zero so basal-expression ULP scaling cannot inflate DE rankings.
    noisy_null = PerturbationDEResult(
        statistic=np.array([1e-4, 5e-5, 1e-6, 0.0]),
        pvalue=np.ones(4),
        pvalue_adj=np.ones(4),
        effect_size=np.array([4e-6, 2e-6, 1e-7, 0.0]),
    )
    assert de_overlap(signed_gt, noisy_null, None, k=2, rank_by="absolute_effect") == pytest.approx(0.5)
    assert de_overlap_at_truth_size(signed_gt, noisy_null, None, rank_by="absolute_effect") == pytest.approx(0.5)
    assert de_jaccard(signed_gt, noisy_null, None, padj=0.05) == 0.0
    assert de_direction_concordance(signed_gt, noisy_null, None, padj=0.05) == 0.0
    assert de_direction_concordance(signed_gt, noisy_null, None, padj=None) == 0.0
    assert de_spearman(signed_gt, noisy_null, None, degs_only=False) == 0.0
    assert de_auroc(signed_gt, noisy_null, None, padj=0.05) == pytest.approx(0.5)
    assert de_auprc(signed_gt, noisy_null, None, padj=0.05) == pytest.approx(0.5)


def test_no_unintended_duplicate_protocols_exist_across_the_canonical_universe():
    """No two protocols in the canonical 124-family universe produce identical score vectors."""
    import anndata as ad
    import pandas as pd

    from analyses.ranking_sensitivity.prediction_runtime import evaluate_prediction, prepare_prediction_fold

    rng = np.random.default_rng(999)
    n_genes = 4200
    genes = [f"G{i}" for i in range(n_genes)]
    perts = [f"G{i}" for i in range(6)] + [f"CHEM_{i}" for i in range(4)]

    ctrl_means = rng.uniform(1.0, 4.0, size=n_genes)
    ctrl_stds = rng.uniform(0.2, 0.8, size=n_genes)
    ctrl_stds[:3] = 3.5
    ctrl_stds[3:6] = 0.02
    ctrl = np.clip(rng.normal(ctrl_means, ctrl_stds, size=(60, n_genes)), 0.0, None)

    obs_rows, obs_labels = [ctrl], ["control"] * 60
    pred_rows, pred_labels, prof_rows = [], [], []
    for idx, pert in enumerate(perts):
        n_cells = 45
        effect = np.zeros(n_genes)
        n_aff = 2600 if idx < 2 else (200 + idx * 25)
        aff_idx = rng.choice(n_genes, size=n_aff, replace=False)
        effect[aff_idx] = rng.normal(0.0, 2.0, size=n_aff)
        high_var = aff_idx[: n_aff // 2]
        base = np.clip(rng.normal(ctrl_means, ctrl_stds, size=(n_cells, n_genes)), 0.0, None)
        noise = rng.normal(0, 0.10, size=(n_cells, n_genes))
        noise[:, high_var] = rng.normal(0, 2.2, size=(n_cells, len(high_var)))
        x_obs = np.clip(base + effect + noise, 0, None)
        if pert.startswith("G"):
            x_obs[:, int(pert[1:])] = 0.01
        obs_rows.append(x_obs)
        obs_labels.extend([pert] * n_cells)

        other_effect = rng.normal(0, 1.4, size=n_genes)
        mix = 0.10 * effect + 0.90 * other_effect
        p_base = np.clip(rng.normal(ctrl_means, ctrl_stds, size=(n_cells, n_genes)), 0.0, None)
        p_noise = rng.normal(0, 0.5, size=(n_cells, n_genes))
        p_noise[:, high_var] = rng.normal(0, 1.8, size=(n_cells, len(high_var)))
        x_pred = np.clip(p_base + mix + p_noise, 0, None)
        if pert.startswith("G"):
            x_pred[:, int(pert[1:])] = 45.0 + 20.0 * idx
        pred_rows.append(x_pred)
        pred_labels.extend([pert] * n_cells)
        prof_rows.append(x_pred.mean(axis=0) + rng.normal(-2.0, 3.0, size=n_genes))

    truth = ad.AnnData(
        X=np.vstack(obs_rows).astype(np.float32),
        obs=pd.DataFrame({"perturbation": obs_labels}),
        var=pd.DataFrame(index=genes),
    )
    pred = ad.AnnData(
        X=np.vstack(pred_rows).astype(np.float32),
        obs=pd.DataFrame({"perturbation": pred_labels}),
        var=pd.DataFrame(index=genes),
    )
    prof = ad.AnnData(
        X=np.vstack(prof_rows).astype(np.float32),
        obs=pd.DataFrame({"perturbation": perts}),
        var=pd.DataFrame(index=genes),
    )

    protocols = build_protocols()
    fold = prepare_prediction_fold(
        truth,
        task="essential_perturbation_generalization",
        fold_label="fold-0",
        protocols=protocols,
        minimum_cells=20,
        workers=2,
    )
    df_pop = evaluate_prediction(
        fold,
        pred,
        task="essential_perturbation_generalization",
        fold_label="fold-0",
        model="m_pop",
        training_seed=42,
        expected_units=perts,
        protocols=protocols,
    )
    df_pt = evaluate_prediction(
        fold,
        pred,
        profile_prediction=prof,
        task="essential_perturbation_generalization",
        fold_label="fold-0",
        model="m_pt",
        training_seed=42,
        expected_units=perts,
        protocols=protocols,
    )
    piv = pd.concat([df_pop, df_pt], ignore_index=True).pivot(
        index="protocol_id", columns=["model", "evaluation_unit"], values="score"
    )

    duplicates = []
    names = sorted(piv.index)
    for idx, p1 in enumerate(names):
        v1 = piv.loc[p1].to_numpy(float)
        for p2 in names[idx + 1 :]:
            v2 = piv.loc[p2].to_numpy(float)
            m1, m2 = np.isfinite(v1), np.isfinite(v2)
            if np.array_equal(m1, m2) and m1.any() and np.allclose(v1[m1], v2[m2], rtol=1e-6, atol=1e-6):
                duplicates.append((p1, p2))
    assert duplicates == []
