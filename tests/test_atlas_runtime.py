from __future__ import annotations

from functools import partial

from scperteval.blocks import spaces
from scperteval.protocols import metrics

from analyses.ranking_sensitivity.atlas_runtime import (
    build_protocols,
    load_eligible_families,
    target_key_for_task,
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


def test_effect_vs_significance_protocols_separate_large_lfc_from_high_tstat():
    """Audit Finding A1 regression: effect-ranked panels, DES, and de_spearman use mt - mr, not Welch t."""
    import anndata as ad
    import numpy as np
    import pytest
    import scperteval as spe

    from analyses.ranking_sensitivity.prediction_runtime import evaluate_prediction, prepare_prediction_fold

    rng = np.random.default_rng(19)
    n_ctrl, n_pert, ng = 120, 120, 110
    genes = [f"g{i}" for i in range(ng)]

    # Genes 0..49: tiny biological shift (+0.12..+0.22) with tiny variance -> huge |t|, smallest padj.
    # Genes 50..99: large biological shift (+1.5..+3.5) with larger variance -> moderate |t|, still padj < 0.05.
    # Genes 100..109: unperturbed background.
    tiny_shifts = np.linspace(0.12, 0.22, 50)
    large_shifts = np.linspace(1.5, 3.5, 50)

    ctrl = np.zeros((n_ctrl, ng), dtype=np.float64)
    ctrl[:, :50] = 1.0 + rng.normal(0.0, 0.015, size=(n_ctrl, 50))
    ctrl[:, 50:100] = 1.0 + rng.normal(0.0, 1.4, size=(n_ctrl, 50))
    ctrl[:, 100:] = 1.0 + rng.normal(0.0, 0.3, size=(n_ctrl, 10))

    truth_parts = [ctrl]
    labels = ["control"] * n_ctrl
    lfc_parts, tstat_parts, pred_labels = [], [], []
    ctrl_mean = ctrl.mean(0)

    for sign, unit in [(1.0, "g0"), (-1.0, "g1")]:
        pert = np.zeros((n_pert, ng), dtype=np.float64)
        pert[:, :50] = 1.0 + sign * tiny_shifts + rng.normal(0.0, 0.015, size=(n_pert, 50))
        pert[:, 50:100] = 1.0 + sign * large_shifts + rng.normal(0.0, 1.4, size=(n_pert, 50))
        pert[:, 100:] = 1.0 + rng.normal(0.0, 0.3, size=(n_pert, 10))
        truth_parts.append(pert)
        labels.extend([unit] * n_pert)

        # model_lfc accurately captures the large-LFC block (50..99) and reverses the tiny-LFC block (0..49).
        m_lfc = np.zeros((n_pert, ng), dtype=np.float64)
        m_lfc[:, :50] = ctrl_mean[:50] - sign * tiny_shifts + rng.normal(0.0, 0.5, size=(n_pert, 50))
        m_lfc[:, 50:100] = pert[:, 50:100]
        m_lfc[:, 100:] = ctrl_mean[100:] + rng.normal(0.0, 0.01, size=(n_pert, 10))
        lfc_parts.append(m_lfc)

        # model_tstat accurately captures the tiny-LFC block (0..49) and reverses the large-LFC block (50..99).
        m_tstat = np.zeros((n_pert, ng), dtype=np.float64)
        m_tstat[:, :50] = pert[:, :50]
        m_tstat[:, 50:100] = ctrl_mean[50:100] - sign * large_shifts + rng.normal(0.0, 1.4, size=(n_pert, 50))
        m_tstat[:, 100:] = ctrl_mean[100:] + rng.normal(0.0, 0.3, size=(n_pert, 10))
        tstat_parts.append(m_tstat)
        pred_labels.extend([unit] * n_pert)

    truth = ad.AnnData(np.vstack(truth_parts).astype(np.float32))
    truth.var_names = genes
    truth.obs["perturbation"] = labels

    pred_lfc = ad.AnnData(np.vstack(lfc_parts).astype(np.float32))
    pred_lfc.var_names = genes
    pred_lfc.obs["perturbation"] = pred_labels

    pred_tstat = ad.AnnData(np.vstack(tstat_parts).astype(np.float32))
    pred_tstat.var_names = genes
    pred_tstat.obs["perturbation"] = pred_labels

    by_id = {p.name: p for p in build_protocols()}
    selected = [
        by_id["atlas-565fc8e4d1e0"],  # Pearson delta, Top-50 DEGs by effect size
        by_id["atlas-360265edbe74"],  # Pearson delta, Top-50 DEGs by significance
        by_id["atlas-07453ff7aff3"],  # DES: overlap at truth size, ranked by effect size
        by_id["atlas-30e944517698"],  # Overlap at truth size, ranked by significance
        by_id["atlas-5fbbf72e0e18"],  # DE Spearman over all genes
        by_id["atlas-aa0897b93146"],  # DE Spearman over top-2000 DEGs
        by_id["atlas-e2f6bd496766"],  # DE Spearman over all significant DEGs
    ]
    prepared = prepare_prediction_fold(
        truth,
        task="essential_perturbation_generalization",
        fold_label="fold-0",
        protocols=selected,
        minimum_cells=20,
        workers=1,
    )
    scores_lfc = (
        evaluate_prediction(
            prepared,
            pred_lfc,
            task="essential_perturbation_generalization",
            fold_label="fold-0",
            model="model-lfc",
            training_seed=42,
            expected_units=["g0", "g1"],
            protocols=selected,
        )
        .groupby("protocol_id")["score"]
        .mean()
    )
    scores_tstat = (
        evaluate_prediction(
            prepared,
            pred_tstat,
            task="essential_perturbation_generalization",
            fold_label="fold-0",
            model="model-tstat",
            training_seed=42,
            expected_units=["g0", "g1"],
            protocols=selected,
        )
        .groupby("protocol_id")["score"]
        .mean()
    )

    # Top-50 DEGs by effect size vs Top-50 DEGs by significance now select opposite winners.
    assert scores_lfc["atlas-565fc8e4d1e0"] > 0.9
    assert scores_tstat["atlas-565fc8e4d1e0"] < -0.5
    assert scores_tstat["atlas-360265edbe74"] > 0.9
    assert scores_lfc["atlas-360265edbe74"] < -0.5

    # Direct verification that de_spearman correlates signed LFC (mt - mr), not Welch t:
    # construct a prediction whose per-gene mean shift matches truth linearly while per-gene variances distort t.
    noisy_scales = np.tile(np.array([0.02, 4.0]), ng // 2)
    pred_same_lfc_parts = []
    for unit in ("g0", "g1"):
        unit_cells = np.asarray(truth[truth.obs["perturbation"] == unit].X, dtype=np.float64)
        target_mean = unit_cells.mean(0)
        raw_noise = rng.normal(0.0, 1.0, size=(n_pert, ng)) * noisy_scales
        raw_noise -= raw_noise.mean(0)
        pred_same_lfc_parts.append(target_mean + raw_noise)
    pred_same_lfc = ad.AnnData(np.vstack(pred_same_lfc_parts).astype(np.float32))
    pred_same_lfc.var_names = genes
    pred_same_lfc.obs["perturbation"] = pred_labels

    for pid in ("atlas-5fbbf72e0e18", "atlas-aa0897b93146", "atlas-e2f6bd496766", "atlas-07453ff7aff3"):
        res = spe.score(prepared, by_id[pid], pred_same_lfc, de_method="t-test")
        assert res.aggregate["mean"] == pytest.approx(1.0), pid
    # Under significance ranking, distorted variances permute |t| / padj, so significance overlap-at-N < 1.0.
    sig_overlap = spe.score(prepared, by_id["atlas-30e944517698"], pred_same_lfc, de_method="t-test")
    assert sig_overlap.aggregate["mean"] < 1.0
