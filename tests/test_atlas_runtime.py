from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scperteval as spe
from scperteval.blocks import spaces
from scperteval.protocols import metrics

from analyses.ranking_sensitivity.atlas_runtime import (
    _clipped_r2,
    _de_jaccard,
    _de_signed_macro_f1,
    _explained_variance,
    _pearson,
    _r2,
    _squared_pearson,
    build_protocol,
    build_protocols,
    load_eligible_families,
    target_key_for_task,
)


def test_every_eligible_family_resolves_to_one_concrete_protocol():
    families = load_eligible_families()
    protocols = build_protocols()
    assert len(protocols) == 105
    assert [protocol.name for protocol in protocols] == families["family_id"].tolist()
    assert len({protocol.name for protocol in protocols}) == 105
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
    assert len(target_rows) == 4
    for family_id, row in target_rows.iterrows():
        protocol = protocols[family_id]
        operation = row["target_operation"]
        cache_key = protocol.space.cache_key
        assert cache_key[0:2] == ("combine", "union" if operation == "force_include_target" else "difference")
        assert cache_key[-1] == spaces.own_target().cache_key


def test_de_metric_parameters_preserve_the_frozen_family_semantics():
    families = load_eligible_families().set_index("family_id")
    protocols = {protocol.name: protocol for protocol in build_protocols()}

    auroc_top50 = protocols["atlas-536de444734a"]
    assert auroc_top50.metric.func is metrics.de_auroc
    assert auroc_top50.metric.keywords == {"padj": 0.05, "top_k": 50, "rank_by": "significance"}
    assert auroc_top50.space.cache_key == spaces.full().cache_key

    # Full-universe and HVG DE classifiers use significance ranking rather than |t| fallback.
    for family_id, expected_func in [
        ("atlas-428776a58af6", metrics.de_auroc),
        ("atlas-7a077a1c92dd", metrics.de_auprc),
        ("atlas-0be15139ac03", metrics.de_auprc),
    ]:
        proto = protocols[family_id]
        assert proto.metric.func is expected_func
        assert proto.metric.keywords == {"padj": 0.05, "top_k": None, "rank_by": "significance"}

    # All-gene and HVG direction-concordance evaluate over their declared gene universes without padj filtering.
    dir_all = protocols["atlas-5ee5635f1d13"]
    assert dir_all.metric.func is metrics.de_direction_concordance
    assert dir_all.metric.keywords == {"padj": None, "top_k": None, "rank_by": "significance"}
    assert dir_all.space.cache_key == spaces.full().cache_key

    dir_hvg = protocols["atlas-be231ecb7069"]
    assert dir_hvg.metric.func is metrics.de_direction_concordance
    assert dir_hvg.metric.keywords == {"padj": None, "top_k": None, "rank_by": "significance"}
    assert dir_hvg.space.cache_key == spaces.hvg(2000).cache_key

    dir_deg = protocols["atlas-e1c8ece43a71"]
    assert dir_deg.metric.keywords == {"padj": 0.05, "top_k": None, "rank_by": "significance"}

    spearman = protocols["atlas-aa0897b93146"]
    assert spearman.metric.func is metrics.de_spearman
    assert spearman.metric.keywords["degs_only"] is True
    assert spearman.metric.keywords["top_k"] == 2000
    assert families.loc[spearman.name, "feature_set"] == "DEG"


def test_continuous_de_weighted_mse_is_distinct_from_uniform_mse():
    families = load_eligible_families().set_index("family_id")
    wmse_row = pd.Series({**families.loc["atlas-e54e61617f0d"].to_dict(), "family_id": "atlas-e54e61617f0d"})
    mse_row = pd.Series({**families.loc["atlas-d774bbf8f739"].to_dict(), "family_id": "atlas-d774bbf8f739"})
    wmse_proto = build_protocol(wmse_row)
    mse_proto = build_protocol(mse_row)

    rng = np.random.default_rng(7)
    ctrl = rng.normal(1.0, 0.2, size=(30, 8)).astype(np.float32)
    p1 = ctrl.copy()
    p1[:, 0] += 4.0  # gene 0 is strongly perturbation-specific
    p2 = ctrl.copy()
    p2[:, 1] += 4.0
    truth = ad.AnnData(np.vstack([ctrl, p1, p2]))
    truth.var_names = [f"g{i}" for i in range(8)]
    truth.obs["perturbation"] = ["control"] * 30 + ["pertA"] * 30 + ["pertB"] * 30
    pred = ad.AnnData(np.vstack([ctrl[:30], ctrl[:30]]))
    pred.var_names = truth.var_names.copy()
    pred.obs["perturbation"] = ["pertA"] * 30 + ["pertB"] * 30

    prepared = spe.prepare(truth, [wmse_proto, mse_proto], min_cells=10, seed=42, workers=1, name="wmse_test")
    wmse_scores = spe.score(prepared, wmse_proto, pred).per_perturbation["score"].to_numpy(float)
    mse_scores = spe.score(prepared, mse_proto, pred).per_perturbation["score"].to_numpy(float)
    assert np.all(np.isfinite(wmse_scores))
    assert not np.allclose(wmse_scores, mse_scores)
    # Gene 0 carries nearly all weight on pertA, so weighted MSE exceeds unweighted 1/8 average MSE.
    assert wmse_scores[0] > mse_scores[0]

    bad = wmse_row.copy()
    bad["weighting"] = "unsupported"
    with pytest.raises(ValueError, match="unsupported feature weighting"):
        build_protocol(bad)


def test_runtime_rejects_unbounded_topk_overlap_and_blank_deg_ranking():
    families = load_eligible_families().set_index("family_id")
    overlap_row = pd.Series({**families.loc["atlas-68b9c5ae47c4"].to_dict(), "family_id": "bad-overlap"})
    overlap_row["canonical_feature_k"] = "all"
    with pytest.raises(ValueError, match="finite integer canonical_feature_k"):
        build_protocol(overlap_row)

    blank_deg = pd.Series({**families.loc["atlas-565fc8e4d1e0"].to_dict(), "family_id": "bad-deg"})
    blank_deg["feature_ranking_basis"] = ""
    with pytest.raises(ValueError, match="unsupported DEG ranking basis"):
        build_protocol(blank_deg)


def test_profile_and_de_metric_wrappers_enforce_undefined_score_conventions():
    constant = np.zeros(5, dtype=float)
    varying = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
    other = np.array([1.0, 0.5, 2.0, 1.5, 3.0], dtype=float)

    for fn in (_r2, _clipped_r2, _explained_variance, _pearson, _squared_pearson):
        assert np.isnan(fn(constant, constant, None))
        assert np.isnan(fn(constant, varying, None))
        assert np.isnan(fn(np.array([1.0]), np.array([2.0]), None))
    assert _pearson(varying, constant, None) == 0.0
    assert _squared_pearson(varying, constant, None) == 0.0
    assert np.isfinite(_r2(varying, other, None))

    empty_gt = SimpleNamespace(statistic=np.array([0.1, -0.2, 0.3]), pvalue_adj=np.array([0.8, 0.9, 0.7]))
    nonempty_pred = SimpleNamespace(statistic=np.array([3.0, -4.0, 0.1]), pvalue_adj=np.array([0.001, 0.002, 0.8]))
    outcome = _de_jaccard(empty_gt, nonempty_pred, None, padj=0.05)
    assert outcome.undefined_reason == "no_ground_truth_positive_degs"
    assert np.isnan(outcome.value)

    signed_gt = SimpleNamespace(
        statistic=np.array([5.0, -5.0, 0.1, -0.1]),
        pvalue_adj=np.array([0.001, 0.001, 0.8, 0.8]),
    )
    flipped_pred = SimpleNamespace(
        statistic=np.array([-5.0, 5.0, 0.1, -0.1]),
        pvalue_adj=np.array([0.001, 0.001, 0.8, 0.8]),
    )
    assert _de_signed_macro_f1(signed_gt, signed_gt, None, padj=0.05) == pytest.approx(1.0)
    # Flipping up- and down-DEGs scores 0 on both +/-1 classes (only class 0 matches -> 1/3),
    # whereas unsigned 2-class macro-F1 would falsely score 1.0.
    assert _de_signed_macro_f1(signed_gt, flipped_pred, None, padj=0.05) == pytest.approx(1.0 / 3.0)


def test_namespaced_genetic_context_uses_the_bare_model_target_column():
    assert (
        target_key_for_task(
            "genetic_context_transfer",
            ["perturbation", "evaluation_condition", "model_perturbation"],
        )
        == "model_perturbation"
    )
    assert target_key_for_task("essential_perturbation_generalization", ["perturbation"]) is None


def test_no_unintended_duplicate_protocols_exist_across_the_canonical_universe():
    """Only translation-invariant L1/L2 pairs differing solely in centering may score identically."""
    families = load_eligible_families().set_index("family_id")
    rng = np.random.default_rng(999)
    n_genes = 4200
    genes = [f"G{i}" for i in range(n_genes)]
    perts = [f"G{i}" for i in range(6)] + [f"CHEM_{i}" for i in range(4)]

    ctrl_means = rng.uniform(1.0, 4.0, size=n_genes)
    ctrl_stds = rng.uniform(0.2, 0.8, size=n_genes)
    ctrl_stds[:3] = 3.5  # inside HVG-2000
    ctrl_stds[3:6] = 0.02  # outside HVG-2000
    ctrl = np.clip(rng.normal(ctrl_means, ctrl_stds, size=(60, n_genes)), 0.0, None)

    obs_rows, obs_labels = [ctrl], ["control"] * 60
    pred_rows, pred_labels = [], []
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

    protocols = build_protocols()
    prepared = spe.prepare(truth, protocols, min_cells=20, seed=42, workers=2, name="dup_guard")
    scores = {
        proto.name: spe.score(prepared, proto, pred, de_method="t-test")
        .per_perturbation.sort_values("perturbation")["score"]
        .to_numpy(float)
        for proto in protocols
    }
    translation_invariant = {"MAE", "squared-error", "transposed-retrieval-rank-MSE"}
    names = sorted(scores)
    for idx, p1 in enumerate(names):
        v1 = scores[p1]
        for p2 in names[idx + 1 :]:
            v2 = scores[p2]
            m1, m2 = np.isfinite(v1), np.isfinite(v2)
            if np.array_equal(m1, m2) and m1.any() and np.allclose(v1[m1], v2[m2], rtol=1e-6, atol=1e-6):
                r1, r2 = families.loc[p1], families.loc[p2]
                assert r1["metric_family"] == r2["metric_family"]
                assert r1["metric_family"] in translation_invariant
                assert {r1["centering"], r2["centering"]} == {"control-centered", "uncentered"}
