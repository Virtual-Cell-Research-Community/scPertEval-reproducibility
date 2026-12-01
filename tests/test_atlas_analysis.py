from __future__ import annotations

import pandas as pd

from analyses.ranking_sensitivity.atlas_analysis import (
    compare_rankings,
    factor_for_pair,
    rank_models,
    select_bump_examples,
)


def family(**updates: str) -> pd.Series:
    values = {
        "population": "PBULK",
        "space": "GEX",
        "metric_family": "pearson",
        "feature_set": "All",
        "feature_ranking_basis": "",
        "canonical_feature_k": "all",
        "centering": "uncentered",
        "reference_population": "none",
        "target_operation": "no_target_operation",
        "weighting": "uniform",
        "weight_source": "",
        "weight_reference": "",
        "weight_transform": "",
    }
    values.update(updates)
    return pd.Series(values)


def test_rank_models_uses_average_ranks_and_fractional_winner_sets() -> None:
    ranking = rank_models({"a": 0.8, "b": 0.8, "c": 0.2}, "higher")
    assert ranking.ranks == {"a": 1.5, "b": 1.5, "c": 3.0}
    assert ranking.winners == ("a", "b")


def test_compare_rankings_counts_strict_pairwise_reversals() -> None:
    first = rank_models({"a": 3.0, "b": 2.0, "c": 1.0}, "higher")
    second = rank_models({"a": 1.0, "b": 2.0, "c": 3.0}, "higher")
    comparison = compare_rankings(first, second)
    assert comparison["winner_changed"]
    assert comparison["n_reversed_model_pairs"] == 3
    assert comparison["pairwise_reversal_fraction"] == 1.0


def test_factor_pair_separates_evaluation_family_score_and_space() -> None:
    score_change = factor_for_pair(family(), family(metric_family="r2"))
    assert score_change == ("score_function", "pearson", "r2")
    family_change = factor_for_pair(family(), family(population="SC", metric_family="mmd-rbf"))
    assert family_change == ("evaluation_family", "PBULK", "SC")
    # Simultaneous population + space + metric change is a confounded multi-choice change.
    assert factor_for_pair(family(), family(population="SC", space="PCA", metric_family="sinkhorn-divergence")) is None
    space_change = factor_for_pair(family(metric_family="mmd-rbf"), family(metric_family="mmd-rbf", space="PCA"))
    assert space_change == ("expression_space", "GEX", "PCA")
    assert factor_for_pair(family(), family(space="PCA", metric_family="mmd-rbf")) is None
    assert factor_for_pair(family(), family(metric_family="r2", feature_set="HVG")) is None

    # Pure DEG ranking-basis or pure k switches are single-choice; changing both at once is rejected.
    deg_sig_50 = family(feature_set="DEG", feature_ranking_basis="significance", canonical_feature_k="50")
    deg_eff_50 = family(feature_set="DEG", feature_ranking_basis="effect", canonical_feature_k="50")
    deg_sig_100 = family(feature_set="DEG", feature_ranking_basis="significance", canonical_feature_k="100")
    assert factor_for_pair(deg_sig_50, deg_eff_50) == (
        "feature_panel",
        "DEG/significance · k=50",
        "DEG/effect · k=50",
    )
    assert factor_for_pair(deg_sig_50, deg_sig_100) == (
        "feature_panel",
        "DEG/significance · k=50",
        "DEG/significance · k=100",
    )
    assert factor_for_pair(deg_eff_50, deg_sig_100) is None

    # DE binary classifier changing candidate universe (HVG vs All) AND positive target set (all vs top-50) is rejected.
    auprc_hvg = family(
        population="DE",
        reference_population="control",
        feature_set="HVG",
        canonical_feature_k="2000",
        metric_family="auprc",
    )
    auprc_top50 = family(
        population="DE",
        reference_population="control",
        feature_set="DEG",
        feature_ranking_basis="significance",
        canonical_feature_k="50",
        metric_family="auprc",
    )
    assert factor_for_pair(auprc_hvg, auprc_top50) is None


def test_rank_models_uses_consistent_tolerance_for_ranks_and_winners() -> None:
    ranking = rank_models({"a": 0.5, "b": 0.5 - 1e-13, "c": 0.1}, "higher")
    assert ranking.winners == ("a", "b")
    assert ranking.ranks == {"a": 1.5, "b": 1.5, "c": 3.0}


def test_select_bump_examples_replaces_gated_frozen_aggregation_example() -> None:
    candidates = pd.DataFrame(
        [
            {
                "comparison_id": "chemical_context_transfer|aggregation|atlas-727bef1a4b26",
                "task": "chemical_context_transfer",
                "analysis_eligible": True,
                "factor": "aggregation",
                "winner_changed": True,
                "pairwise_reversal_fraction": 0.45,
                "minimum_fold_common_fraction": 1.0,
            }
        ]
    )
    selected = select_bump_examples(
        candidates,
        [
            {
                "comparison_id": "chemical_context_transfer|aggregation|atlas-9d5a81b78415",
                "rationale": "Mean vs median.",
            }
        ],
    )
    chosen = selected[selected["selected"]]
    assert chosen["comparison_id"].tolist() == ["chemical_context_transfer|aggregation|atlas-727bef1a4b26"]
    assert "deterministic replacement" in chosen.iloc[0]["selection_rule"]


def test_select_bump_examples_covers_tasks_then_adds_a_factor() -> None:
    rows = []
    tasks = [
        "essential_perturbation_generalization",
        "genetic_context_transfer",
        "chemical_context_transfer",
    ]
    for index, task in enumerate(tasks):
        rows.append(
            {
                "comparison_id": f"{task}|score-function",
                "task": task,
                "analysis_eligible": True,
                "factor": "score_function",
                "winner_changed": True,
                "pairwise_reversal_fraction": 0.8 - index * 0.1,
                "minimum_fold_common_fraction": 1.0,
            }
        )
    rows.append(
        {
            "comparison_id": "essential_perturbation_generalization|centering",
            "task": "essential_perturbation_generalization",
            "analysis_eligible": True,
            "factor": "centering",
            "winner_changed": True,
            "pairwise_reversal_fraction": 0.4,
            "minimum_fold_common_fraction": 1.0,
        }
    )
    selected = select_bump_examples(pd.DataFrame(rows))
    chosen = selected[selected["selected"]]
    assert len(chosen) == 4
    assert set(chosen["task"]) == set(tasks)
    assert set(chosen["factor"]) == {"score_function", "centering"}


def test_cross_perturbation_factor_requires_the_same_distance_and_all_other_choices() -> None:
    direct = family(metric_family="squared-error", centering="control-centered", reference_population="control")
    retrieval = family(
        metric_family="transposed-retrieval-rank-MSE", centering="control-centered", reference_population="control"
    )
    assert factor_for_pair(direct, retrieval) == (
        "cross_perturbation",
        "direct · squared-error",
        "retrieval_predicted_query · squared-error",
    )
    observed = family(metric_family="retrieval-rank-rmse", centering="control-centered", reference_population="control")
    assert factor_for_pair(retrieval, observed)[0] == "cross_perturbation"
    # A different distance, panel or representation makes it a multi-factor change.
    assert (
        factor_for_pair(family(metric_family="pearson"), family(metric_family="transposed-retrieval-rank-MSE")) is None
    )
    assert factor_for_pair(direct, retrieval.copy().replace({"All": "HVG"})) is None
    assert (
        factor_for_pair(family(population="SC", metric_family="mmd-rbf"), family(metric_family="retrieval-rank-cosine"))
        is None
    )
    # Distances compared within retrieval remain score-function contrasts.
    assert factor_for_pair(
        family(metric_family="transposed-retrieval-rank-MAE"), family(metric_family="transposed-retrieval-rank-cosine")
    ) == ("score_function", "transposed-retrieval-rank-MAE", "transposed-retrieval-rank-cosine")


def _bundle(root, protocols, *, prediction="p" * 64, model="m1"):
    import hashlib
    import json

    path = root / "task" / model / "fold-0" / "seed-42.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "task": "task",
            "fold": "fold-0",
            "held_out_context": "",
            "model": model,
            "training_seed": 42,
            "protocol_id": protocol,
            "evaluation_unit": "u1",
            "score": 0.5,
            "undefined_reason": "",
            "representation": "centroid",
            "better": "lower",
            "score_defined": True,
        }
        for protocol in protocols
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    record = {
        "status": "complete",
        "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "inputs": {"prediction_sha256": prediction},
    }
    path.with_suffix(".complete.json").write_text(json.dumps(record))


def test_collect_details_merges_disjoint_roots_bound_to_the_same_prediction(tmp_path) -> None:
    import pytest

    from analyses.ranking_sensitivity.atlas_analysis import OPERATIONAL_COLUMNS, collect_details

    families = pd.DataFrame(
        [{"family_id": protocol, **{column: "x" for column in OPERATIONAL_COLUMNS}} for protocol in ("a", "b", "c")]
    )
    manifest = pd.DataFrame({"task": ["task"] * 3, "protocol_id": ["a", "b", "c"]})
    _bundle(tmp_path / "v1", ["a", "b"])
    _bundle(tmp_path / "v2", ["c"])
    merged = collect_details([tmp_path / "v1", tmp_path / "v2"], families, manifest)
    assert sorted(merged["protocol_id"]) == ["a", "b", "c"]

    _bundle(tmp_path / "stale", ["c"], prediction="q" * 64)
    with pytest.raises(ValueError, match="different predictions"):
        collect_details([tmp_path / "v1", tmp_path / "stale"], families, manifest)
    _bundle(tmp_path / "overlap", ["b", "c"])
    with pytest.raises(ValueError, match="overlap"):
        collect_details([tmp_path / "v1", tmp_path / "overlap"], families, manifest)
    with pytest.raises(ValueError, match="task manifest"):
        collect_details([tmp_path / "v1"], families, manifest)


def test_single_contrast_counts_are_integers_even_when_pairs_hold_object_dtype():
    from analyses.ranking_sensitivity.atlas_analysis import summarize_comparisons

    pairs = pd.DataFrame(
        {
            "comparison_id": ["t|a|b", "t|a|c"],
            "task": ["t", "t"],
            "analysis_eligible": [True, False],
            "factor": ["feature_panel", ""],
            "level_a": ["HVG · k=2000", ""],
            "level_b": ["All · k=all", ""],
            "winner_changed": pd.Series([True, None], dtype=object),
            "pairwise_reversal_fraction": [0.5, None],
        }
    )
    aggregation = pd.DataFrame(columns=pairs.columns)

    _, factor_summary, concrete = summarize_comparisons(pairs, aggregation)

    assert concrete["n_winner_changes"].tolist() == [1]
    assert factor_summary["n_winner_changes"].tolist() == [1]


def test_protocol_rankings_uses_equal_fold_mean_and_pooled_unit_median() -> None:
    import numpy as np
    import pytest

    from analyses.ranking_sensitivity.atlas_analysis import aggregation_comparisons, protocol_rankings

    # 3-fold LOCO task where m_robust wins 2 folds cleanly ([0.10, 0.20, 0.30], [0.15, 0.25, 0.35])
    # but blows up on 1 outlier context ([90.0, 100.0, 110.0]), while m_mediocre scores 2.0 everywhere.
    # Also include an undefined ground-truth unit in fold-0 that must be ignored by both reductions,
    # and make fold-2 have 5 defined units to verify equal-fold weighting on mean vs unit pooling on median.
    fold_units = {
        "fold-0": [("u0", True), ("u1", True), ("u2", True), ("u_undef", False)],
        "fold-1": [("u3", True), ("u4", True), ("u5", True)],
        "fold-2": [("u6", True), ("u7", True), ("u8", True), ("u9", True), ("u10", True)],
    }
    robust_scores = {
        "u0": 0.10,
        "u1": 0.20,
        "u2": 0.30,
        "u_undef": 999.0,
        "u3": 0.15,
        "u4": 0.25,
        "u5": 0.35,
        "u6": 90.0,
        "u7": 95.0,
        "u8": 100.0,
        "u9": 105.0,
        "u10": 110.0,
    }
    availability_rows = []
    detail_rows = []
    for fold, units in fold_units.items():
        for unit, gt_defined in units:
            availability_rows.append(
                {
                    "task": "chemical_context_transfer",
                    "fold": fold,
                    "protocol_id": "p_err",
                    "evaluation_unit": unit,
                    "ground_truth_defined": gt_defined,
                }
            )
            availability_rows.append(
                {
                    "task": "chemical_context_transfer",
                    "fold": fold,
                    "protocol_id": "p_incomplete",
                    "evaluation_unit": unit,
                    "ground_truth_defined": gt_defined,
                }
            )
            for model, val in [("m_robust", robust_scores[unit]), ("m_mediocre", 2.0)]:
                detail_rows.append(
                    {
                        "task": "chemical_context_transfer",
                        "fold": fold,
                        "protocol_id": "p_err",
                        "model": model,
                        "evaluation_unit": unit,
                        "score": val,
                        "score_defined": True,
                        "better": "lower",
                    }
                )
                inc_val = np.nan if model == "m_mediocre" else val
                detail_rows.append(
                    {
                        "task": "chemical_context_transfer",
                        "fold": fold,
                        "protocol_id": "p_incomplete",
                        "model": model,
                        "evaluation_unit": unit,
                        "score": inc_val,
                        "score_defined": np.isfinite(inc_val),
                        "better": "lower",
                    }
                )

    rankings, winners, _ = protocol_rankings(
        pd.DataFrame(detail_rows),
        pd.DataFrame(availability_rows),
        coverage_threshold=0.5,
    )
    err_rankings = rankings[rankings["protocol_id"] == "p_err"].set_index(["aggregation", "model"])

    # Mean: within-fold means are 0.20 (3 units), 0.25 (3 units), 100.0 (5 units) -> equal-fold average = 100.45 / 3
    # (NOT pooled unit mean (0.60 + 0.75 + 500.0) / 11 = 45.577...).
    assert err_rankings.loc[("mean", "m_robust"), "score"] == pytest.approx((0.20 + 0.25 + 100.0) / 3.0)
    assert err_rankings.loc[("mean", "m_mediocre"), "score"] == pytest.approx(2.0)
    assert err_rankings.loc[("mean", "m_mediocre"), "winner"]
    assert not err_rankings.loc[("mean", "m_robust"), "winner"]

    # Median: pooled median across all 11 defined evaluation units
    # [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 90.0, 95.0, 100.0, 105.0, 110.0] -> 6th value = 0.35
    # (NOT cross-fold mean of fold medians (0.20 + 0.25 + 100.0) / 3 = 33.4833...).
    assert err_rankings.loc[("median", "m_robust"), "score"] == pytest.approx(0.35)
    assert err_rankings.loc[("median", "m_mediocre"), "score"] == pytest.approx(2.0)
    assert err_rankings.loc[("median", "m_robust"), "winner"]
    assert not err_rankings.loc[("median", "m_mediocre"), "winner"]

    agg_pairs, _ = aggregation_comparisons(rankings)
    assert len(agg_pairs) == 1
    assert agg_pairs.iloc[0]["protocol_a"] == "p_err"
    assert bool(agg_pairs.iloc[0]["winner_changed"])
    assert agg_pairs.iloc[0]["winners_a"] == "m_mediocre"
    assert agg_pairs.iloc[0]["winners_b"] == "m_robust"

    # Incomplete protocol with all-NaN model score degrades gracefully without crashing rank_models.
    inc_winners = winners[winners["protocol_id"] == "p_incomplete"]
    assert not inc_winners["headline_eligible"].any()
    assert not inc_winners["complete_model_panel"].any()
