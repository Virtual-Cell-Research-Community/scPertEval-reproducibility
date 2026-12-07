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
        "population": "pseudobulk",
        "space": "gene_expression",
        "metric_family": "pearson",
        "feature_set": "all",
        "feature_ranking_basis": "",
        "canonical_feature_k": "all",
        "centering": "uncentered",
        "reference_population": "none",
        "target_operation": "no_target_operation",
        "weighting": "unweighted",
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
    near_tie = rank_models({"a": 1.0, "b": 1.0 + 1e-16, "c": 0.5}, "higher")
    assert near_tie.ranks == {"a": 1.5, "b": 1.5, "c": 3.0}
    assert near_tie.winners == ("a", "b")


def test_factor_pair_excludes_confounded_deg_and_classifier_panel_contrasts() -> None:
    # Changing both DEG ranking rule and k is a double change, not a single-factor contrast.
    deg_50_sig = family(feature_set="deg", feature_ranking_basis="significance", canonical_feature_k="50")
    deg_100_eff = family(feature_set="deg", feature_ranking_basis="effect", canonical_feature_k="100")
    assert factor_for_pair(deg_50_sig, deg_100_eff) is None
    deg_50_eff = family(feature_set="deg", feature_ranking_basis="effect", canonical_feature_k="50")
    assert factor_for_pair(deg_50_sig, deg_50_eff)[0] == "feature_panel"

    # DE classifiers on HVG (2000-gene background) vs thresholded DEG (positive-class label on All) are confounded.
    auroc_hvg = family(
        population="differential_expression", metric_family="auroc", feature_set="hvg", canonical_feature_k="2000"
    )
    auroc_deg = family(
        population="differential_expression", metric_family="auroc", feature_set="deg", canonical_feature_k="all"
    )
    assert factor_for_pair(auroc_hvg, auroc_deg) is None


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
    family_change = factor_for_pair(family(), family(population="single_cell", metric_family="mmd-rbf"))
    assert family_change == ("evaluation_family", "pseudobulk", "single_cell")
    space_change = factor_for_pair(family(metric_family="mmd-rbf"), family(metric_family="mmd-rbf", space="pca"))
    assert space_change == ("expression_space", "gene_expression", "pca")
    assert factor_for_pair(family(), family(space="pca", metric_family="mmd-rbf")) is None
    assert factor_for_pair(family(), family(metric_family="r2", feature_set="hvg")) is None

    # Control-centered PBULK vs control-referenced DE isolates against the same control reference.
    pbulk_ctrl = family(population="pseudobulk", centering="control-centered", reference_population="control")
    de_ctrl = family(
        population="differential_expression",
        centering="uncentered",
        reference_population="control",
        metric_family="spearman",
    )
    assert factor_for_pair(pbulk_ctrl, de_ctrl) == ("evaluation_family", "pseudobulk", "differential_expression")
    # Unreferenced PBULK vs control-referenced DE confounds reference isolation and is excluded.
    pbulk_unref = family(population="pseudobulk", centering="uncentered", reference_population="none")
    assert factor_for_pair(pbulk_unref, de_ctrl) is None
    # Translation-invariant PBULK metrics (MSE, MAE, L1/L2 retrieval) canonicalized to uncentered
    # still match control-centered metrics and control-referenced DE on the same panel.
    pbulk_mse = family(
        population="pseudobulk", centering="uncentered", reference_population="none", metric_family="mse"
    )
    assert factor_for_pair(pbulk_ctrl, pbulk_mse) == ("score_function", "pearson", "mse")
    assert factor_for_pair(pbulk_mse, de_ctrl) == ("evaluation_family", "pseudobulk", "differential_expression")
    assert factor_for_pair(pbulk_ctrl, family(metric_family="mse", feature_set="hvg")) is None
    ret_cos_ctrl = family(
        centering="control-centered", reference_population="control", metric_family="transposed-retrieval-rank-cosine"
    )
    ret_mse = family(centering="uncentered", reference_population="none", metric_family="transposed-retrieval-rank-mse")
    assert factor_for_pair(ret_cos_ctrl, ret_mse) == (
        "score_function",
        "transposed-retrieval-rank-cosine",
        "transposed-retrieval-rank-mse",
    )
    assert factor_for_pair(ret_mse, de_ctrl) is None
    # DE classifier on DEG (positive-class label on All) vs PBULK restricted to DEG is excluded.
    pbulk_deg = family(
        population="pseudobulk",
        centering="control-centered",
        reference_population="control",
        feature_set="deg",
        canonical_feature_k="100",
    )
    de_auprc_deg = family(
        population="differential_expression",
        centering="uncentered",
        reference_population="control",
        feature_set="deg",
        canonical_feature_k="100",
        metric_family="auprc",
    )
    assert factor_for_pair(pbulk_deg, de_auprc_deg) is None
    for set_metric in ("topk-overlap", "jaccard", "set-overlap-at-n", "set-overlap-at-truth-size"):
        de_set_deg = de_auprc_deg.copy()
        de_set_deg["metric_family"] = set_metric
        assert factor_for_pair(pbulk_deg, de_set_deg) is None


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
    direct = family(metric_family="mse", centering="control-centered", reference_population="control")
    retrieval = family(
        metric_family="transposed-retrieval-rank-mse", centering="control-centered", reference_population="control"
    )
    assert factor_for_pair(direct, retrieval) == (
        "cross_perturbation",
        "direct · mse",
        "retrieval_predicted_query · mse",
    )
    observed = family(metric_family="retrieval-rank-mse", centering="control-centered", reference_population="control")
    assert factor_for_pair(retrieval, observed)[0] == "cross_perturbation"
    # A different distance, panel or representation makes it a multi-factor change.
    assert (
        factor_for_pair(family(metric_family="pearson"), family(metric_family="transposed-retrieval-rank-mse")) is None
    )
    assert factor_for_pair(direct, retrieval.copy().replace({"all": "hvg"})) is None
    assert (
        factor_for_pair(
            family(population="single_cell", metric_family="mmd-rbf"), family(metric_family="retrieval-rank-cosine")
        )
        is None
    )
    # Distances compared within retrieval remain score-function contrasts.
    assert factor_for_pair(
        family(metric_family="transposed-retrieval-rank-mae"), family(metric_family="transposed-retrieval-rank-cosine")
    ) == ("score_function", "transposed-retrieval-rank-mae", "transposed-retrieval-rank-cosine")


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
