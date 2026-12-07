from __future__ import annotations

import json
from pathlib import Path

from analyses.ranking_sensitivity.atlas_protocol_audit import (
    canonical_metric,
    de_method_audit,
    group_families,
    scope_decision,
    target_operation,
    task_protocol_records,
)

CONFIG = json.loads(Path("configs/evaluation/atlas-protocol-eligibility.json").read_text())


def row(**overrides: str) -> dict[str, str]:
    base = {
        "protocol_id": "p1",
        "work_id": "w1",
        "paper": "paper-one",
        "population": "pseudobulk",
        "metric_family": "centroid",
        "space": "gene_expression",
        "centering": "uncentered",
        "reference_population": "none",
        "feature_set": "all",
        "feature_ranking_basis": "",
        "feature_k_bin": "",
        "feature_universe_set": "",
        "feature_universe_k": "",
        "feature_universe_ranking": "",
        "target_gene_policy": "ordinary",
        "weighting": "unweighted",
        "weight_source": "",
        "weight_reference": "",
        "weight_transform": "",
        "wide_display_family": "pearson",
        "cross_perturbation_group": "",
        "discrimination_top_k": "",
        "evaluation_sampling": "",
        "de_definition": "",
        "feature_de_definition": "",
        "gene_other_stat": "",
    }
    return base | overrides


def test_no_special_target_policies_collapse_without_duplicate_votes() -> None:
    rows = [
        row(protocol_id="ordinary", target_gene_policy="ordinary"),
        row(protocol_id="unspecified", target_gene_policy="unspecified"),
        row(protocol_id="na", target_gene_policy="not_applicable"),
    ]
    assert {target_operation(item, CONFIG) for item in rows} == {"no_target_operation"}
    families = group_families(rows, CONFIG)
    assert len(families) == 1
    assert set(families[0].protocol_ids) == {"ordinary", "unspecified", "na"}


def test_metric_equivalence_collapses_mse_and_rmse_family_labels() -> None:
    assert canonical_metric(row(wide_display_family="mse"), CONFIG) == "mse"
    assert canonical_metric(row(wide_display_family="rmse"), CONFIG) == "mse"


def test_scope_excludes_unlisted_cross_perturbation_and_accepts_existing_population_metric() -> None:
    cross = group_families([row(cross_perturbation_group="unknown_group")], CONFIG)[0]
    assert scope_decision(cross, CONFIG) == ("excluded", "cross_perturbation_group_out_of_scope")

    population = group_families(
        [
            row(
                population="single_cell",
                metric_family="joint_distribution",
                space="pca",
                wide_display_family="mmd-rbf",
            )
        ],
        CONFIG,
    )[0]
    assert scope_decision(population, CONFIG) == ("included", "")
    marginal = group_families(
        [
            row(
                population="single_cell",
                metric_family="marginal_distribution",
                space="gene_expression",
                wide_display_family="mmd-rbf",
            )
        ],
        CONFIG,
    )[0]
    assert marginal.family_id != population.family_id
    assert scope_decision(marginal, CONFIG) == ("excluded", "metric_out_of_scope")


def test_de_audit_aliases_wilcoxon_and_mann_whitney() -> None:
    rows = [
        row(
            work_id="w1",
            de_definition=json.dumps({"method": "wilcoxon_rank_sum"}),
        ),
        row(
            protocol_id="p2",
            work_id="w2",
            de_definition=json.dumps({"method": "mann_whitney_u"}),
        ),
    ]
    records = de_method_audit(rows, CONFIG, in_scope_protocol_ids={"p1", "p2"})
    record = next(
        item
        for item in records
        if item["definition_field"] == "de_definition" and item["canonical_method"] == "rank_sum"
    )
    assert record["independent_work_count"] == 2
    assert record["in_scope_independent_work_count"] == 2
    assert record["meets_two_work_threshold"] == "true"
    assert record["scperteval_support"] == "existing"


def test_de_audit_does_not_count_missing_definitions_as_unspecified_callers() -> None:
    records = de_method_audit([row()], CONFIG)
    assert records == []


def test_limma_only_family_is_postponed_but_remains_auditable() -> None:
    family = group_families(
        [
            row(
                population="differential_expression",
                metric_family="differential_expression",
                wide_display_family="mean-rowwise-rmse",
                de_definition=json.dumps({"method": "limma", "evaluated_object": "effect_vector"}),
            )
        ],
        CONFIG,
    )[0]
    assert scope_decision(family, CONFIG) == ("excluded", "de_method_postponed")


def test_task_manifest_expands_applicability_without_duplicate_votes() -> None:
    records = task_protocol_records(
        [
            {
                "family_id": "family",
                "applicable_tasks": "genetic_context_transfer;essential_perturbation_generalization",
                "population": "pseudobulk",
                "space": "gene_expression",
                "metric_family": "pearson",
                "target_operation": "exclude_own_target",
                "implementation_status": "selector_or_composition",
                "required_extensions": "target_gene_policy",
            }
        ]
    )
    assert [record["task"] for record in records] == [
        "essential_perturbation_generalization",
        "genetic_context_transfer",
    ]
    assert {record["protocol_id"] for record in records} == {"family"}


def test_scope_admits_retrieval_and_keeps_other_cross_perturbation_groups_excluded() -> None:
    from analyses.ranking_sensitivity.atlas_protocol_audit import canonicalize_families

    retrieval = group_families(
        [
            row(
                cross_perturbation_group="perturbation_discrimination",
                wide_display_family="transposed-retrieval-rank-mae",
                centering="control-centered",
                reference_population="control",
            )
        ],
        CONFIG,
    )[0]
    assert scope_decision(retrieval, CONFIG) == ("included", "")

    union_panel = group_families(
        [
            row(
                cross_perturbation_group="perturbation_discrimination",
                feature_set="other",
                wide_display_family="retrieval-rank-mse",
            )
        ],
        CONFIG,
    )[0]
    assert scope_decision(union_panel, CONFIG) == ("included", "")

    direct_other = group_families([row(feature_set="other")], CONFIG)[0]
    assert scope_decision(direct_other, CONFIG) == ("excluded", "feature_set_out_of_scope")
    curated_universe = group_families(
        [row(feature_set="deg", feature_k_bin="1-50", feature_universe_set="curated", feature_universe_k="977")],
        CONFIG,
    )[0]
    assert scope_decision(curated_universe, CONFIG) == ("excluded", "feature_set_out_of_scope")

    effect = group_families([row(cross_perturbation_group="effect_size")], CONFIG)[0]
    assert scope_decision(effect, CONFIG) == ("excluded", "cross_perturbation_effect_size_out_of_scope")
    pooled = group_families(
        [row(comparison_axis="across_conditions_and_features", population="differential_expression")],
        CONFIG,
    )[0]
    assert scope_decision(pooled, CONFIG) == ("excluded", "pooled_response_out_of_scope")

    # Pre-threshold canonicalization merges translation-invariant L1/L2 centering variants and
    # all + force_include_target before counting independent works.
    merged = canonicalize_families(
        group_families(
            [
                row(
                    protocol_id="p1",
                    work_id="w1",
                    wide_display_family="mae",
                    centering="uncentered",
                    reference_population="none",
                    target_gene_policy="force_include_target",
                ),
                row(
                    protocol_id="p2",
                    work_id="w2",
                    wide_display_family="mae",
                    centering="control-centered",
                    reference_population="control",
                    target_gene_policy="ordinary",
                ),
            ],
            CONFIG,
        ),
        CONFIG,
    )
    assert len(merged) == 1
    assert merged[0].work_ids == ("w1", "w2")
    assert merged[0].identity["centering"] == "uncentered"
    assert merged[0].identity["reference_population"] == "none"
    assert merged[0].identity["target_operation"] == "no_target_operation"


def test_v4_signed_de_polarities_and_gene_other_stat_stay_distinct() -> None:
    families = group_families(
        [
            row(
                protocol_id="up",
                population="differential_expression",
                metric_family="differential_expression",
                reference_population="control",
                wide_display_family="f1",
                de_definition=json.dumps({"evaluated_object": "signed_classes", "target_class": "up"}),
            ),
            row(
                protocol_id="down",
                population="differential_expression",
                metric_family="differential_expression",
                reference_population="control",
                wide_display_family="f1",
                de_definition=json.dumps({"evaluated_object": "signed_classes", "target_class": "down"}),
            ),
            row(
                protocol_id="unsigned",
                population="differential_expression",
                metric_family="differential_expression",
                reference_population="control",
                wide_display_family="f1",
                de_definition=json.dumps({"evaluated_object": "binary_calls"}),
            ),
        ],
        CONFIG,
    )
    assert len(families) == 3
    by_polarity = {fam.identity["de_polarity"]: fam for fam in families}
    assert set(by_polarity) == {"signed_classes:up", "signed_classes:down", "unsigned"}
    assert scope_decision(by_polarity["unsigned"], CONFIG) == ("included", "")
    assert scope_decision(by_polarity["signed_classes:up"], CONFIG) == ("excluded", "metric_out_of_scope")

    other_stats = group_families(
        [
            row(
                protocol_id="skew",
                population="gene_other_stat",
                gene_other_stat=json.dumps({"statistic": "skewness"}),
            ),
            row(
                protocol_id="kurt",
                population="gene_other_stat",
                gene_other_stat=json.dumps({"statistic": "excess_kurtosis"}),
            ),
        ],
        CONFIG,
    )
    assert len(other_stats) == 2
    assert all(scope_decision(item, CONFIG) == ("excluded", "population_out_of_scope") for item in other_stats)
