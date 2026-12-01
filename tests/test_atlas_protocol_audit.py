from __future__ import annotations

import json
from pathlib import Path

from analyses.ranking_sensitivity.atlas_protocol_audit import (
    build_audit,
    canonical_metric,
    canonicalize_families,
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
        "population": "PBULK",
        "space": "GEX",
        "centering": "uncentered",
        "reference_population": "none",
        "feature_set": "All",
        "feature_ranking_basis": "",
        "feature_k_bin": "",
        "feature_universe_set": "",
        "feature_universe_k": "",
        "feature_universe_ranking": "",
        "target_gene_policy": "ordinary",
        "weighting": "uniform",
        "weight_source": "",
        "weight_reference": "",
        "weight_transform": "",
        "ranking_equivalence_family": "pearson",
        "wide_display_family": "pearson",
        "cross_perturbation_group": "",
        "evaluation_sampling": "",
        "de_definition": "",
        "feature_de_definition": "",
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
    assert canonical_metric(row(wide_display_family="MSE"), CONFIG) == "squared-error"
    assert canonical_metric(row(wide_display_family="squared-error"), CONFIG) == "squared-error"


def test_scope_excludes_unlisted_cross_perturbation_and_accepts_existing_population_metric() -> None:
    cross = group_families([row(cross_perturbation_group="unknown_group")], CONFIG)[0]
    assert scope_decision(cross, CONFIG) == ("excluded", "cross_perturbation_group_out_of_scope")

    population = group_families([row(population="SC", space="PCA", wide_display_family="mmd-rbf")], CONFIG)[0]
    assert scope_decision(population, CONFIG) == ("included", "")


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
                population="DE",
                wide_display_family="mean-rowwise-rmse",
                de_definition=json.dumps({"method": "limma"}),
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
                "population": "PBULK",
                "space": "GEX",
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
    retrieval = group_families(
        [
            row(
                cross_perturbation_group="identity_matching",
                wide_display_family="transposed-retrieval-rank-MAE",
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
                cross_perturbation_group="identity_matching",
                feature_set="Other",
                wide_display_family="retrieval-rank-rmse",
            )
        ],
        CONFIG,
    )[0]
    assert scope_decision(union_panel, CONFIG) == ("included", "")

    direct_other = group_families([row(feature_set="Other")], CONFIG)[0]
    assert scope_decision(direct_other, CONFIG) == ("excluded", "feature_set_out_of_scope")

    effect = group_families([row(cross_perturbation_group="effect_size")], CONFIG)[0]
    assert scope_decision(effect, CONFIG) == ("excluded", "cross_perturbation_effect_size_out_of_scope")
    pooled = group_families([row(cross_perturbation_group="pooled_response", population="DE")], CONFIG)[0]
    assert scope_decision(pooled, CONFIG) == ("excluded", "pooled_response_out_of_scope")


def test_operational_canonicalization_merges_redundant_taxonomy_encodings() -> None:
    # 1. DE centering -> uncentered; 2. Common-DEGs All/topk-overlap -> DEG/effect/51-250;
    # 3. Translation-invariant PBULK L1/L2 -> uncentered/none; 4. All + force_include_target stays distinct.
    raw = group_families(
        [
            row(
                protocol_id="de_ctrl",
                work_id="w1",
                population="DE",
                centering="control-centered",
                reference_population="control",
                feature_set="DEG",
                feature_ranking_basis="effect",
                feature_k_bin="1-50",
                wide_display_family="topk-overlap",
            ),
            row(
                protocol_id="de_unc",
                work_id="w2",
                population="DE",
                centering="uncentered",
                reference_population="control",
                feature_set="DEG",
                feature_ranking_basis="effect",
                feature_k_bin="1-50",
                wide_display_family="topk-overlap",
            ),
            row(
                protocol_id="common_degs_all",
                work_id="w3",
                population="DE",
                centering="uncentered",
                reference_population="control",
                feature_set="All",
                wide_display_family="topk-overlap",
            ),
            row(
                protocol_id="common_degs_100",
                work_id="w4",
                population="DE",
                centering="uncentered",
                reference_population="control",
                feature_set="DEG",
                feature_ranking_basis="effect",
                feature_k_bin="51-250",
                wide_display_family="topk-overlap",
            ),
            row(
                protocol_id="mae_ctrl",
                work_id="w5",
                centering="control-centered",
                reference_population="control",
                wide_display_family="MAE",
            ),
            row(
                protocol_id="mae_unc",
                work_id="w6",
                centering="uncentered",
                reference_population="none",
                wide_display_family="MAE",
            ),
            row(
                protocol_id="ret_mse_ctrl",
                work_id="w7",
                centering="control-centered",
                reference_population="control",
                cross_perturbation_group="identity_matching",
                wide_display_family="transposed-retrieval-rank-MSE",
            ),
            row(
                protocol_id="ret_mse_unc",
                work_id="w8",
                centering="uncentered",
                reference_population="none",
                cross_perturbation_group="identity_matching",
                wide_display_family="transposed-retrieval-rank-MSE",
            ),
            row(
                protocol_id="all_r2_forced",
                work_id="w9",
                feature_set="All",
                target_gene_policy="force_include_target",
                wide_display_family="r2",
            ),
            row(
                protocol_id="all_r2_plain",
                work_id="w10",
                feature_set="All",
                target_gene_policy="ordinary",
                wide_display_family="r2",
            ),
        ],
        CONFIG,
    )
    assert len(raw) == 10
    merged = canonicalize_families(raw, CONFIG)
    assert len(merged) == 6
    by_protos = {frozenset(f.protocol_ids): f for f in merged}
    assert by_protos[frozenset({"de_ctrl", "de_unc"})].identity["centering"] == "uncentered"
    common = by_protos[frozenset({"common_degs_all", "common_degs_100"})]
    assert common.identity["feature_ranking_basis"] == "effect"
    assert common.identity["feature_k_bin"] == "51-250"
    assert by_protos[frozenset({"mae_ctrl", "mae_unc"})].identity["centering"] == "uncentered"
    assert by_protos[frozenset({"mae_ctrl", "mae_unc"})].identity["reference_population"] == "none"
    assert by_protos[frozenset({"ret_mse_ctrl", "ret_mse_unc"})].identity["centering"] == "uncentered"
    assert by_protos[frozenset({"all_r2_forced"})].identity["target_operation"] == "force_include_target"
    assert by_protos[frozenset({"all_r2_plain"})].identity["target_operation"] == "no_target_operation"


def test_build_audit_canonicalizes_before_minimum_independent_works_gate(tmp_path: Path, monkeypatch) -> None:
    singletons = [
        row(
            protocol_id="p_ctrl",
            work_id="w1",
            centering="control-centered",
            reference_population="control",
            wide_display_family="squared-error",
            feature_de_definition=json.dumps({"method": "t_test"}),
        ),
        row(
            protocol_id="p_unc",
            work_id="w2",
            centering="uncentered",
            reference_population="none",
            wide_display_family="squared-error",
        ),
    ]
    monkeypatch.setattr(
        "analyses.ranking_sensitivity.atlas_protocol_audit.read_atlas_csv",
        lambda atlas_repo, revision, source_path: (singletons, "deadbeef"),
    )
    counts = build_audit(
        atlas_repo=tmp_path,
        config_path=Path("configs/evaluation/atlas-protocol-eligibility.json"),
        output_dir=tmp_path / "out",
        summary_path=tmp_path / "summary.md",
    )
    assert counts["eligible"] == 1
    assert counts["all"] == 1
