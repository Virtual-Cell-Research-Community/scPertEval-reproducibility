from __future__ import annotations

from pathlib import Path

import pandas as pd

from analyses.manuscript_figures.evaluation_practice import (
    disagreement_data,
    evaluation_practice_figure,
    factor_data,
    workflow_numbers,
)
from analyses.manuscript_figures.ranking_sensitivity import ranking_sensitivity_figure
from analyses.vocabulary import ATLAS_AXES, AXIS_LABELS, BENCHMARK_TASKS, CENSUS_TASKS

TASKS = list(BENCHMARK_TASKS)


def test_factor_grid_pools_target_policy_into_feature_selection_and_omits_sparse_choices():
    factors = pd.DataFrame(
        [
            {
                "task": TASKS[0],
                "factor": "evaluation_family",
                "n_matched_contrasts": 20,
                "n_winner_changes": 5,
                "winner_change_rate": 0.25,
            },
            {
                "task": TASKS[0],
                "factor": "feature_panel",
                "n_matched_contrasts": 15,
                "n_winner_changes": 6,
                "winner_change_rate": 0.4,
            },
            {
                "task": TASKS[0],
                "factor": "target_policy",
                "n_matched_contrasts": 5,
                "n_winner_changes": 0,
                "winner_change_rate": 0.0,
            },
            {
                "task": TASKS[0],
                "factor": "expression_space",
                "n_matched_contrasts": 2,
                "n_winner_changes": 1,
                "winner_change_rate": 0.5,
            },
            {
                "task": TASKS[1],
                "factor": "score_function",
                "n_matched_contrasts": 20,
                "n_winner_changes": 5,
                "winner_change_rate": 0.25,
            },
            {
                "task": TASKS[2],
                "factor": "score_function",
                "n_matched_contrasts": 9,
                "n_winner_changes": 3,
                "winner_change_rate": 1 / 3,
            },
        ]
    )
    rows = factor_data(factors)

    assert list(rows["column"].cat.categories) == [
        AXIS_LABELS["representation"],
        AXIS_LABELS["feature_selection"],
        AXIS_LABELS["metric"],
    ]
    assert "embedding" not in set(rows["choice"])
    assert len(rows) == 3 * len(TASKS)
    feat = rows[rows["choice"] == "feature_selection"].set_index("task")
    assert feat.loc[TASKS[0], ["label", "count"]].tolist() == ["30%", "6/20"]
    metric = rows[rows["choice"] == "metric"].set_index("task")
    assert metric.loc[TASKS[1], ["label", "count"]].tolist() == ["25%", "5/20"]
    assert metric.loc[TASKS[2], "label"] == "–"
    assert pd.isna(metric.loc[TASKS[2], "rate"])


def test_disagreement_rows_follow_the_task_order_and_census_names():
    disagreement = pd.DataFrame(
        {
            "task": list(reversed(TASKS)),
            "n_protocol_pairs": [100, 100, 100],
            "n_winner_disagreements": [80, 50, 20],
            "winner_disagreement_rate": [0.8, 0.5, 0.2],
        }
    )
    rows = disagreement_data(disagreement)

    assert rows["task"].tolist() == TASKS
    assert list(rows["tick"].cat.categories) == [CENSUS_TASKS[t] for t in reversed(TASKS)]
    assert rows.loc[0, "label"] == "20%\n20/100"


def _source_data(tmp_path: Path) -> tuple[Path, Path, Path]:
    census, ranking = tmp_path / "census", tmp_path / "ranking"
    census.mkdir()
    ranking.mkdir()
    pd.DataFrame(
        [
            ("works", 3),
            ("works_model_paper", 2),
            ("works_benchmark_paper", 1),
            ("protocol_records", 5),
            ("distinct_protocols", 4),
        ],
        columns=["quantity", "value"],
    ).to_csv(census / "corpus-summary.csv", index=False)
    pd.DataFrame({"group": ["Genetic single, Few-shot"], "papers": [35]}).to_csv(
        census / "task-summary.csv", index=False
    )
    axes = list(ATLAS_AXES)
    pd.DataFrame(
        {"group": "Genetic single, Few-shot", "level": range(1, len(axes) + 1), "axis": axes, "pair_sharing": 0.5}
    ).to_csv(census / "consensus-decay.csv", index=False)
    pd.DataFrame({"group": "Genetic single, Few-shot", "axis": axes, "pair_sharing": 0.5}).to_csv(
        census / "single-choice-agreement.csv", index=False
    )
    pd.DataFrame(
        {
            "group": "Genetic single, Few-shot",
            "axis": ["fsw", "emb", "pop", "eff", "met", "full"],
            "distinct_values": [3, 2, 2, 3, 4, 5],
            "pair_sharing": [0.4, 0.9, 0.9, 0.8, 0.5, 0.1],
        }
    ).to_csv(census / "taxonomy-choice-agreement.csv", index=False)
    pd.DataFrame(
        [
            {"bar": "fsw", "order": 0, "segment": "DEGs", "count": 3, "total": 5, "fraction": 0.6},
            {"bar": "fsw", "order": 1, "segment": "Other", "count": 2, "total": 5, "fraction": 0.4},
            {"bar": "emb", "order": 0, "segment": "Gene expression", "count": 5, "total": 5, "fraction": 1.0},
            {"bar": "pop", "order": 0, "segment": "Pseudobulk", "count": 5, "total": 5, "fraction": 1.0},
            {"bar": "eff_op", "order": 0, "segment": "None", "count": 2, "total": 5, "fraction": 0.4},
            {"bar": "eff_op", "order": 1, "segment": "Centering", "count": 3, "total": 5, "fraction": 0.6},
            {"bar": "eff_ref", "order": 0, "segment": "None", "count": 2, "total": 5, "fraction": 0.4},
            {"bar": "eff_ref", "order": 1, "segment": "Control", "count": 3, "total": 5, "fraction": 0.6},
            {"bar": "met", "order": 0, "segment": "Pearson", "count": 5, "total": 5, "fraction": 1.0},
        ]
    ).to_csv(census / "marginal-choice-prevalence.csv", index=False)
    pd.DataFrame(
        [{"task": t, "model": m, "n_protocols": 10, "winner_share": 0.5} for t in TASKS for m in ("a", "b")]
    ).to_csv(ranking / "winner-shares.csv", index=False)
    pd.DataFrame(
        {"task": TASKS, "n_protocol_pairs": 45, "n_winner_disagreements": 9, "winner_disagreement_rate": 0.2}
    ).to_csv(ranking / "task-protocol-disagreement.csv", index=False)
    pd.DataFrame(
        {
            "task": TASKS,
            "factor": "aggregation",
            "n_matched_contrasts": 10,
            "n_winner_changes": 2,
            "winner_change_rate": 0.2,
        }
    ).to_csv(ranking / "factor-sensitivity.csv", index=False)
    pd.DataFrame(
        [
            {
                "task": t,
                "factor": "aggregation",
                "level_a": "mean",
                "level_b": "median",
                "n_backgrounds": 10,
                "n_winner_changes": 2,
                "winner_change_rate": 0.2,
            }
            for t in TASKS
        ]
    ).to_csv(ranking / "concrete-factor-contrasts.csv", index=False)
    pd.DataFrame(
        [
            {
                "selection_order": 1,
                "task": TASKS[0],
                "factor": "feature_panel",
                "protocol_a": "p0",
                "protocol_b": "p1",
                "model": m,
                "rank_a": r_a,
                "rank_b": r_b,
                "winner_a": w_a,
                "winner_b": w_b,
            }
            for m, r_a, r_b, w_a, w_b in [("a", 1.0, 2.0, True, False), ("b", 2.0, 1.0, False, True)]
        ]
    ).to_csv(ranking / "bump-plot-source.csv", index=False)
    scope = tmp_path / "scope.csv"
    pd.DataFrame({"scope_decision": ["included"] * 10 + ["excluded"]}).to_csv(scope, index=False)
    return census, ranking, scope


def test_workflow_numbers_come_from_the_source_data(tmp_path: Path):
    census, ranking, scope = _source_data(tmp_path)
    numbers = workflow_numbers(census, ranking, scope)

    assert numbers["works"] == 3
    assert numbers["census_tasks"] == 1
    assert numbers["recurring_protocols"] == 11
    assert numbers["implemented_protocols"] == 10
    assert numbers["models_per_task"] == [2]


def test_census_and_ranking_figures_render_from_source_data(tmp_path: Path):
    import matplotlib.pyplot as plt

    census, ranking, scope = _source_data(tmp_path)
    fig2 = evaluation_practice_figure(census)
    fig3 = ranking_sensitivity_figure(census, ranking, scope_audit=scope)
    fig3_dark = ranking_sensitivity_figure(census, ranking, dark=True, scope_audit=scope)
    try:
        assert len([ax for ax in fig2.axes if ax.get_visible()]) >= 5
        assert len([ax for ax in fig3.axes if ax.get_visible()]) >= 6
        assert len([ax for ax in fig3_dark.axes if ax.get_visible()]) >= 6
        fig2_texts = [t.get_text() for ax in fig2.axes for t in ax.texts] + [t.get_text() for t in fig2.texts]
        fig3_texts = [t.get_text() for ax in fig3.axes for t in ax.texts] + [t.get_text() for t in fig3.texts]
        assert "None 40%" in fig2_texts
        assert "Literature corpus (3 studies)" in fig2_texts
        assert "Study A" in fig2_texts
        assert "Study-pair comparison" in fig2_texts
        assert "Pairs of studies with no\nshared choice or protocol" in fig2_texts
        assert "in at least 2 studies" in fig3_texts
        assert "All protocol pairs" in fig3_texts
        assert "Vary one protocol component at a time" in fig3_texts
        assert "Compare specific component choices" in fig3_texts
        assert "Example model-rank reversals" in fig3_texts
        assert not any("work" in t.lower() for t in fig2_texts + fig3_texts)
        assert not any("stage" in t.lower() for t in fig3_texts)
        assert not any("nan" in t.lower() for t in fig2_texts + fig3_texts)
    finally:
        plt.close(fig2)
        plt.close(fig3)
        plt.close(fig3_dark)


def test_workflow_numbers_reject_a_scope_audit_smaller_than_the_ranked_universe(tmp_path: Path):
    import pytest

    census, ranking, scope = _source_data(tmp_path)
    pd.DataFrame({"scope_decision": ["included"] * 9}).to_csv(scope, index=False)
    with pytest.raises(ValueError, match="different universes"):
        workflow_numbers(census, ranking, scope)
