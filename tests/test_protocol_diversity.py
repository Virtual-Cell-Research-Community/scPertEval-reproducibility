import math

from analyses.protocol_diversity.diversity import (
    AtlasInputs,
    consensus_decay,
    corpus_summary,
    intervention_label,
    pair_sharing,
    pair_sharing_within,
    papers_by_task,
    pinned_atlas_revision,
    protocol_prefix,
    rank_frequency,
    single_axis_agreement,
    task_label,
    task_summary,
)

COLUMN = "PBULK__GEX__control-centered__All__target-unspecified__uniform__pearson"


def context(compositions, tcd="perturbation_responses_available", dose="", time=""):
    return {
        "intervention_compositions": compositions,
        "target_context_data": tcd,
        "dose_generalization": dose,
        "time_generalization": time,
    }


def test_pooled_singletons_and_combinations_fold_into_combination():
    assert intervention_label('[{"genetic":1},{"genetic":2}]') == "Genetic combination"
    assert intervention_label('[{"genetic":1}]') == "Genetic single"
    assert intervention_label('[{"chemical":1,"genetic":1}]') is None
    assert intervention_label('[{"chemical":1},{"biological":1}]') is None


def test_sparse_strata_are_excluded():
    assert task_label(context('[{"genetic":1}]')) == "Genetic single, Few-shot"
    assert task_label(context('[{"chemical":1}]', tcd="controls_only")) == "Chemical single, Zero-shot"
    assert task_label(context('[{"genetic":1}]', tcd="no_target_context_data")) is None
    assert task_label(context('[{"chemical":1}]', dose="extrapolation")) is None
    assert task_label(context('[{"chemical":1}]', time="interpolation")) is None


def test_protocol_prefix_keeps_cross_perturbation_suffix_at_full_level():
    assert protocol_prefix(COLUMN, 1) == "PBULK"
    assert protocol_prefix(COLUMN + "__hit_retrieval", 7) == COLUMN + "__hit_retrieval"


def test_pair_sharing():
    assert pair_sharing({"a": {"x"}, "b": {"x", "y"}, "c": {"z"}}) == 1 / 3
    assert math.isnan(pair_sharing({"a": {"x"}}))


def test_rank_frequency_is_fraction_of_group_papers():
    ranks = rank_frequency({"t": {"a": {"x", "y"}, "b": {"x"}}})
    assert ranks[["protocol", "rank", "paper_fraction"]].values.tolist() == [["x", 1, 1.0], ["y", 2, 0.5]]


def test_single_axis_agreement_compares_one_axis_and_keeps_metric_suffix():
    a = "pb__expr__none__all__keep__none__pearson"
    b = "pb__expr__none__hvg__keep__none__pearson__rank"
    groups = {"task": {"p1": {a}, "p2": {b}}}
    table = single_axis_agreement(groups).set_index("axis")["pair_sharing"]
    assert table["representation"] == 1.0
    assert table["feature_selection"] == 0.0
    assert table["metric"] == 0.0


def test_census_reads_the_atlas_revision_pinned_for_ranking_sensitivity():
    assert len(pinned_atlas_revision()) == 40


def test_corpus_summary_counts_only_works_with_protocol_records():
    atlas = AtlasInputs(
        papers=[
            {"work_id": "w1", "publication_role": "model_paper"},
            {"work_id": "w2", "publication_role": "benchmark_paper"},
            {"work_id": "w3", "publication_role": "model_paper"},
        ],
        protocols=[{"work_id": "w1", "matrix_column": "x"}, {"work_id": "w2", "matrix_column": "x"}],
        contexts=[],
        manifest={},
        dataset_names={},
        sha256={},
        revision="test",
    )
    summary = dict(corpus_summary(atlas).values.tolist())
    assert summary["works"] == 2
    assert summary["works_model_paper"] == 1
    assert summary["distinct_protocols"] == 1


def test_pair_sharing_within_compares_only_papers_with_the_same_attribute():
    groups = {"t": {"a": {"x"}, "b": {"x"}, "c": {"x"}, "d": {"y"}}}
    table = pair_sharing_within(groups, {"a": "2024", "b": "2024", "c": "2025", "d": "2025"}, "year")
    rows = table.set_index("year")
    assert rows.loc["2024", "pair_sharing"] == 1.0
    assert rows.loc["2025", "pair_sharing"] == 0.0
    assert rows.loc["2025", "papers"] == 2


def test_census_panels_mark_the_full_protocol_and_cumulative_rows():
    from analyses.protocol_diversity.figure import FULL_PROTOCOL, choice_rows, combined_labels

    rows = choice_rows()
    labels = combined_labels()
    choices = [key for key in rows if key != FULL_PROTOCOL]
    assert rows[FULL_PROTOCOL] < min(rows[c] for c in choices)
    assert [rows[c] for c in choices] == sorted((rows[c] for c in choices), reverse=True)
    assert not labels[choices[0]].startswith("+")
    assert all(labels[c].startswith("+ ") for c in choices[1:])
    assert labels[FULL_PROTOCOL].startswith("= ")


def test_census_figure_draws_one_legend_for_both_panels(tmp_path):
    import pandas as pd

    from analyses.protocol_diversity.figure import census_figure
    from analyses.vocabulary import ATLAS_AXES

    groups = ["Genetic single, Few-shot", "Chemical single, Zero-shot"]
    pd.DataFrame(
        [
            {
                "group": g,
                "level": i + 1,
                "axis": a,
                "papers": 25,
                "distinct_protocols": i + 2,
                "pair_sharing": 0.9 - i / 10,
            }
            for g in groups
            for i, a in enumerate(ATLAS_AXES)
        ]
    ).to_csv(tmp_path / "consensus-decay.csv", index=False)
    pd.DataFrame(
        [{"group": g, "axis": a, "distinct_values": 3, "pair_sharing": 0.6} for g in groups for a in ATLAS_AXES]
    ).to_csv(tmp_path / "single-choice-agreement.csv", index=False)

    figure = census_figure(tmp_path, dark=False)

    assert len(figure.legends) == 1
    assert [t.get_text() for t in figure.legends[0].get_texts()] == groups


def test_census_table_reports_pairs_sharing_no_protocol():
    import pandas as pd

    from analyses.protocol_diversity.figure import ALL_TASKS, to_latex

    table = pd.DataFrame(
        [
            {
                "task": ALL_TASKS,
                "dataset": "All",
                "papers": 10,
                "protocols": 20,
                "single_paper_protocol_fraction": 0.5,
                "most_common_protocol_paper_fraction": 0.3,
                "pair_sharing": 0.25,
            }
        ]
    )
    latex = to_latex(table)

    assert r"Pairs sharing\\no protocol" in latex
    assert r"All works, all tasks & 10 & 20 & 50\% & 30\% & 75\% \\" in latex


def test_non_genetic_tasks_collapse_target_policy_and_omit_single_axis_row():
    p_na = "PBULK__GEX__control-centered__All__target-not_applicable__uniform__pearson"
    p_ord = "PBULK__GEX__control-centered__All__target-ordinary__uniform__pearson"
    p_unspec = "PBULK__GEX__control-centered__All__target-unspecified__uniform__pearson"
    atlas = AtlasInputs(
        papers=[],
        protocols=[
            {"protocol_id": "1", "work_id": "w1", "matrix_column": p_na},
            {"protocol_id": "2", "work_id": "w2", "matrix_column": p_ord},
            {"protocol_id": "3", "work_id": "w3", "matrix_column": p_unspec},
        ],
        contexts=[
            *(
                {
                    "work_id": f"w{i}",
                    "protocol_id": str(i),
                    "dataset": "d_chem",
                    **context('[{"chemical":1}]', tcd="controls_only"),
                }
                for i in (1, 2, 3)
            ),
            *(
                {
                    "work_id": f"w{i}",
                    "protocol_id": str(i),
                    "dataset": "d_bio",
                    **context('[{"biological":1}]'),
                }
                for i in (1, 2, 3)
            ),
            *(
                {
                    "work_id": f"w{i}",
                    "protocol_id": str(i),
                    "dataset": "d_gen",
                    **context('[{"genetic":1}]'),
                }
                for i in (2, 3)
            ),
        ],
        manifest={},
        dataset_names={"d_chem": "Chem", "d_bio": "Bio", "d_gen": "Gen"},
        sha256={},
        revision="test",
    )
    groups = papers_by_task(atlas)
    summary = task_summary(groups).set_index("group")
    assert summary.loc["Chemical single, Zero-shot", ["protocols", "pair_sharing"]].tolist() == [1, 1.0]
    assert summary.loc["Biological single, Few-shot", ["protocols", "pair_sharing"]].tolist() == [1, 1.0]
    assert summary.loc["Genetic single, Few-shot", ["protocols", "pair_sharing"]].tolist() == [2, 0.0]

    agreement = single_axis_agreement(groups)
    assert "target_gene_policy" not in set(agreement.loc[agreement["group"] == "Chemical single, Zero-shot", "axis"])
    assert "target_gene_policy" not in set(agreement.loc[agreement["group"] == "Biological single, Few-shot", "axis"])
    gen_target = agreement[
        (agreement["group"] == "Genetic single, Few-shot") & (agreement["axis"] == "target_gene_policy")
    ]
    assert len(gen_target) == 1 and gen_target["pair_sharing"].iloc[0] == 0.0

    decay = consensus_decay(groups)
    for non_genetic in ("Chemical single, Zero-shot", "Biological single, Few-shot"):
        sub = decay[decay["group"] == non_genetic].set_index("level")
        assert sub.loc[4, "distinct_protocols"] == sub.loc[5, "distinct_protocols"] == 1
        assert sub.loc[4, "pair_sharing"] == sub.loc[5, "pair_sharing"] == 1.0


def test_census_and_composite_figures_and_web_export_handle_non_genetic_target_omission(tmp_path):
    import pandas as pd

    from analyses.manuscript_figures.evaluation_practice import evaluation_practice_figure
    from analyses.protocol_diversity.figure import census_figure
    from analyses.vocabulary import BENCHMARK_TASKS
    from analyses.web_export.export import census_payload

    groups = {
        "Genetic single, Few-shot": {
            f"w{i}": {
                f"PBULK__GEX__control-centered__All__target-{'ordinary' if i < 15 else 'unspecified'}__uniform__pearson"
            }
            for i in range(25)
        },
        "Genetic single, Zero-shot": {
            f"u{i}": {
                f"PBULK__GEX__control-centered__All__target-{'ordinary' if i < 20 else 'exclude_own_target'}__uniform__pearson"
            }
            for i in range(25)
        },
        "Chemical single, Zero-shot": {
            f"c{i}": {
                f"PBULK__GEX__control-centered__All__target-{'not_applicable' if i < 12 else 'ordinary'}__uniform__pearson"
            }
            for i in range(25)
        },
        "Biological single, Few-shot": {
            f"b{i}": {
                f"PBULK__GEX__control-centered__All__target-{'not_applicable' if i < 10 else 'unspecified'}__uniform__pearson"
            }
            for i in range(25)
        },
    }
    census_dir = tmp_path / "census"
    source = census_dir / "source-data"
    source.mkdir(parents=True)
    pd.DataFrame(
        [
            ("works", 50),
            ("works_model_paper", 35),
            ("works_benchmark_paper", 10),
            ("works_competition", 5),
            ("protocol_records", 100),
            ("distinct_protocols", 10),
        ],
        columns=["quantity", "value"],
    ).to_csv(source / "corpus-summary.csv", index=False)
    task_summary(groups).to_csv(source / "task-summary.csv", index=False)
    consensus_decay(groups).to_csv(source / "consensus-decay.csv", index=False)
    single_axis_agreement(groups).to_csv(source / "single-choice-agreement.csv", index=False)

    fig_census = census_figure(source, dark=False)
    assert len(fig_census.legends) == 1

    payload = census_payload(census_dir)
    target_rows = [row for row in payload["single_choice"] if row["choice"] == "target_gene_policy"]
    assert {row["task"] for row in target_rows} == {"Genetic single, Few-shot", "Genetic single, Zero-shot"}

    ranking = tmp_path / "ranking"
    ranking.mkdir()
    tasks = list(BENCHMARK_TASKS)
    pd.DataFrame(
        [{"task": t, "model": m, "n_protocols": 10, "winner_share": 0.5} for t in tasks for m in ("a", "b")]
    ).to_csv(ranking / "winner-shares.csv", index=False)
    pd.DataFrame(
        {"task": tasks, "n_protocol_pairs": 45, "n_winner_disagreements": 9, "winner_disagreement_rate": 0.2}
    ).to_csv(ranking / "task-protocol-disagreement.csv", index=False)
    pd.DataFrame(
        {
            "task": tasks,
            "factor": "aggregation",
            "n_matched_contrasts": 10,
            "n_winner_changes": 2,
            "winner_change_rate": 0.2,
        }
    ).to_csv(ranking / "factor-sensitivity.csv", index=False)
    scope = tmp_path / "scope.csv"
    pd.DataFrame({"scope_decision": ["included"] * 10}).to_csv(scope, index=False)

    fig_composite = evaluation_practice_figure(source, ranking, scope_audit=scope)
    assert len([ax for ax in fig_composite.axes if ax.get_visible()]) == 5
