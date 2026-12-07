"""Reader-facing names shared by all manuscript figures.

One label per evaluation choice, anchored on the section titles of the
manuscript's taxonomy (Fig. 1). The Atlas census and the ranking-sensitivity
analysis use different internal codes for the same choices; both are mapped
here so that a choice carries the same name in every panel and in the text.
"""

from __future__ import annotations

AXIS_LABELS = {
    "representation": "Representation",
    "embedding": "Embedding",
    "effect_isolation": "Perturbation effect isolation",
    "feature_selection": "Feature selection",
    "target_gene_policy": "Target-gene policy",
    "feature_weighting": "Feature weighting",
    "metric": "Metric",
    "cross_perturbation": "Cross-perturbation evaluation",
    "aggregation": "Aggregation",
}
"""Evaluation choice → label. Order follows the taxonomy (representation → metric → reporting)."""

ATLAS_AXES = (
    "representation",
    "embedding",
    "effect_isolation",
    "feature_selection",
    "feature_weighting",
    "metric",
)
"""Evaluation choices of the literature census, in taxonomy order (target-gene handling is part of feature selection)."""

RANKING_FACTORS = {
    "evaluation_family": "representation",
    "expression_space": "embedding",
    "centering": "effect_isolation",
    "feature_panel": "feature_selection",
    "target_policy": "feature_selection",
    "weighting": "feature_weighting",
    "score_function": "metric",
    "cross_perturbation": "cross_perturbation",
    "aggregation": "aggregation",
}
"""Ranking-sensitivity factor code → evaluation choice."""

VALUE_LABELS = {
    "representation": {
        "single_cell": "Single-cell",
        "single_cell__joint": "Single-cell (joint)",
        "single_cell__marginal": "Single-cell (marginal)",
        "pseudobulk": "Pseudobulk",
        "differential_expression": "DE statistics",
        "differential_expression__de-score": "DE statistics (score)",
        "differential_expression__de-ranking": "DE statistics (ranking)",
        "differential_expression__deg-set": "DE statistics (DEG set)",
        "differential_expression__deg-direction": "DE statistics (direction)",
        "cell_composition": "Composition",
        "gene_var": "Gene dispersion",
        "gene_other_stat": "Other gene statistic",
        "gene_other_stat__skewness": "Gene skewness",
        "gene_other_stat__excess_kurtosis": "Gene excess kurtosis",
        "gene_other_stat__zero_count": "Gene zero count",
        "SC": "Single-cell",
        "PBULK": "Pseudobulk",
        "DE": "DE statistics",
        "COMP": "Composition",
        "MASS": "Abundance",
        "VAR": "Gene dispersion",
    },
    "embedding": {
        "gene_expression": "Genes",
        "pca": "PCA",
        "nonlinear_latent": "Nonlinear latent",
        "foundation_model": "Foundation model",
        "biological_program": "Prior knowledge",
        "other": "Other",
        "not_applicable": "Not applicable",
        "GEX": "Genes",
        "PCA": "PCA",
        "FM": "Foundation model",
        "BIO": "Prior knowledge",
    },
    "effect_isolation": {
        "uncentered": "None",
        "control-centered": "Control",
        "pert-centered": "Other perturbations",
        "additive-single-centered": "Additive singletons",
        "other-centered": "Other",
        "other": "Other",
    },
    "feature_weighting": {
        "unweighted": "Unweighted",
        "weighted": "Weighted",
        "weighted-de_statistic": "DE-statistic weights",
        "weighted-effect_magnitude": "Effect-magnitude weights",
        "weighted-variance_ratio": "Variance-ratio weights",
        "weighted-other": "Other weights",
        "uniform": "Unweighted",
    },
}

TARGET_CONTEXT_LABELS = {
    "controls_only": "Zero-shot",
    "perturbation_responses_available": "Few-shot",
}

BENCHMARK_TASKS = {
    "essential_perturbation_generalization": "Perturbation generalization",
    "genetic_context_transfer": "Genetic context transfer",
    "chemical_context_transfer": "Chemical context transfer",
}
"""Benchmark task id → label, in display order."""

CENSUS_TASKS = {
    "essential_perturbation_generalization": "Genetic single, Few-shot",
    "genetic_context_transfer": "Genetic single, Zero-shot",
    "chemical_context_transfer": "Chemical single, Zero-shot",
}
"""Benchmark task → the census task (modality, order, target context) it is an instance of."""


def axis_label(choice: str) -> str:
    return AXIS_LABELS[RANKING_FACTORS.get(choice, choice)]
