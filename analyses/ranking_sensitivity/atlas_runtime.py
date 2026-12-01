"""Resolve the frozen Atlas semantic families to concrete scPertEval protocols."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scperteval.blocks import spaces
from scperteval.blocks.spaces import FeatureSpace, SubsetSpace
from scperteval.protocols import metrics
from scperteval.protocols.metrics import _de_check_finite, _de_positives, _de_pred_positives
from scperteval.types import MetricOutcome, Protocol

from .cross_perturbation import decompose
from .retrieval import PerUnitDEGUnion, retrieval_rank

DEFAULT_ELIGIBILITY = Path("configs/evaluation/atlas-protocol-eligibility.csv")
N_ELIGIBLE_FAMILIES = 105
"""Expected size of the frozen executable family table."""
RETRIEVAL_HVG_K = 4000
RETRIEVAL_UNION_DEGS = PerUnitDEGUnion(padj=0.05, top_k=25, rank_by="absolute_effect", reference="control")
"""PerturBench-style union panel (``feature_set == "Other"``); mirrors the eligibility config."""


def _pearson(gt: np.ndarray, prediction: np.ndarray, ctx) -> float:
    """Pearson correlation obeying constant_truth -> NaN and constant_prediction -> 0.0."""
    if gt.size < 2 or np.ptp(gt) == 0.0:
        return float("nan")
    if np.ptp(prediction) == 0.0:
        return 0.0
    return float(metrics.pearson(gt, prediction, ctx))


def _squared_pearson(gt: np.ndarray, prediction: np.ndarray, ctx) -> float:
    """Squared Pearson correlation obeying constant_truth -> NaN and constant_prediction -> 0.0."""
    value = _pearson(gt, prediction, ctx)
    return float(value * value) if np.isfinite(value) else float("nan")


def _r2(gt: np.ndarray, prediction: np.ndarray, ctx) -> float:
    """R² returning NaN on constant ground truth rather than sklearn's force_finite fallback."""
    if gt.size < 2 or np.ptp(gt) == 0.0:
        return float("nan")
    return float(metrics.r2(gt, prediction, ctx))


def _clipped_r2(gt: np.ndarray, prediction: np.ndarray, ctx) -> float:
    """Zero-clipped R² returning NaN on constant ground truth."""
    if gt.size < 2 or np.ptp(gt) == 0.0:
        return float("nan")
    return float(metrics.clipped_r2(gt, prediction, ctx))


def _explained_variance(gt: np.ndarray, prediction: np.ndarray, ctx) -> float:
    """Explained variance returning NaN on constant ground truth."""
    if gt.size < 2 or np.ptp(gt) == 0.0:
        return float("nan")
    return float(metrics.explained_variance(gt, prediction, ctx))


def _de_jaccard(
    gt,
    prediction,
    ctx,
    *,
    padj: float | None = 0.05,
    top_k: int | None = None,
    rank_by: str = "significance",
):
    """DEG Jaccard similarity returning undefined when ground truth has no positive DEGs."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    truth_pos = _de_positives(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if not truth_pos.any():
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    pred_pos = _de_pred_positives(prediction, padj=padj, top_k=top_k, rank_by=rank_by)
    union = int(np.logical_or(truth_pos, pred_pos).sum())
    return 0.0 if union == 0 else float(np.logical_and(truth_pos, pred_pos).sum() / union)


def _de_signed_macro_f1(
    gt,
    prediction,
    ctx,
    *,
    padj: float | None = 0.05,
    top_k: int | None = None,
    rank_by: str = "significance",
):
    """Three-class signed DEG Macro-F1 across {-1 (down), 0 (non-DEG), +1 (up)} (Eqs. 67–69)."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    truth_pos = _de_positives(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if not truth_pos.any():
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    t_stat = np.asarray(gt.statistic, dtype=float)
    p_stat = np.asarray(prediction.statistic, dtype=float)
    y_true = np.where(truth_pos, np.sign(t_stat).astype(int), 0)
    if np.all(y_true == y_true[0]):
        return MetricOutcome(float("nan"), "single_ground_truth_class")
    pred_pos = _de_pred_positives(prediction, padj=padj, top_k=top_k, rank_by=rank_by)
    y_pred = np.where(pred_pos, np.sign(p_stat).astype(int), 0)
    f1_values: list[float] = []
    for cls in (-1, 0, 1):
        t_c = y_true == cls
        if not t_c.any():
            continue
        p_c = y_pred == cls
        tp = int(np.logical_and(t_c, p_c).sum())
        fp = int(np.logical_and(~t_c, p_c).sum())
        fn = int(np.logical_and(t_c, ~p_c).sum())
        denom = 2 * tp + fp + fn
        f1_values.append(0.0 if denom == 0 else (2 * tp) / denom)
    return float(np.mean(f1_values))


PROFILE_METRICS = {
    "MAE": metrics.mae,
    "clipped-r2": _clipped_r2,
    "cosine": metrics.cosine,
    "explained-variance": _explained_variance,
    "pearson": _pearson,
    "r2": _r2,
    "spearman": metrics.spearman,
    "squared-error": metrics.mse,
    "squared-pearson": _squared_pearson,
}
POPULATION_METRICS = {
    "energy-distance": metrics.energy_distance,
    "mmd-rbf": metrics.unbiased_mmd_median,
    "sinkhorn-divergence": metrics.sinkhorn_w2,
}
# Atlas DEG ranking basis -> scPertEval ``rank_by``. Blank ranking basis is only allowed when
# ``feature_set != "DEG"``; unknown ("other") takes ``absolute_effect`` per eligibility config.
DEG_RANK_BY = {
    "significance": "significance",
    "effect": "absolute_effect",
    "other": "absolute_effect",
}

TARGET_POLICIES = {
    "no_target_operation",
    "force_include_target",
    "exclude_own_target",
}

DE_METRICS = {
    "auprc": metrics.de_auprc,
    "average-precision": metrics.de_auprc,
    "auroc": metrics.de_auroc,
    "class-precision": metrics.de_precision,
    "deg-identification-auprc": metrics.de_auprc,
    "deg-set-precision": metrics.de_precision,
    "deg-set-intersection": metrics.de_recall,
    "direction-concordance": metrics.de_direction_concordance,
    "f1": metrics.de_f1,
    "jaccard": _de_jaccard,
    "macro-f1": _de_signed_macro_f1,
    "set-overlap-at-truth-size": metrics.de_overlap_at_truth_size,
    "spearman": metrics.de_spearman,
}


def load_eligible_families(path: Path = DEFAULT_ELIGIBILITY) -> pd.DataFrame:
    """Load and minimally validate the frozen executable family table."""
    frame = pd.read_csv(path, keep_default_na=False)
    expected = N_ELIGIBLE_FAMILIES
    if len(frame) != expected or frame["family_id"].nunique() != expected:
        raise ValueError(f"expected {expected} unique eligible Atlas families, found {len(frame)} rows")
    if set(frame["scope_decision"]) != {"included"}:
        raise ValueError("eligibility table contains non-included families")
    return frame


def _canonical_k(row: pd.Series) -> int | None:
    value = str(row["canonical_feature_k"])
    return int(value) if value.isdigit() else None


def _target_operation(space: SubsetSpace, operation: str) -> SubsetSpace:
    """Apply one frozen target-gene operation to a subset space."""
    if operation not in TARGET_POLICIES:
        raise ValueError(f"unsupported target operation {operation!r}")
    if operation == "force_include_target":
        return space | spaces.own_target()
    if operation == "exclude_own_target":
        return space - spaces.own_target()
    return space


def _deg_rank_by(family_id: str, rank: str) -> str:
    if rank not in DEG_RANK_BY:
        raise ValueError(f"{family_id}: unsupported DEG ranking basis {rank!r}")
    return DEG_RANK_BY[rank]


def gene_space(row: pd.Series) -> SubsetSpace:
    """Resolve one row's truth-derived gene universe and target policy."""
    family_id = str(row["family_id"])
    feature_set = str(row["feature_set"]).lower()
    if feature_set not in {"all", "deg", "hvg", "heg"}:
        raise ValueError(f"{family_id}: unsupported feature set {row['feature_set']!r}")
    rank = str(row["feature_ranking_basis"])
    top_k = _canonical_k(row)
    if feature_set == "all":
        base = spaces.full()
    elif feature_set == "deg":
        rank_by = _deg_rank_by(family_id, rank)
        base = spaces.degs(padj=0.05, top_k=top_k, rank_by=rank_by, reference="control")
    elif feature_set == "hvg":
        base = spaces.hvg(top_k or 2000)
    else:
        base = spaces.heg(top_k or 1000)
    return _target_operation(base, str(row["target_operation"]))


def _space(row: pd.Series, subset: SubsetSpace) -> FeatureSpace:
    if str(row["space"]) == "GEX":
        return subset
    if str(row["space"]) != "PCA":
        raise ValueError(f"{row['family_id']}: unsupported space {row['space']!r}")
    if subset.cache_key == spaces.full().cache_key:
        return spaces.pca(50)
    return spaces.pca(50).on(subset)


def _de_metric(row: pd.Series):
    """Translate the former DEComparison semantics to one pure DE metric.

    A DEG feature panel defined the positive/relevant genes inside the complete classification
    universe in the old API.  Keep that universe complete here and bind the selector knobs to the
    metric; applying ``spaces.degs`` first would remove all negatives and make AUROC undefined.
    """
    family_id = str(row["family_id"])
    family = str(row["metric_family"])
    feature_set = str(row["feature_set"]).lower()
    top_k = _canonical_k(row)
    rank = str(row["feature_ranking_basis"])
    if family in {"set-overlap-at-n", "topk-overlap"}:
        if top_k is None:
            raise ValueError(f"{family_id}: {family} requires a finite integer canonical_feature_k")
        rank_by = _deg_rank_by(family_id, rank)
        return partial(metrics.de_overlap, k=top_k, rank_by=rank_by)
    metric = DE_METRICS.get(family)
    if metric is None:
        raise ValueError(f"{family_id}: unsupported DE metric {family!r}")
    if feature_set == "deg":
        rank_by = _deg_rank_by(family_id, rank)
    elif rank == "":
        rank_by = "significance"
    else:
        rank_by = _deg_rank_by(family_id, rank)
    if family == "direction-concordance" and feature_set != "deg":
        return partial(metric, padj=None, top_k=None, rank_by=rank_by)
    if family == "spearman":
        degs_only = feature_set == "deg"
        return partial(metric, degs_only=degs_only, padj=0.05, top_k=top_k if degs_only else None, rank_by=rank_by)
    return partial(metric, padj=0.05, top_k=top_k if feature_set == "deg" else None, rank_by=rank_by)


def _de_space(row: pd.Series) -> SubsetSpace:
    """Return the DE classification universe while preserving the old panel semantics."""
    feature_set = str(row["feature_set"]).lower()
    if feature_set == "deg":
        if str(row["target_operation"]) != "no_target_operation":
            raise ValueError("target operations on DEG-positive sets need an explicit label policy")
        return spaces.full()
    return gene_space(row)


def retrieval_space(row: pd.Series) -> tuple[SubsetSpace, bool]:
    """Resolve one retrieval family's dataset-wide gene axis and per-query target exclusion.

    Retrieval stacks every perturbation into one matrix, so the gene axis must not vary by
    perturbation. Forced target inclusion therefore adds every target gene of the fold
    (``perturbed_genes``), and own-target exclusion is applied per query by the metric.
    """
    family_id = str(row["family_id"])
    if str(row["space"]) != "GEX":
        raise ValueError(f"{family_id}: retrieval is only defined in gene space")
    feature_set = str(row["feature_set"]).lower()
    if feature_set == "all":
        base: SubsetSpace = spaces.full()
    elif feature_set == "hvg":
        base = spaces.hvg(_canonical_k(row) or 2000)
    elif feature_set == "other":
        base = spaces.hvg(RETRIEVAL_HVG_K) | RETRIEVAL_UNION_DEGS
    else:
        raise ValueError(f"{family_id}: unsupported retrieval feature set {row['feature_set']!r}")
    operation = str(row["target_operation"])
    if operation == "no_target_operation":
        return base, False
    if operation == "force_include_target":
        return base | spaces.perturbed_genes(), False
    if operation == "exclude_own_target":
        return base, True
    raise ValueError(f"{family_id}: unsupported target operation {operation!r}")


def _retrieval_protocol(row: pd.Series) -> Protocol:
    spec = decompose(str(row["metric_family"]))
    space, exclude_query_target = retrieval_space(row)
    options: dict[str, object] = {}
    if exclude_query_target and str(row["feature_set"]).lower() != "all":
        # The metric must map each query's target from the full gene axis onto the panel.
        options["gene_space"] = space
    return Protocol(
        str(row["family_id"]),
        partial(
            retrieval_rank,
            distance=spec.distance,
            transpose=spec.transpose,
            exclude_query_target=exclude_query_target,
            **options,
        ),
        representation="centroid",
        scope="dataset",
        space=space,
        centering="control_mean" if str(row["centering"]) == "control-centered" else None,
        better="lower",
        perfect=0.0,
        group="atlas-retrieval",
    )


def _weighted_profile_metric(row: pd.Series):
    """Resolve continuous feature-weighted profile metrics declared in the Atlas."""
    family_id = str(row["family_id"])
    if (
        str(row["population"]) != "PBULK"
        or str(row["metric_family"]) != "squared-error"
        or str(row.get("weight_source", "")) != "DE_statistic"
        or str(row.get("weight_reference", "")) != "pert-rest"
        or str(row.get("weight_transform", "")) != "abs-minmax-square-sum-normalize"
        or str(row["feature_set"]).lower() != "all"
        or str(row["target_operation"]) != "no_target_operation"
    ):
        raise ValueError(f"{family_id}: unsupported continuous weighting specification")
    return partial(metrics.weighted_mse, exp=2.0, reference="all_perturbed")


def build_protocol(row: pd.Series) -> Protocol:
    """Build one fully concrete protocol from its frozen semantic row."""
    family_id = str(row["family_id"])
    weighting = str(row.get("weighting", "uniform") or "uniform")
    if weighting not in {"uniform", "continuous"}:
        raise ValueError(f"{family_id}: unsupported feature weighting {weighting!r}")
    if str(row.get("cross_perturbation_group", "")) == "identity_matching":
        if weighting != "uniform":
            raise ValueError(f"{family_id}: weighted retrieval is not supported")
        if str(row["population"]) != "PBULK":
            raise ValueError(f"{family_id}: retrieval requires pseudobulk profiles")
        return _retrieval_protocol(row)
    subset = gene_space(row)
    population = str(row["population"])
    metric_family = str(row["metric_family"])
    centering = "control_mean" if str(row["centering"]) == "control-centered" else None

    if population == "PBULK":
        if weighting == "continuous":
            metric = _weighted_profile_metric(row)
        else:
            metric = PROFILE_METRICS.get(metric_family)
            if metric is None:
                raise ValueError(f"{family_id}: unsupported profile metric {metric_family!r}")
        lower = metric_family in {"MAE", "squared-error"}
        return Protocol(
            family_id,
            metric,
            representation="centroid",
            space=_space(row, subset),
            centering=centering,
            better="lower" if lower else "higher",
            perfect=0.0 if lower else 1.0,
            group="atlas-profile",
        )
    if weighting != "uniform":
        raise ValueError(f"{family_id}: continuous weighting is only supported on PBULK profiles")
    if population == "SC":
        metric = POPULATION_METRICS.get(metric_family)
        if metric is None:
            raise ValueError(f"{family_id}: unsupported population metric {metric_family!r}")
        return Protocol(
            family_id,
            metric,
            representation="population",
            space=_space(row, subset),
            better="lower",
            perfect=0.0,
            group="atlas-population",
            requires_extra="sinkhorn" if metric_family == "sinkhorn-divergence" else None,
        )
    if population == "DE":
        return Protocol(
            family_id,
            _de_metric(row),
            representation="de",
            space=_de_space(row),
            reference="control",
            neg_reference="control",
            better="higher",
            perfect=1.0,
            group="atlas-de",
        )
    raise ValueError(f"{family_id}: unsupported population representation {population!r}")


def build_protocols(path: Path = DEFAULT_ELIGIBILITY) -> list[Protocol]:
    """Build every concrete protocol of one frozen family table in stable manifest order."""
    return [build_protocol(row) for _, row in load_eligible_families(path).iterrows()]


def target_key_for_task(task: str, obs_columns) -> str | None:
    """Resolve the gene-target column needed by ``spaces.own_target``.

    Essential-screen labels are bare gene symbols and need no separate key.  Genetic-context
    labels are namespaced evaluation IDs, while ``model_perturbation`` retains the bare target.
    Prefer an explicit ``target_gene`` column whenever a prepared view provides one.
    """
    columns = set(obs_columns)
    if "target_gene" in columns:
        return "target_gene"
    if task == "genetic_context_transfer" and "model_perturbation" in columns:
        return "model_perturbation"
    return None
