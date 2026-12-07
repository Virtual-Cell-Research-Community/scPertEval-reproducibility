"""Resolve the frozen Atlas semantic families to concrete scPertEval protocols."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scperteval.blocks import spaces
from scperteval.blocks.de import effect_values, mejia_weights
from scperteval.blocks.spaces import FeatureSpace, SubsetSpace, resolve_space
from scperteval.protocols import metrics
from scperteval.types import MetricOutcome, PerturbationDEResult, Protocol

from .atlas_protocol_audit import RETRIEVAL_GROUPS
from .cross_perturbation import decompose
from .retrieval import PerUnitDEGUnion, retrieval_rank

DEFAULT_ELIGIBILITY = Path("configs/evaluation/atlas-protocol-eligibility.csv")
N_ELIGIBLE_FAMILIES = 124
"""Expected size of the frozen executable family table."""
RETRIEVAL_HVG_K = 4000
RETRIEVAL_UNION_DEGS = PerUnitDEGUnion(padj=0.05, top_k=25, rank_by="absolute_effect", reference="control")
"""PerturBench-style union panel (``feature_set == "Other"``); mirrors the eligibility config."""


def _scale(better: str, perfect: float):
    """Attach scPertEval ``(representation, scope, better, perfect)`` metadata to a runtime wrapper."""

    def decorate(fn):
        fn._scperteval_metric = ("centroid", "perturbation", better, perfect)
        return fn

    return decorate


def _has_ground_truth_variance(values) -> bool:
    """Return whether a 1-D ground-truth profile has at least 2 elements and positive variance.

    ``scikit-learn``'s ``r2_score`` and ``explained_variance_score`` default to ``force_finite=True``,
    returning ``1.0`` when ``gt == prediction`` (masking constant panels in ``truth_availability``)
    and ``0.0`` (or ``1.0`` on singleton panels for explained variance) when evaluating predictions.
    Guarding here ensures variance-normalized profile metrics return ``NaN`` on constant/singleton
    ground truth, matching ``pearson``/``spearman`` and the ``never_silently_replace_na_with_zero``
    policy.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return False
    if not np.isfinite(arr).all():
        return True
    return bool(np.ptp(arr) > 0 and np.var(arr) > 0)


def _guarded_r2(gt, prediction, ctx) -> float:
    if not _has_ground_truth_variance(gt):
        return float("nan")
    return float(metrics.r2(gt, prediction, ctx))


def _guarded_clipped_r2(gt, prediction, ctx) -> float:
    if not _has_ground_truth_variance(gt):
        return float("nan")
    return float(metrics.clipped_r2(gt, prediction, ctx))


def _guarded_explained_variance(gt, prediction, ctx) -> float:
    if not _has_ground_truth_variance(gt):
        return float("nan")
    return float(metrics.explained_variance(gt, prediction, ctx))


@_scale("higher", 1.0)
def _guarded_weighted_r2(gt, prediction, ctx, exp: float = 2.0, *, reference: str = "all_perturbed") -> float:
    if not _has_ground_truth_variance(gt):
        return float("nan")
    return float(metrics.weighted_r2(gt, prediction, ctx, exp=exp, reference=reference))


_guarded_r2._scperteval_metric = metrics.r2._scperteval_metric  # type: ignore[attr-defined]
_guarded_clipped_r2._scperteval_metric = metrics.clipped_r2._scperteval_metric  # type: ignore[attr-defined]
_guarded_explained_variance._scperteval_metric = metrics.explained_variance._scperteval_metric  # type: ignore[attr-defined]

_FLOAT32_PBULK_NOISE_ATOL = 1e-5


def _canonicalize_null_pbulk(pred_arr: np.ndarray, *, gt_arr: np.ndarray) -> np.ndarray:
    """Collapse sub-float32-quantization centered PBULK residue (``|pred_f32 - control_f64| <= 1e-5``) to zero."""
    if (
        not np.array_equal(pred_arr, gt_arr)
        and pred_arr.size > 0
        and np.all(np.isfinite(pred_arr))
        and float(np.max(np.abs(pred_arr))) <= _FLOAT32_PBULK_NOISE_ATOL
    ):
        return np.zeros_like(pred_arr)
    return pred_arr


@_scale("higher", 1.0)
def pearson(gt, prediction, ctx) -> float:
    """Pearson correlation returning ``nan`` on constant truth and ``0.0`` on constant prediction."""
    gt_arr = np.asarray(gt, dtype=np.float64)
    pred_arr = _canonicalize_null_pbulk(np.asarray(prediction, dtype=np.float64), gt_arr=gt_arr)
    if gt_arr.size < 2 or pred_arr.shape != gt_arr.shape:
        return float("nan")
    if not (np.isfinite(gt_arr).all() and np.isfinite(pred_arr).all()):
        return float("nan")
    if np.ptp(gt_arr) == 0 or np.var(gt_arr) <= 0:
        return float("nan")
    if np.ptp(pred_arr) == 0 or np.var(pred_arr) <= 0:
        return 0.0
    return float(np.corrcoef(gt_arr, pred_arr)[0, 1])


@_scale("higher", 1.0)
def spearman(gt, prediction, ctx) -> float:
    """Spearman rank correlation returning ``nan`` on constant truth and ``0.0`` on constant prediction."""
    gt_arr = np.asarray(gt, dtype=np.float64)
    pred_arr = _canonicalize_null_pbulk(np.asarray(prediction, dtype=np.float64), gt_arr=gt_arr)
    if gt_arr.size < 2 or pred_arr.shape != gt_arr.shape:
        return float("nan")
    if not (np.isfinite(gt_arr).all() and np.isfinite(pred_arr).all()):
        return float("nan")
    if np.ptp(gt_arr) == 0 or np.var(gt_arr) <= 0:
        return float("nan")
    if np.ptp(pred_arr) == 0 or np.var(pred_arr) <= 0:
        return 0.0
    result: Any = spearmanr(gt_arr, pred_arr)
    return float(result.statistic)


@_scale("higher", 1.0)
def cosine(gt, prediction, ctx) -> float:
    """Cosine similarity returning ``nan`` on zero truth and ``0.0`` on zero prediction."""
    gt_arr = np.asarray(gt, dtype=np.float64)
    pred_arr = _canonicalize_null_pbulk(np.asarray(prediction, dtype=np.float64), gt_arr=gt_arr)
    if gt_arr.size == 0 or pred_arr.shape != gt_arr.shape:
        return float("nan")
    if not (np.isfinite(gt_arr).all() and np.isfinite(pred_arr).all()):
        return float("nan")
    gt_norm = float(np.linalg.norm(gt_arr))
    if gt_norm <= 0.0:
        return float("nan")
    pred_norm = float(np.linalg.norm(pred_arr))
    if pred_norm <= 0.0:
        return 0.0
    return float(np.dot(gt_arr, pred_arr) / (gt_norm * pred_norm))


@_scale("higher", 1.0)
def squared_pearson(gt, prediction, ctx) -> float:
    """Squared Pearson correlation returning ``nan`` on constant truth and ``0.0`` on constant prediction."""
    value = pearson(gt, prediction, ctx)
    return value * value


@_scale("higher", 1.0)
def weighted_pearson(gt, prediction, ctx, exp: float = 2.0) -> float:
    """Effect-size-weighted Pearson correlation returning ``0.0`` on constant prediction against varying truth."""
    gt_arr = np.asarray(gt, dtype=np.float64)
    pred_arr = _canonicalize_null_pbulk(np.asarray(prediction, dtype=np.float64), gt_arr=gt_arr)
    if gt_arr.size < 2 or pred_arr.shape != gt_arr.shape:
        return float("nan")
    if not (np.isfinite(gt_arr).all() and np.isfinite(pred_arr).all()):
        return float("nan")
    s = ctx.de(ctx.current_pert, ctx.cfg.truth, "all_perturbed").statistic
    space = getattr(ctx, "current_space", None)
    if space is not None:
        resolved = resolve_space(space)
        if not isinstance(resolved, SubsetSpace):
            raise TypeError(f"weighted_pearson requires a gene-subset space, got {space!r}")
        keep = resolved.select(ctx, ctx.current_pert)
        if not (isinstance(keep, slice) and keep == slice(None)):
            s = s[keep]
    w = mejia_weights(s, exp=exp)
    if w.sum() <= 0 or not np.isfinite(w).all():
        return float("nan")
    d_gt, d_pred = gt_arr - np.sum(w * gt_arr), pred_arr - np.sum(w * pred_arr)
    var_gt, var_pred = float(np.sum(w * d_gt**2)), float(np.sum(w * d_pred**2))
    if np.ptp(gt_arr) == 0 or var_gt <= 0:
        return float("nan")
    if np.ptp(pred_arr) == 0 or var_pred <= 0:
        return 0.0
    return float(np.sum(w * d_gt * d_pred) / np.sqrt(var_gt * var_pred))


@_scale("higher", 1.0)
def direction_concordance(gt, prediction, ctx) -> float:
    """Fraction of genes with nonzero ground-truth shift whose predicted sign matches."""
    gt_arr = np.asarray(gt, dtype=np.float64)
    pred_arr = _canonicalize_null_pbulk(np.asarray(prediction, dtype=np.float64), gt_arr=gt_arr)
    if gt_arr.size == 0 or pred_arr.shape != gt_arr.shape:
        return float("nan")
    if not (np.isfinite(gt_arr).all() and np.isfinite(pred_arr).all()):
        return float("nan")
    nonzero = gt_arr != 0.0
    if not np.any(nonzero):
        return float("nan")
    return float(np.mean(np.sign(gt_arr[nonzero]) == np.sign(pred_arr[nonzero])))


def _population_scale(fn):
    """Attach scPertEval ``('population', 'perturbation', 'lower', 0.0)`` metadata to a wrapper."""
    fn._scperteval_metric = ("population", "perturbation", "lower", 0.0)
    return fn


@_population_scale
def _guarded_sinkhorn_w2(gt, prediction, ctx) -> float:
    """Guard ``geomloss``'s ``log(diameter)`` crash when both populations collapse to one point."""
    gt_arr = np.asarray(gt, dtype=np.float32)
    pred_arr = np.asarray(prediction, dtype=np.float32)
    if gt_arr.ndim != 2 or pred_arr.ndim != 2:
        return float("nan")
    if gt_arr.shape[0] == 0 or pred_arr.shape[0] == 0 or gt_arr.shape[1] == 0 or pred_arr.shape[1] != gt_arr.shape[1]:
        return float("nan")
    mins = np.minimum(gt_arr.min(axis=0), pred_arr.min(axis=0))
    maxs = np.maximum(gt_arr.max(axis=0), pred_arr.max(axis=0))
    if not (np.isfinite(mins).all() and np.isfinite(maxs).all()):
        return float("nan")
    if float(np.linalg.norm(maxs - mins)) == 0.0:
        return 0.0
    return float(metrics.sinkhorn_w2(gt, prediction, ctx))


PROFILE_METRICS = {
    "mae": metrics.mae,
    "MAE": metrics.mae,
    "clipped-r2": _guarded_clipped_r2,
    "cosine": cosine,
    "direction-concordance": direction_concordance,
    "explained-variance": _guarded_explained_variance,
    "pearson": pearson,
    "r2": _guarded_r2,
    "spearman": spearman,
    "mse": metrics.mse,
    "squared-error": metrics.mse,
    "squared-pearson": squared_pearson,
}
POPULATION_METRICS = {
    "energy-distance": metrics.energy_distance,
    "mmd-rbf": metrics.unbiased_mmd_median,
    "sinkhorn-divergence": _guarded_sinkhorn_w2,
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

_DE_RANKINGS = ("absolute_effect", "significance")
_FLOAT32_DE_NOISE_ATOL = 1e-5
_NULL_DE_MIN_PADJ = 0.99


def _de_scale(fn):
    """Attach scPertEval ``('de', 'perturbation', 'higher', 1.0)`` metadata to a DE wrapper."""
    fn._scperteval_metric = ("de", "perturbation", "higher", 1.0)
    return fn


def _canonicalize_null_de(result, *, gt=None):
    """Collapse sub-float32-quantization DE residue to exact zero when no DE evidence exists.

    Serializing lifted zero-shift populations (such as ``no-change``) in IEEE-754 ``float32``
    leaves rounding residue ``|mt - mr| ~ 1e-7 * mr`` proportional to basal expression with
    ``pvalue_adj >= 0.99999`` across all genes. Canonicalizing such evidence-free results to exact
    zero prevents ``float32`` ULP scaling from ranking genes by basal expression while leaving
    self-evaluation (``result is gt``) and every substantive model shift untouched.
    """
    if result is gt or not hasattr(result, "statistic") or not hasattr(result, "pvalue_adj"):
        return result
    padj = np.asarray(result.pvalue_adj, dtype=np.float64)
    if padj.size == 0 or not np.all(padj >= _NULL_DE_MIN_PADJ):
        return result
    eff = effect_values(result)
    if not np.all(np.isfinite(eff)) or float(np.max(np.abs(eff))) > _FLOAT32_DE_NOISE_ATOL:
        return result
    zeros = np.zeros_like(eff, dtype=np.float64)
    ones = np.ones_like(padj, dtype=np.float64)
    return PerturbationDEResult(
        statistic=zeros,
        pvalue=ones,
        pvalue_adj=ones,
        effect_size=zeros,
        extra=getattr(result, "extra", {}),
    )


@_de_scale
def de_overlap(gt, prediction, ctx, k: int = 50, *, rank_by: str = "significance"):
    """Order- and float32-noise-guarded top-``k`` DE overlap delegating to ``scperteval``."""
    return metrics.de_overlap(gt, _canonicalize_null_de(prediction, gt=gt), ctx, k=k, rank_by=rank_by)


@_de_scale
def de_overlap_at_truth_size(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Order- and float32-noise-guarded overlap at truth DEG set size delegating to ``scperteval``."""
    return metrics.de_overlap_at_truth_size(
        gt, _canonicalize_null_de(prediction, gt=gt), ctx, padj=padj, top_k=top_k, rank_by=rank_by
    )


@_de_scale
def de_recall(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Order- and float32-noise-guarded DE recall delegating to ``scperteval``."""
    return metrics.de_recall(gt, _canonicalize_null_de(prediction, gt=gt), ctx, padj=padj, top_k=top_k, rank_by=rank_by)


@_de_scale
def de_precision(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Order- and float32-noise-guarded DE precision delegating to ``scperteval``."""
    return metrics.de_precision(
        gt, _canonicalize_null_de(prediction, gt=gt), ctx, padj=padj, top_k=top_k, rank_by=rank_by
    )


@_de_scale
def de_f1(gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"):
    """Order- and float32-noise-guarded binary DE F1 delegating to ``scperteval``."""
    return metrics.de_f1(gt, _canonicalize_null_de(prediction, gt=gt), ctx, padj=padj, top_k=top_k, rank_by=rank_by)


@_de_scale
def de_jaccard(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Order- and float32-noise-guarded DE Jaccard similarity delegating to ``scperteval``."""
    return metrics.de_jaccard(
        gt, _canonicalize_null_de(prediction, gt=gt), ctx, padj=padj, top_k=top_k, rank_by=rank_by
    )


@_de_scale
def _de_signed_macro_f1(
    gt,
    prediction,
    ctx,
    *,
    padj: float | None = 0.05,
    top_k: int | None = None,
    rank_by: str = "significance",
):
    """Three-class signed DEG Macro-F1 across {-1 (down), 0 (non-DEG), +1 (up)}."""
    prediction = _canonicalize_null_de(prediction, gt=gt)
    invalid = metrics._de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = metrics._de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    if round(float(w_t.sum())) == 0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    t_sign = np.sign(effect_values(gt))
    p_sign = np.sign(effect_values(prediction))
    t_up = np.where(t_sign > 0, w_t, 0.0)
    t_down = np.where(t_sign < 0, w_t, 0.0)
    t_zero = 1.0 - t_up - t_down
    present = [(t_c, cls) for cls, t_c in ((-1, t_down), (0, t_zero), (1, t_up)) if t_c.sum() > 0]
    if len(present) < 2:
        return MetricOutcome(float("nan"), "single_ground_truth_class")
    w_pos = metrics._de_pred_weights(prediction, padj=padj, top_k=top_k, rank_by=rank_by)
    p_up = np.where(p_sign > 0, w_pos, 0.0)
    p_down = np.where(p_sign < 0, w_pos, 0.0)
    p_zero = 1.0 - p_up - p_down
    p_by_cls = {-1: p_down, 0: p_zero, 1: p_up}
    f1_values: list[float] = []
    for t_c, cls in present:
        p_c = p_by_cls[cls]
        tp = float(np.dot(t_c, p_c))
        denom = float(t_c.sum() + p_c.sum())
        f1_values.append(0.0 if denom == 0.0 else (2.0 * tp) / denom)
    return float(np.mean(f1_values))


@_de_scale
def de_auprc(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Order- and float32-noise-guarded DE AUPRC."""
    return metrics.de_auprc(gt, _canonicalize_null_de(prediction, gt=gt), ctx, padj=padj, top_k=top_k, rank_by=rank_by)


@_de_scale
def de_auroc(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Order- and float32-noise-guarded DE AUROC."""
    return metrics.de_auroc(gt, _canonicalize_null_de(prediction, gt=gt), ctx, padj=padj, top_k=top_k, rank_by=rank_by)


@_de_scale
def de_direction_concordance(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Float32-noise-guarded DE direction concordance delegating to ``scperteval``."""
    return metrics.de_direction_concordance(
        gt, _canonicalize_null_de(prediction, gt=gt), ctx, padj=padj, top_k=top_k, rank_by=rank_by
    )


@_de_scale
def de_spearman(
    gt,
    prediction,
    ctx,
    *,
    degs_only: bool = False,
    padj: float | None = 0.05,
    top_k: int | None = None,
    rank_by: str = "significance",
):
    """Float32-noise-guarded DE Spearman correlation."""
    return metrics.de_spearman(
        gt,
        _canonicalize_null_de(prediction, gt=gt),
        ctx,
        degs_only=degs_only,
        padj=padj,
        top_k=top_k,
        rank_by=rank_by,
    )


DE_METRICS = {
    "auprc": de_auprc,
    "auroc": de_auroc,
    "precision": de_precision,
    "recall": de_recall,
    "direction-concordance": de_direction_concordance,
    "f1": de_f1,
    "jaccard": de_jaccard,
    "macro-f1": _de_signed_macro_f1,
    "set-overlap-at-truth-size": de_overlap_at_truth_size,
    "spearman": de_spearman,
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
    if str(row["space"]) in {"gene_expression", "GEX"}:
        return subset
    if str(row["space"]) not in {"pca", "PCA"}:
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
    de_polarity = str(row.get("de_polarity", "") or "")
    if de_polarity.startswith("signed_classes:"):
        raise ValueError(f"{family_id}: signed per-class DE polarity {de_polarity!r} is not supported")
    if family == "macro-f1" and de_polarity not in {"", "signed_classes"}:
        raise ValueError(f"{family_id}: macro-f1 requires signed_classes DE polarity, got {de_polarity!r}")
    if family not in {"macro-f1", "direction-concordance"} and de_polarity not in {"", "unsigned"}:
        raise ValueError(f"{family_id}: {family} requires unsigned DE polarity, got {de_polarity!r}")
    feature_set = str(row["feature_set"]).lower()
    top_k = _canonical_k(row)
    rank = str(row["feature_ranking_basis"])
    if family in {"set-overlap-at-n", "topk-overlap"}:
        if top_k is None:
            raise ValueError(f"{family_id}: {family} requires a finite integer canonical_feature_k")
        rank_by = _deg_rank_by(family_id, rank)
        return partial(de_overlap, k=top_k, rank_by=rank_by)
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
    if str(row["space"]) not in {"gene_expression", "GEX"}:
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
    """Resolve feature-weighted profile metrics declared in the Atlas."""
    family_id = str(row["family_id"])
    metric_family = str(row["metric_family"])
    if (
        str(row["population"]) not in {"pseudobulk", "PBULK"}
        or metric_family not in {"mse", "squared-error", "r2"}
        or str(row.get("weight_source", "")) not in {"de_statistic", "DE_statistic"}
        or str(row.get("weight_reference", "")) not in {"pert-rest", "perturbation-versus-rest"}
        or str(row.get("weight_transform", ""))
        not in {
            "abs-minmax-square-sum-normalize",
            "abs-minmax-square",
            "absolute t-score; min-max normalize; square; sum-normalize",
        }
        or str(row["feature_set"]).lower() != "all"
        or str(row["target_operation"]) != "no_target_operation"
    ):
        raise ValueError(f"{family_id}: unsupported feature weighting specification")
    if metric_family in {"mse", "squared-error"}:
        return partial(metrics.weighted_mse, exp=2.0, reference="all_perturbed")
    return partial(_guarded_weighted_r2, exp=2.0, reference="all_perturbed")


def build_protocol(row: pd.Series) -> Protocol:
    """Build one fully concrete protocol from its frozen semantic row."""
    family_id = str(row["family_id"])
    weighting = str(row.get("weighting", "unweighted") or "unweighted")
    if weighting not in {"unweighted", "weighted", "uniform", "continuous"}:
        raise ValueError(f"{family_id}: unsupported feature weighting {weighting!r}")
    is_weighted = weighting in {"weighted", "continuous"}
    if str(row.get("cross_perturbation_group", "")) in RETRIEVAL_GROUPS:
        if is_weighted:
            raise ValueError(f"{family_id}: weighted retrieval is not supported")
        if str(row["population"]) not in {"pseudobulk", "PBULK"}:
            raise ValueError(f"{family_id}: retrieval requires pseudobulk profiles")
        return _retrieval_protocol(row)
    subset = gene_space(row)
    population = str(row["population"])
    metric_family = str(row["metric_family"])
    centering = "control_mean" if str(row["centering"]) == "control-centered" else None

    if population in {"pseudobulk", "PBULK"}:
        if is_weighted:
            metric = _weighted_profile_metric(row)
        else:
            metric = PROFILE_METRICS.get(metric_family)
            if metric is None:
                raise ValueError(f"{family_id}: unsupported profile metric {metric_family!r}")
        lower = metric_family in {"mae", "mse", "MAE", "squared-error"}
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
    if is_weighted:
        raise ValueError(f"{family_id}: feature weighting is only supported on pseudobulk profiles")
    if population in {"single_cell", "SC"}:
        sc_comp = str(row.get("single_cell_comparison", "") or "")
        if sc_comp not in {"", "joint_distribution"}:
            raise ValueError(f"{family_id}: unsupported single-cell comparison {sc_comp!r}")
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
    if population in {"differential_expression", "DE"}:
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
