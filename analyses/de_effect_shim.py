"""Compatibility shim giving pinned ``scperteval@774e600`` true DE effect sizes (``mt - mr``).

In ``scperteval@774e600``, :class:`~scperteval.types.PerturbationDEResult` stores only ``statistic``
(Welch's ``t``-statistic under ``de_method="t-test"``), so ``spaces.top``, ``spaces.degs(...,
rank_by="absolute_effect")``, ``_de_scores(..., rank_by="absolute_effect")``, ``_de_positives(...,
rank_by="absolute_effect")``, ``de_spearman``, and ``de_direction_concordance`` previously ranked
or correlated ``|t|`` / ``t`` instead of biological mean shift ``mean_target - mean_reference``
(log fold-change in ``log1p`` expression space).

When running against an upstream ``scperteval`` revision that natively defines
``PerturbationDEResult.effect_size``, :func:`ensure_de_effect_size_support` is a complete no-op.
"""

from __future__ import annotations

from dataclasses import replace
from functools import wraps
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from scperteval.blocks import de as de_mod
from scperteval.blocks.spaces import catalog as space_catalog
from scperteval.blocks.spaces.registry import SPACES, _bound_select
from scperteval.context import Context
from scperteval.dataset import to_dense
from scperteval.protocols import metrics as metrics_mod
from scperteval.types import MetricOutcome, PerturbationDEResult

_INSTALLED = False


def effect_values(result: Any) -> np.ndarray:
    """Signed per-gene effect size (``mean_target - mean_reference``), falling back to ``statistic``."""
    eff = getattr(result, "effect_size", None)
    return np.asarray(result.statistic if eff is None else eff, dtype=np.float64)


def _with_extra_effect(res: PerturbationDEResult, effect: np.ndarray) -> PerturbationDEResult:
    eff = np.asarray(effect, dtype=np.float64)
    if "effect_size" in PerturbationDEResult.__dataclass_fields__:
        return replace(res, effect_size=eff)
    return PerturbationDEResult(
        statistic=res.statistic,
        pvalue=res.pvalue,
        pvalue_adj=res.pvalue_adj,
        extra={**res.extra, "effect_size": eff},
    )


def _top_rule(ctx, pert, k, *, reference: str = "all_perturbed"):
    """The k strongest ground-truth effect sizes for this perturbation, by absolute value."""
    eff = effect_values(ctx.de(pert, ctx.cfg.truth, reference))
    candidates = np.flatnonzero(np.isfinite(eff))
    if candidates.size == 0 or not np.any(eff[candidates] != 0):
        return np.empty(0, dtype=int)
    return candidates[np.argsort(-np.abs(eff[candidates]), kind="stable")[:k]]


def _degs_rule(
    ctx,
    pert,
    padj,
    *,
    top_k: int | None = None,
    rank_by: str = "significance",
    reference: str = "all_perturbed",
):
    """Ground-truth differentially expressed genes ordered by significance or ``|effect_size|``."""
    if padj is not None and not 0 < padj <= 1:
        raise ValueError("padj must be in (0, 1]")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")
    if rank_by not in space_catalog._DEG_RANKINGS:
        raise ValueError(f"unknown rank_by {rank_by!r}; expected {list(space_catalog._DEG_RANKINGS)}")
    de = ctx.de(pert, ctx.cfg.truth, reference)
    primary = de.statistic if rank_by == "significance" else effect_values(de)
    keep = np.isfinite(primary) & np.isfinite(de.pvalue_adj)
    if padj is not None:
        keep &= de.pvalue_adj < padj
    candidates = np.flatnonzero(keep)
    if top_k is None:
        return candidates
    if rank_by == "significance":
        order = np.lexsort((candidates, -np.abs(de.statistic[candidates]), de.pvalue_adj[candidates]))
    else:
        if padj is None and not np.any(primary[candidates] != 0):
            return np.empty(0, dtype=int)
        order = np.lexsort((candidates, de.pvalue_adj[candidates], -np.abs(primary[candidates])))
    return candidates[order[:top_k]]


def _refresh_registered_subset_instances(space_name: str) -> None:
    """Rebind any already-instantiated ``<space_name>_<value>`` entries in ``SPACES`` to the updated rule."""
    defn = SPACES._catalog[space_name]
    prefix = f"{space_name}_"
    for key in list(SPACES.names()):
        if key != space_name and not key.startswith(prefix):
            continue
        meta = dict(SPACES.meta(key))
        if "select" not in meta:
            continue
        value = meta.get("value")
        select = _bound_select(defn, value, key)
        meta["select"] = select
        if meta.get("empty_subset_policy") == "nan":

            def apply_allowing_empty(X, ctx, pert, *, _select=select):
                return to_dense(X[:, _select(ctx, pert)])

            SPACES._items[key] = (apply_allowing_empty, meta)
        else:
            from scperteval.blocks.spaces.registry import UndefinedSpace

            def apply_checked(X, ctx, pert, *, _key=key, _select=select):
                keep = _select(ctx, pert)
                if isinstance(keep, np.ndarray) and keep.size == 0:
                    raise UndefinedSpace(
                        "empty_gene_space",
                        f"space {_key!r} selected no genes for {pert!r}.",
                    )
                return to_dense(X[:, keep])

            SPACES._items[key] = (apply_checked, meta)


def _de_check_finite(gt, prediction) -> MetricOutcome | None:
    t_stat = np.asarray(gt.statistic, dtype=float)
    t_padj = np.asarray(gt.pvalue_adj, dtype=float)
    t_eff = effect_values(gt)
    if not (np.isfinite(t_stat).all() and np.isfinite(t_padj).all() and np.isfinite(t_eff).all()):
        return MetricOutcome(float("nan"), "non_finite_ground_truth_de_statistic")
    if hasattr(prediction, "statistic"):
        p_stat = np.asarray(prediction.statistic, dtype=float)
        p_padj = np.asarray(prediction.pvalue_adj, dtype=float)
        p_eff = effect_values(prediction)
        if not (np.isfinite(p_stat).all() and np.isfinite(p_padj).all() and np.isfinite(p_eff).all()):
            return MetricOutcome(float("nan"), "non_finite_prediction_de_statistic")
    elif not np.isfinite(np.asarray(prediction, dtype=float)).all():
        return MetricOutcome(float("nan"), "non_finite_prediction_de_statistic")
    return None


def _de_scores(result, rank_by: str = "significance") -> np.ndarray:
    if rank_by not in metrics_mod._DE_RANKINGS:
        raise ValueError(f"unknown rank_by {rank_by!r}; expected {list(metrics_mod._DE_RANKINGS)}")
    if not hasattr(result, "statistic"):
        return np.asarray(result, dtype=float)
    if rank_by == "significance":
        abs_stat = np.abs(np.asarray(result.statistic, dtype=float))
        if abs_stat.size == 0:
            return abs_stat
        padj = np.asarray(result.pvalue_adj, dtype=float)
        order = np.lexsort((-abs_stat, padj))
        padj_s = padj[order]
        abs_s = abs_stat[order]
        changed = np.empty(order.size, dtype=bool)
        changed[0] = False
        changed[1:] = (padj_s[1:] != padj_s[:-1]) | (abs_s[1:] != abs_s[:-1])
        scores = np.empty(order.size, dtype=float)
        scores[order] = -np.cumsum(changed).astype(float)
        return scores
    return np.abs(effect_values(result))


def _de_positives(
    result,
    *,
    padj: float | None = 0.05,
    top_k: int | None = None,
    rank_by: str = "significance",
) -> np.ndarray:
    if padj is not None and not 0 < padj <= 1:
        raise ValueError("padj must be in (0, 1]")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")
    if rank_by not in metrics_mod._DE_RANKINGS:
        raise ValueError(f"unknown rank_by {rank_by!r}; expected {list(metrics_mod._DE_RANKINGS)}")
    stat = np.asarray(result.statistic, dtype=float)
    pvals = np.asarray(result.pvalue_adj, dtype=float)
    mask = np.ones(len(stat), dtype=bool) if padj is None else (pvals < padj)
    if top_k is None:
        return mask
    candidates = np.flatnonzero(mask)
    if candidates.size <= top_k:
        return mask
    if rank_by == "significance":
        order = np.lexsort((candidates, -np.abs(stat[candidates]), pvals[candidates]))
    else:
        eff = effect_values(result)
        order = np.lexsort((candidates, pvals[candidates], -np.abs(eff[candidates])))
    out = np.zeros(len(stat), dtype=bool)
    out[candidates[order[:top_k]]] = True
    return out


def ensure_de_effect_size_support() -> bool:
    """Install ``effect_size = mt - mr`` support on ``scperteval@774e600`` if not natively present."""
    global _INSTALLED
    if _INSTALLED or "effect_size" in PerturbationDEResult.__dataclass_fields__:
        return False

    PerturbationDEResult.effect_size = property(lambda self: self.extra.get("effect_size"))  # type: ignore[attr-defined]

    orig_ttest_from_moments = de_mod.ttest_from_moments
    orig_de_mwu = de_mod.de_mwu

    @wraps(orig_ttest_from_moments)
    def ttest_from_moments_with_effect(mt, vt, nt, mr, vr, nr) -> PerturbationDEResult:
        res = orig_ttest_from_moments(mt, vt, nt, mr, vr, nr)
        return _with_extra_effect(res, np.asarray(mt, dtype=np.float64) - np.asarray(mr, dtype=np.float64))

    @wraps(de_mod.de_ttest)
    def de_ttest_with_effect(target, reference) -> PerturbationDEResult:
        return ttest_from_moments_with_effect(*de_mod._moments(target), *de_mod._moments(reference))

    @wraps(de_mod.de_ttest_overestim)
    def de_ttest_overestim_with_effect(target, reference) -> PerturbationDEResult:
        mt, vt, nt = de_mod._moments(target)
        mr, vr, _nr = de_mod._moments(reference)
        return ttest_from_moments_with_effect(mt, vt, nt, mr, vr, nt)

    @wraps(orig_de_mwu)
    def de_mwu_with_effect(target, reference) -> PerturbationDEResult:
        res = orig_de_mwu(target, reference)
        nt, nr, ng = target.shape[0], reference.shape[0], target.shape[1]
        if nt > 0 and nr > 0:
            mt = np.asarray(target.mean(0)).ravel() if sp.issparse(target) else np.asarray(target).mean(0)
            mr = np.asarray(reference.mean(0)).ravel() if sp.issparse(reference) else np.asarray(reference).mean(0)
            effect = np.asarray(mt, dtype=np.float64) - np.asarray(mr, dtype=np.float64)
        else:
            effect = np.full(ng, np.nan, dtype=np.float64)
        return _with_extra_effect(res, effect)

    de_mod.ttest_from_moments = ttest_from_moments_with_effect
    de_mod.de_ttest = de_ttest_with_effect
    de_mod.de_ttest_overestim = de_ttest_overestim_with_effect
    de_mod.de_mwu = de_mwu_with_effect
    de_mod.effect_values = effect_values  # type: ignore[attr-defined]

    ttest_meta = dict(de_mod.DE_METHODS.meta("t-test"))
    ttest_meta["from_moments"] = ttest_from_moments_with_effect
    de_mod.DE_METHODS._items["t-test"] = (de_ttest_with_effect, ttest_meta)
    de_mod.DE_METHODS._items["t-test_overestim_var"] = (
        de_ttest_overestim_with_effect,
        dict(de_mod.DE_METHODS.meta("t-test_overestim_var")),
    )
    de_mod.DE_METHODS._items["MWU"] = (de_mwu_with_effect, dict(de_mod.DE_METHODS.meta("MWU")))

    orig_ctx_de = Context.de
    orig_ctx_de_view = Context._de_view

    @wraps(orig_ctx_de)
    def ctx_de_with_effect(self: Context, pert, source, reference="all_perturbed"):
        res = orig_ctx_de(self, pert, source, reference)
        if res.effect_size is not None:
            return res
        mt, _, _ = self._moments(source, pert)
        mr, _, _ = self._moments(reference, pert)
        return _with_extra_effect(res, np.asarray(mt, dtype=np.float64) - np.asarray(mr, dtype=np.float64))

    @wraps(orig_ctx_de_view)
    def ctx_de_view_with_effect(self: Context, pert, source, p):
        from scperteval.blocks.spaces import SubsetSpace, resolve_space

        space = resolve_space(p.space)
        if not isinstance(space, SubsetSpace):
            raise TypeError(f"DE protocol {p.name!r} requires a gene-subset space, got {p.space!r}")
        is_negative = source == self.candidates.get("negative")
        reference = p.effective_neg_reference(source) if is_negative else (p.reference or "all_perturbed")
        res = self.de(pert, source, reference)
        keep = space.select(self, pert)
        if isinstance(keep, slice) and keep == slice(None):
            return res
        extra = dict(res.extra)
        if "effect_size" in extra and extra["effect_size"] is not None:
            extra["effect_size"] = extra["effect_size"][keep]
        return PerturbationDEResult(
            statistic=res.statistic[keep],
            pvalue=res.pvalue[keep],
            pvalue_adj=res.pvalue_adj[keep],
            extra=extra,
        )

    Context.de = ctx_de_with_effect  # type: ignore[method-assign]
    Context._de_view = ctx_de_view_with_effect  # type: ignore[method-assign]

    space_catalog.top = _top_rule
    space_catalog.degs = _degs_rule
    SPACES._catalog["top"] = replace(SPACES._catalog["top"], rule=_top_rule)
    SPACES._catalog["degs"] = replace(SPACES._catalog["degs"], rule=_degs_rule)
    _refresh_registered_subset_instances("top")
    _refresh_registered_subset_instances("degs")

    orig_direction = metrics_mod.de_direction_concordance
    orig_spearman = metrics_mod.de_spearman

    @wraps(orig_direction)
    def de_direction_concordance_with_effect(
        gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
    ):
        invalid = _de_check_finite(gt, prediction)
        if invalid is not None:
            return invalid
        truth_pos = _de_positives(gt, padj=padj, top_k=top_k, rank_by=rank_by)
        if not truth_pos.any():
            return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
        t_eff = effect_values(gt)
        p_eff = effect_values(prediction)
        return float(np.mean(np.sign(t_eff[truth_pos]) == np.sign(p_eff[truth_pos])))

    @wraps(orig_spearman)
    def de_spearman_with_effect(
        gt,
        prediction,
        ctx,
        *,
        degs_only: bool = False,
        padj: float | None = 0.05,
        top_k: int | None = None,
        rank_by: str = "significance",
    ):
        invalid = _de_check_finite(gt, prediction)
        if invalid is not None:
            return invalid
        t_eff = effect_values(gt)
        p_eff = effect_values(prediction)
        if degs_only:
            use = _de_positives(gt, padj=padj, top_k=top_k, rank_by=rank_by)
            if not use.any():
                return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
            t_eff = t_eff[use]
            p_eff = p_eff[use]
        if np.ptp(t_eff) == 0:
            return MetricOutcome(float("nan"), "constant_ground_truth_de_statistic")
        if np.ptp(p_eff) == 0:
            return 0.0
        result: Any = spearmanr(t_eff, p_eff)
        return float(result.statistic)

    metrics_mod._de_check_finite = _de_check_finite
    metrics_mod._de_scores = _de_scores
    metrics_mod._de_positives = _de_positives
    metrics_mod.de_direction_concordance = de_direction_concordance_with_effect
    metrics_mod.de_spearman = de_spearman_with_effect

    _INSTALLED = True
    return True
