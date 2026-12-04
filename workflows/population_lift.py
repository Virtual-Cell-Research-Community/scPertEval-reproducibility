"""Lift centroid predictions into matched cell populations using control residuals."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from workflows.predictions import expected_test_conditions
from workflows.preparation_utils import file_checksum

CONSTRUCTION = "waterfilling-nonnegative-control-residual-lift"
ZERO_SHIFT_ALIGNMENT = "scperteval-float64-control-moments"
_SCPERTEVAL_SUBSAMPLE = 8192
_SCPERTEVAL_SEED = 42


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def _mean_f64(matrix) -> np.ndarray:
    if sp.issparse(matrix):
        return np.asarray(matrix.astype(np.float64).mean(axis=0)).ravel()
    return np.asarray(matrix, dtype=np.float64).mean(axis=0).ravel()


def _scperteval_de_control_indices(
    control_indices: np.ndarray,
    *,
    cap: int = _SCPERTEVAL_SUBSAMPLE,
    seed: int = _SCPERTEVAL_SEED,
) -> np.ndarray:
    """Match ``scperteval.dataset.Dataset.control_cells`` capped control subset."""
    if len(control_indices) <= cap:
        return np.sort(control_indices)
    return np.sort(_rng(seed, "control").choice(control_indices, size=cap, replace=False))


def _memory_copy(data: ad.AnnData) -> ad.AnnData:
    return data.to_memory() if data.isbacked else data.copy()


def _rng(seed: int, *labels: str) -> np.random.Generator:
    entropy = [seed, *(zlib.crc32(label.encode()) for label in labels)]
    return np.random.default_rng(np.asarray(entropy, dtype=np.uint32))


def _sample_indices(
    control_indices: np.ndarray,
    treated_indices: np.ndarray,
    *,
    condition: str,
    seed: int,
    model_id: str | None = None,
) -> np.ndarray:
    """Sample controls from the marginal control pool without leaking held-out batch counts."""
    labels = (model_id, condition) if model_id is not None else (condition,)
    return (
        _rng(seed, *labels)
        .choice(
            control_indices,
            size=len(treated_indices),
            replace=len(control_indices) < len(treated_indices),
        )
        .astype(np.int64)
    )


def _nonnegative_with_target_mean(values: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Project columns in L2 onto ``{y >= 0 : mean(y) = target}`` via exact water-filling.

    Unlike multiplicative rescaling ``clip(v, 0) * (target / mean(clip(v, 0)))``, which
    collapses sample variance as ``O(target^2)`` on strongly downregulated genes and inflates
    two-sample Welch ``|t|`` statistics, Euclidean projection finds the unique per-gene shift
    ``tau_g`` satisfying ``mean(max(v[:, g] - tau_g, 0)) == target[g]``. Unclipped genes retain
    their exact control residual variance (``tau_g == 0`` when ``mean(v[:, g]) == target[g]``),
    while downregulated genes transition smoothly to sparse count-like tails without rescaling.
    """
    v = np.asarray(values, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    n = v.shape[0]
    if n == 0:
        return np.zeros_like(v, dtype=np.float32)
    result = np.zeros_like(v, dtype=np.float64)
    positive = t > 0
    if np.any(positive):
        vp = v[:, positive]
        tp = t[positive]
        sorted_v = np.sort(vp, axis=0)[::-1]
        csum = np.cumsum(sorted_v, axis=0)
        k = np.arange(1, n + 1, dtype=np.float64)[:, None]
        active = (k * sorted_v) > (csum - n * tp[None, :])
        k_star = np.maximum(active.sum(axis=0), 1)
        col_idx = np.arange(vp.shape[1])
        tau = (csum[k_star - 1, col_idx] - n * tp) / k_star
        result[:, positive] = np.maximum(vp - tau[None, :], 0.0)
    return result.astype(np.float32)


def lift_prediction_population(
    truth: ad.AnnData,
    prediction: ad.AnnData,
    split: dict,
    fold: int,
    *,
    seed: int = 42,
    batch_key: str = "batch",
    model_id: str | None = None,
) -> ad.AnnData:
    """Broadcast each predicted mean effect over deterministically sampled controls.

    The sampled control residuals are centered before adding the model prediction, and each
    gene column is projected in L2 onto nonnegative expression with exact centroid equal to
    the nonnegative point prediction. Passing ``model_id`` scopes control-cell sampling per
    model so competing lifted models do not share identical Monte Carlo control draws.
    """
    if "perturbation" not in prediction.obs:
        raise ValueError("prediction is missing obs['perturbation']")
    if not prediction.var_names.is_unique or not truth.var_names.is_unique:
        raise ValueError("truth and prediction require unique gene identifiers")
    pred_genes = list(map(str, prediction.var_names))
    truth_genes = list(map(str, truth.var_names))
    if set(pred_genes) != set(truth_genes):
        raise ValueError("truth and prediction do not contain the same gene set")
    if pred_genes != truth_genes:
        prediction = prediction[:, truth_genes].copy()

    fold_spec = split["folds"][fold]
    if "test_context" in fold_spec:
        required = {"context", "evaluation_condition"}
        missing = sorted(required - set(truth.obs.columns))
        if missing:
            raise ValueError(f"context-transfer truth is missing obs fields: {', '.join(missing)}")
        context_mask = truth.obs["context"].astype(str) == str(fold_spec["test_context"])
        local = _memory_copy(truth[context_mask.to_numpy(), truth_genes])
        labels = local.obs["evaluation_condition"].astype(str).to_numpy()
    else:
        if "perturbation" not in truth.obs:
            raise ValueError("perturbation-generalization truth is missing obs['perturbation']")
    conditions = expected_test_conditions(split, fold, "population")
    if "test_context" not in fold_spec:
        eligible = truth.obs["perturbation"].astype(str).isin(["control", *conditions])
        local = _memory_copy(truth[eligible.to_numpy(), truth_genes])
        labels = local.obs["perturbation"].astype(str).to_numpy()

    control_indices = np.flatnonzero(labels == "control")
    if not len(control_indices):
        raise ValueError("truth contains no eligible control cells")
    raw_control_mean = np.maximum(np.asarray(local.X[control_indices].mean(axis=0)).ravel().astype(np.float64), 0.0)
    de_control_indices = _scperteval_de_control_indices(control_indices)
    ref_control_mean = np.maximum(_mean_f64(local.X[de_control_indices]), 0.0)
    prediction_labels = prediction.obs["perturbation"].astype(str).to_numpy()

    matrices: list[np.ndarray] = []
    observations: list[pd.DataFrame] = []
    for condition in conditions:
        treated_indices = np.flatnonzero(labels == condition)
        if not len(treated_indices):
            raise ValueError(f"truth contains no treated cells for {condition!r}")
        point_indices = np.flatnonzero(prediction_labels == condition)
        if not len(point_indices):
            raise ValueError(f"prediction contains no rows for {condition!r}")

        point = _dense(prediction.X[point_indices]).mean(axis=0, dtype=np.float64)
        if not np.isfinite(point).all():
            raise ValueError(f"prediction centroid for {condition!r} contains non-finite expression")
        point = np.maximum(point, 0)
        if np.allclose(point, raw_control_mean, rtol=1e-4, atol=5e-5):
            point = ref_control_mean
        selected = _sample_indices(
            control_indices,
            treated_indices,
            condition=condition,
            seed=seed,
            model_id=model_id,
        )
        controls = _dense(local.X[selected]).astype(np.float64, copy=False)
        residuals = controls - controls.mean(axis=0, dtype=np.float64)
        lifted = _nonnegative_with_target_mean(point + residuals, point)
        matrices.append(lifted)

        obs = pd.DataFrame(
            {
                "perturbation": condition,
                "source_control": local.obs_names[selected].astype(str),
            },
            index=[f"{condition}-lifted-{index}" for index in range(len(selected))],
        )
        if batch_key in local.obs:
            obs[batch_key] = local.obs.iloc[selected][batch_key].astype(str).to_numpy()
        observations.append(obs)

    return ad.AnnData(
        X=np.concatenate(matrices).astype(np.float32, copy=False),
        obs=pd.concat(observations),
        var=pd.DataFrame(index=prediction.var_names.copy()),
    )


def lifted_manifest(
    *,
    output_path: Path,
    source_prediction_path: Path,
    truth_path: Path,
    split_manifest_path: Path,
    model_id: str,
    fold: int,
    seed: int,
    source_prediction_sha256: str | None = None,
    truth_identity: str | None = None,
    split_manifest_sha256: str | None = None,
    model_scoped_sampling: bool = True,
) -> dict:
    """Build the small provenance manifest consumed by the evaluation driver."""
    output = ad.read_h5ad(output_path, backed="r")
    try:
        n_obs, n_vars = output.shape
    finally:
        output.file.close()
    return {
        "schema_version": 1,
        "capability": "population",
        "model": {"id": model_id},
        "split": {
            "fold": fold,
            "manifest_sha256": split_manifest_sha256 or file_checksum(split_manifest_path),
        },
        "expression": {
            "space": "log1p_expression",
            "evaluation_space": "log1p_expression",
            "evaluation_transform": "identity",
        },
        "population": {
            "construction": CONSTRUCTION,
            "zero_shift_reference_alignment": ZERO_SHIFT_ALIGNMENT,
            "control_sampling_seed": seed,
            "batch_matched_when_available": False,
            "model_scoped_control_sampling": model_scoped_sampling,
            "negative_centroid_values": "clip-to-zero-before-lift",
        },
        "source": {
            "prediction_sha256": source_prediction_sha256 or file_checksum(source_prediction_path),
            "truth_identity": truth_identity or f"sha256:{file_checksum(truth_path)}",
        },
        "artifact": {
            "path": output_path.name,
            "format": "h5ad",
            "sha256": file_checksum(output_path),
            "n_obs": n_obs,
            "n_vars": n_vars,
            "perturbation_key": "perturbation",
        },
    }


def manifest_is_current(
    manifest_path: Path,
    *,
    source_prediction_sha256: str,
    truth_identity: str,
    split_manifest_sha256: str,
    model_id: str | None = None,
) -> bool:
    """Return whether a completed lift still matches all source artifacts and construction."""
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
        output_path = manifest_path.parent / manifest["artifact"]["path"]
        population = manifest["population"]
        return (
            output_path.is_file()
            and population.get("construction") == CONSTRUCTION
            and population.get("zero_shift_reference_alignment") == ZERO_SHIFT_ALIGNMENT
            and population.get("batch_matched_when_available") is False
            and (
                model_id is None
                or (manifest["model"]["id"] == model_id and population.get("model_scoped_control_sampling") is True)
            )
            and manifest["source"]["prediction_sha256"] == source_prediction_sha256
            and manifest["source"]["truth_identity"] == truth_identity
            and manifest["split"]["manifest_sha256"] == split_manifest_sha256
        )
    except (KeyError, OSError, json.JSONDecodeError):
        return False
