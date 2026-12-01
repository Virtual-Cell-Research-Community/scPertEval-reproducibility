"""Pure data helpers for joint scDisInFact leave-one-context-out runs."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from models.state.context_config import observed_population_sizes, sample_heldout_controls


def _fold(split: dict, fold: int) -> dict:
    try:
        return split["folds"][fold]
    except IndexError as error:
        raise ValueError(f"fold {fold} is outside 0..{len(split['folds']) - 1}") from error


def select_scdisinfact_training_data(
    data: ad.AnnData,
    split: dict,
    fold: int,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
) -> ad.AnnData:
    """Keep every training-context cell and held-out-context controls only."""
    required = {perturbation_key, context_key}
    missing = sorted(required - set(data.obs.columns))
    if missing:
        raise ValueError(f"scDisInFact input is missing obs fields: {', '.join(missing)}")

    fold_spec = _fold(split, fold)
    test_context = str(fold_spec["test_context"])
    train_contexts = set(map(str, fold_spec["train_contexts"]))
    labels = data.obs[perturbation_key].astype(str)
    contexts = data.obs[context_key].astype(str)
    keep = contexts.isin(train_contexts) | ((contexts == test_context) & (labels == "control"))
    result = data[keep.to_numpy()].copy()

    observed_contexts = set(result.obs[context_key].astype(str))
    expected_contexts = train_contexts | {test_context}
    if observed_contexts != expected_contexts:
        raise ValueError(
            "scDisInFact training data do not cover the frozen contexts; "
            f"missing={sorted(expected_contexts - observed_contexts)}"
        )
    heldout = result.obs[context_key].astype(str) == test_context
    if set(result.obs.loc[heldout, perturbation_key].astype(str)) != {"control"}:
        raise ValueError("scDisInFact training data leak held-out-context treatments")
    return result


def select_heldout_controls(
    data: ad.AnnData,
    split: dict,
    fold: int,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
    population_size: int | None = None,
    seed: int = 42,
) -> ad.AnnData:
    """Select enough controls for the largest observed held-out population."""
    if population_size is None:
        sizes = observed_population_sizes(
            data,
            split,
            fold,
            perturbation_key=perturbation_key,
            context_key=context_key,
        )
        population_size = max(sizes.values())
    return sample_heldout_controls(
        data,
        split,
        fold,
        population_size,
        perturbation_key=perturbation_key,
        context_key=context_key,
        seed=seed,
    )


def heldout_control_panel_totals(
    raw_data: ad.AnnData,
    controls: ad.AnnData,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
) -> np.ndarray:
    """Compute each sampled held-out control cell's exact panel sum on raw.h5ad's 10k scale.

    ``raw.h5ad`` is library-size normalized to 10,000 UMIs on the full transcriptome before
    gene-panel subsetting, so ``sum_g expm1(X_raw[i, g]) = 10,000 * L_panel[i] / L_full[i]``.
    Only held-out control rows referenced by ``controls`` are read from ``raw_data``.
    """
    if controls.n_obs == 0:
        raise ValueError("controls must contain at least one cell")
    control_genes = list(map(str, controls.var_names))
    raw_genes = list(map(str, raw_data.var_names))
    if set(control_genes) != set(raw_genes) or len(control_genes) != len(raw_genes):
        raise ValueError("raw_data and controls do not share the same unique gene panel")

    source_column = (
        controls.obs["source_obs_name"].astype(str)
        if "source_obs_name" in controls.obs
        else pd.Series(controls.obs_names.astype(str), index=controls.obs_names)
    )
    source_names = source_column.tolist()
    obs_index = pd.Index(raw_data.obs_names.astype(str))
    if not obs_index.is_unique:
        raise ValueError("raw_data observation names must be unique")

    unique_names = sorted(set(source_names))
    positions = obs_index.get_indexer(unique_names)
    if np.any(positions < 0):
        missing = [name for name, pos in zip(unique_names, positions, strict=True) if pos < 0]
        raise ValueError(f"held-out control observations missing from raw_data: {missing[:5]}")

    order = np.argsort(positions)
    sorted_positions = positions[order]
    sorted_names = [unique_names[idx] for idx in order]

    subset_view = raw_data[sorted_positions]
    subset = subset_view.to_memory() if subset_view.isbacked else subset_view.copy()
    if perturbation_key in subset.obs and set(subset.obs[perturbation_key].astype(str)) != {"control"}:
        raise ValueError("held-out control panel totals leaked non-control observations")
    if context_key in controls.obs and context_key in subset.obs:
        expected_contexts = set(controls.obs[context_key].astype(str).unique())
        observed_contexts = set(subset.obs[context_key].astype(str).unique())
        if observed_contexts != expected_contexts:
            raise ValueError(
                f"held-out control contexts mismatch between raw_data ({sorted(observed_contexts)}) "
                f"and controls ({sorted(expected_contexts)})"
            )
    if raw_genes != control_genes:
        subset = subset[:, control_genes].copy()

    if sp.issparse(subset.X):
        csr = subset.X.tocsr().astype(np.float64)
        csr.data = np.expm1(csr.data)
        unique_totals = np.asarray(csr.sum(axis=1)).ravel()
    else:
        values = np.asarray(subset.X, dtype=np.float64)
        unique_totals = np.expm1(values).sum(axis=1)

    if not np.isfinite(unique_totals).all() or np.any(unique_totals <= 0):
        raise ValueError("held-out control panel totals in raw_data must be finite and positive")

    totals_by_name = {name: float(total) for name, total in zip(sorted_names, unique_totals, strict=True)}
    return np.asarray([totals_by_name[name] for name in source_names], dtype=np.float64)


def scale_predictions_to_panel_log1p(
    predictions: dict[str, np.ndarray],
    panel_target_sums: np.ndarray,
) -> dict[str, np.ndarray]:
    """Map native panel-count predictions onto raw.h5ad's full-transcriptome 10k log1p scale."""
    if not predictions:
        raise ValueError("no scDisInFact predictions were supplied")
    targets = np.asarray(panel_target_sums, dtype=np.float64).ravel()
    if not np.isfinite(targets).all() or np.any(targets <= 0):
        raise ValueError("panel_target_sums must be finite and strictly positive")

    scaled: dict[str, np.ndarray] = {}
    for condition, raw_matrix in predictions.items():
        matrix = np.asarray(raw_matrix, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"condition {condition!r} must be a 2D array, got shape {matrix.shape}")
        if len(matrix) > len(targets):
            raise ValueError(
                f"condition {condition!r} has {len(matrix)} rows, exceeding {len(targets)} control targets"
            )
        if not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError("scDisInFact predictions must be finite and non-negative")
        totals = matrix.sum(axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise ValueError("scDisInFact predicted count rows must have positive totals")
        row_targets = targets[: len(matrix), None]
        scaled[condition] = np.log1p(matrix * (row_targets / totals)).astype(np.float32)
    return scaled


def convert_native_prediction_adata_to_panel_log1p(
    prediction: ad.AnnData,
    controls: ad.AnnData,
    panel_target_sums: np.ndarray,
) -> ad.AnnData:
    """Convert an archived raw-count scDisInFact prediction AnnData to panel-matched log1p scale."""
    targets = np.asarray(panel_target_sums, dtype=np.float64).ravel()
    if len(targets) != controls.n_obs:
        raise ValueError("panel_target_sums length must match controls.n_obs")
    if not np.isfinite(targets).all() or np.any(targets <= 0):
        raise ValueError("panel_target_sums must be finite and strictly positive")

    source_names = (
        controls.obs["source_obs_name"].astype(str).to_numpy()
        if "source_obs_name" in controls.obs
        else controls.obs_names.astype(str).to_numpy()
    )
    values = prediction.X.toarray().astype(np.float64) if sp.issparse(prediction.X) else np.asarray(prediction.X, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("scDisInFact predictions must be finite and non-negative")

    result = prediction.copy()
    new_values = np.empty_like(values, dtype=np.float32)
    row_targets = np.empty(prediction.n_obs, dtype=np.float32)
    row_sources = np.empty(prediction.n_obs, dtype=object)

    groups = prediction.obs.groupby("perturbation", sort=False, observed=True).indices
    for condition, indices in groups.items():
        idx = np.asarray(indices, dtype=np.int64)
        if len(idx) > len(targets):
            raise ValueError(f"condition {condition!r} has {len(idx)} rows, exceeding {len(targets)} controls")
        block = values[idx]
        totals = block.sum(axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise ValueError(f"condition {condition!r} contains non-positive predicted count totals")
        cond_targets = targets[: len(idx), None]
        new_values[idx] = np.log1p(block * (cond_targets / totals)).astype(np.float32)
        row_targets[idx] = targets[: len(idx)].astype(np.float32)
        row_sources[idx] = source_names[: len(idx)]

    result.X = new_values
    result.obs["source_obs_name"] = pd.Series(row_sources, index=result.obs_names, dtype="object")
    result.obs["panel_target_sum"] = row_targets
    return result


def build_prediction_adata(
    predictions: dict[str, np.ndarray],
    var: pd.DataFrame,
    *,
    test_context: str,
    population_size: int | None = None,
    population_sizes: dict[str, int] | None = None,
    controls: ad.AnnData | None = None,
    panel_target_sums: np.ndarray | None = None,
) -> ad.AnnData:
    """Package per-condition predictions into the canonical evaluation AnnData."""
    if not predictions:
        raise ValueError("no scDisInFact predictions were supplied")
    source_names = None
    if controls is not None:
        source_names = (
            controls.obs["source_obs_name"].astype(str).to_numpy()
            if "source_obs_name" in controls.obs
            else controls.obs_names.astype(str).to_numpy()
        )
    targets = np.asarray(panel_target_sums, dtype=np.float32).ravel() if panel_target_sums is not None else None

    matrices = []
    rows = []
    names = []
    for condition in sorted(predictions):
        expected_size = population_sizes[condition] if population_sizes is not None else population_size
        if expected_size is None:
            raise ValueError("population_sizes are required for match-observed predictions")
        matrix = np.asarray(predictions[condition])[:expected_size]
        if matrix.shape != (expected_size, len(var)):
            raise ValueError(f"condition {condition!r} has shape {matrix.shape}; expected {(expected_size, len(var))}")
        if not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError("scDisInFact predictions must be finite and non-negative")
        if np.any(matrix.sum(axis=1) <= 0):
            raise ValueError("scDisInFact prediction rows must have positive totals")
        matrices.append(matrix.astype(np.float32))
        archival = f"{test_context}::{condition}"
        for index in range(expected_size):
            names.append(f"{archival}::prediction-{index}")
            row: dict[str, object] = {
                "perturbation": archival,
                "model_perturbation": condition,
                "context": test_context,
            }
            if source_names is not None:
                row["source_obs_name"] = str(source_names[index])
            if targets is not None:
                row["panel_target_sum"] = float(targets[index])
            rows.append(row)
    return ad.AnnData(
        X=np.concatenate(matrices, axis=0),
        obs=pd.DataFrame(rows, index=pd.Index(names)),
        var=var.copy(),
    )
