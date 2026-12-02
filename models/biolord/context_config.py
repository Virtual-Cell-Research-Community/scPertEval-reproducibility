"""Pure data helpers for joint bioLORD leave-one-context-out runs."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
import torch

from models.state.context_config import (
    control_sample_rng,
    heldout_control_pool,
    model_conditions,
    observed_population_sizes,
    sample_heldout_controls,
    validation_context_pairs,
)


class BestValidationStateTracker:
    """Track and restore the module ``state_dict`` achieving the best validation metric."""

    def __init__(self, *, monitor: str = "val_biolord_metric", mode: str = "max") -> None:
        if mode not in {"min", "max"}:
            raise ValueError(f"unknown checkpoint mode {mode!r}; expected 'min' or 'max'")
        self.monitor = monitor
        self.mode = mode
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.best_state_dict: dict[str, torch.Tensor] | None = None

    def _is_better(self, score: float) -> bool:
        if not np.isfinite(score):
            return False
        if self.best_score is None:
            return True
        return score > self.best_score if self.mode == "max" else score < self.best_score

    def update_from_metrics(
        self,
        metrics: Mapping[str, object],
        module: torch.nn.Module,
        *,
        epoch: int,
    ) -> bool:
        raw = metrics.get(self.monitor)
        if raw is None:
            return False
        score = float(raw.detach().cpu().item() if isinstance(raw, torch.Tensor) else raw)
        if not self._is_better(score):
            return False
        self.best_score = score
        self.best_epoch = int(epoch)
        self.best_state_dict = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        return True

    def restore(self, module: torch.nn.Module) -> tuple[int, float]:
        if self.best_state_dict is None or self.best_epoch is None or self.best_score is None:
            raise RuntimeError(f"bioLORD did not record a finite {self.monitor!r} validation checkpoint")
        params = list(module.parameters())
        buffers = list(module.buffers())
        device = params[0].device if params else (buffers[0].device if buffers else torch.device("cpu"))
        module.load_state_dict({key: value.to(device=device) for key, value in self.best_state_dict.items()})
        return self.best_epoch, self.best_score


def _fold(split: dict, fold: int) -> dict:
    try:
        return split["folds"][fold]
    except IndexError as error:
        raise ValueError(f"fold {fold} is outside 0..{len(split['folds']) - 1}") from error


def assign_biolord_splits(
    data: ad.AnnData,
    split: dict,
    fold: int,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
) -> ad.AnnData:
    """Assign training, validation, and held-out-treatment cells for one fold."""
    required = {perturbation_key, context_key}
    missing = sorted(required - set(data.obs.columns))
    if missing:
        raise ValueError(f"bioLORD input is missing obs fields: {', '.join(missing)}")

    fold_spec = _fold(split, fold)
    test_context = str(fold_spec["test_context"])
    val_pairs = validation_context_pairs(split, fold)
    labels = data.obs[perturbation_key].astype(str)
    contexts = data.obs[context_key].astype(str)
    controls = (labels == "control").to_numpy()
    in_val_pairs = np.fromiter(
        ((context, label) in val_pairs for context, label in zip(contexts, labels)),
        dtype=bool,
        count=data.n_obs,
    )
    assignments = np.full(data.n_obs, "train", dtype=object)
    assignments[(contexts.to_numpy() == test_context) & ~controls] = "test"
    assignments[in_val_pairs & ~controls] = "valid"

    result = data.copy()
    result.obs["biolord_split"] = pd.Categorical(
        assignments,
        categories=["train", "valid", "test"],
    )
    counts = result.obs["biolord_split"].value_counts()
    if any(int(counts.get(part, 0)) == 0 for part in ["train", "valid", "test"]):
        raise ValueError(f"bioLORD fold contains an empty split: {counts.to_dict()}")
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
    condition: str | None = None,
) -> ad.AnnData:
    """Select held-out controls in random order for one condition or the maximum population size."""
    if population_size is None:
        sizes = observed_population_sizes(
            data,
            split,
            fold,
            perturbation_key=perturbation_key,
            context_key=context_key,
        )
        population_size = sizes[condition] if condition is not None else max(sizes.values())
    return sample_heldout_controls(
        data,
        split,
        fold,
        population_size,
        perturbation_key=perturbation_key,
        context_key=context_key,
        seed=seed,
        condition=condition,
    )


def relabel_biolord_predictions(
    prediction: ad.AnnData,
    split: dict,
    fold: int,
    *,
    perturbation_key: str = "model_perturbation",
    population_size: int | None = None,
    population_sizes: dict[str, int] | None = None,
    seed: int = 42,
) -> ad.AnnData:
    """Keep frozen test conditions and sample independent per-condition populations."""
    if perturbation_key not in prediction.obs:
        raise ValueError(f"bioLORD predictions are missing obs[{perturbation_key!r}]")
    test_context = str(_fold(split, fold)["test_context"])
    allowed = set(model_conditions(split, capability="population"))
    labels = prediction.obs[perturbation_key].astype(str)
    result = prediction[labels.isin(allowed)].copy()
    result.obs["perturbation"] = test_context + "::" + result.obs[perturbation_key].astype(str)
    if population_sizes is not None:
        sizes = population_sizes
    elif population_size is not None:
        sizes = {condition: population_size for condition in allowed}
    else:
        raise ValueError("population_sizes are required for match-observed predictions")
    model_labels = result.obs[perturbation_key].astype(str).to_numpy()
    selected_rows: list[int] = []
    for condition in sorted(sizes):
        size = int(sizes[condition])
        indices = np.flatnonzero(model_labels == condition)
        if not len(indices):
            continue
        chosen = control_sample_rng(seed, test_context, condition).choice(
            indices,
            size=size,
            replace=len(indices) < size,
        )
        selected_rows.extend(map(int, chosen))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Observation names are not unique")
        result = result[np.asarray(selected_rows, dtype=np.int64)].copy()
    within_population = result.obs.groupby("perturbation", observed=True).cumcount()
    result.obs_names = pd.Index(
        [
            f"{label}::prediction-{index}"
            for label, index in zip(result.obs["perturbation"], within_population, strict=True)
        ]
    )
    counts = result.obs["perturbation"].value_counts()
    expected = {f"{test_context}::{condition}" for condition in allowed}
    expected_counts = {f"{test_context}::{condition}": size for condition, size in sizes.items()}
    actual_counts = {condition: int(counts.get(condition, 0)) for condition in expected}
    if actual_counts != expected_counts:
        raise ValueError(
            f"bioLORD predictions do not cover the frozen populations; expected {expected_counts}, got {actual_counts}"
        )
    return result


@torch.no_grad()
def predict_biolord_populations(
    model,
    data: ad.AnnData,
    split: dict,
    fold: int,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
    population_size: int | None = None,
    population_sizes: Mapping[str, int] | None = None,
    seed: int = 42,
) -> ad.AnnData:
    """Predict held-out populations per condition without materializing pool x all-conditions."""
    if not (
        hasattr(model, "get_dataset")
        and hasattr(model, "module")
        and hasattr(model.module, "get_expression")
    ):
        controls = heldout_control_pool(
            data,
            split,
            fold,
            perturbation_key=perturbation_key,
            context_key=context_key,
        )
        raw_predictions = model.compute_prediction_adata(
            data,
            controls,
            target_attributes=[perturbation_key],
            add_attributes=[context_key],
        )
        return relabel_biolord_predictions(
            raw_predictions,
            split,
            fold,
            perturbation_key=perturbation_key,
            population_size=population_size,
            population_sizes=dict(population_sizes) if population_sizes is not None else None,
            seed=seed,
        )

    test_context = str(_fold(split, fold)["test_context"])
    allowed = sorted(model_conditions(split, capability="population"))
    if population_sizes is not None:
        sizes = {condition: int(population_sizes[condition]) for condition in allowed}
    elif population_size is not None:
        sizes = {condition: int(population_size) for condition in allowed}
    else:
        sizes = observed_population_sizes(
            data,
            split,
            fold,
            perturbation_key=perturbation_key,
            context_key=context_key,
        )
    if any(size <= 0 for size in sizes.values()):
        raise ValueError("population sizes must be positive")

    labels = data.obs[perturbation_key].astype(str)
    contexts = data.obs[context_key].astype(str)
    pool_indices = np.flatnonzero(((contexts == test_context) & (labels == "control")).to_numpy())
    if not len(pool_indices):
        raise ValueError(f"held-out context {test_context!r} has no control cells")

    label_values = labels.to_numpy()
    template_indices: list[int] = []
    for condition in allowed:
        matches = np.flatnonzero(label_values == condition)
        if not len(matches):
            raise ValueError(f"bioLORD adata is missing condition {condition!r}")
        template_indices.append(int(matches[0]))

    template_ds = model.get_dataset(data, indices=template_indices)
    condition_codes = {
        condition: template_ds[perturbation_key][row_idx : row_idx + 1].to(model.device)
        for row_idx, condition in enumerate(allowed)
    }

    model.module.eval()
    matrices: list[np.ndarray] = []
    obs_rows: list[dict[str, str]] = []
    obs_names: list[str] = []
    for condition in sorted(sizes):
        size = sizes[condition]
        chosen_local = control_sample_rng(seed, test_context, condition).choice(
            len(pool_indices),
            size=size,
            replace=len(pool_indices) < size,
        )
        chosen_global = pool_indices[np.asarray(chosen_local, dtype=np.int64)]
        source_ds = model.get_dataset(data, indices=chosen_global)
        dataset_comb = {key: value.to(model.device) for key, value in source_ds.items()}
        dataset_comb[perturbation_key] = condition_codes[condition].expand(size, -1)
        pred, _ = model.module.get_expression(dataset_comb)
        matrices.append(pred.detach().cpu().numpy().astype(np.float32, copy=False))
        archival = f"{test_context}::{condition}"
        for index, global_idx in enumerate(chosen_global):
            obs_names.append(f"{archival}::prediction-{index}")
            obs_rows.append(
                {
                    perturbation_key: condition,
                    context_key: test_context,
                    "perturbation": archival,
                    "source_obs_name": str(data.obs_names[int(global_idx)]),
                }
            )

    return ad.AnnData(
        X=np.concatenate(matrices, axis=0),
        obs=pd.DataFrame(obs_rows, index=pd.Index(obs_names)),
        var=data.var.copy(),
    )


__all__ = [
    "BestValidationStateTracker",
    "assign_biolord_splits",
    "heldout_control_pool",
    "predict_biolord_populations",
    "relabel_biolord_predictions",
    "select_heldout_controls",
]
