"""Pure split helpers for STATE leave-one-context-out training."""

from __future__ import annotations

import warnings
import zlib
from collections.abc import Mapping
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def _fold(split: dict, fold: int) -> dict:
    try:
        return split["folds"][fold]
    except IndexError as error:
        raise ValueError(f"fold {fold} is outside 0..{len(split['folds']) - 1}") from error


def model_conditions(split: dict, *, capability: str) -> list[str]:
    """Return model-space condition labels, optionally excluding undersized populations."""
    if "perturbations" in split:
        return sorted(map(str, split["perturbations"]))
    if "drugs" not in split or "doses" not in split:
        raise ValueError("context split must declare perturbations or drugs and doses")
    excluded = {(item["drug"], float(item["dose"])) for item in split.get("population_exclusions", [])}
    conditions = []
    for drug in split["drugs"]:
        for dose in split["doses"]:
            if capability == "population" and (drug["label"], float(dose)) in excluded:
                continue
            conditions.append(f"{drug['canonical_label']}::{float(dose):g}nM")
    return sorted(conditions)


def observed_population_sizes(
    data: ad.AnnData,
    split: dict,
    fold: int,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
) -> dict[str, int]:
    """Return the held-out treated-cell count for every population condition."""
    required = {perturbation_key, context_key}
    missing = sorted(required - set(data.obs.columns))
    if missing:
        raise ValueError(f"context data are missing obs fields: {', '.join(missing)}")
    test_context = str(_fold(split, fold)["test_context"])
    allowed = model_conditions(split, capability="population")
    in_context = data.obs[context_key].astype(str) == test_context
    labels = data.obs.loc[in_context, perturbation_key].astype(str)
    counts = labels[labels.isin(allowed)].value_counts().to_dict()
    missing_conditions = sorted(set(allowed) - set(counts))
    if missing_conditions:
        raise ValueError(f"held-out context is missing population conditions: {missing_conditions}")
    return {condition: int(counts[condition]) for condition in allowed}


def control_sample_rng(
    seed: int,
    test_context: str,
    condition: str | None = None,
) -> np.random.Generator:
    """Build a deterministic RNG keyed by ``(seed, test_context[, condition])``."""
    entropy = [seed, zlib.crc32(str(test_context).encode())]
    if condition is not None:
        entropy.append(zlib.crc32(str(condition).encode()))
    return np.random.default_rng(np.asarray(entropy, dtype=np.uint32))


def heldout_control_pool(
    data: ad.AnnData,
    split: dict,
    fold: int,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
) -> ad.AnnData:
    """Return every held-out control cell in the fold's test context."""
    test_context = str(_fold(split, fold)["test_context"])
    labels = data.obs[perturbation_key].astype(str)
    contexts = data.obs[context_key].astype(str)
    indices = np.flatnonzero(((contexts == test_context) & (labels == "control")).to_numpy())
    if not len(indices):
        raise ValueError(f"held-out context {test_context!r} has no control cells")
    result = data[indices].copy()
    result.obs["source_obs_name"] = result.obs_names.astype(str)
    return result


def sample_heldout_controls(
    data: ad.AnnData,
    split: dict,
    fold: int,
    population_size: int,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
    seed: int = 42,
    condition: str | None = None,
) -> ad.AnnData:
    """Sample held-out controls in random order, with replacement only when required."""
    if population_size <= 0:
        raise ValueError("population_size must be positive")
    test_context = str(_fold(split, fold)["test_context"])
    labels = data.obs[perturbation_key].astype(str)
    contexts = data.obs[context_key].astype(str)
    indices = np.flatnonzero(((contexts == test_context) & (labels == "control")).to_numpy())
    if not len(indices):
        raise ValueError(f"held-out context {test_context!r} has no control cells")
    rng = control_sample_rng(seed, test_context, condition)
    replace = len(indices) < population_size
    selected = rng.choice(indices, population_size, replace=replace)
    # Replacement sampling temporarily repeats source observation names. The archival query
    # identifiers assigned immediately below are unique, so suppress AnnData's transient warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Observation names are not unique")
        result = data[selected].copy()
    result.obs["source_obs_name"] = result.obs_names.astype(str)
    prefix = f"{test_context}::{condition}" if condition is not None else test_context
    result.obs_names = pd.Index([f"{prefix}::control-sample-{index}" for index in range(population_size)])
    return result


def sample_heldout_controls_by_condition(
    data: ad.AnnData,
    split: dict,
    fold: int,
    *,
    perturbation_key: str = "model_perturbation",
    context_key: str = "context",
    population_size: int | None = None,
    population_sizes: Mapping[str, int] | None = None,
    capability: str = "population",
    seed: int = 42,
) -> dict[str, ad.AnnData]:
    """Sample independent deterministic held-out control populations for every test condition."""
    conditions = model_conditions(split, capability=capability)
    if population_size is not None:
        sizes = {condition: int(population_size) for condition in conditions}
    elif population_sizes is not None:
        sizes = {condition: int(population_sizes[condition]) for condition in conditions}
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
    return {
        condition: sample_heldout_controls(
            data,
            split,
            fold,
            sizes[condition],
            perturbation_key=perturbation_key,
            context_key=context_key,
            seed=seed,
            condition=condition,
        )
        for condition in conditions
    }


def validation_by_context(split: dict, fold: int) -> dict[str, list[str]]:
    """Assign validation conditions round-robin across training contexts for one fold.

    Holding out each validation condition in only one training context ensures every
    perturbation remains observed in at least ``len(train_contexts) - 1`` training contexts.
    """
    fold_spec = _fold(split, fold)
    train_contexts = list(map(str, fold_spec["train_contexts"]))
    validation = sorted(map(str, split.get("validation_conditions", [])))
    if validation and len(train_contexts) < 2:
        raise ValueError(
            "context-transfer validation requires at least two training contexts so every "
            "validation condition remains observed in training"
        )
    by_context: dict[str, list[str]] = {context: [] for context in train_contexts}
    for index, condition in enumerate(validation):
        by_context[train_contexts[index % len(train_contexts)]].append(condition)
    return by_context


def validation_context_pairs(split: dict, fold: int) -> set[tuple[str, str]]:
    """Return ``(train_context, condition)`` pairs reserved for validation in one fold."""
    by_context = validation_by_context(split, fold)
    return {
        (context, condition)
        for context, conditions in by_context.items()
        for condition in conditions
    }


def state_steps_per_epoch(
    obs: pd.DataFrame,
    toml_config: dict,
    dataset_name: str,
    *,
    perturbation_key: str = "perturbation",
    cell_type_key: str = "cell_type",
    default_cell_type: str | None = None,
    cell_set_len: int = 64,
    batch_size: int = 64,
) -> int:
    """Compute the exact number of ``PerturbationBatchSampler`` training steps per epoch."""
    if cell_set_len <= 0 or batch_size <= 0:
        raise ValueError("cell_set_len and batch_size must be positive")
    if perturbation_key not in obs.columns:
        raise ValueError(f"STATE obs are missing perturbation key {perturbation_key!r}")
    if cell_type_key in obs.columns:
        cell_types = obs[cell_type_key].astype(str)
    elif default_cell_type is not None:
        cell_types = pd.Series(default_cell_type, index=obs.index, dtype="object")
    else:
        raise ValueError(f"STATE obs are missing cell_type key {cell_type_key!r}")

    perturbations = obs[perturbation_key].astype(str)
    fewshot = toml_config.get("fewshot", {})
    heldout_by_context: dict[str, set[str]] = {}
    prefix = f"{dataset_name}."
    for key, spec in fewshot.items():
        if key.startswith(prefix):
            context = key[len(prefix) :]
            heldout_by_context[context] = set(map(str, spec.get("val", []))) | set(map(str, spec.get("test", [])))

    keep = np.fromiter(
        (
            pert == "control" or pert not in heldout_by_context.get(ct, set())
            for ct, pert in zip(cell_types, perturbations)
        ),
        dtype=bool,
        count=len(obs),
    )
    if not keep.any():
        raise ValueError("STATE training split contains zero cells")

    group_sizes = (
        pd.DataFrame({"cell_type": cell_types[keep], "perturbation": perturbations[keep]})
        .groupby(["cell_type", "perturbation"], observed=True)
        .size()
        .to_numpy(dtype=np.int64)
    )
    n_sentences = int(np.sum((group_sizes + cell_set_len - 1) // cell_set_len))
    return max(1, (n_sentences + batch_size - 1) // batch_size)
def build_context_toml(
    split: dict,
    fold: int,
    out_path: Path,
    dataset_name: str,
    dataset_dir: Path,
) -> Path:
    """Write a few-shot split that retains held-out controls and round-robins validation."""
    fold_spec = _fold(split, fold)
    test_context = str(fold_spec["test_context"])
    train_contexts = list(map(str, fold_spec["train_contexts"]))
    val_by_context = validation_by_context(split, fold)
    test = model_conditions(split, capability="point")

    def values(items: list[str]) -> str:
        return ", ".join(f'"{item}"' for item in items)

    lines = [
        "[datasets]",
        f'{dataset_name} = "{dataset_dir}"',
        "",
        "[training]",
        f'{dataset_name} = "train"',
        "",
        "[zeroshot]",
        "",
        "[fewshot]",
    ]
    for context in train_contexts:
        lines.extend(
            [
                f'[fewshot."{dataset_name}.{context}"]',
                f"val = [{values(val_by_context[context])}]",
                "test = []",
                "",
            ]
        )
    lines.extend(
        [
            f'[fewshot."{dataset_name}.{test_context}"]',
            "val = []",
            f"test = [{values(test)}]",
            "",
        ]
    )
    out_path.write_text("\n".join(lines))
    return out_path


def relabel_context_predictions(
    prediction: ad.AnnData,
    split: dict,
    fold: int,
    *,
    capability: str = "population",
    perturbation_key: str = "perturbation",
) -> ad.AnnData:
    """Keep held-out-context predictions and assign archival evaluation identifiers."""
    fold_spec = _fold(split, fold)
    test_context = str(fold_spec["test_context"])
    if "cell_type" not in prediction.obs:
        raise ValueError("STATE context predictions are missing obs['cell_type']")
    if perturbation_key not in prediction.obs:
        raise ValueError(f"STATE context predictions are missing obs[{perturbation_key!r}]")
    labels = prediction.obs[perturbation_key].astype(str)
    allowed = set(model_conditions(split, capability=capability))
    mask = (prediction.obs["cell_type"].astype(str) == test_context) & labels.isin(allowed)
    result = prediction[mask].copy()
    result.obs["perturbation"] = test_context + "::" + result.obs[perturbation_key].astype(str)
    observed = set(result.obs["perturbation"].astype(str))
    expected = {f"{test_context}::{condition}" for condition in allowed}
    if observed != expected:
        raise ValueError(
            "STATE context predictions do not cover the frozen test conditions; "
            f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )
    return result
