"""Estimate paired percentile intervals for the mean scores in a primary Atlas model panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _identity(unit: str, contextual: bool) -> str:
    return unit.split("::", 1)[1] if contextual else unit


def fold_draws(
    mask: pd.DataFrame, weights: np.ndarray, model_dirs: list[Path], fold: str
) -> np.ndarray:
    """Apply each draw to the same truth-defined units for every model."""
    truth_defined = mask.to_numpy(dtype=bool)
    denominators = weights @ truth_defined.astype(float)
    means = []
    for model_dir in model_dirs:
        detail = pd.read_csv(
            model_dir / fold / "seed-42.csv",
            usecols=["evaluation_unit", "protocol_id", "score", "score_defined"],
        )
        scores = detail.pivot(index="evaluation_unit", columns="protocol_id", values="score")
        defined = detail.pivot(index="evaluation_unit", columns="protocol_id", values="score_defined")
        values = scores.loc[mask.index, mask.columns].to_numpy(dtype=float)
        finite = defined.loc[mask.index, mask.columns].to_numpy(dtype=bool) & np.isfinite(values)
        complete = np.all(~truth_defined | finite, axis=0)
        totals = weights @ np.where(truth_defined & finite, values, 0.0)
        means.append(np.divide(totals, denominators, out=np.full_like(totals, np.nan),
                               where=(denominators > 0) & complete))
    return np.stack(means, axis=-1)


def paired_score_intervals(details: Path, availability: Path, rankings: Path) -> pd.DataFrame:
    truth = pd.read_csv(
        availability, usecols=["task", "fold", "protocol_id", "evaluation_unit", "ground_truth_defined"]
    )
    records = []
    for task, group in truth.groupby("task", sort=True):
        contextual = task != "essential_perturbation_generalization"
        identities = sorted({_identity(unit, contextual) for unit in group.evaluation_unit.unique()})
        position = {unit: i for i, unit in enumerate(identities)}
        size = len(identities)
        draws = np.random.default_rng(42).multinomial(size, np.full(size, 1 / size), size=1000)
        # Row zero reconstructs the original point estimate independently of the ranking table.
        weights = np.vstack([np.ones(size), draws])
        model_dirs = sorted((details / task).iterdir())
        blocks = []
        protocols = sorted(group.protocol_id.unique())
        for fold, fold_truth in group.groupby("fold", sort=True):
            mask = fold_truth.pivot(index="evaluation_unit", columns="protocol_id", values="ground_truth_defined")
            mask = mask.sort_index().loc[:, protocols]
            columns = [position[_identity(unit, contextual)] for unit in mask.index]
            blocks.append(fold_draws(mask, weights[:, columns], model_dirs, fold))
        aggregate = np.mean(np.stack(blocks), axis=0)
        for j, protocol in enumerate(protocols):
            for m, model in enumerate(model_dirs):
                scores = aggregate[:, j, m]
                if np.isfinite(scores).all():
                    low, high = np.quantile(scores[1:], [0.025, 0.975])
                    records.append((task, protocol, model.name, scores[0], low, high))
    keys = ["task", "protocol_id", "model"]
    intervals = pd.DataFrame(records, columns=[*keys, "mean_score", "lower_95", "upper_95"])
    rank = pd.read_csv(rankings)
    headline = rank.loc[rank.headline_eligible & rank.aggregation.eq("mean"), [*keys, "score"]]
    result = headline.merge(intervals, on=keys, how="left", validate="one_to_one")
    if result.isna().any().any():
        raise ValueError("An eligible model or protocol lacks a complete set of bootstrap scores")
    np.testing.assert_allclose(result.score, result.mean_score, atol=1e-10, rtol=1e-10)
    return result.drop(columns="score")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("details", "availability", "rankings", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    paired_score_intervals(args.details, args.availability, args.rankings).to_csv(args.output, index=False)
