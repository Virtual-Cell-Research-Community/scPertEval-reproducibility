"""Archive and verify the secondary control-residual lift of the same native cells."""

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.baselines.perturbation_baselines import _atomic_write_h5ad
from workflows.model_runs import add_point_run_arguments, begin_population_model_run
from workflows.population_lift import CONSTRUCTION, lift_prediction_population
from workflows.run_contract import completed_run_is_valid, file_checksum, run_directory


def check_means(native, points, lifted):
    if not native.var_names.equals(points.var_names) or not lifted.var_names.equals(points.var_names):
        raise ValueError("Native, centroid, and lifted gene axes must match")
    labels = points.obs["perturbation"].astype(str)
    groups = native.obs.groupby("perturbation", observed=True).indices
    lift_groups = lifted.obs.groupby("perturbation", observed=True).indices
    if not labels.is_unique or set(labels) != set(groups) or set(groups) != set(lift_groups):
        raise ValueError("Incomplete or duplicated condition set")
    rows = []
    for row, condition in enumerate(labels):
        source = native.X[groups[condition]].mean(axis=0, dtype=np.float64)
        np.testing.assert_array_equal(points.X[row], source.astype(points.X.dtype))
        if len(lift_groups[condition]) != len(groups[condition]):
            raise ValueError(f"Population sizes differ for {condition}")
        cells = lifted.X[lift_groups[condition]]
        if np.any(cells < 0):
            raise ValueError(f"Negative lifted expression for {condition}")
        post = cells.mean(axis=0, dtype=np.float64)
        expected = np.maximum(source, 0)
        np.testing.assert_allclose(post, expected, rtol=2e-6, atol=1e-7)
        rows.append({
            "perturbation": condition, "n_cells": len(cells),
            "negative_native_centroids": int((source < 0).sum()),
            "max_clipping_change": float(np.max(expected - source)),
            "max_post_lift_mean_error": float(np.max(np.abs(post - expected))),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--native-runs-root", type=Path, required=True)
    add_point_run_arguments(parser)
    args = parser.parse_args()
    source = run_directory(args.native_runs_root, experiment=args.dataset, model="sclambda-native",
                           fold=f"fold-{args.fold}", seed=args.seed)
    record = source / "resolved-run.json"
    if not completed_run_is_valid(source, resolved_sha256=file_checksum(record)):
        raise ValueError(f"Unverified native population in {source}")
    artifacts = {a["role"]: source / a["path"] for a in json.loads((source / "completion.json").read_text())["artifacts"]}
    run = begin_population_model_run(
        args, repository_root=ROOT, model_id="sclambda-native-centroid-lift",
        environment="uv.lock", configuration={"comparison": "secondary", "construction": CONSTRUCTION},
        additional_inputs={"native_completion": source / "completion.json", "centroids": artifacts["native_centroids"]},
    )
    if run.skipped:
        return
    points = ad.read_h5ad(artifacts["native_centroids"])
    split = json.loads(run.split_manifest_path.read_text())
    truth = ad.read_h5ad(run.raw_path, backed="r")
    try:
        lifted = lift_prediction_population(truth, points, split, args.fold, seed=args.seed, model_id="sclambda")
    finally:
        truth.file.close()
    _atomic_write_h5ad(lifted, run.prediction_path)
    del lifted
    native = ad.read_h5ad(artifacts["prediction"], backed="r")
    archived = ad.read_h5ad(run.prediction_path, backed="r")
    try:
        check_means(native, points, archived).to_csv(run.metrics_path, index=False)
    finally:
        native.file.close()
        archived.file.close()
    run.complete(implementation_revision=CONSTRUCTION)


if __name__ == "__main__":
    main()
