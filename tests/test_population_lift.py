from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from models.baselines.context_baselines import predict_context_baselines
from scripts.lift_production_predictions import _truth_identity
from workflows.population_lift import (
    CONSTRUCTION,
    _nonnegative_with_target_mean,
    lift_prediction_population,
    lifted_manifest,
    manifest_is_current,
)


@pytest.mark.parametrize("manifest_key", ["artifact", "output"])
def test_truth_identity_accepts_both_prepared_data_manifest_schemas(tmp_path, manifest_key: str) -> None:
    truth = tmp_path / "raw.h5ad"
    truth.write_bytes(b"truth")
    checksum = "a" * 64
    truth.with_suffix(".manifest.json").write_text(f'{{"{manifest_key}": {{"sha256": "{checksum}"}}}}\n')

    assert _truth_identity(truth) == f"sha256:{checksum}"


def test_truth_identity_falls_back_to_file_stat_without_manifest_checksum(tmp_path) -> None:
    truth = tmp_path / "raw.h5ad"
    truth.write_bytes(b"truth")
    truth.with_suffix(".manifest.json").write_text('{"schema_version": 1}\n')

    status = truth.stat()
    assert _truth_identity(truth) == f"stat-v1:{status.st_size}:{status.st_mtime_ns}"


def test_point_predictions_lift_to_deterministic_centroid_preserving_populations() -> None:
    truth = AnnData(
        X=np.asarray(
            [
                [1.0, 2.0],
                [2.0, 1.0],
                [1.5, 1.5],
                [3.0, 2.0],
                [3.5, 2.5],
                [2.5, 3.0],
                [2.0, 2.5],
                [2.5, 2.0],
            ],
            dtype=np.float32,
        ),
        obs=pd.DataFrame(
            {
                "perturbation": ["control"] * 3 + ["G1"] * 3 + ["G2"] * 2,
                "batch": ["b1", "b1", "b2", "b1", "b1", "b2", "b1", "b2"],
            },
            index=[f"truth-{index}" for index in range(8)],
        ),
        var=pd.DataFrame(index=["a", "b"]),
    )
    point = AnnData(
        X=np.asarray([[4.0, 3.0], [-0.5, 3.5]], dtype=np.float32),
        obs=pd.DataFrame(
            {"perturbation": ["G1", "G2"]},
            index=["prediction-G1", "prediction-G2"],
        ),
        var=truth.var.copy(),
    )
    split = {
        "id": "test-split",
        "dataset": "test",
        "prediction_population_policy": {"mode": "match-observed"},
        "folds": [{"test": ["G1", "G2"]}],
    }

    first = lift_prediction_population(truth, point, split, 0, seed=42)
    second = lift_prediction_population(truth, point, split, 0, seed=42)

    np.testing.assert_allclose(first.X, second.X)
    assert first.obs["source_control"].tolist() == second.obs["source_control"].tolist()
    assert first.obs["perturbation"].value_counts().to_dict() == {"G1": 3, "G2": 2}
    assert first.obs.loc[first.obs["perturbation"] == "G1", "batch"].value_counts().to_dict() == {
        "b1": 2,
        "b2": 1,
    }
    np.testing.assert_allclose(
        np.asarray(first[first.obs["perturbation"] == "G1"].X).mean(axis=0),
        point.X[0],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(first[first.obs["perturbation"] == "G2"].X).mean(axis=0),
        np.maximum(point.X[1], 0),
        rtol=1e-6,
    )
    assert np.asarray(first.X).min() >= 0


def test_waterfilling_projection_avoids_downregulated_variance_collapse() -> None:
    """L2 water-filling avoids the O(target^2) multiplicative variance collapse on knockdowns."""
    rng = np.random.default_rng(17)
    n_cells = 80
    controls = np.log1p(rng.negative_binomial(n=2, p=0.4, size=(n_cells, 2))).astype(np.float64)
    ctrl_mean = controls.mean(axis=0)
    # 97% knockdown on column 0 vs matched upregulation on column 1
    delta = 0.97 * ctrl_mean[0]
    target = np.array([ctrl_mean[0] - delta, ctrl_mean[1] + delta], dtype=np.float64)
    shifted = target + (controls - ctrl_mean)

    waterfilled = _nonnegative_with_target_mean(shifted, target)
    # Legacy multiplicative rescaling for comparison
    clipped = np.maximum(shifted, 0.0)
    legacy = clipped * (target / clipped.mean(axis=0))

    assert waterfilled.min() >= 0.0
    np.testing.assert_allclose(waterfilled.mean(axis=0), target, rtol=1e-5, atol=1e-6)
    # Upregulated unclipped column is untouched
    np.testing.assert_allclose(waterfilled[:, 1], shifted[:, 1].astype(np.float32), rtol=1e-6)
    # Downregulated column preserves substantially higher variance than O(target^2) multiplicative squash
    assert float(waterfilled[:, 0].var(ddof=1)) > 2.5 * float(legacy[:, 0].var(ddof=1))


def test_waterfilling_projection_recovers_target_mean_when_all_shifted_entries_negative() -> None:
    values = np.full((10, 2), -3.0, dtype=np.float32)
    target = np.array([0.5, 0.0], dtype=np.float64)
    projected = _nonnegative_with_target_mean(values, target)
    assert projected.min() >= 0.0
    np.testing.assert_allclose(projected.mean(axis=0), target, rtol=1e-6, atol=1e-7)


def test_population_lift_does_not_leak_heldout_batch_counts_and_scopes_rng_by_model() -> None:
    truth_a = AnnData(
        X=np.arange(24, dtype=np.float32).reshape(12, 2),
        obs=pd.DataFrame(
            {
                "perturbation": ["control"] * 8 + ["G1"] * 4,
                "batch": ["b1"] * 4 + ["b2"] * 4 + ["b1"] * 4,
            },
            index=[f"cell-{index}" for index in range(12)],
        ),
        var=pd.DataFrame(index=["a", "b"]),
    )
    truth_b = truth_a.copy()
    truth_b.obs.loc[truth_b.obs["perturbation"] == "G1", "batch"] = ["b2"] * 4
    point = AnnData(
        X=np.asarray([[10.0, 12.0]], dtype=np.float32),
        obs=pd.DataFrame({"perturbation": ["G1"]}, index=["prediction-G1"]),
        var=truth_a.var.copy(),
    )
    split = {
        "id": "test-split",
        "dataset": "test",
        "prediction_population_policy": {"mode": "match-observed"},
        "folds": [{"test": ["G1"]}],
    }

    gears_a = lift_prediction_population(truth_a, point, split, 0, seed=42, model_id="gears")
    gears_b = lift_prediction_population(truth_b, point, split, 0, seed=42, model_id="gears")
    scgpt_a = lift_prediction_population(truth_a, point, split, 0, seed=42, model_id="scgpt")

    assert gears_a.obs["source_control"].tolist() == gears_b.obs["source_control"].tolist()
    np.testing.assert_array_equal(gears_a.X, gears_b.X)
    assert gears_a.obs["source_control"].tolist() != scgpt_a.obs["source_control"].tolist()


def test_manifest_is_current_rejects_legacy_lift_construction(tmp_path: Path) -> None:
    output = tmp_path / "population-lifted.h5ad"
    AnnData(X=np.ones((2, 2), dtype=np.float32), obs=pd.DataFrame({"perturbation": ["G1", "G1"]})).write_h5ad(output)
    source = tmp_path / "predictions.h5ad"
    source.write_bytes(b"source")
    truth = tmp_path / "raw.h5ad"
    truth.write_bytes(b"truth")
    split = tmp_path / "split.json"
    split.write_text("{}\n")

    manifest = lifted_manifest(
        output_path=output,
        source_prediction_path=source,
        truth_path=truth,
        split_manifest_path=split,
        model_id="gears",
        fold=0,
        seed=42,
        source_prediction_sha256="a" * 64,
        truth_identity="sha256:" + "b" * 64,
        split_manifest_sha256="c" * 64,
    )
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest))
    assert manifest["population"]["construction"] == CONSTRUCTION
    assert manifest["population"]["batch_matched_when_available"] is False
    assert manifest_is_current(
        manifest_path,
        source_prediction_sha256="a" * 64,
        truth_identity="sha256:" + "b" * 64,
        split_manifest_sha256="c" * 64,
        model_id="gears",
    )

    manifest["population"]["construction"] = "centroid-preserving-control-residual-lift"
    manifest_path.write_text(json.dumps(manifest))
    assert not manifest_is_current(
        manifest_path,
        source_prediction_sha256="a" * 64,
        truth_identity="sha256:" + "b" * 64,
        split_manifest_sha256="c" * 64,
        model_id="gears",
    )


def test_context_baselines_sbatch_preserves_population_vs_point_split() -> None:
    sbatch = (Path(__file__).resolve().parents[1] / "scripts" / "context_baselines_helix.sbatch").read_text()
    assert "--capability population \\\n  --models no-change fold-mean" in sbatch
    assert "--capability point \\\n  --models linear" in sbatch


def test_context_population_baselines_sample_independently_and_clip_nonnegative() -> None:
    # Context A has strong downregulation on G1 (mean_delta = -4.0); Context B has 8 distinct controls.
    x_a = np.vstack(
        [
            np.full((4, 2), 5.0, dtype=np.float32),
            np.full((3, 2), 1.0, dtype=np.float32),
            np.full((3, 2), 6.0, dtype=np.float32),
        ]
    )
    x_b = np.vstack(
        [
            np.arange(16, dtype=np.float32).reshape(8, 2) * 0.25,
            np.ones((3, 2), dtype=np.float32),
            np.ones((3, 2), dtype=np.float32),
        ]
    )
    data = AnnData(
        X=np.vstack([x_a, x_b]),
        obs=pd.DataFrame(
            {
                "context": ["A"] * 10 + ["B"] * 14,
                "model_perturbation": ["control"] * 4
                + ["G1"] * 3
                + ["G2"] * 3
                + ["control"] * 8
                + ["G1"] * 3
                + ["G2"] * 3,
                "evaluation_condition": ["control"] * 4
                + ["A::G1"] * 3
                + ["A::G2"] * 3
                + ["control"] * 8
                + ["B::G1"] * 3
                + ["B::G2"] * 3,
            },
            index=[f"cell-{i}" for i in range(24)],
        ),
        var=pd.DataFrame(index=["g0", "g1"]),
    )
    split = {
        "id": "ctx-split",
        "dataset": "ctx",
        "contexts": ["A", "B"],
        "perturbations": ["G1", "G2"],
        "folds": [{"id": "holdout-B", "test_context": "B", "train_contexts": ["A"]}],
    }
    preds = predict_context_baselines(data, split, 0, capability="population")
    no_change = np.asarray(preds["no-change"].X)
    fold_mean = np.asarray(preds["fold-mean"].X)
    assert fold_mean.min() >= 0.0
    assert not np.allclose(no_change[:3], no_change[3:])
