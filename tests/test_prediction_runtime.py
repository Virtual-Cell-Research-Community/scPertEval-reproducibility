from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scperteval.protocols import metrics
from scperteval.types import Protocol

from analyses.ranking_sensitivity.prediction_runtime import (
    evaluate_prediction,
    prepare_prediction_fold,
)
from workflows.evaluate import align_prediction_genes, apply_prediction_evaluation_transform
from workflows.predictions import EVALUATION_TRANSFORMS, validate_prediction_h5ad


def test_evaluate_prediction_scores_concrete_protocols_with_tidy_identity_columns():
    rng = np.random.default_rng(4)
    labels = ["control"] * 20
    truth_parts = [rng.poisson(1, size=(20, 6)).astype(np.float32)]
    prediction_parts = []
    prediction_labels = []
    for index, perturbation in enumerate(["pertA", "pertB"]):
        values = rng.poisson(1, size=(12, 6)).astype(np.float32)
        values[:, index] += 4
        truth_parts.append(values)
        labels.extend([perturbation] * len(values))
        prediction_parts.append(values.copy())
        prediction_labels.extend([perturbation] * len(values))
    truth = ad.AnnData(np.vstack(truth_parts))
    truth.var_names = [f"g{i}" for i in range(truth.n_vars)]
    truth.obs["perturbation"] = labels
    prediction = ad.AnnData(np.vstack(prediction_parts))
    prediction.var_names = truth.var_names.copy()
    prediction.obs["perturbation"] = prediction_labels
    protocols = [
        Protocol("atlas-mse", metrics.mse, representation="centroid", better="lower", perfect=0.0),
        Protocol("atlas-pearson", metrics.pearson, representation="centroid"),
    ]
    prepared = prepare_prediction_fold(
        truth,
        task="synthetic",
        fold_label="fold-0",
        protocols=protocols,
        minimum_cells=10,
        workers=1,
    )
    result = evaluate_prediction(
        prepared,
        prediction,
        task="synthetic",
        fold_label="fold-0",
        model="model-a",
        training_seed=42,
        expected_units=["pertA", "pertB"],
        protocols=protocols,
    )
    assert len(result) == 4
    assert result["score_defined"].all()
    assert set(result["protocol_id"]) == {"atlas-mse", "atlas-pearson"}
    assert set(result["evaluation_unit"]) == {"pertA", "pertB"}
    assert set(result["model"]) == {"model-a"}
    assert set(result["better"]) == {"lower", "higher"}


def test_evaluate_prediction_rejects_wrong_cohort():
    truth = ad.AnnData(np.ones((30, 2), dtype=np.float32))
    truth.var_names = ["g0", "g1"]
    truth.obs["perturbation"] = ["control"] * 10 + ["pertA"] * 10 + ["pertB"] * 10
    prediction = ad.AnnData(np.ones((10, 2), dtype=np.float32))
    prediction.var_names = truth.var_names.copy()
    prediction.obs["perturbation"] = ["pertA"] * 10
    protocol = Protocol("atlas-mse", metrics.mse, representation="centroid", better="lower", perfect=0.0)
    prepared = prepare_prediction_fold(
        truth,
        task="synthetic",
        fold_label="fold-0",
        protocols=[protocol],
        minimum_cells=5,
        workers=1,
    )
    try:
        evaluate_prediction(
            prepared,
            prediction,
            task="synthetic",
            fold_label="fold-0",
            model="model-a",
            training_seed=42,
            expected_units=["pertA", "pertB"],
            protocols=[protocol],
        )
    except ValueError as error:
        assert "missing=['pertB']" in str(error)
    else:
        raise AssertionError("expected a frozen-cohort mismatch")


def test_evaluate_prediction_routes_centroid_protocols_to_point_bundle_and_population_to_lifted():
    from analyses.ranking_sensitivity.atlas_runtime import pearson

    truth = ad.AnnData(
        np.asarray(
            [
                [1.0, 2.0, 3.0, 4.0],
                [1.5, 2.5, 3.5, 4.5],
                [2.0, 3.0, 4.0, 5.0],
                [1.0, 4.0, 2.0, 6.0],
                [1.2, 4.2, 2.2, 6.2],
                [0.8, 3.8, 1.8, 5.8],
            ],
            dtype=np.float32,
        )
    )
    truth.var_names = ["g0", "g1", "g2", "g3"]
    truth.obs["perturbation"] = ["control"] * 3 + ["pertA"] * 3
    ctrl_mean = np.asarray(truth.X[:3].mean(axis=0)).ravel()

    # Point bundle retains negative predictions and an extra point-only condition (e.g. sci-Plex3).
    point = ad.AnnData(
        np.asarray([[-1.0, 4.0, 2.0, 6.0], [0.5, 0.5, 0.5, 0.5]], dtype=np.float32),
        obs={"perturbation": ["pertA", "pertExcluded"]},
        var=truth.var.copy(),
    )
    # Lifted bundle clips negative predictions to 0 and contains only the shared cohort.
    lifted = ad.AnnData(
        np.tile(np.maximum(point.X[0], 0.0), (3, 1)).astype(np.float32),
        obs={"perturbation": ["pertA"] * 3},
        var=truth.var.copy(),
    )
    protocols = [
        Protocol("atlas-mse", metrics.mse, representation="centroid", better="lower", perfect=0.0),
        Protocol("atlas-edist", metrics.energy_distance, representation="population", better="lower", perfect=0.0),
    ]
    prepared = prepare_prediction_fold(
        truth,
        task="synthetic",
        fold_label="fold-0",
        protocols=protocols,
        minimum_cells=3,
        workers=1,
    )
    result = evaluate_prediction(
        prepared,
        lifted,
        profile_prediction=point,
        task="synthetic",
        fold_label="fold-0",
        model="point-model",
        training_seed=42,
        expected_units=["pertA"],
        protocols=protocols,
    ).set_index("protocol_id")

    expected_unclipped_mse = float(np.mean((truth.X[3:].mean(axis=0) - point.X[0]) ** 2))
    clipped_mse = float(np.mean((truth.X[3:].mean(axis=0) - lifted.X.mean(axis=0)) ** 2))
    assert expected_unclipped_mse != clipped_mse
    assert np.isclose(result.loc["atlas-mse", "score"], expected_unclipped_mse)
    assert np.isfinite(result.loc["atlas-edist", "score"])

    # Verify no-change point centroid scores exact 0.0 on control-centered Pearson without lift noise.
    nc_point = ad.AnnData(ctrl_mean[None, :].astype(np.float32), obs={"perturbation": ["pertA"]}, var=truth.var.copy())
    pcc_ctrl = Protocol("atlas-pcc-ctrl", pearson, representation="centroid", centering="control_mean")
    prep_pcc = prepare_prediction_fold(
        truth,
        task="synthetic",
        fold_label="fold-0",
        protocols=[pcc_ctrl],
        minimum_cells=3,
        workers=1,
    )
    nc_res = evaluate_prediction(
        prep_pcc,
        lifted,
        profile_prediction=nc_point,
        task="synthetic",
        fold_label="fold-0",
        model="no-change",
        training_seed=42,
        expected_units=["pertA"],
        protocols=[pcc_ctrl],
    )
    assert nc_res["score"].iloc[0] == 0.0
    assert bool(nc_res["score_defined"].iloc[0]) is True


def test_prediction_validation_enforces_gene_order_and_evaluators_align_columns(tmp_path: Path):
    truth = ad.AnnData(
        X=np.array([[1.0, 2.0, 3.0], [4.0, 1.0, 0.5]], dtype=np.float32),
        obs=pd.DataFrame({"perturbation": ["control", "G1"]}, index=["c0", "c1"]),
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    shuffled = ad.AnnData(
        X=np.array([[0.5, 4.0, 1.0]], dtype=np.float32),
        obs=pd.DataFrame({"perturbation": ["G1"]}, index=["p0"]),
        var=pd.DataFrame(index=["G3", "G1", "G2"]),
    )
    truth_path = tmp_path / "truth.h5ad"
    shuffled_path = tmp_path / "shuffled.h5ad"
    truth.write_h5ad(truth_path)
    shuffled.write_h5ad(shuffled_path)
    split = {"folds": [{"test": ["G1"]}]}

    with pytest.raises(ValueError, match="gene order"):
        validate_prediction_h5ad(shuffled_path, truth_path, split, 0, "point")

    aligned = align_prediction_genes(shuffled, truth)
    assert list(aligned.var_names) == ["G1", "G2", "G3"]
    np.testing.assert_allclose(aligned.X, [[4.0, 1.0, 0.5]])

    truth_multi = ad.AnnData(
        X=np.vstack([np.tile([1.0, 2.0, 3.0], (5, 1)), np.tile([4.0, 1.0, 0.5], (5, 1))]).astype(np.float32),
        obs=pd.DataFrame(
            {"perturbation": ["control"] * 5 + ["G1"] * 5},
            index=[f"cell-{i}" for i in range(10)],
        ),
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    proto = Protocol("atlas-mse", metrics.mse, representation="centroid", better="lower", perfect=0.0)
    prepared = prepare_prediction_fold(
        truth_multi,
        task="synthetic",
        fold_label="fold-0",
        protocols=[proto],
        minimum_cells=5,
        workers=1,
    )
    scored = evaluate_prediction(
        prepared,
        shuffled,
        profile_prediction=shuffled,
        task="synthetic",
        fold_label="fold-0",
        model="model-a",
        training_seed=42,
        expected_units=["G1"],
        protocols=[proto],
    )
    assert scored["score"].iloc[0] == pytest.approx(0.0)


def test_every_declared_evaluation_transform_is_implemented_and_matches_schema():
    root = Path(__file__).resolve().parents[1]
    schema = json.loads((root / "schemas" / "prediction-manifest.schema.json").read_text())
    schema_enum = tuple(schema["properties"]["expression"]["properties"]["evaluation_transform"]["enum"])
    assert schema_enum == EVALUATION_TRANSFORMS

    sample = ad.AnnData(
        X=np.array([[1.0, 3.0], [2.0, 2.0]], dtype=np.float32),
        obs=pd.DataFrame({"perturbation": ["G1", "G2"]}, index=["p0", "p1"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    for transform in EVALUATION_TRANSFORMS:
        transformed = apply_prediction_evaluation_transform(sample, transform)
        assert transformed.shape == sample.shape
        assert np.isfinite(transformed.X).all()


def _validate_against_manifest_schema(instance, subschema: dict, root_schema: dict) -> None:
    """Minimal dependency-free validator for ``schemas/prediction-manifest.schema.json``."""
    import re

    if "$ref" in subschema:
        ref = subschema["$ref"]
        assert ref.startswith("#/$defs/")
        subschema = root_schema["$defs"][ref.removeprefix("#/$defs/")]
    if "const" in subschema:
        assert instance == subschema["const"], f"expected const {subschema['const']!r}, got {instance!r}"
    if "enum" in subschema:
        assert instance in subschema["enum"], f"{instance!r} not in {subschema['enum']!r}"
    if "type" in subschema:
        allowed = subschema["type"] if isinstance(subschema["type"], list) else [subschema["type"]]
        type_map = {
            "object": lambda x: isinstance(x, dict),
            "string": lambda x: isinstance(x, str),
            "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
            "null": lambda x: x is None,
        }
        assert any(type_map[t](instance) for t in allowed), f"{instance!r} does not match type {allowed}"
    if isinstance(instance, str):
        if "minLength" in subschema:
            assert len(instance) >= subschema["minLength"]
        if "pattern" in subschema:
            assert re.match(subschema["pattern"], instance) is not None
    if isinstance(instance, int) and not isinstance(instance, bool):
        if "minimum" in subschema:
            assert instance >= subschema["minimum"]
        if "maximum" in subschema:
            assert instance <= subschema["maximum"]
    if isinstance(instance, dict):
        if "minProperties" in subschema:
            assert len(instance) >= subschema["minProperties"]
        for req in subschema.get("required", []):
            assert req in instance, f"missing required key {req!r}"
        props = subschema.get("properties", {})
        addl = subschema.get("additionalProperties", True)
        for key, value in instance.items():
            if key in props:
                _validate_against_manifest_schema(value, props[key], root_schema)
            elif addl is False:
                raise AssertionError(f"unexpected property {key!r}")
            elif isinstance(addl, dict):
                _validate_against_manifest_schema(value, addl, root_schema)
    if "oneOf" in subschema:
        matches = 0
        for branch in subschema["oneOf"]:
            try:
                _validate_against_manifest_schema(instance, branch, root_schema)
                matches += 1
            except AssertionError:
                pass
        assert matches == 1, f"expected 1 matching oneOf branch, got {matches} for {instance!r}"
    for rule in subschema.get("allOf", []):
        if "if" in rule:
            try:
                _validate_against_manifest_schema(instance, rule["if"], root_schema)
                cond = True
            except AssertionError:
                cond = False
            branch = rule["then"] if cond else rule.get("else", {})
            if "not" in branch:
                with pytest.raises(AssertionError):
                    _validate_against_manifest_schema(instance, branch["not"], root_schema)
            else:
                _validate_against_manifest_schema(instance, branch, root_schema)


def test_prediction_manifest_schema_accepts_match_observed_and_bounded_population_policies(tmp_path: Path):
    from workflows.predictions import build_prediction_manifest

    root = Path(__file__).resolve().parents[1]
    schema = json.loads((root / "schemas" / "prediction-manifest.schema.json").read_text())

    truth = ad.AnnData(
        X=np.ones((8, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"perturbation": ["control"] * 4 + ["G1"] * 4},
            index=[f"c{i}" for i in range(8)],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    pred = ad.AnnData(
        X=np.ones((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"perturbation": ["G1"] * 4}, index=[f"p{i}" for i in range(4)]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    truth_path = tmp_path / "raw.h5ad"
    pred_path = tmp_path / "predictions.h5ad"
    ds_manifest = tmp_path / "raw.manifest.json"
    split_match_path = tmp_path / "split_match.json"
    split_bounded_path = tmp_path / "split_bounded.json"
    truth.write_h5ad(truth_path)
    pred.write_h5ad(pred_path)
    ds_manifest.write_text('{"schema_version": 1}\n')
    split_match_path.write_text(
        json.dumps(
            {
                "id": "match-split",
                "dataset": "synth",
                "prediction_population_policy": {
                    "mode": "match-observed",
                    "control_sampling": "with-replacement-if-needed",
                },
                "folds": [{"test": ["G1"]}],
            }
        )
        + "\n"
    )
    split_bounded_path.write_text(
        json.dumps({"id": "bounded-split", "dataset": "synth", "folds": [{"test": ["G1"]}]}) + "\n"
    )

    match_manifest = build_prediction_manifest(
        prediction_path=pred_path,
        truth_path=truth_path,
        dataset_manifest_path=ds_manifest,
        split_manifest_path=split_match_path,
        capability="population",
        model_id="cellflow",
        implementation_revision="rev1",
        adapter_revision="rev2",
        fold=0,
        seed=42,
        environment="pixi#cellflow",
        command="python train_predict.py",
    )
    _validate_against_manifest_schema(match_manifest, schema, schema)

    bounded_manifest = build_prediction_manifest(
        prediction_path=pred_path,
        truth_path=truth_path,
        dataset_manifest_path=ds_manifest,
        split_manifest_path=split_bounded_path,
        capability="population",
        model_id="state",
        implementation_revision="rev1",
        adapter_revision="rev2",
        fold=0,
        seed=42,
        environment="pixi#state",
        command="python train_predict.py",
        minimum_cells_per_condition=4,
        maximum_cells_per_condition=100,
    )
    _validate_against_manifest_schema(bounded_manifest, schema, schema)

    invalid_manifest = {**match_manifest, "population": {"size_policy": "unknown"}}
    with pytest.raises(AssertionError):
        _validate_against_manifest_schema(invalid_manifest, schema, schema)
