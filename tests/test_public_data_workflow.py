from __future__ import annotations

import hashlib
import json
import pickle
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from models.baselines.context_baselines import main as run_context_baselines_cli
from models.baselines.context_baselines import predict_context_baselines
from models.baselines.perturbation_baselines import (
    predict_perturbation_baseline,
    validate_fold_conversion,
)
from models.biolord.context_config import (
    assign_biolord_splits,
    predict_biolord_populations,
    relabel_biolord_predictions,
    select_heldout_controls,
)
from models.cellflow.train_predict import (
    annotate_cellflow,
    predict_populations,
    split_cellflow_data,
)
from models.cellflow.train_predict import load_embeddings as load_cellflow_embeddings
from models.cpa.context_config import assign_cpa_splits, build_counterfactual_queries
from models.data.prepare_context import _input_provenance, _verify_inputs_unchanged, prepare_context_view
from models.data.prepare_data import (
    canonical_annotations,
    finalize_model_annotations,
    prepare_canonical_raw,
    prepare_frozen_experiment_raw,
    smoke_subsample,
    validate_frozen_experiment_metadata,
)
from models.data.prepare_split import build_split_manifest, kfold_gene_splits, to_tabicl_custom_split
from models.fmlp.generate_esm2_embeddings import (
    _atomic_numpy,
    _load_cached,
    select_miller_sequences,
    target_sha256,
)
from models.genepert.train_predict import (
    fit_genepert,
    grouped_expression_means,
    l2_normalized_embeddings,
)
from models.sams_vae_s.train_predict import context_split_masks, encoded_arrays
from models.scdisinfact.context_config import (
    build_prediction_adata,
    convert_native_prediction_adata_to_panel_log1p,
    heldout_control_panel_totals,
    scale_predictions_to_panel_log1p,
    select_scdisinfact_training_data,
)
from models.scdisinfact.context_config import select_heldout_controls as select_scdisinfact_controls
from models.scdisinfact.context_config import (
    select_heldout_controls_by_condition as select_scdisinfact_controls_by_condition,
)
from models.scdisinfact.joint_patch import choose_present_reference, coerce_reference_id
from models.scgpt.anndata_compat import register_null_encoding_reader
from models.sclambda.scalability_patch import (
    build_condition_embedding_table,
    selected_centered_condition_means,
)
from models.state.context_config import (
    build_context_toml,
    model_conditions,
    observed_population_sizes,
    relabel_context_predictions,
    sample_heldout_controls,
    sample_heldout_controls_by_condition,
)
from models.state.train_predict import prepare_context_dataset as prepare_state_context_dataset
from models.state.train_predict import prepare_dataset as prepare_state_dataset
from models.tabicl.prediction_only import fit_prediction_only
from models.tabicl.split_compat import initialize_with_nonempty_validation
from models.trvae.context_config import build_prediction_adata as build_trvae_prediction_adata
from models.trvae.context_config import densify_expression as densify_trvae_expression
from models.trvae.context_config import select_heldout_controls as select_trvae_controls
from models.trvae.context_config import (
    select_heldout_controls_by_condition as select_trvae_controls_by_condition,
)
from models.trvae.context_config import select_trvae_training_data
from models.trvae.scarchon_patch import eligible_mmd_groups
from models.txpert_public.train_predict import (
    _split_data as split_txpert_data,
)
from models.txpert_public.train_predict import (
    build_control_batch_queries,
    cache_matched_average_controls,
    checkpoint_callback_kwargs,
    predict_test_centroids,
    txpert_annotations,
)
from workflows import data as data_workflow
from workflows.data import MANIFEST_ROOT, load_manifest, source_artifacts
from workflows.evaluate import (
    apply_prediction_evaluation_transform,
    apply_score_conventions,
    compare_to_reference,
    evaluate_bundle,
    matched_draw,
    paired_model_wilcoxon,
    paired_perturbation_bootstrap,
    rank_models,
    select_showcase_scenarios,
    summarize_evaluations,
    validate_comparable_cohorts,
    validate_matched_population_sizes,
)
from workflows.feature_coverage import audit_feature_coverage
from workflows.predictions import (
    build_prediction_manifest,
    cap_population_predictions,
    expected_test_conditions,
    validate_prediction_h5ad,
)
from workflows.preparation import harmonize_scperturb, merge_disambiguated_gene_names
from workflows.preparation_utils import (
    CELL_CYCLE_SHA256,
    add_crispri_residual_expression,
    assert_raw_counts,
    file_checksum,
)
from workflows.run_contract import (
    begin_run,
    complete_run,
    completed_run_is_valid,
    reproducible_command,
    resume_incomplete_run,
    run_directory,
)
from workflows.semantic_h5ad import compare_semantic_h5ad, semantic_h5ad_sha256

ROOT = Path(__file__).resolve().parents[1]
DATASET_IDS = {
    "replogle-weissman-2022-k562-essential",
    "replogle-weissman-2022-k562-gwps",
    "replogle-weissman-2022-rpe1",
    "nadig-oconner-2024-hepg2",
    "nadig-oconner-2024-jurkat",
    "srivatsan-trapnell-2020-sciplex3",
}


def test_genepert_adapter_uses_normalized_embeddings_and_development_means() -> None:
    data = AnnData(
        X=sp.csr_matrix(
            np.asarray(
                [
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [8.0, 10.0],
                    [12.0, 14.0],
                    [100.0, 200.0],
                ],
                dtype=np.float32,
            )
        ),
        obs={"condition": ["A+ctrl", "A+ctrl", "B+ctrl", "B+ctrl", "TEST+ctrl"]},
        var=pd.DataFrame(index=["g1", "g2"]),
    )
    means, counts = grouped_expression_means(data, ["A+ctrl", "B+ctrl"], block_rows=2)
    np.testing.assert_allclose(means, [[2.0, 3.0], [10.0, 12.0]])
    np.testing.assert_array_equal(counts, [2, 2])

    embeddings = {
        "A": np.asarray([3.0, 4.0]),
        "B": np.asarray([0.0, 2.0]),
        "TEST": np.asarray([3.0, 0.0]),
    }
    normalized = l2_normalized_embeddings(embeddings, ["A", "B", "TEST"])
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1.0)
    model, prediction = fit_genepert(
        embeddings,
        ["A", "B"],
        means,
        ["TEST"],
        alpha=10.0,
    )
    assert model.alpha == 10.0
    assert prediction.shape == (1, 2)
    assert np.isfinite(prediction).all()


def test_esm2_generator_reproduces_longest_canonical_sequence_and_atomic_cache(tmp_path: Path) -> None:
    canonical = tmp_path / "canonical.tsv"
    canonical.write_text(
        "ENSG1\tENST1\tEnsembl Canonical\nENSG2\tENST2\tEnsembl Canonical\nENSG3\tENST3\tnot canonical\n"
    )
    peptides = tmp_path / "peptides.fa"
    peptides.write_text(
        ">p1 transcript:ENST1 gene_symbol:GENE\nAAA\n"
        ">p2 transcript:ENST2 gene_symbol:GENE\nAAAAA\n"
        ">p3 transcript:ENST3 gene_symbol:OTHER\nCCCC\n"
    )
    assert select_miller_sequences(canonical, peptides) == {"GENE": "AAAAA"}
    assert target_sha256(["B", "A"]) == target_sha256(["A", "B"])

    cache = tmp_path / "embedding.npy"
    expected = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    _atomic_numpy(expected, cache)
    np.testing.assert_array_equal(_load_cached(cache, expected_dimension=3), expected)
    assert _load_cached(cache, expected_dimension=2) is None


def test_txpert_shared_view_leak_free_centroids_and_checkpoint_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tomllib.loads((ROOT / "configs" / "models" / "txpert-public.toml").read_text())
    assert manifest["capability"] == "point"
    assert manifest["input"]["space"] == "normalize_total_10000_log1p"
    assert manifest["output"]["space"] == "normalize_total_10000_log1p"
    assert manifest["output"]["evaluation_transform"] == "identity"
    assert manifest["training"]["checkpoint_every_n_epochs"] == 1

    ckpt_kwargs = checkpoint_callback_kwargs(tmp_path)
    assert ckpt_kwargs["every_n_epochs"] == 1
    assert ckpt_kwargs["monitor"] == "val_pearson_delta"
    assert ckpt_kwargs["mode"] == "max"
    assert ckpt_kwargs["save_top_k"] == 1

    counts = np.asarray([[1.0, 3.0], [2.0, 2.0]], dtype=np.float32)
    shared = np.log1p(counts * 2_500.0)
    legacy_4k = np.log1p(np.expm1(shared) * 0.4).astype(np.float32)
    prediction = AnnData(X=legacy_4k, obs={"perturbation": ["A", "B"]})
    restored = apply_prediction_evaluation_transform(prediction, "renormalize-log1p-to-10000")
    np.testing.assert_allclose(restored.X, shared, rtol=1e-5)

    annotated = AnnData(
        X=sp.csr_matrix(
            np.asarray(
                [
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [1.0, 2.0],
                    [10.0, 20.0],
                    [5.0, 6.0],
                    [7.0, 8.0],
                    [999.0, 999.0],
                    [888.0, 888.0],
                ],
                dtype=np.float32,
            )
        ),
        obs=pd.DataFrame(
            {
                "perturbation": ["control", "control", "control", "control", "A", "B", "C", "C"],
                "is_control": [True, True, True, True, False, False, False, False],
                "batch": ["b1", "b1", "b1", "b2", "b1", "b1", "b2", "b2"],
            },
            index=[f"cell-{i}" for i in range(8)],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    txpert_annotations(annotated)
    assert annotated.obs["condition"].tolist()[:5] == ["ctrl", "ctrl", "ctrl", "ctrl", "A+ctrl"]
    assert annotated.obs["condition_name"].tolist()[4] == "K562_A+ctrl_1+1"
    assert annotated.obs["control"].tolist()[:5] == [1, 1, 1, 1, 0]

    fold = {"train": ["A"], "val": ["B"], "test": ["C"]}
    train, validation, controls, development = split_txpert_data(annotated, fold)
    assert set(train.obs["perturbation"]) == {"A"}
    assert set(validation.obs["perturbation"]) == {"B"}
    assert set(controls.obs["perturbation"]) == {"control"}
    assert "C" not in set(development.obs["perturbation"])

    means, weights, cell_lines, batches = build_control_batch_queries(controls)
    assert batches == ["b1", "b2"]
    assert cell_lines == ["K562", "K562"]
    np.testing.assert_allclose(weights, [0.75, 0.25])
    np.testing.assert_allclose(means, [[5.0 / 3.0, 8.0 / 3.0], [10.0, 20.0]], rtol=1e-6)

    class FakeTensor:
        def __init__(self, array: np.ndarray) -> None:
            self.array = np.asarray(array, dtype=np.float32)

        def detach(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.array

    class FakeInferenceMode:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    fake_torch = ModuleType("torch")
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.as_tensor = lambda arr, dtype=None, device=None: FakeTensor(arr)  # type: ignore[attr-defined]
    fake_torch.zeros = lambda shape, dtype=None, device=None: FakeTensor(np.zeros(shape, dtype=np.float32))  # type: ignore[attr-defined]
    fake_torch.inference_mode = FakeInferenceMode  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    class FakeTxPertPredictor:
        def eval(self) -> None:
            return None

        def to(self, _device: str) -> None:
            return None

        def sample_inference(self, cntr: FakeTensor, pert_idxs: list[list[int]], _p: FakeTensor, _ct: list[str]):
            shift = np.asarray([[float(idx[0] + 1), float(2 * (idx[0] + 1))] for idx in pert_idxs], dtype=np.float32)
            return FakeTensor(cntr.array + shift)

    pert2id = {"A": 0, "B": 1, "C": 2, "ctrl": 3}
    centroids = predict_test_centroids(
        FakeTxPertPredictor(),
        controls,
        ["C"],
        pert2id,
        device="cpu",
        batch_size=1,
    )
    assert centroids.shape == (1, 2)
    assert centroids.obs["perturbation"].tolist() == ["C"]
    expected_centroid = 0.75 * (means[0] + np.array([3.0, 6.0])) + 0.25 * (means[1] + np.array([3.0, 6.0]))
    np.testing.assert_allclose(centroids.X[0], expected_centroid, rtol=1e-6)

    # Corrupting held-out test treated cells (batch and expression) cannot alter TxPert splits or centroids.
    corrupted = annotated.copy()
    test_mask = corrupted.obs["perturbation"] == "C"
    corrupted.obs.loc[test_mask, "batch"] = "b1"
    _, _, controls_after, development_after = split_txpert_data(corrupted, fold)
    centroids_after = predict_test_centroids(
        FakeTxPertPredictor(),
        controls_after,
        ["C"],
        pert2id,
        device="cpu",
        batch_size=2,
    )
    np.testing.assert_allclose(development_after.X.toarray(), development.X.toarray())
    np.testing.assert_allclose(centroids_after.X, centroids.X, rtol=1e-6)


def test_txpert_caches_exact_batch_matched_average_controls() -> None:
    dataset = SimpleNamespace(
        match_cntr=True,
        avg_cntr=True,
        treatment_cell_types=pd.Series(["K562", "K562", "K562"]),
        treatment_cell_batches=pd.Series(["batch-1", "batch-1", "batch-2"]),
        control_ct_batch_indices={
            "K562": {
                "batch-1": np.asarray([0, 1]),
                "batch-2": np.asarray([2]),
            }
        },
        control_data=np.asarray([[1.0, 3.0], [3.0, 5.0], [7.0, 9.0]]),
    )

    cache_matched_average_controls(dataset)
    first = dataset._get_control_data(0)
    repeated = dataset._get_control_data(1)
    second_batch = dataset._get_control_data(2)

    assert first is repeated
    np.testing.assert_array_equal(first, [2.0, 4.0])
    np.testing.assert_array_equal(second_batch, [7.0, 9.0])
    assert len(dataset._matched_average_control_cache) == 2


def test_cellflow_prediction_uses_one_fixed_batch_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    preprocessing = ModuleType("cellflow.preprocessing")
    preprocessing.project_pca = lambda adata, ref_adata: adata.obsm.__setitem__(  # type: ignore[attr-defined]
        "X_pca", np.asarray(adata.X)
    )
    cellflow = ModuleType("cellflow")
    cellflow.preprocessing = preprocessing  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "cellflow", cellflow)
    monkeypatch.setitem(__import__("sys").modules, "cellflow.preprocessing", preprocessing)

    controls = AnnData(
        X=np.ones((4, 2), dtype=np.float32),
        obs=pd.DataFrame(index=[f"control-{index}" for index in range(4)]),
        var=pd.DataFrame(index=["g1", "g2"]),
    )
    truth = AnnData(
        X=np.ones((5, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"perturbation": ["G1", "G1", "G2", "G2", "G2"]},
            index=[f"truth-{index}" for index in range(5)],
        ),
        var=controls.var.copy(),
    )
    reference = controls.copy()
    reference.varm["PCs"] = np.eye(2, dtype=np.float32)
    reference.varm["X_mean"] = np.zeros((2, 1), dtype=np.float32)

    class FakeModel:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def predict(self, *, adata, sample_rep, condition_id_key, covariate_data):
            self.batch_sizes.append(adata.n_obs)
            target = str(covariate_data.iloc[0]["condition"])
            return {target: np.zeros((adata.n_obs, 2), dtype=np.float32)}

    model = FakeModel()
    result = predict_populations(model, controls, truth, ["G1", "G2"], reference, seed=42)

    assert model.batch_sizes == [3, 3]
    assert result.obs["perturbation"].value_counts().to_dict() == {"G2": 3, "G1": 2}


def test_cellflow_embeddings_annotations_and_frozen_split(tmp_path: Path) -> None:
    embedding_path = tmp_path / "esm2.pickle"
    with embedding_path.open("wb") as stream:
        pickle.dump(
            {
                "A": np.asarray([3.0, 4.0], dtype=np.float32),
                "B": np.asarray([5.0, 12.0], dtype=np.float32),
            },
            stream,
        )
    embeddings = load_cellflow_embeddings(embedding_path, ["A", "B"])
    np.testing.assert_array_equal(embeddings["control"], np.zeros(2, dtype=np.float32))

    data = AnnData(
        X=sp.csr_matrix(np.eye(8, dtype=np.float32)),
        obs={
            "perturbation": ["control", "control", "control", "control", "A", "A", "B", "B"],
            "is_control": [True, True, True, True, False, False, False, False],
        },
    )
    annotate_cellflow(data, embeddings)
    assert data.obs["condition"].tolist()[:5] == ["control"] * 4 + ["A"]
    assert data.obs["gene_target_2"].unique().tolist() == ["control"]
    assert data.uns["gene_embeddings"]["A"].tolist() == [3.0, 4.0]

    fold = {"train": ["A"], "val": ["B"], "test": []}
    train, validation, test_controls = split_cellflow_data(
        data,
        fold,
        seed=42,
        n_control_train=2,
        n_control_val=1,
        n_control_test=3,
        development_pool="train",
    )
    assert train.obs["condition"].value_counts().to_dict() == {"control": 2, "A": 2}
    assert validation.obs["condition"].value_counts().to_dict() == {"B": 2, "control": 1}
    assert test_controls.n_obs == 3
    assert test_controls.obs["is_control"].all()


def _cellflow_split_fixture() -> AnnData:
    perturbations = ["control"] * 12 + ["A"] * 3 + ["B"] * 2 + ["C"] * 2
    return AnnData(
        X=sp.csr_matrix(np.eye(len(perturbations), dtype=np.float32)),
        obs=pd.DataFrame(
            {
                "perturbation": perturbations,
                "is_control": [label == "control" for label in perturbations],
            },
            index=[f"cell-{index}" for index in range(len(perturbations))],
        ),
    )


def test_cellflow_fits_full_development_pool_with_unchanged_control_subsamples() -> None:
    data = _cellflow_split_fixture()
    fold = {"train": ["A"], "val": ["B"], "test": ["C"]}
    sizes = {"n_control_train": 4, "n_control_val": 2, "n_control_test": 3}

    default_train, _, default_test = split_cellflow_data(data, fold, seed=7, **sizes)
    train_only, _, train_only_test = split_cellflow_data(data, fold, seed=7, development_pool="train", **sizes)

    assert default_train.obs["perturbation"].value_counts().to_dict() == {"control": 4, "A": 3, "B": 2}
    assert train_only.obs["perturbation"].value_counts().to_dict() == {"control": 4, "A": 3}
    assert "C" not in set(default_train.obs["perturbation"])
    control_names = default_train.obs_names[default_train.obs["is_control"].to_numpy()]
    assert control_names.tolist() == train_only.obs_names[train_only.obs["is_control"].to_numpy()].tolist()
    assert default_test.obs_names.tolist() == train_only_test.obs_names.tolist()
    with pytest.raises(ValueError, match="unknown CellFlow development pool"):
        split_cellflow_data(data, fold, seed=7, development_pool="validation", **sizes)


@pytest.mark.parametrize(
    ("arguments", "pool", "usage_fragment"),
    [
        ([], "train-plus-validation", "fitted as training perturbations"),
        (["--development-pool", "train"], "train", "metrics at training end"),
    ],
)
def test_cellflow_records_development_pool_in_resolved_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arguments: list[str],
    pool: str,
    usage_fragment: str,
) -> None:
    import sys

    import models.cellflow.train_predict as cellflow_adapter

    cellflow = ModuleType("cellflow")
    model_module = ModuleType("cellflow.model")
    model_module.CellFlow = object  # type: ignore[attr-defined]
    preprocessing = ModuleType("cellflow.preprocessing")
    preprocessing.centered_pca = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    preprocessing.project_pca = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    for name, module in {
        "cellflow": cellflow,
        "cellflow.model": model_module,
        "cellflow.preprocessing": preprocessing,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    captured: dict = {}

    def begin_run(args, **kwargs):
        captured.update(kwargs["configuration"])
        return SimpleNamespace(skipped=True, handle=SimpleNamespace(directory=tmp_path))

    monkeypatch.setattr(cellflow_adapter, "begin_population_model_run", begin_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_predict.py", "--embedding-path", str(tmp_path / "esm2.pickle"), *arguments],
    )
    cellflow_adapter.main()

    assert captured["development_pool"] == pool
    assert usage_fragment in captured["validation_usage"]
    assert captured["num_iterations"] == 200_000
    assert captured["n_control_cells_val"] == 256


def test_sams_vae_s_uses_joint_conditions_and_frozen_context_partitions() -> None:
    data = AnnData(
        X=sp.csr_matrix(np.arange(36, dtype=np.float32).reshape(9, 4)),
        obs={
            "model_perturbation": ["control", "A", "B", "control", "A", "B", "control", "A", "B"],
            "context": ["train-a", "train-a", "train-a", "train-b", "train-b", "train-b", "test", "test", "test"],
        },
        var=pd.DataFrame(index=["g1", "g2", "g3", "g4"]),
    )
    split = {
        "contexts": ["train-a", "train-b", "test"],
        "validation_conditions": ["B"],
        "folds": [{"test_context": "test", "train_contexts": ["train-a", "train-b"]}],
    }
    development, validation = context_split_masks(data, split, 0)
    assert development.tolist() == [True, True, False, True, True, True, True, False, False]
    assert validation.tolist() == [False, False, True, False, False, False, False, False, False]

    expression, perturbations, covariates = encoded_arrays(
        data,
        development,
        conditions=["A", "B"],
        contexts=["test", "train-a", "train-b"],
        perturbation_key="model_perturbation",
        context_key="context",
    )
    assert expression.shape == (6, 4)
    np.testing.assert_array_equal(perturbations, [[0, 0], [1, 0], [0, 0], [1, 0], [0, 1], [0, 0]])
    np.testing.assert_array_equal(
        covariates,
        [[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1], [1, 0, 0]],
    )
    assert (perturbations.sum(axis=0) > 0).all()


def test_dataset_manifests_pin_sources_and_reference_outputs() -> None:
    assert {path.stem for path in MANIFEST_ROOT.glob("*.toml")} == DATASET_IDS
    for dataset_id in DATASET_IDS:
        manifest = load_manifest(dataset_id)
        assert manifest["schema_version"] == 1
        assert manifest["contract"]["x"] == "raw_counts"
        assert len(manifest["reference_output"]["sha256"]) == 64
        assert manifest["reference_output"]["n_obs"] > 0
        assert manifest["reference_output"]["n_vars"] > 0
        for artifact in source_artifacts(manifest):
            assert artifact["url"].startswith("https://")
            assert artifact["size_bytes"] > 0
            assert len(artifact["checksum"]) in {32, 64}


def test_cell_cycle_reference_is_pinned() -> None:
    path = ROOT / "data" / "references" / "regev_lab_cell_cycle_genes.csv"
    assert file_checksum(path) == CELL_CYCLE_SHA256


def test_context_transfer_cohorts_are_frozen_and_internally_consistent() -> None:
    genetic = json.loads((ROOT / "configs" / "experiments" / "replogle-nadig-four-context-50-cell.json").read_text())
    assert genetic["n_perturbations"] == len(genetic["perturbations"]) == 480
    assert genetic["perturbations"] == sorted(set(genetic["perturbations"]))
    assert genetic["n_test_populations"] == len(genetic["contexts"]) * genetic["n_perturbations"]
    assert len(genetic["folds"]) == len(genetic["contexts"]) == 4
    assert genetic["minimum_treated_cells_per_context"] == 50
    assert genetic["training_seeds"] == [42]
    assert genetic["prediction_population_policy"] == {
        "mode": "match-observed",
        "control_sampling": "with-replacement-if-needed",
    }
    assert len(genetic["validation_conditions"]) == 48
    assert set(genetic["validation_conditions"]) <= set(genetic["perturbations"])
    assert all(len(expected_test_conditions(genetic, fold["id"], "population")) == 480 for fold in genetic["folds"])

    chemical = json.loads((ROOT / "configs" / "experiments" / "sciplex3-nine-drug-context-transfer.json").read_text())
    assert chemical["n_drugs"] == len(chemical["drugs"]) == 9
    assert chemical["time_hours"] == 24
    assert chemical["gene_panel"]["outcome_informed"] is True
    assert chemical["n_point_conditions"] == len(chemical["drugs"]) * len(chemical["doses"]) == 36
    assert chemical["n_population_conditions"] == 33
    assert chemical["population_minimum_cells_per_context"] == 50
    assert chemical["training_seeds"] == [42]
    assert "sams-vae-s" in chemical["models"]
    assert chemical["prediction_population_policy"] == {
        "mode": "match-observed",
        "control_sampling": "with-replacement-if-needed",
    }
    assert len(chemical["population_exclusions"]) == 3
    assert len(chemical["folds"]) == len(chemical["contexts"]) == 3
    assert len(chemical["validation_conditions"]) == 4
    assert set(chemical["validation_conditions"]) <= set(model_conditions(chemical, capability="point"))
    for fold in chemical["folds"]:
        assert len(expected_test_conditions(chemical, fold["id"], "point")) == 36
        assert len(expected_test_conditions(chemical, fold["id"], "population")) == 33


def test_gwps_retired_experiment_is_frozen_and_reconstructable() -> None:
    experiment = json.loads(
        (
            ROOT / "configs" / "experiments" / "replogle-weissman-2022-k562-gwps-perturbation-generalization.json"
        ).read_text()
    )
    assert experiment["role"] == "retired-exploratory"
    assert experiment["training_seeds"] == [42, 43, 44]
    assert experiment["gene_panel"] == {"strategy": "all-measured-genes", "n_genes": 8248}
    assert experiment["model_view_preparation"] == {
        "cell_selection": "all-cells-for-frozen-targets-plus-all-controls",
        "reapply_generic_qc_filters": False,
        "miller_mean_cell_downsampling": False,
        "gene_selection": "all-measured-genes",
        "normalization": "normalize-total-10000-log1p",
        "raw_counts_remain_immutable": True,
    }
    assert experiment["n_perturbations"] == len(experiment["perturbations"]) == 6935
    assert experiment["perturbations"] == sorted(set(experiment["perturbations"]))
    assert experiment["eligibility"]["n_targets_shared"] == 6935
    assert experiment["development_pool_policy"]["test_targets_never_available_to_models"]
    assert experiment["development_pool_policy"]["fixed_budget_and_training_free_methods_may_use_train_plus_validation"]
    assert experiment["model_development_usage"]["tabicl"] == {
        "in_context_examples": "train-plus-validation",
        "selection": "none-equal-modality-fusion",
        "early_stopping": False,
        "gradient_training": False,
    }
    assert experiment["model_development_usage"]["gears"]["selection"] == ("best-validation-checkpoint")

    folds = kfold_gene_splits(
        experiment["perturbations"],
        n_folds=experiment["split"]["n_folds"],
        seed=experiment["split"]["seed"],
        rotate_validation=False,
    )
    payload = json.dumps(folds, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == experiment["split"]["folds_sha256"]
    assert [len(fold["train"]) for fold in folds] == experiment["split"]["training_targets_per_fold"]
    assert [len(fold["val"]) for fold in folds] == experiment["split"]["validation_targets_per_fold"]
    assert [len(fold["test"]) for fold in folds] == experiment["split"]["test_targets_per_fold"]

    tabicl = to_tabicl_custom_split(folds[0])
    assert tabicl["val"] == []
    assert set(tabicl["train"]) == {*folds[0]["train"], *folds[0]["val"], "control"}
    assert tabicl["test"] == folds[0]["test"]
    assert set(tabicl["train"]).isdisjoint(tabicl["test"])

    validation = json.loads(
        (ROOT / "configs" / "experiments" / "replogle-weissman-2022-k562-gwps-metadata-validation.json").read_text()
    )
    assert validation["input_sha256"] == experiment["canonical_input"]["sha256"]
    assert validation["shape"] == [
        experiment["canonical_input"]["n_obs"],
        experiment["canonical_input"]["n_vars"],
    ]
    assert validation["n_frozen_targets"] == experiment["n_perturbations"]
    assert validation["n_targets_at_minimum"] == experiment["eligibility"]["n_targets_at_least_50_cells"]
    assert (
        validation["n_measured_targets_at_minimum"] == experiment["eligibility"]["n_targets_measured_at_least_50_cells"]
    )
    assert validation["status"] == "valid"


def test_essential_primary_experiment_freezes_expanded_panel_cohort() -> None:
    experiment = json.loads(
        (
            ROOT / "configs" / "experiments" / "replogle-weissman-2022-k562-essential-perturbation-generalization.json"
        ).read_text()
    )
    assert experiment["role"] == "primary"
    assert experiment["status"] == "inputs-materialized-runtime-gates-passed"
    assert experiment["training_seeds"] == [42]
    assert experiment["gene_panel"] == {"strategy": "all-measured-genes", "n_genes": 8563}
    assert experiment["models"] == [
        "gears",
        "presage",
        "scgpt",
        "sclambda",
        "tabicl",
        "txpert-public",
        "genepert",
        "fmlp-genept",
        "fmlp-esm2",
        "cellflow",
    ]
    assert experiment["new_model_runtime_gates"] == {
        "status": "passed",
        "representative_fold": 0,
        "maximum_projected_gpu_hours_per_fold": 24,
        "models": ["txpert-public", "genepert", "fmlp-genept", "fmlp-esm2", "cellflow"],
    }
    assert experiment["n_perturbations"] == len(experiment["perturbations"]) == 1352
    assert experiment["perturbations"] == sorted(set(experiment["perturbations"]))
    assert all(experiment["cohort_freeze_requirements"].values())
    assert experiment["model_view_artifact"] == {
        "path": "models/data/replogle-weissman-2022-k562-essential/raw.h5ad",
        "sha256": "673ed91b5ad7bd04b16422a1273ed2e095d5670acefa130c414df9efdc97b70a",
        "size_bytes": 5728456037,
        "n_obs": 198346,
        "n_vars": 8563,
        "n_control_cells": 10688,
        "n_treated_cells": 187658,
        "n_perturbations": 1352,
        "expression_space": "normalize-total-10000-log1p",
        "materialized_at": "2026-11-14T15:20:56+01:00",
    }

    folds = kfold_gene_splits(experiment["perturbations"], n_folds=5, seed=42)
    payload = json.dumps(folds, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == experiment["split"]["folds_sha256"]
    assert [len(fold["test"]) for fold in folds] == experiment["split"]["test_targets_per_fold"]

    audit_path = ROOT / experiment["coverage_audit"]["path"]
    audit = json.loads(audit_path.read_text())
    assert file_checksum(audit_path) == experiment["coverage_audit"]["sha256"]
    assert audit["counts"]["preliminary_gears_genept_common"] == 1574
    assert audit["counts"]["txpert_public_supported_in_preliminary"] == 1574
    assert audit["counts"]["final_common_targets"] == 1352
    assert audit["final_targets"] == experiment["perturbations"]
    assert audit["retention_fraction_of_preliminary"] > 0.85

    validation_path = ROOT / experiment["metadata_validation"]["path"]
    validation = json.loads(validation_path.read_text())
    assert file_checksum(validation_path) == experiment["metadata_validation"]["sha256"]
    assert validation["input_sha256"] == experiment["canonical_input"]["sha256"]
    assert validation["n_frozen_targets"] == experiment["n_perturbations"]
    assert validation["n_frozen_targeted_cells"] == experiment["eligibility"]["final_targeted_cells"]
    assert validation["all_frozen_targets_measured"]
    assert validation["status"] == "valid"

    state = tomllib.loads((ROOT / "configs" / "models" / "state.toml").read_text())
    assert state["tasks"] == ["leave-one-context-out"]


def test_feature_coverage_audit_intersects_every_required_reference(tmp_path: Path) -> None:
    data = AnnData(
        X=np.ones((6, 3), dtype=np.float32),
        obs=pd.DataFrame(
            {
                "perturbation": ["control", "A", "A", "B", "B", "C"],
                "is_control": [True, False, False, False, False, False],
            },
            index=[f"cell-{index}" for index in range(6)],
        ),
        var=pd.DataFrame(index=["A", "B", "C"]),
    )
    input_path = tmp_path / "adata.h5ad"
    data.write_h5ad(input_path)

    references = {
        "gene2go": {"A": [1], "B": [1], "C": [1]},
        "genept": {"A": [1], "B": [1]},
    }
    paths = {}
    for name, value in references.items():
        path = tmp_path / f"{name}.pkl"
        path.write_bytes(pickle.dumps(value))
        paths[name] = path
    txpert_path = tmp_path / "txpert.csv"
    pd.DataFrame({"0": ["A", "B", "C"]}).to_csv(txpert_path)
    esm2_canonical_path = tmp_path / "canonical.tsv"
    esm2_canonical_path.write_text(
        "ENSGA\tENSTA\tEnsembl Canonical\nENSGB\tENSTB\tEnsembl Canonical\nENSGC\tENSTC\tEnsembl Canonical\n"
    )
    esm2_fasta_path = tmp_path / "proteins.fa"
    esm2_fasta_path.write_text(
        ">protein-a transcript:ENSTA gene_symbol:A\nAAAA\n"
        ">protein-b transcript:ENSTB gene_symbol:B\n" + "A" * 1_025 + "\n"
        ">protein-c transcript:ENSTC gene_symbol:C\nCCCC\n"
    )

    report = audit_feature_coverage(
        input_path=input_path,
        gene2go_path=paths["gene2go"],
        genept_path=paths["genept"],
        esm2_canonical_path=esm2_canonical_path,
        esm2_peptide_fasta_path=esm2_fasta_path,
        txpert_gene_set_path=txpert_path,
        minimum_cells=2,
    )

    assert report["counts"]["preliminary_gears_genept_common"] == 2
    assert report["counts"]["final_common_targets"] == 1
    assert report["missing_from_esm2"] == ["B"]
    assert report["missing_from_txpert_public"] == []
    assert report["final_targets"] == ["A"]


def test_perturbation_baselines_validate_native_fold_and_predict_test_conditions() -> None:
    fold = {
        "train": ["ctrl", "G1+ctrl", "G2+ctrl"],
        "val": ["G3+ctrl"],
        "test": ["G4+ctrl"],
    }
    validate_fold_conversion(
        fold,
        {"train": ["G1", "G2"], "val": ["G3"], "test": ["G4"]},
    )
    with pytest.raises(ValueError, match="test split differs"):
        validate_fold_conversion(
            fold,
            {"train": ["G1", "G2"], "val": ["G3"], "test": ["G5"]},
        )

    perturbations = [
        "control",
        "control",
        "G1",
        "G1",
        "G2",
        "G2",
        "G3",
        "G3",
        "G4",
        "G4",
    ]
    data = AnnData(
        X=np.arange(1, 41, dtype=np.float32).reshape(10, 4),
        obs=pd.DataFrame(
            {"perturbation": perturbations},
            index=[f"cell-{index}" for index in range(10)],
        ),
        var=pd.DataFrame(index=["G1", "G2", "G3", "G4"]),
    )
    for model in ["no-change", "fold-mean", "linear"]:
        prediction = predict_perturbation_baseline(model, data, fold, pca_dim=2)
        assert prediction.shape == (1, 4)
        assert prediction.obs["perturbation"].tolist() == ["G4"]
        assert prediction.var_names.tolist() == data.var_names.tolist()
        assert np.isfinite(prediction.X).all()
    np.testing.assert_allclose(
        predict_perturbation_baseline("fold-mean", data, fold).X,
        np.array([[19.0, 20.0, 21.0, 22.0]], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="halves are required"):
        predict_perturbation_baseline("interpolated-technical-duplicate", data, fold)


def test_sclambda_scalability_helpers_match_conditionwise_embedding_and_means() -> None:
    conditions = np.array(["ctrl", "G1+ctrl", "G2+ctrl", "G1+ctrl"])
    embeddings = {
        "ctrl": np.zeros(3, dtype=np.float32),
        "G1": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "G2": np.array([4.0, 5.0, 6.0], dtype=np.float32),
    }
    unique, inverse, table = build_condition_embedding_table(conditions, embeddings)
    by_condition = dict(zip(unique, table, strict=True))
    np.testing.assert_allclose(by_condition["ctrl"], embeddings["ctrl"])
    np.testing.assert_allclose(by_condition["G1+ctrl"], embeddings["G1"])
    np.testing.assert_allclose(by_condition["G2+ctrl"], embeddings["G2"])
    np.testing.assert_allclose(
        table[inverse], np.vstack([embeddings["ctrl"], embeddings["G1"], embeddings["G2"], embeddings["G1"]])
    )

    expression = sp.csr_matrix(
        np.array(
            [
                [1.0, 3.0],
                [5.0, 7.0],
                [9.0, 11.0],
                [13.0, 15.0],
            ],
            dtype=np.float32,
        )
    )
    means = selected_centered_condition_means(
        expression,
        inverse,
        unique,
        np.array(["G1+ctrl", "G2+ctrl"]),
        np.array([1.0, 3.0], dtype=np.float32),
    )
    np.testing.assert_allclose(means["G1+ctrl"], [8.0, 8.0])
    np.testing.assert_allclose(means["G2+ctrl"], [8.0, 8.0])


def test_tabicl_initializes_with_frozen_validation_before_using_merged_pool(
    tmp_path: Path,
) -> None:
    validation_split = tmp_path / "fold_presage.json"
    model_split = tmp_path / "fold_tabicl.json"
    validation_split.write_text(json.dumps({"train": ["G1", "control"], "val": ["G2"], "test": ["G3"]}))
    model_split.write_text(json.dumps({"train": ["G1", "G2", "control"], "val": [], "test": ["G3"]}))

    class FakeDataModule:
        split_json_path = ""
        initialized_from: Path | None = None

        def setup(self) -> None:
            path = Path(self.split_json_path)
            assert json.loads(path.read_text())["val"]
            self.initialized_from = path

    datamodule = FakeDataModule()
    initialize_with_nonempty_validation(
        datamodule,
        validation_split_path=validation_split,
        model_split_path=model_split,
    )

    assert datamodule.initialized_from == validation_split
    assert Path(datamodule.split_json_path) == model_split


def test_tabicl_prediction_only_fit_skips_and_restores_upstream_evaluation() -> None:
    def forbidden_degs(**_kwargs):
        raise AssertionError("TabICLv2 prediction-only runs must not compute PRESAGE DEGs")

    def forbidden_evaluator(**_kwargs):
        raise AssertionError("TabICLv2 prediction-only runs must not build the PRESAGE evaluator")

    upstream = SimpleNamespace(
        compute_or_load_presage_degs=forbidden_degs,
        _build_presage_evaluator=forbidden_evaluator,
    )

    class FakeModel:
        def fit(self, **kwargs):
            assert upstream.compute_or_load_presage_degs(adata=object()) == {}
            evaluator, train_keys, train_targets = upstream._build_presage_evaluator(adata=object())
            assert evaluator.evaluate_split(object(), test=True) == ({}, {})
            assert train_keys is None
            assert train_targets is None
            return kwargs

    result = fit_prediction_only(
        FakeModel(),
        upstream_module=upstream,
        output_dir="checkpoint-dir",
        datamodule="datamodule",
    )

    assert result == {"output_dir": "checkpoint-dir", "datamodule": "datamodule"}
    assert upstream.compute_or_load_presage_degs is forbidden_degs
    assert upstream._build_presage_evaluator is forbidden_evaluator


def test_scgpt_registers_newer_anndata_null_encoding_for_its_pinned_reader() -> None:
    import h5py
    from anndata._io import specs

    key = (h5py.Dataset, specs.IOSpec("null", "0.1.0"), frozenset())
    previous = specs._REGISTRY.read.pop(key, None)
    try:
        assert register_null_encoding_reader()
        assert specs._REGISTRY.read[key](object(), _reader=object()) is None
        assert not register_null_encoding_reader()
    finally:
        specs._REGISTRY.read.pop(key, None)
        if previous is not None:
            specs._REGISTRY.read[key] = previous


def test_harmonize_scperturb_preserves_raw_counts_and_standardizes_obs() -> None:
    obs = pd.DataFrame(
        {
            "batch": ["b1", "b1"],
            "gene": ["non-targeting", "G1"],
            "gene_id": ["", "ENSG1"],
            "guide_id": ["ctrl", "guide-1"],
        },
        index=["cell-1", "cell-2"],
    )
    source = AnnData(
        X=sp.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    result = harmonize_scperturb(source)
    assert_raw_counts(result.X)
    assert result.obs["perturbation"].astype(str).tolist() == ["non-targeting", "G1"]
    assert result.obs["is_control"].tolist() == [True, False]
    assert result.obs["guide_target"].astype(str).tolist() == ["non-targeting", "G1"]
    assert result.obs["n_guides"].tolist() == [1, 1]


def test_prepare_canonical_raw_accepts_explicit_source_annotation_fields() -> None:
    source = AnnData(
        X=sp.csr_matrix(
            np.array(
                [
                    [1, 1],
                    [2, 1],
                    [1, 3],
                    [4, 1],
                ],
                dtype=np.int32,
            )
        ),
        obs=pd.DataFrame(
            {
                "target_gene": ["non-targeting", "non-targeting", "G1", "G2"],
                "control_class": ["non-targeting", "non-targeting", "targeted", "targeted"],
            },
            index=["control-1", "control-2", "g1", "g2"],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    labels, controls = canonical_annotations(
        source.obs,
        perturbation_key="target_gene",
        control_key="control_class",
        control_value="non-targeting",
    )
    assert labels.tolist() == ["control", "control", "G1", "G2"]
    assert controls.tolist() == [True, True, False, False]

    result = prepare_canonical_raw(
        source,
        min_genes=1,
        min_cells=1,
        perturbation_key="target_gene",
        control_key="control_class",
        control_value="non-targeting",
    )
    assert result.obs["perturbation"].tolist() == ["control", "control", "G1", "G2"]
    assert result.obs["is_control"].tolist() == [True, True, False, False]
    assert result.uns["log1p"] == {}
    np.testing.assert_allclose(np.expm1(result.X.toarray()).sum(axis=1), 10_000, rtol=1e-5)


def test_metadata_only_validation_checks_frozen_cohort_without_reading_expression() -> None:
    source = AnnData(
        X=sp.csr_matrix(np.ones((6, 2), dtype=np.int32)),
        obs=pd.DataFrame(
            {
                "target_gene": ["non-targeting", "non-targeting", "G1", "G1", "G2", "G2"],
                "control_class": [
                    "non-targeting",
                    "non-targeting",
                    "targeted",
                    "targeted",
                    "targeted",
                    "targeted",
                ],
            },
            index=[f"cell-{index}" for index in range(6)],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    experiment = {
        "dataset": "example",
        "canonical_input": {"n_obs": 6, "n_vars": 2},
        "minimum_treated_cells_per_perturbation": 2,
        "perturbations": ["G1", "G2"],
        "eligibility": {"observed_perturbations": 4},
    }
    report = validate_frozen_experiment_metadata(
        source,
        experiment,
        perturbation_key="target_gene",
        control_key="control_class",
        control_value="non-targeting",
    )
    assert report == {
        "dataset": "example",
        "shape": [6, 2],
        "source_fields": {
            "perturbation_key": "target_gene",
            "control_key": "control_class",
            "control_value": "non-targeting",
        },
        "n_control_cells": 2,
        "n_targeted_cells": 4,
        "n_source_targets": 2,
        "n_targets_at_minimum": 2,
        "n_measured_targets_at_minimum": 2,
        "n_frozen_targets": 2,
        "n_frozen_targeted_cells": 4,
        "frozen_cells_minimum": 2,
        "frozen_cells_median": 2.0,
        "frozen_cells_maximum": 2,
        "all_frozen_targets_measured": True,
        "minimum_cells_requirement": 2,
        "status": "valid",
    }

    materialized = prepare_frozen_experiment_raw(
        source,
        {
            **experiment,
            "gene_panel": {"strategy": "all-measured-genes", "n_genes": 2},
        },
        perturbation_key="target_gene",
        control_key="control_class",
        control_value="non-targeting",
    )
    assert materialized.shape == (6, 2)
    assert materialized.obs["perturbation"].tolist() == [
        "control",
        "control",
        "G1",
        "G1",
        "G2",
        "G2",
    ]
    assert materialized.obs["is_control"].tolist() == [True, True, False, False, False, False]
    assert materialized.uns["log1p"] == {}
    np.testing.assert_allclose(
        np.expm1(materialized.X.toarray()).sum(axis=1),
        10_000,
        rtol=1e-5,
    )


def test_merge_disambiguated_gene_names_sums_duplicate_symbol_columns() -> None:
    source = AnnData(
        X=sp.csr_matrix(np.array([[1, 2, 4]], dtype=np.float32)),
        obs=pd.DataFrame(index=["cell"]),
        var=pd.DataFrame(index=["G1_ENSG1", "G1_ENSG2", "G2"]),
    )
    result = merge_disambiguated_gene_names(source)
    assert result.var_names.tolist() == ["G1", "G2"]
    assert result.X.toarray().tolist() == [[3.0, 4.0]]
    assert result.var["n_merged"].tolist() == [2, 1]

    singleton = AnnData(
        X=sp.csr_matrix(np.array([[100, 100, 5]], dtype=np.int8)),
        obs=pd.DataFrame(index=["cell"]),
        var=pd.DataFrame(index=["G1_ENSG000001.4", "G1_ENSG000002.1", "G2_ENSG000003"]),
    )
    merged_singleton = merge_disambiguated_gene_names(singleton)
    assert merged_singleton.var_names.tolist() == ["G1", "G2"]
    assert merged_singleton.X.toarray().tolist() == [[200, 5]]
    assert merged_singleton.var["n_merged"].tolist() == [2, 1]


def test_add_crispri_residual_expression_guards_zero_control_mean() -> None:
    adata = AnnData(
        X=sp.csr_matrix(
            np.array(
                [
                    [0.0, 4.0],
                    [0.0, 6.0],
                    [0.0, 2.0],
                    [3.0, 2.0],
                    [1.0, 1.0],
                ],
                dtype=np.float32,
            )
        ),
        obs=pd.DataFrame(
            {"target_gene": ["non-targeting", "non-targeting", "ZERO_CTRL", "ZERO_CTRL", "POS_CTRL"]},
            index=[f"cell-{index}" for index in range(5)],
        ),
        var=pd.DataFrame(index=["ZERO_CTRL", "POS_CTRL"]),
    )
    add_crispri_residual_expression(adata)
    assert np.isnan(adata.obs.loc[["cell-2", "cell-3"], "residual_expression"]).all()
    np.testing.assert_allclose(adata.obs.loc["cell-4", "residual_expression"], 0.2, rtol=1e-5)


def test_smoke_subsample_can_retain_every_perturbation_with_bounded_cells() -> None:
    perturbations = ["control"] * 4 + ["G1"] * 3 + ["G2"] * 3
    source = AnnData(
        X=sp.csr_matrix(np.ones((len(perturbations), 2), dtype=np.float32)),
        obs=pd.DataFrame(
            {"perturbation": perturbations},
            index=[f"cell-{index}" for index in range(len(perturbations))],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )

    result = smoke_subsample(
        source,
        n_perts=2,
        cells_per_pert=2,
        control_cells=3,
        seed=42,
    )

    assert result.obs["perturbation"].value_counts().to_dict() == {
        "control": 3,
        "G1": 2,
        "G2": 2,
    }


def test_frozen_smoke_selects_backed_rows_before_materialization(tmp_path: Path) -> None:
    perturbations = ["non-targeting"] * 4 + ["G1"] * 3 + ["G2"] * 3
    source = AnnData(
        X=sp.csr_matrix(np.arange(1, 21, dtype=np.int32).reshape(10, 2)),
        obs=pd.DataFrame(
            {
                "target_gene": perturbations,
                "control_class": ["non-targeting"] * 4 + ["targeted"] * 6,
            },
            index=[f"cell-{index}" for index in range(10)],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    experiment = {
        "perturbations": ["G1", "G2"],
        "gene_panel": {"n_genes": 2},
    }
    full = prepare_frozen_experiment_raw(
        source,
        experiment,
        perturbation_key="target_gene",
        control_key="control_class",
        control_value="non-targeting",
    )
    expected = smoke_subsample(full, n_perts=2, cells_per_pert=2, control_cells=3, seed=42)

    source_path = tmp_path / "source.h5ad"
    source.write_h5ad(source_path)
    backed = ad.read_h5ad(source_path, backed="r")
    try:
        actual = prepare_frozen_experiment_raw(
            backed,
            experiment,
            perturbation_key="target_gene",
            control_key="control_class",
            control_value="non-targeting",
            smoke=(2, 2, 3, 42),
        )
    finally:
        backed.file.close()

    assert actual.obs_names.tolist() == expected.obs_names.tolist()
    assert actual.obs["perturbation"].value_counts().to_dict() == {
        "control": 3,
        "G1": 2,
        "G2": 2,
    }
    np.testing.assert_allclose(actual.X.toarray(), expected.X.toarray())


def test_all_toml_files_parse() -> None:
    for path in MANIFEST_ROOT.glob("*.toml"):
        assert tomllib.loads(path.read_text())["id"] == path.stem
    for path in (ROOT / "configs" / "models").glob("*.toml"):
        manifest = tomllib.loads(path.read_text())
        assert manifest["id"] == path.stem
        assert manifest["capability"] in {"point", "population"}


def test_canonical_raw_model_view_maps_controls_and_normalizes_without_mutating_source() -> None:
    source = AnnData(
        X=sp.csr_matrix(np.array([[1, 1], [2, 0], [0, 4]], dtype=np.float32)),
        obs=pd.DataFrame(
            {
                "perturbation": ["non-targeting", "G1", "G2"],
                "is_control": [True, False, False],
            },
            index=["control", "g1", "g2"],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )

    result = prepare_canonical_raw(source, min_genes=1, min_cells=1, target_sum=10)

    assert source.obs["perturbation"].tolist() == ["non-targeting", "G1", "G2"]
    assert source.X.toarray().tolist() == [[1.0, 1.0], [2.0, 0.0], [0.0, 4.0]]
    assert result.obs["perturbation"].tolist() == ["control", "G1", "G2"]
    expected = np.log1p(np.array([[5.0, 5.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32))
    np.testing.assert_allclose(result.X.toarray(), expected, rtol=1e-6)


def test_model_annotations_serialize_mixed_object_columns(tmp_path: Path) -> None:
    model_view = AnnData(
        X=sp.csr_matrix(np.eye(3, dtype=np.float32)),
        obs=pd.DataFrame(
            {
                "perturbation": ["control", "G1", "G2"],
                "batch": ["batch-a", 2, None],
                "is_control": [True, False, False],
                "numeric_qc": [1.0, 2.0, 3.0],
            },
            index=["cell-1", "cell-2", "cell-3"],
        ),
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    finalized = finalize_model_annotations(model_view, "K562")
    output = tmp_path / "model-view.h5ad"
    finalized.write_h5ad(output)
    restored = ad.read_h5ad(output)

    assert restored.obs["batch"].tolist() == ["batch-a", "2", ""]
    assert restored.obs["condition"].tolist() == ["ctrl", "G1+ctrl", "G2+ctrl"]
    assert restored.obs["is_control"].tolist() == [True, False, False]
    assert restored.obs["numeric_qc"].tolist() == [1.0, 2.0, 3.0]


def test_stage_dataset_sources_verifies_and_symlinks_without_copying(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_directory = tmp_path / "upstream"
    source_directory.mkdir()
    source = source_directory / "source.txt"
    source.write_bytes(b"verified source")
    manifest = {
        "source": {
            "filename": source.name,
            "url": "https://example.invalid/source.txt",
            "size_bytes": source.stat().st_size,
            "checksum_type": "md5",
            "checksum": data_workflow.file_checksum(source, "md5"),
        }
    }
    monkeypatch.setattr(data_workflow, "load_manifest", lambda _dataset_id: manifest)

    staged = data_workflow.stage_dataset_sources("example", source_directory, tmp_path / "data")

    assert len(staged) == 1
    assert staged[0].is_symlink()
    assert staged[0].resolve() == source.resolve()


def test_unseen_perturbation_split_manifest_is_explicit_and_full_coverage(tmp_path: Path) -> None:
    genes = ["G1", "G2", "G3", "G4", "G5"]
    folds = kfold_gene_splits(genes, n_folds=5, seed=42)
    manifest = build_split_manifest(
        split_id="example-unseen-perturbation-5-fold",
        dataset_id="example",
        raw_path=tmp_path / "raw.h5ad",
        raw_sha256="a" * 64,
        n_obs=100,
        n_vars=20,
        genes=genes,
        folds=folds,
        seed=42,
    )

    assert manifest["n_perturbations"] == 5
    assert manifest["model_view"]["expression_space"] == "log1p_expression"
    assert manifest["prediction_population_policy"] == {
        "mode": "match-observed",
        "control_sampling": "with-replacement-if-needed",
    }
    assert sorted(gene for fold in manifest["folds"] for gene in fold["test"]) == genes


def test_semantic_h5ad_checksum_ignores_hdf5_compression(tmp_path: Path) -> None:
    adata = AnnData(
        X=sp.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.float32)),
        obs=pd.DataFrame({"perturbation": pd.Categorical(["control", "G1"])}, index=["c1", "c2"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    plain = tmp_path / "plain.h5ad"
    compressed = tmp_path / "compressed.h5ad"
    adata.write_h5ad(plain)
    adata.write_h5ad(compressed, compression="gzip")

    assert plain.read_bytes() != compressed.read_bytes()
    assert semantic_h5ad_sha256(plain) == semantic_h5ad_sha256(compressed)
    compare_semantic_h5ad(plain, compressed)


def test_semantic_h5ad_mismatch_reports_annotation_columns(tmp_path: Path) -> None:
    left = AnnData(
        X=sp.csr_matrix(np.eye(2, dtype=np.float32)),
        obs=pd.DataFrame({"score": [1.0, 2.0], "label": ["a", "b"]}, index=["c1", "c2"]),
        var=pd.DataFrame({"selected": [True, False]}, index=["g1", "g2"]),
    )
    right = left.copy()
    right.obs["score"] = [1.0, 2.5]
    right.var["selected"] = right.var["selected"].astype(str)
    left_path = tmp_path / "left.h5ad"
    right_path = tmp_path / "right.h5ad"
    left.write_h5ad(left_path)
    right.write_h5ad(right_path)

    with pytest.raises(ValueError) as error:
        compare_semantic_h5ad(left_path, right_path)
    message = str(error.value)
    assert "H5AD semantic components differ: obs, var" in message
    assert "obs.score" in message
    assert "different_values=1" in message
    assert "var.selected" in message
    assert "dtype=bool/object" in message


def test_prediction_manifest_validates_fold_conditions_and_gene_set(tmp_path: Path) -> None:
    truth = AnnData(
        X=sp.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.float32)),
        obs=pd.DataFrame({"perturbation": ["control", "G1"]}, index=["c1", "c2"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    prediction = AnnData(
        X=np.array([[0.5, 1.5]], dtype=np.float32),
        obs=pd.DataFrame({"perturbation": ["G1"]}, index=["prediction-G1"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    truth_path = tmp_path / "truth.h5ad"
    prediction_path = tmp_path / "prediction.h5ad"
    dataset_manifest = tmp_path / "example.toml"
    split_manifest = tmp_path / "split.json"
    truth.write_h5ad(truth_path)
    prediction.write_h5ad(prediction_path)
    dataset_manifest.write_text('id = "example"\n')
    split_manifest.write_text(
        json.dumps({"schema_version": 1, "id": "split", "folds": [{"train": [], "val": [], "test": ["G1"]}]})
    )

    manifest = build_prediction_manifest(
        prediction_path=prediction_path,
        truth_path=truth_path,
        dataset_manifest_path=dataset_manifest,
        split_manifest_path=split_manifest,
        capability="point",
        model_id="model",
        implementation_revision="upstream-rev",
        adapter_revision="adapter-rev",
        fold=0,
        seed=42,
        environment="test",
        command="test command",
    )

    assert manifest["capability"] == "point"
    assert manifest["prediction_id"].endswith("-seed-42")
    assert manifest["expression"]["space"] == "log1p_expression"
    assert manifest["expression"]["evaluation_space"] == "log1p_expression"
    assert manifest["expression"]["evaluation_transform"] == "identity"
    assert manifest["provenance"]["training_seed"] == 42
    assert manifest["artifact"]["n_obs"] == 1
    assert len(manifest["artifact"]["sha256"]) == 64


def test_run_contract_skips_only_checksum_valid_completed_runs(tmp_path: Path) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text('{"frozen": true}\n')
    root = tmp_path / "runs"
    kwargs = {
        "experiment": "experiment",
        "model": "model",
        "fold": "holdout-a",
        "seed": 42,
        "configuration": {"epochs": 1},
        "inputs": {"input": input_path},
        "command": ["python", "runner.py"],
        "repo_root": ROOT,
    }

    first = begin_run(root, **kwargs)
    assert not first.skipped
    assert first.directory == run_directory(
        root,
        experiment="experiment",
        model="model",
        fold="holdout-a",
        seed=42,
    )
    prediction = first.directory / "predictions" / "predictions.h5ad"
    prediction.write_bytes(b"prediction")
    complete_run(first, {"prediction": prediction})
    assert completed_run_is_valid(first.directory, resolved_sha256=first.resolved_sha256)

    second = begin_run(root, **kwargs)
    assert second.skipped
    prediction.write_bytes(b"tampered")
    third = begin_run(root, **kwargs)
    assert not third.skipped


def test_force_is_not_part_of_reproducible_run_identity(tmp_path: Path) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text('{"frozen": true}\n')
    root = tmp_path / "runs"
    kwargs = {
        "experiment": "experiment",
        "model": "model",
        "fold": "holdout-a",
        "seed": 42,
        "configuration": {"epochs": 1},
        "inputs": {"input": input_path},
        "repo_root": ROOT,
    }

    first = begin_run(root, command=["python", "runner.py", "--force"], **kwargs)
    prediction = first.directory / "predictions" / "predictions.h5ad"
    prediction.write_bytes(b"prediction")
    complete_run(first, {"prediction": prediction})

    assert reproducible_command(["python", "runner.py", "--force"]) == ["python", "runner.py"]
    assert begin_run(root, command=["python", "runner.py"], **kwargs).skipped


def test_run_contract_accepts_a_valid_precomputed_artifact_checksum(tmp_path: Path) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text('{"frozen": true}\n')
    handle = begin_run(
        tmp_path / "runs",
        experiment="experiment",
        model="model",
        fold="holdout-a",
        seed=42,
        configuration={"epochs": 1},
        inputs={"input": input_path},
        command=["python", "runner.py"],
        repo_root=ROOT,
    )
    prediction = handle.directory / "predictions" / "predictions.h5ad"
    prediction.write_bytes(b"prediction")
    checksum = hashlib.sha256(b"prediction").hexdigest()

    completion = complete_run(
        handle,
        {"prediction": prediction},
        precomputed_checksums={"prediction": checksum},
    )

    record = json.loads(completion.read_text())
    assert record["artifacts"][0]["sha256"] == checksum
    assert completed_run_is_valid(handle.directory, resolved_sha256=handle.resolved_sha256)


def test_run_contract_resumes_incomplete_run_without_rewriting_provenance(tmp_path: Path) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text('{"frozen": true}\n')
    root = tmp_path / "runs"
    first = begin_run(
        root,
        experiment="experiment",
        model="model",
        fold="holdout-a",
        seed=42,
        configuration={"epochs": 1},
        inputs={"input": input_path},
        command=["python", "runner.py"],
        repo_root=ROOT,
    )
    provenance = (first.directory / "resolved-run.json").read_bytes()

    resumed = resume_incomplete_run(
        root,
        experiment="experiment",
        model="model",
        fold="holdout-a",
        seed=42,
    )

    assert resumed.directory == first.directory
    assert resumed.resolved_sha256 == first.resolved_sha256
    assert (first.directory / "resolved-run.json").read_bytes() == provenance


def test_population_prediction_archive_rejects_more_than_100_cells(tmp_path: Path) -> None:
    truth = AnnData(
        X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)),
        obs=pd.DataFrame({"perturbation": ["control", "G1"]}, index=["c1", "c2"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    prediction = AnnData(
        X=np.ones((101, 2), dtype=np.float32),
        obs=pd.DataFrame({"perturbation": ["G1"] * 101}, index=[f"prediction-{i}" for i in range(101)]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    truth_path = tmp_path / "truth.h5ad"
    prediction_path = tmp_path / "prediction.h5ad"
    truth.write_h5ad(truth_path)
    prediction.write_h5ad(prediction_path)
    split = {"folds": [{"test": ["G1"]}]}

    with pytest.raises(ValueError, match="exceeds archival cap"):
        validate_prediction_h5ad(
            prediction_path,
            truth_path,
            split,
            0,
            "population",
            minimum_cells_per_condition=50,
        )


def test_population_predictions_are_capped_deterministically_per_condition() -> None:
    prediction = AnnData(
        X=np.arange(212, dtype=np.float32).reshape(106, 2),
        obs=pd.DataFrame(
            {"perturbation": ["G1"] * 103 + ["G2"] * 3},
            index=[f"prediction-{index}" for index in range(106)],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )

    first = cap_population_predictions(prediction, maximum_cells_per_condition=100, seed=42)
    second = cap_population_predictions(prediction, maximum_cells_per_condition=100, seed=42)

    assert first.obs["perturbation"].value_counts().to_dict() == {"G1": 100, "G2": 3}
    assert first.obs_names.is_unique
    assert first.obs_names.tolist() == second.obs_names.tolist()
    assert set(first.obs_names) <= set(prediction.obs_names)


def test_population_prediction_archive_matches_observed_counts(tmp_path: Path) -> None:
    truth = AnnData(
        X=np.ones((6, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"perturbation": ["control", "G1", "G1", "G2", "G2", "G2"]},
            index=[f"truth-{index}" for index in range(6)],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    prediction = AnnData(
        X=np.ones((5, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"perturbation": ["G1", "G1", "G2", "G2", "G2"]},
            index=[f"prediction-{index}" for index in range(5)],
        ),
        var=truth.var.copy(),
    )
    truth_path = tmp_path / "truth.h5ad"
    prediction_path = tmp_path / "prediction.h5ad"
    truth.write_h5ad(truth_path)
    prediction.write_h5ad(prediction_path)
    split = {
        "prediction_population_policy": {"mode": "match-observed"},
        "folds": [{"test": ["G1", "G2"]}],
    }
    assert validate_prediction_h5ad(
        prediction_path,
        truth_path,
        split,
        0,
        "population",
    )[:2] == (5, 2)

    prediction[:-1].copy().write_h5ad(prediction_path)
    with pytest.raises(ValueError, match="do not match observed treated-cell counts"):
        validate_prediction_h5ad(
            prediction_path,
            truth_path,
            split,
            0,
            "population",
        )


def test_matched_population_draw_and_rank_aggregation_are_deterministic() -> None:
    labels = ["control"] * 4 + ["G1"] * 4 + ["G2"] * 4
    data = AnnData(
        X=np.arange(24, dtype=np.float32).reshape(12, 2),
        obs=pd.DataFrame({"perturbation": labels}, index=[f"cell-{index}" for index in range(12)]),
        var=pd.DataFrame(index=["a", "b"]),
    )
    first = matched_draw(data, ["G1", "G2"], 2, 42, retain_controls=True)
    second = matched_draw(data, ["G1", "G2"], 2, 42, retain_controls=True)
    assert first.obs_names.tolist() == second.obs_names.tolist()
    assert first.obs["perturbation"].value_counts().to_dict() == {"control": 4, "G1": 2, "G2": 2}

    detail = pd.DataFrame(
        {
            "model": ["m1", "m1", "m2", "m2"],
            "dataset": ["d"] * 4,
            "split": ["s"] * 4,
            "capability": ["point"] * 4,
            "variant": ["v"] * 4,
            "factor": ["reference"] * 4,
            "level": ["reference"] * 4,
            "protocol": ["pearson_ctrl"] * 4,
            "better": ["higher"] * 4,
            "perturbation": ["G1", "G2", "G1", "G2"],
            "score": [0.9, 0.7, 0.8, 0.6],
            "effect_strength": [2.0, 1.0, 2.0, 1.0],
        }
    )
    summary = summarize_evaluations(detail)
    ranking = rank_models(summary)
    assert set(summary["aggregation"]) == {"mean", "median", "effect-weighted-mean"}
    assert (ranking.loc[ranking["model"] == "m1", "rank"] == 1).all()


def test_population_sizes_must_match_observed_treated_counts() -> None:
    truth = AnnData(
        X=np.ones((8, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"perturbation": ["control"] * 2 + ["G1"] * 2 + ["G2"] * 4},
            index=[f"truth-{index}" for index in range(8)],
        ),
        var=pd.DataFrame(index=["a", "b"]),
    )
    matching = AnnData(
        X=np.ones((6, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"perturbation": ["G1"] * 2 + ["G2"] * 4},
            index=[f"prediction-{index}" for index in range(6)],
        ),
        var=truth.var.copy(),
    )
    assert validate_matched_population_sizes(truth, matching, ["G1", "G2"]) == {
        "G1": 2,
        "G2": 4,
    }

    mismatched = matching[:-1].copy()
    with pytest.raises(ValueError, match="do not match observed treated-cell counts"):
        validate_matched_population_sizes(truth, mismatched, ["G1", "G2"])


def test_one_factor_rank_comparisons_and_paired_bootstrap_report_reversals() -> None:
    rows = []
    reference_scores = {
        "m1": [10.0, 0.0, 0.0, 0.0],
        "m2": [2.0, 2.0, 2.0, 2.0],
        "m3": [1.0, 1.0, 1.0, 1.0],
    }
    alternative_scores = {
        "m1": [0.0, 0.0, 0.0, 0.0],
        "m2": [1.0, 1.0, 1.0, 1.0],
        "m3": [2.0, 2.0, 2.0, 2.0],
    }
    for model, scores in reference_scores.items():
        for index, score in enumerate(scores):
            rows.append(
                {
                    "model": model,
                    "dataset": "d",
                    "split": "s",
                    "capability": "point",
                    "variant": "reference",
                    "factor": "reference",
                    "level": "reference",
                    "protocol": "pearson_ctrl",
                    "better": "higher",
                    "perturbation": f"G{index}",
                    "score": score,
                    "effect_strength": float(index + 1),
                }
            )
    for model, scores in alternative_scores.items():
        for index, score in enumerate(scores):
            rows.append(
                {
                    "model": model,
                    "dataset": "d",
                    "split": "s",
                    "capability": "point",
                    "variant": "metric-alternative",
                    "factor": "metric",
                    "level": "alternative",
                    "protocol": "r2_ctrl",
                    "better": "higher",
                    "perturbation": f"G{index}",
                    "score": score,
                    "effect_strength": float(index + 1),
                }
            )

    detail = pd.DataFrame(rows)
    summary = summarize_evaluations(detail)
    rank_changes, comparisons = compare_to_reference(summary)

    metric_comparison = comparisons.set_index("scenario").loc["metric-alternative"]
    assert bool(metric_comparison["winner_changed"])
    assert metric_comparison["alternative_winners"] == "m3"
    assert metric_comparison["pairwise_reversal_fraction"] > 0
    median_comparison = comparisons.set_index("scenario").loc["aggregation-median"]
    assert bool(median_comparison["winner_changed"])
    assert median_comparison["alternative_winners"] == "m2"
    assert not rank_changes.empty

    first_ranks, first_comparisons = paired_perturbation_bootstrap(detail, n_bootstrap=50, seed=7)
    second_ranks, second_comparisons = paired_perturbation_bootstrap(detail, n_bootstrap=50, seed=7)
    pd.testing.assert_frame_equal(first_ranks, second_ranks)
    pd.testing.assert_frame_equal(first_comparisons, second_comparisons)
    assert set(first_comparisons["scenario"]) == {
        "metric-alternative",
        "aggregation-effect-weighted-mean",
        "aggregation-median",
    }
    assert (first_ranks["n_bootstrap"] == 50).all()


def test_ranking_uses_average_ties_and_keeps_missing_scores_missing() -> None:
    summary = pd.DataFrame(
        [
            {
                "model": "a",
                "dataset": "d",
                "split": "s",
                "variant": "v",
                "aggregation": "mean",
                "better": "higher",
                "score": 1.0,
            },
            {
                "model": "b",
                "dataset": "d",
                "split": "s",
                "variant": "v",
                "aggregation": "mean",
                "better": "higher",
                "score": 1.0,
            },
            {
                "model": "c",
                "dataset": "d",
                "split": "s",
                "variant": "v",
                "aggregation": "mean",
                "better": "higher",
                "score": 0.0,
            },
            {
                "model": "missing",
                "dataset": "d",
                "split": "s",
                "variant": "v",
                "aggregation": "mean",
                "better": "higher",
                "score": np.nan,
            },
        ]
    )
    ranked = rank_models(summary).set_index("model")
    assert ranked.loc["a", "rank"] == 1.5
    assert ranked.loc["b", "rank"] == 1.5
    assert ranked.loc["c", "rank"] == 3.0
    assert np.isnan(ranked.loc["missing", "rank"])


def test_winner_detection_retains_all_average_rank_ties() -> None:
    rows = []
    for variant, factor, scores in [
        ("reference", "reference", {"a": 1.0, "b": 1.0, "c": 0.0}),
        ("alternative", "metric", {"a": 2.0, "b": 1.0, "c": 0.0}),
    ]:
        for model, score in scores.items():
            rows.append(
                {
                    "model": model,
                    "dataset": "d",
                    "split": "s",
                    "capability": "point",
                    "variant": variant,
                    "factor": factor,
                    "level": variant,
                    "protocol": variant,
                    "better": "higher",
                    "aggregation": "mean",
                    "score": score,
                    "n_perturbations": 2,
                }
            )
    _, comparisons = compare_to_reference(pd.DataFrame(rows))
    comparison = comparisons.set_index("scenario").loc["alternative"]
    assert comparison["reference_winners"] == "a;b"
    assert comparison["alternative_winners"] == "a"
    assert bool(comparison["winner_changed"])


def test_declared_no_change_pearson_convention_only_replaces_undefined_scores() -> None:
    detail = pd.DataFrame(
        [
            {"model": "no-change", "variant": "reference", "protocol": "pearson_ctrl", "score": np.nan},
            {"model": "peer", "variant": "reference", "protocol": "pearson_ctrl", "score": 0.5},
            {"model": "no-change", "variant": "top50", "protocol": "pearson_ctrl_top_k=50", "score": 0.25},
            {"model": "no-change", "variant": "r2", "protocol": "r2_ctrl", "score": np.nan},
            {"model": "no-change", "variant": "empty", "protocol": "pearson_ctrl_degs_padj=0.05", "score": np.nan},
            {"model": "peer", "variant": "empty", "protocol": "pearson_ctrl_degs_padj=0.05", "score": np.nan},
        ]
    )
    detail["dataset"] = "d"
    detail["split"] = "s"
    detail["fold"] = 0
    detail["training_seed"] = 42
    detail["perturbation"] = "G1"
    grid = {
        "score_conventions": [
            {
                "model": "no-change",
                "protocol_pattern": r"^pearson_ctrl(?:_|$)",
                "undefined_value": 0.0,
                "require_other_model_finite": True,
            }
        ]
    }
    result = apply_score_conventions(detail, grid)
    assert result.loc[0, "score"] == 0.0
    assert result.loc[2, "score"] == 0.25
    assert np.isnan(result.loc[3, "score"])
    assert np.isnan(result.loc[4, "score"])
    isolated = apply_score_conventions(detail[detail["model"] == "no-change"], grid, model_id="no-change")
    assert np.isnan(isolated.loc[0, "score"])


def test_context_bootstrap_samples_perturbation_identities_and_retains_contexts() -> None:
    rows = []
    for variant, factor in [("reference", "reference"), ("alternative", "metric")]:
        for model_index, model in enumerate(["m1", "m2"]):
            for context_index, context in enumerate(["A", "B"]):
                for perturbation_index, perturbation in enumerate(["G1", "G2"]):
                    rows.append(
                        {
                            "model": model,
                            "dataset": "d",
                            "split": "s",
                            "capability": "point",
                            "variant": variant,
                            "factor": factor,
                            "level": variant,
                            "protocol": "pearson_ctrl" if variant == "reference" else "r2_ctrl",
                            "better": "higher",
                            "perturbation": f"{context}::{perturbation}",
                            "held_out_context": context,
                            "score": float(
                                model_index + context_index + perturbation_index + (variant == "alternative")
                            ),
                            "effect_strength": 1.0,
                        }
                    )
    detail = pd.DataFrame(rows)
    _, comparisons = paired_perturbation_bootstrap(detail, n_bootstrap=20, seed=3)
    alternative = comparisons.set_index("scenario").loc["alternative"]
    assert alternative["n_perturbations"] == 2
    assert alternative["n_evaluation_populations"] == 4

    tests = paired_model_wilcoxon(detail)
    assert set(tests["n_perturbations"]) == {2}
    assert tests["pvalue_holm"].between(0, 1).all()


def test_showcase_selection_prefers_largest_winner_change_and_population_reversal() -> None:
    comparisons = pd.DataFrame(
        [
            {
                "dataset": "d",
                "split": "s",
                "scenario": "large-no-change",
                "stratum": "profile",
                "winner_changed": False,
                "pairwise_reversal_fraction": 0.9,
            },
            {
                "dataset": "d",
                "split": "s",
                "scenario": "small-change",
                "stratum": "profile",
                "winner_changed": True,
                "pairwise_reversal_fraction": 0.2,
            },
            {
                "dataset": "d",
                "split": "s",
                "scenario": "large-change",
                "stratum": "profile",
                "winner_changed": True,
                "pairwise_reversal_fraction": 0.4,
            },
            {
                "dataset": "d",
                "split": "s",
                "scenario": "population-small",
                "stratum": "population",
                "winner_changed": False,
                "pairwise_reversal_fraction": 0.1,
            },
            {
                "dataset": "d",
                "split": "s",
                "scenario": "population-large",
                "stratum": "population",
                "winner_changed": True,
                "pairwise_reversal_fraction": 0.5,
            },
        ]
    )
    selected = select_showcase_scenarios(comparisons)
    assert selected["scenario"].tolist() == ["large-change", "population-large"]


def test_evaluation_grid_scores_a_fixed_point_bundle(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    labels = ["control"] * 12 + ["G1"] * 12 + ["G2"] * 12
    truth = AnnData(
        X=rng.normal(size=(36, 8)).astype(np.float32),
        obs=pd.DataFrame({"perturbation": labels}, index=[f"cell-{index}" for index in range(36)]),
        var=pd.DataFrame(index=[f"gene-{index}" for index in range(8)]),
    )
    prediction = AnnData(
        X=np.vstack(
            [
                truth.X[truth.obs["perturbation"] == "G1"].mean(axis=0),
                truth.X[truth.obs["perturbation"] == "G2"].mean(axis=0),
            ]
        ),
        obs=pd.DataFrame({"perturbation": ["G1", "G2"]}, index=["prediction-G1", "prediction-G2"]),
        var=truth.var.copy(),
    )
    truth_path = tmp_path / "truth.h5ad"
    prediction_path = tmp_path / "prediction.h5ad"
    split_path = tmp_path / "split.json"
    grid_path = tmp_path / "grid.json"
    truth.write_h5ad(truth_path)
    prediction.write_h5ad(prediction_path)
    split_path.write_text(
        json.dumps(
            {
                "id": "split",
                "dataset": "example",
                "folds": [{"train": [], "val": [], "test": ["G1", "G2"]}],
            }
        )
    )
    grid_path.write_text(
        json.dumps(
            {
                "minimum_observed_cells": 12,
                "population": {"draw_size": 60, "draw_seeds": [42]},
                "variants": [
                    {
                        "id": "reference",
                        "factor": "reference",
                        "level": "control-centered-pearson-all-genes",
                        "protocol": "pearson_ctrl",
                        "de_method": "t-test",
                        "better": "higher",
                        "capabilities": ["point", "population"],
                    }
                ],
            }
        )
    )

    detail = evaluate_bundle(
        truth_path=truth_path,
        prediction_path=prediction_path,
        split_manifest_path=split_path,
        grid_path=grid_path,
        model_id="example-model",
        capability="point",
        fold=0,
    )

    assert detail["perturbation"].tolist() == ["G1", "G2"]
    assert detail["score"].notna().all()
    assert detail["model"].unique().tolist() == ["example-model"]


def test_evaluation_grid_retains_no_deg_perturbations_as_nan(tmp_path: Path) -> None:
    labels = ["control"] * 12 + ["G1"] * 12
    truth = AnnData(
        X=np.ones((24, 4), dtype=np.float32),
        obs=pd.DataFrame({"perturbation": labels}, index=[f"cell-{index}" for index in range(24)]),
        var=pd.DataFrame(index=[f"gene-{index}" for index in range(4)]),
    )
    prediction = AnnData(
        X=np.ones((1, 4), dtype=np.float32),
        obs=pd.DataFrame({"perturbation": ["G1"]}, index=["prediction-G1"]),
        var=truth.var.copy(),
    )
    truth_path = tmp_path / "truth.h5ad"
    prediction_path = tmp_path / "prediction.h5ad"
    split_path = tmp_path / "split.json"
    grid_path = tmp_path / "grid.json"
    truth.write_h5ad(truth_path)
    prediction.write_h5ad(prediction_path)
    split_path.write_text(
        json.dumps(
            {
                "id": "split",
                "dataset": "example",
                "folds": [{"train": [], "val": [], "test": ["G1"]}],
            }
        )
    )
    grid_path.write_text(
        json.dumps(
            {
                "minimum_observed_cells": 12,
                "population": {"size_policy": "match-observed"},
                "variants": [
                    {
                        "id": "genes-degs",
                        "factor": "gene_set",
                        "level": "degs-padj-0.05",
                        "protocol": "pearson_ctrl_degs_padj=0.05",
                        "de_method": "t-test",
                        "better": "higher",
                        "capabilities": ["point", "population"],
                    }
                ],
            }
        )
    )

    detail = evaluate_bundle(
        truth_path=truth_path,
        prediction_path=prediction_path,
        split_manifest_path=split_path,
        grid_path=grid_path,
        model_id="example-model",
        capability="point",
        fold=0,
    )

    assert detail["perturbation"].tolist() == ["G1"]
    assert detail["variant"].tolist() == ["genes-degs"]
    assert detail["score"].isna().all()


def test_point_predictions_use_shared_population_compatible_profile_cohort(tmp_path: Path) -> None:
    conditions = ["A::Drug 1::10nM", "A::Drug 2::10nM"]
    labels = ["control"] * 2 + [conditions[0]] * 2 + [conditions[1]] * 2
    truth = AnnData(
        X=np.arange(24, dtype=np.float32).reshape(6, 4),
        obs=pd.DataFrame(
            {
                "context": ["A"] * 6,
                "evaluation_condition": labels,
            },
            index=[f"truth-{index}" for index in range(6)],
        ),
        var=pd.DataFrame(index=[f"gene-{index}" for index in range(4)]),
    )
    prediction = AnnData(
        X=np.vstack([truth.X[2:4].mean(axis=0), truth.X[4:6].mean(axis=0)]),
        obs=pd.DataFrame(
            {"perturbation": conditions},
            index=["prediction-drug-1", "prediction-drug-2"],
        ),
        var=truth.var.copy(),
    )
    truth_path = tmp_path / "truth.h5ad"
    prediction_path = tmp_path / "prediction.h5ad"
    split_path = tmp_path / "split.json"
    grid_path = tmp_path / "grid.json"
    truth.write_h5ad(truth_path)
    prediction.write_h5ad(prediction_path)
    split_path.write_text(
        json.dumps(
            {
                "id": "chemical-split",
                "dataset": "chemical-example",
                "contexts": ["A"],
                "drugs": [
                    {"label": "Drug 1", "canonical_label": "Drug 1"},
                    {"label": "Drug 2", "canonical_label": "Drug 2"},
                ],
                "doses": [10.0],
                "population_exclusions": [{"drug": "Drug 2", "dose": 10.0}],
                "profile_evaluation_condition_capability": "population",
                "folds": [{"id": "holdout-a", "test_context": "A", "train_contexts": []}],
            }
        )
    )
    grid_path.write_text(
        json.dumps(
            {
                "minimum_observed_cells": 2,
                "population": {"size_policy": "match-observed"},
                "variants": [
                    {
                        "id": "representation-absolute",
                        "factor": "representation",
                        "level": "absolute",
                        "protocol": "pearson",
                        "de_method": "t-test",
                        "better": "higher",
                        "capabilities": ["point", "population"],
                    }
                ],
            }
        )
    )

    detail = evaluate_bundle(
        truth_path=truth_path,
        prediction_path=prediction_path,
        split_manifest_path=split_path,
        grid_path=grid_path,
        model_id="point-model",
        capability="point",
        fold=0,
    )

    assert detail["perturbation"].tolist() == [conditions[0]]


def test_comparable_cohort_validation_rejects_model_specific_conditions() -> None:
    detail = pd.DataFrame(
        {
            "dataset": ["d", "d", "d"],
            "split": ["s", "s", "s"],
            "fold": [0, 0, 0],
            "variant": ["reference", "reference", "reference"],
            "model": ["m1", "m1", "m2"],
            "perturbation": ["p1", "p2", "p1"],
        }
    )

    with pytest.raises(ValueError, match="different evaluation cohorts"):
        validate_comparable_cohorts(detail)


def test_genetic_context_view_freezes_model_and_evaluation_condition_ids(tmp_path: Path) -> None:
    inputs = {}
    for context in ["context-a", "context-b"]:
        labels = ["non-targeting"] * 2 + ["G1"] * 2 + ["G2"] * 2
        canonical = AnnData(
            X=sp.csr_matrix(np.ones((6, 201), dtype=np.float32)),
            obs=pd.DataFrame(
                {
                    "perturbation": labels,
                    "is_control": [True, True, False, False, False, False],
                    "batch": ["b1"] * 6,
                },
                index=[f"{context}-cell-{index}" for index in range(6)],
            ),
            var=pd.DataFrame(index=[f"gene-{index}" for index in range(201)]),
        )
        path = tmp_path / f"{context}.h5ad"
        canonical.write_h5ad(path)
        inputs[context] = path
    config = {
        "id": "context-test",
        "contexts": ["context-a", "context-b"],
        "perturbations": ["G1", "G2"],
    }

    result = prepare_context_view(
        config,
        inputs,
        minimum_cells=2,
        max_cells=2,
        max_controls=2,
        seed=42,
    )

    assert result.shape == (12, 201)
    assert "counts" not in result.layers
    assert set(result.obs["model_perturbation"].astype(str)) == {"control", "G1", "G2"}
    assert set(result.obs.loc[~result.obs["is_control"], "evaluation_condition"].astype(str)) == {
        "context-a::G1",
        "context-a::G2",
        "context-b::G1",
        "context-b::G2",
    }

    split = {
        **config,
        "folds": [
            {
                "id": "holdout-context-b",
                "test_context": "context-b",
                "train_contexts": ["context-a"],
            }
        ],
    }
    predictions = predict_context_baselines(result, split, 0)
    assert set(predictions) == {"no-change", "fold-mean", "linear"}
    assert predictions["no-change"].obs["perturbation"].tolist() == ["context-b::G1", "context-b::G2"]
    assert predictions["fold-mean"].shape == (2, 201)

    population_predictions = predict_context_baselines(
        result,
        split,
        0,
        capability="population",
        population_size=2,
    )
    for prediction in population_predictions.values():
        assert prediction.shape == (4, 201)
        assert prediction.obs["perturbation"].value_counts().to_dict() == {
            "context-b::G1": 2,
            "context-b::G2": 2,
        }
    np.testing.assert_allclose(
        population_predictions["no-change"].X[:2].toarray(),
        population_predictions["no-change"].X[2:].toarray(),
    )


def test_context_linear_baseline_models_control_centered_deltas_and_preserves_heldout_control_mean() -> None:
    # Training controls vary only along gene-0, while held-out context-c has large baseline shifts
    # along genes 1..5 that are strictly orthogonal to the training control-state PC subspace.
    control_by_context = {
        "context-a": np.array([1.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float32),
        "context-b": np.array([3.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float32),
        "context-c": np.array([2.0, 10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32),
    }
    delta_by_condition = {
        "G1": np.array([0.4, -0.2, 0.8, 0.0, 1.2, -0.5], dtype=np.float32),
        "G2": np.array([-0.3, 0.7, -0.4, 0.9, -0.6, 1.1], dtype=np.float32),
    }
    context_modulation = np.array([0.1, 0.2, -0.1, 0.3, -0.2, 0.4], dtype=np.float32)

    def make_dataset(*, zero_deltas: bool, heldout_treated_shift: float = 0.0) -> AnnData:
        rows = []
        matrices = []
        for context in ["context-a", "context-b", "context-c"]:
            ctrl = control_by_context[context]
            score = float(ctrl[0] - 2.0)  # centered along the 1D training control-state subspace
            for perturbation in ["control", "G1", "G2"]:
                for rep in range(2):
                    if perturbation == "control":
                        expr = ctrl
                    elif context == "context-c":
                        # Held-out treated cells must never be read by any context baseline.
                        expr = ctrl + heldout_treated_shift
                    elif zero_deltas:
                        expr = ctrl
                    else:
                        expr = ctrl + delta_by_condition[perturbation] + score * context_modulation
                    matrices.append(expr)
                    rows.append(
                        {
                            "context": context,
                            "model_perturbation": perturbation,
                            "cell": f"{context}-{perturbation}-{rep}",
                        }
                    )
        obs = pd.DataFrame(rows).set_index("cell")
        return AnnData(
            X=np.vstack(matrices).astype(np.float32),
            obs=obs,
            var=pd.DataFrame(index=[f"gene-{i}" for i in range(6)]),
        )

    split = {
        "id": "linear-delta-test",
        "contexts": ["context-a", "context-b", "context-c"],
        "perturbations": ["G1", "G2"],
        "folds": [
            {
                "id": "holdout-c",
                "test_context": "context-c",
                "train_contexts": ["context-a", "context-b"],
            }
        ],
    }

    zero_data = make_dataset(zero_deltas=True, heldout_treated_shift=999.0)
    zero_preds = predict_context_baselines(zero_data, split, 0, capability="point", linear_ridge=1.0)
    np.testing.assert_allclose(zero_preds["linear"].X[0], control_by_context["context-c"], atol=1e-5)
    np.testing.assert_allclose(zero_preds["linear"].X[1], control_by_context["context-c"], atol=1e-5)
    np.testing.assert_allclose(zero_preds["linear"].X, zero_preds["no-change"].X, atol=1e-5)

    # With tiny ridge and test_context at the mean of training control PCs (score == 0),
    # linear recovers control_means[test_context] + delta_p == fold-mean, invariant to held-out treated cells.
    active_a = make_dataset(zero_deltas=False, heldout_treated_shift=-500.0)
    active_b = make_dataset(zero_deltas=False, heldout_treated_shift=500.0)
    preds_a = predict_context_baselines(active_a, split, 0, capability="point", linear_ridge=1e-8)
    preds_b = predict_context_baselines(active_b, split, 0, capability="point", linear_ridge=1e-8)
    np.testing.assert_allclose(preds_a["linear"].X, preds_b["linear"].X, atol=1e-6)
    np.testing.assert_allclose(preds_a["linear"].X, preds_a["fold-mean"].X, atol=1e-4)

    # Shifting test_context along the training control-state PC modulates deltas via context_scores.
    shifted = active_a.copy()
    c_ctrl_mask = (shifted.obs["context"] == "context-c") & (shifted.obs["model_perturbation"] == "control")
    shifted_ctrl = control_by_context["context-c"].copy()
    shifted_ctrl[0] = 4.0  # score = +2.0 along training control PC
    shifted.X[c_ctrl_mask.to_numpy()] = shifted_ctrl
    shifted_preds = predict_context_baselines(shifted, split, 0, capability="point", linear_ridge=1e-8)
    expected_g1 = shifted_ctrl + delta_by_condition["G1"] + 2.0 * context_modulation
    expected_g2 = shifted_ctrl + delta_by_condition["G2"] + 2.0 * context_modulation
    np.testing.assert_allclose(shifted_preds["linear"].X[0], expected_g1, atol=1e-4)
    np.testing.assert_allclose(shifted_preds["linear"].X[1], expected_g2, atol=1e-4)


def test_sciplex_context_view_applies_frozen_global_gene_panel(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    genes = [f"gene-{index}" for index in range(220)]
    rows = []
    matrices = []
    for context in ["A", "B"]:
        for perturbation, dose, is_control, time in [
            ("DMSO", 0.0, True, 24),
            ("DMSO", 0.0, True, 72),
            ("drug-a", 10.0, False, 24),
            ("drug-a", 10.0, False, 72),
            ("drug-b", 10.0, False, 24),
        ]:
            matrix = rng.poisson(5, size=(6, len(genes))).astype(np.float32)
            if time == 72:
                matrix[:, 10:18] += 500.0
            elif perturbation == "drug-a":
                matrix[:, :4] += 15.0
            elif perturbation == "drug-b":
                matrix[:, 4:8] += 15.0
            matrices.append(matrix)
            rows.extend(
                {
                    "cell_line": context,
                    "perturbation": perturbation,
                    "dose": dose,
                    "time": time,
                    "is_control": is_control,
                }
                for _ in range(len(matrix))
            )
    canonical = AnnData(
        X=sp.csr_matrix(np.vstack(matrices)),
        obs=pd.DataFrame(rows, index=[f"cell-{index}" for index in range(len(rows))]),
        var=pd.DataFrame(index=genes),
    )
    source = tmp_path / "sciplex.h5ad"
    canonical.write_h5ad(source)
    source_sha256 = file_checksum(source)
    config = {
        "id": "chemical-test",
        "dataset": "chemical-test",
        "contexts": ["A", "B"],
        "time_hours": 24,
        "drugs": [
            {"label": "drug-a", "canonical_label": "drug-a"},
            {"label": "drug-b", "canonical_label": "drug-b"},
        ],
        "doses": [10.0],
        "n_point_conditions": 2,
        "population_exclusions": [],
        "gene_panel": {
            "n_hvgs": 8,
            "hvg_flavor": "seurat",
            "n_de_genes_per_condition": 4,
            "de_method": "t-test",
            "outcome_informed": True,
        },
    }

    result = prepare_context_view(
        config,
        {"chemical-test": source},
        minimum_cells=2,
        max_cells=6,
        max_controls=6,
        seed=42,
    )

    assert 8 <= result.n_vars <= 16
    assert set(pd.to_numeric(result.obs["time"].astype(str)).unique()) == {24}
    assert result.var["gene_panel_selected"].all()
    assert result.var["gene_panel_hvg"].sum() == 8
    assert result.uns["gene_panel"]["differential_expression"]["n_conditions"] == 2
    assert file_checksum(source) == source_sha256


def test_context_view_can_preserve_aligned_native_counts(tmp_path: Path) -> None:
    inputs = {}
    for context in ["context-a", "context-b"]:
        labels = ["non-targeting"] * 2 + ["G1"] * 2
        matrix = np.arange(4 * 201, dtype=np.int32).reshape(4, 201) % 7 + 1
        canonical = AnnData(
            X=sp.csr_matrix(matrix),
            obs=pd.DataFrame(
                {
                    "perturbation": labels,
                    "is_control": [True, True, False, False],
                },
                index=[f"{context}-cell-{index}" for index in range(4)],
            ),
            var=pd.DataFrame(index=[f"gene-{index}" for index in range(201)]),
        )
        path = tmp_path / f"{context}.h5ad"
        canonical.write_h5ad(path)
        inputs[context] = path

    result = prepare_context_view(
        {
            "id": "counts-test",
            "contexts": ["context-a", "context-b"],
            "perturbations": ["G1"],
        },
        inputs,
        minimum_cells=2,
        max_cells=2,
        max_controls=2,
        seed=42,
        retain_counts_layer=True,
    )

    assert result.shape == (8, 201)
    assert "counts" in result.layers
    assert_raw_counts(result.layers["counts"])
    assert np.issubdtype(result.layers["counts"].dtype, np.integer)
    assert np.max(result.X) < np.max(result.layers["counts"])


def test_context_preparation_reuses_validated_perturbationdata_checksum(tmp_path: Path) -> None:
    root = tmp_path / "PerturbationData"
    registry_dir = root / "registry"
    derived_dir = root / "derived" / "example"
    registry_dir.mkdir(parents=True)
    derived_dir.mkdir(parents=True)
    source = derived_dir / "adata.h5ad"
    source.write_bytes(b"canonical data")
    checksum = file_checksum(source)
    registry = registry_dir / "example.toml"
    registry.write_text(
        "\n".join(
            [
                'id = "example"',
                "[derived]",
                'path = "derived/example/adata.h5ad"',
                f"size_bytes = {source.stat().st_size}",
                'checksum_type = "sha256"',
                f'checksum = "{checksum}"',
                "",
            ]
        )
    )

    records, states = _input_provenance({"example": source}, {"example": registry})
    _verify_inputs_unchanged({"example": source}, records, states)

    assert records["example"]["sha256"] == checksum
    assert records["example"]["checksum_source"] == "PerturbationData-registry"
    assert records["example"]["verified_unchanged"] is True


def test_state_context_toml_retains_heldout_controls_and_relabels_predictions(tmp_path: Path) -> None:
    split = {
        "contexts": ["context-a", "context-b", "context-c"],
        "perturbations": ["G1", "G2"],
        "validation_conditions": ["G1", "G2"],
        "folds": [
            {
                "test_context": "context-c",
                "train_contexts": ["context-a", "context-b"],
            }
        ],
    }
    toml_path = build_context_toml(split, 0, tmp_path / "split.toml", "example", tmp_path / "data")
    toml = tomllib.loads(toml_path.read_text())
    assert toml["training"] == {"example": "train"}
    assert toml["fewshot"]["example.context-a"] == {"val": ["G1"], "test": []}
    assert toml["fewshot"]["example.context-b"] == {"val": ["G2"], "test": []}
    assert toml["fewshot"]["example.context-c"] == {"val": [], "test": ["G1", "G2"]}

    prediction = AnnData(
        X=np.ones((7, 3), dtype=np.float32),
        obs=pd.DataFrame(
            {
                "cell_type": ["context-a"] * 2 + ["context-c"] * 5,
                "perturbation": ["G1", "G1", "control", "G1", "G1", "G2", "G2"],
            },
            index=[f"prediction-{index}" for index in range(7)],
        ),
    )
    relabeled = relabel_context_predictions(prediction, split, 0)
    assert relabeled.shape == (4, 3)
    assert relabeled.obs["perturbation"].value_counts().to_dict() == {
        "context-c::G1": 2,
        "context-c::G2": 2,
    }

    model_key_prediction = prediction.copy()
    model_key_prediction.obs["model_perturbation"] = model_key_prediction.obs.pop("perturbation")
    relabeled_model_key = relabel_context_predictions(
        model_key_prediction,
        split,
        0,
        perturbation_key="model_perturbation",
    )
    assert relabeled_model_key.obs["perturbation"].value_counts().to_dict() == {
        "context-c::G1": 2,
        "context-c::G2": 2,
    }


def test_cpa_context_helpers_assign_joint_fold_and_build_bounded_queries() -> None:
    split = {
        "perturbations": ["G1", "G2"],
        "validation_conditions": ["G2"],
        "folds": [
            {
                "id": "holdout-c",
                "test_context": "context-c",
                "train_contexts": ["context-a", "context-b"],
            }
        ],
    }
    rows = []
    for context in ["context-a", "context-b", "context-c"]:
        for perturbation in ["control", "G1", "G2"]:
            for index in range(4):
                rows.append(
                    {
                        "context": context,
                        "model_perturbation": perturbation,
                        "cell": f"{context}-{perturbation}-{index}",
                    }
                )
    obs = pd.DataFrame(rows).set_index("cell")
    data = AnnData(
        X=np.ones((len(obs), 3), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )

    prepared = assign_cpa_splits(data, split, 0)
    assert prepared.obs["cpa_split"].value_counts().to_dict() == {
        "train": 24,
        "test": 8,
        "valid": 4,
    }

    queries = build_counterfactual_queries(prepared, split, 0, population_size=3, seed=7)
    assert queries.shape == (6, 3)
    assert queries.obs["perturbation"].value_counts().to_dict() == {
        "context-c::G1": 3,
        "context-c::G2": 3,
    }
    assert set(queries.obs["context"].astype(str)) == {"context-c"}


def test_context_population_queries_match_observed_counts_and_resample_controls() -> None:
    split = {
        "perturbations": ["G1", "G2"],
        "folds": [
            {
                "id": "holdout-b",
                "test_context": "context-b",
                "train_contexts": ["context-a"],
            }
        ],
    }
    labels = ["control"] * 2 + ["G1"] * 3 + ["G2"] * 5
    data = AnnData(
        X=np.arange(30, dtype=np.float32).reshape(10, 3),
        obs=pd.DataFrame(
            {
                "context": ["context-b"] * 10,
                "model_perturbation": labels,
            },
            index=[f"cell-{index}" for index in range(10)],
        ),
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    assert observed_population_sizes(data, split, 0) == {"G1": 3, "G2": 5}
    controls = sample_heldout_controls(data, split, 0, 5, seed=7)
    assert controls.n_obs == 5
    assert controls.obs_names.is_unique
    assert controls.obs["source_obs_name"].nunique() <= 2

    queries = build_counterfactual_queries(data, split, 0, seed=7)
    assert queries.obs["perturbation"].value_counts().to_dict() == {
        "context-b::G2": 5,
        "context-b::G1": 3,
    }


def test_biolord_context_helpers_build_and_relabel_bounded_populations() -> None:
    split = {
        "perturbations": ["G1", "G2"],
        "validation_conditions": ["G2"],
        "folds": [
            {
                "id": "holdout-c",
                "test_context": "context-c",
                "train_contexts": ["context-a", "context-b"],
            }
        ],
    }
    rows = []
    for context in ["context-a", "context-b", "context-c"]:
        for perturbation in ["control", "G1", "G2"]:
            for index in range(4):
                rows.append(
                    {
                        "context": context,
                        "model_perturbation": perturbation,
                        "cell": f"{context}-{perturbation}-{index}",
                    }
                )
    obs = pd.DataFrame(rows).set_index("cell")
    data = AnnData(
        X=np.ones((len(obs), 3), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )

    prepared = assign_biolord_splits(data, split, 0)
    assert prepared.obs["biolord_split"].value_counts().to_dict() == {
        "train": 24,
        "test": 8,
        "valid": 4,
    }
    controls = select_heldout_controls(prepared, split, 0, population_size=3, seed=7)
    assert controls.shape == (3, 3)
    assert set(controls.obs["model_perturbation"].astype(str)) == {"control"}
    assert set(controls.obs["context"].astype(str)) == {"context-c"}

    prediction = ad.concat(
        [
            AnnData(
                X=np.ones((3, 3), dtype=np.float32),
                obs=pd.DataFrame(
                    {"model_perturbation": [condition] * 3},
                    index=[f"{condition}-{index}" for index in range(3)],
                ),
                var=data.var.copy(),
            )
            for condition in ["control", "G1", "G2"]
        ]
    )
    relabeled = relabel_biolord_predictions(
        prediction,
        split,
        0,
        population_size=3,
    )
    assert relabeled.shape == (6, 3)
    assert relabeled.obs["perturbation"].value_counts().to_dict() == {
        "context-c::G1": 3,
        "context-c::G2": 3,
    }


def test_scdisinfact_context_helpers_keep_native_counts_and_package_predictions() -> None:
    split = {
        "perturbations": ["G1", "G2"],
        "folds": [
            {
                "id": "holdout-b",
                "test_context": "context-b",
                "train_contexts": ["context-a"],
            }
        ],
    }
    rows = []
    for context in ["context-a", "context-b"]:
        for perturbation in ["control", "G1", "G2"]:
            for index in range(4):
                rows.append(
                    {
                        "context": context,
                        "model_perturbation": perturbation,
                        "cell": f"{context}-{perturbation}-{index}",
                    }
                )
    obs = pd.DataFrame(rows).set_index("cell")
    data = AnnData(
        X=sp.csr_matrix(np.arange(1, len(obs) * 3 + 1, dtype=np.int32).reshape(len(obs), 3)),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )

    training = select_scdisinfact_training_data(data, split, 0)
    assert training.shape == (16, 3)
    assert set(training.obs.loc[training.obs["context"] == "context-b", "model_perturbation"]) == {"control"}
    controls = select_scdisinfact_controls(data, split, 0, population_size=3, seed=7)
    assert controls.shape == (3, 3)
    assert set(controls.obs["model_perturbation"]) == {"control"}

    native = {
        "G1": np.asarray([[1, 3, 6], [2, 3, 5], [4, 4, 2]], dtype=np.float32),
        "G2": np.asarray([[6, 3, 1], [5, 3, 2], [2, 4, 4]], dtype=np.float32),
    }
    prediction = build_prediction_adata(
        native,
        data.var,
        test_context="context-b",
        population_size=3,
    )
    assert prediction.shape == (6, 3)
    assert prediction.obs["perturbation"].value_counts().to_dict() == {
        "context-b::G1": 3,
        "context-b::G2": 3,
    }
    np.testing.assert_array_equal(
        prediction[prediction.obs["model_perturbation"] == "G1"].X,
        native["G1"],
    )
    evaluated = apply_prediction_evaluation_transform(
        prediction,
        "normalize-total-10000-log1p",
    )
    np.testing.assert_allclose(np.expm1(evaluated.X).sum(axis=1), 10_000, rtol=1e-5)


def test_scdisinfact_panel_scaling_matches_full_transcriptome_10k_truth_without_leaking_treatments(
    tmp_path: Path,
) -> None:
    manifest = tomllib.loads((ROOT / "configs" / "models" / "scdisinfact.toml").read_text())
    assert manifest["output"]["space"] == "log1p_expression"
    assert manifest["output"]["evaluation_transform"] == "identity"

    split = {
        "perturbations": ["G1", "G2"],
        "folds": [
            {
                "id": "holdout-b",
                "test_context": "context-b",
                "train_contexts": ["context-a"],
            }
        ],
    }
    # Full transcriptome has 6 genes: panel genes G1..G3 carry only 20%..30% of total UMIs,
    # while off-panel genes O1..O3 carry 70%..80% of total UMIs.
    rows = []
    full_counts_list = []
    for context in ["context-a", "context-b"]:
        for label in ["control", "G1", "G2"]:
            for idx in range(2):
                panel = np.array([2 + idx, 3 + idx, 5], dtype=np.int32)
                off_panel = np.array([10 + 3 * idx, 15, 15], dtype=np.int32)
                full_counts_list.append(np.concatenate([panel, off_panel]))
                rows.append(
                    {
                        "context": context,
                        "model_perturbation": label,
                        "perturbation": "non-targeting" if label == "control" else label,
                        "is_control": label == "control",
                        "cell": f"{context}-{label}-{idx}",
                    }
                )
    obs = pd.DataFrame(rows).set_index("cell")
    full_source = AnnData(
        X=sp.csr_matrix(np.vstack(full_counts_list)),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2", "G3", "O1", "O2", "O3"]),
    )
    full_raw = prepare_canonical_raw(full_source, min_genes=1, min_cells=1, target_sum=10_000)
    panel_genes = ["G1", "G2", "G3"]
    raw_panel = full_raw[:, panel_genes].copy()
    counts_panel = full_source[:, panel_genes].copy()

    # Corrupt all held-out treated cells in raw.h5ad to prove scaling never reads them.
    raw_corrupted = raw_panel.copy()
    raw_dense = raw_corrupted.X.toarray()
    treated_holdout = (raw_corrupted.obs["context"] == "context-b") & (
        raw_corrupted.obs["model_perturbation"] != "control"
    )
    raw_dense[treated_holdout.to_numpy()] = np.nan
    raw_corrupted.X = sp.csr_matrix(raw_dense)
    raw_path = tmp_path / "raw.h5ad"
    raw_corrupted.write_h5ad(raw_path)

    # Request population_size=3 (> 2 unique held-out controls) to exercise replacement sampling + backed read.
    controls = select_scdisinfact_controls(counts_panel, split, 0, population_size=3, seed=7)
    backed_raw = ad.read_h5ad(raw_path, backed="r")
    try:
        panel_totals = heldout_control_panel_totals(backed_raw, controls)
    finally:
        backed_raw.file.close()

    assert panel_totals.shape == (3,)
    assert np.all(panel_totals < 3_500.0)

    # Suppose scDisInFact outputs Softplus-drifted count predictions proportional to each control's counts.
    ctrl_counts = controls.X.toarray().astype(np.float32)
    native = {
        "G1": ctrl_counts * 1.37,
        "G2": ctrl_counts[:, ::-1] * 0.83,
    }
    scaled = scale_predictions_to_panel_log1p(native, panel_totals)
    packaged = build_prediction_adata(
        scaled,
        counts_panel.var,
        test_context="context-b",
        population_size=3,
        controls=controls,
        panel_target_sums=panel_totals,
    )
    # Also test postprocessing conversion from an archived raw-count AnnData.
    raw_packaged = build_prediction_adata(
        native,
        counts_panel.var,
        test_context="context-b",
        population_size=3,
    )
    converted = convert_native_prediction_adata_to_panel_log1p(raw_packaged, controls, panel_totals)
    np.testing.assert_allclose(packaged.X, converted.X, rtol=1e-6)

    # Every predicted row's expm1 sum matches its sampled held-out control's exact panel sum (< 3,500, not 10,000),
    # and G1 (whose relative panel proportions equal the source controls) matches raw.h5ad control rows identically.
    g1_rows = packaged[packaged.obs["model_perturbation"] == "G1"]
    np.testing.assert_allclose(np.expm1(g1_rows.X).sum(axis=1), panel_totals, rtol=1e-5)
    expected_raw_controls = np.vstack(
        [raw_panel[name].X.toarray().ravel() for name in controls.obs["source_obs_name"].astype(str)]
    )
    np.testing.assert_allclose(g1_rows.X, expected_raw_controls, rtol=1e-5)

    g2_rows = packaged[packaged.obs["model_perturbation"] == "G2"]
    np.testing.assert_allclose(np.expm1(g2_rows.X).sum(axis=1), panel_totals, rtol=1e-5)


def test_scdisinfact_joint_mmd_uses_a_reference_present_in_the_minibatch() -> None:
    assert coerce_reference_id(0) == 0
    assert coerce_reference_id(np.asarray(2)) == 2
    assert coerce_reference_id(None) is None
    assert choose_present_reference([1, 2], requested=0) == 1
    assert choose_present_reference([0, 2], requested=0) == 0
    assert choose_present_reference([2], requested=0) is None


def test_trvae_context_helpers_build_one_joint_leak_free_fold() -> None:
    split = {
        "perturbations": ["G1", "G2"],
        "folds": [
            {
                "id": "holdout-b",
                "test_context": "context-b",
                "train_contexts": ["context-a"],
            }
        ],
    }
    rows = []
    for context in ["context-a", "context-b"]:
        for perturbation in ["control", "G1", "G2"]:
            for index in range(4):
                rows.append(
                    {
                        "context": context,
                        "model_perturbation": perturbation,
                        "cell": f"{context}-{perturbation}-{index}",
                    }
                )
    obs = pd.DataFrame(rows).set_index("cell")
    data = AnnData(
        X=np.arange(1, len(obs) * 3 + 1, dtype=np.float32).reshape(len(obs), 3),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )

    training = select_trvae_training_data(data, split, 0)
    assert training.shape == (16, 3)
    assert set(training.obs.loc[training.obs["context"] == "context-b", "model_perturbation"]) == {"control"}
    controls = select_trvae_controls(data, split, 0, population_size=3, seed=7)
    assert controls.shape == (3, 3)

    sparse_training = training.copy()
    sparse_training.X = sp.csr_matrix(sparse_training.X)
    dense_training = densify_trvae_expression(sparse_training)
    assert isinstance(dense_training.X, np.ndarray)
    np.testing.assert_array_equal(dense_training.X, training.X)

    prediction = build_trvae_prediction_adata(
        {
            "G1": np.ones((3, 3), dtype=np.float32),
            "G2": np.full((3, 3), 2, dtype=np.float32),
        },
        data.var,
        test_context="context-b",
        population_size=3,
    )
    assert prediction.shape == (6, 3)
    assert prediction.obs["perturbation"].value_counts().to_dict() == {
        "context-b::G1": 3,
        "context-b::G2": 3,
    }


def test_trvae_mmd_discards_only_groups_that_cannot_contribute() -> None:
    groups = [
        np.empty((0, 2)),
        np.ones((1, 2)),
        np.full((2, 2), 2),
        np.full((3, 2), 3),
    ]
    eligible = eligible_mmd_groups(groups)
    assert [len(group) for group in eligible] == [2, 3]
    np.testing.assert_array_equal(eligible[0], groups[2])
    np.testing.assert_array_equal(eligible[1], groups[3])


def test_state_prepare_context_dataset_excludes_heldout_treated_cells_per_fold(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    genes = [f"gene-{index}" for index in range(200)]
    base_means = np.linspace(0.5, 2.5, len(genes), dtype=np.float32)
    ctx_a_targets = [20, 60, 100]
    ctx_b_targets = [40, 80, 120]
    obs_rows = []
    matrices = []
    for context in ["ctx-a", "ctx-b"]:
        for pert in ["control", "P1", "P2"]:
            block = base_means[None, :] + rng.uniform(-0.02, 0.02, size=(8, len(genes))).astype(np.float32)
            if context == "ctx-a" and pert != "control":
                for idx in ctx_a_targets:
                    block[:4, idx] = base_means[idx] + 0.8
                    block[4:, idx] = max(0.05, float(base_means[idx] - 0.8))
            elif context == "ctx-b" and pert != "control":
                for idx in ctx_b_targets:
                    block[:4, idx] = base_means[idx] + 0.8
                    block[4:, idx] = max(0.05, float(base_means[idx] - 0.8))
            matrices.append(block)
            obs_rows.extend({"cell_type": context, "model_perturbation": pert} for _ in range(len(block)))
    raw_adata = AnnData(
        X=sp.csr_matrix(np.vstack(matrices)),
        obs=pd.DataFrame(obs_rows, index=[f"c-{i}" for i in range(len(obs_rows))]),
        var=pd.DataFrame(index=genes),
    )
    raw_path = tmp_path / "raw.h5ad"
    raw_adata.write_h5ad(raw_path)

    split = {
        "id": "state-context-leakage-test",
        "contexts": ["ctx-a", "ctx-b"],
        "folds": [
            {"id": "holdout-b", "test_context": "ctx-b", "train_contexts": ["ctx-a"]},
            {"id": "holdout-a", "test_context": "ctx-a", "train_contexts": ["ctx-b"]},
        ],
    }
    base_dir = tmp_path / "pert_data"
    fold0_paths = prepare_state_context_dataset(
        raw_path, base_dir, split, 0, num_hvgs=3, perturbation_key="model_perturbation"
    )
    fold1_paths = prepare_state_context_dataset(
        raw_path, base_dir, split, 1, num_hvgs=3, perturbation_key="model_perturbation"
    )
    assert fold0_paths[0].parent == base_dir / "holdout-b"
    assert fold1_paths[0].parent == base_dir / "holdout-a"

    fold0_loaded = ad.read_h5ad(fold0_paths[1])
    fold1_loaded = ad.read_h5ad(fold1_paths[0])
    fold0_hvgs = fold0_loaded.var_names[fold0_loaded.var["highly_variable"]].tolist()
    fold1_hvgs = fold1_loaded.var_names[fold1_loaded.var["highly_variable"]].tolist()
    assert fold0_hvgs == [f"gene-{i}" for i in ctx_a_targets]
    assert fold1_hvgs == [f"gene-{i}" for i in ctx_b_targets]

    # Corrupting held-out ctx-b treated cells must leave fold 0's HVG mask completely unchanged.
    mutated = raw_adata.copy()
    dense = mutated.X.toarray()
    heldout_treated = (mutated.obs["cell_type"] == "ctx-b") & (mutated.obs["model_perturbation"] != "control")
    dense[heldout_treated.to_numpy(), 140:150] += 50.0
    mutated.X = sp.csr_matrix(dense)
    mutated_path = tmp_path / "raw_mutated.h5ad"
    mutated.write_h5ad(mutated_path)
    mutated_paths = prepare_state_context_dataset(
        mutated_path, tmp_path / "pert_data_mutated", split, 0, num_hvgs=3, perturbation_key="model_perturbation"
    )
    mutated_loaded = ad.read_h5ad(mutated_paths[0])
    assert mutated_loaded.var_names[mutated_loaded.var["highly_variable"]].tolist() == fold0_hvgs
    np.testing.assert_allclose(
        ad.read_h5ad(fold0_paths[0]).obsm["X_hvg"],
        mutated_loaded.obsm["X_hvg"],
    )


def test_state_prepare_dataset_excludes_test_perturbations_per_fold(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    genes = [f"gene-{index}" for index in range(200)]
    base_means = np.linspace(0.5, 2.5, len(genes), dtype=np.float32)
    train_targets = [30, 90]
    test_targets = [50, 110]
    obs_rows = []
    matrices = []
    for pert in ["control", "G_TRAIN", "G_VAL", "G_TEST"]:
        block = base_means[None, :] + rng.uniform(-0.02, 0.02, size=(8, len(genes))).astype(np.float32)
        if pert == "G_TRAIN":
            for idx in train_targets:
                block[:4, idx] = base_means[idx] + 0.8
                block[4:, idx] = max(0.05, float(base_means[idx] - 0.8))
        elif pert == "G_TEST":
            for idx in test_targets:
                block[:4, idx] = base_means[idx] + 0.8
                block[4:, idx] = max(0.05, float(base_means[idx] - 0.8))
        matrices.append(block)
        obs_rows.extend({"perturbation": pert} for _ in range(len(block)))
    raw_adata = AnnData(
        X=sp.csr_matrix(np.vstack(matrices)),
        obs=pd.DataFrame(obs_rows, index=[f"k-{i}" for i in range(len(obs_rows))]),
        var=pd.DataFrame(index=genes),
    )
    raw_path = tmp_path / "k562_raw.h5ad"
    raw_adata.write_h5ad(raw_path)

    fold0 = {"train": ["G_TRAIN"], "val": ["G_VAL"], "test": ["G_TEST"]}
    fold1 = {"train": ["G_TEST"], "val": ["G_VAL"], "test": ["G_TRAIN"]}
    base_dir = tmp_path / "state_k562"
    out0 = prepare_state_dataset(raw_path, base_dir, "K562", 2, fold0, fold_id="fold-0")
    out1 = prepare_state_dataset(raw_path, base_dir, "K562", 2, fold1, fold_id="fold-1")
    assert out0.parent == base_dir / "fold-0"
    assert out1.parent == base_dir / "fold-1"

    adata0 = ad.read_h5ad(out0)
    adata1 = ad.read_h5ad(out1)
    assert adata0.var_names[adata0.var["highly_variable"]].tolist() == [f"gene-{i}" for i in train_targets]
    assert adata1.var_names[adata1.var["highly_variable"]].tolist() == [f"gene-{i}" for i in test_targets]

    mutated = raw_adata.copy()
    dense = mutated.X.toarray()
    dense[(mutated.obs["perturbation"] == "G_TEST").to_numpy(), 140:150] += 50.0
    mutated.X = sp.csr_matrix(dense)
    mutated_path = tmp_path / "k562_mutated.h5ad"
    mutated.write_h5ad(mutated_path)
    out0_mutated = prepare_state_dataset(mutated_path, tmp_path / "state_k562_mut", "K562", 2, fold0, fold_id="fold-0")
    adata0_mut = ad.read_h5ad(out0_mutated)
    assert adata0_mut.var_names[adata0_mut.var["highly_variable"]].tolist() == [f"gene-{i}" for i in train_targets]


def test_kfold_gene_splits_rotates_disjoint_validation_sets_with_unchanged_test_folds() -> None:
    experiment = json.loads(
        (
            ROOT / "configs" / "experiments" / "replogle-weissman-2022-k562-essential-perturbation-generalization.json"
        ).read_text()
    )
    folds = kfold_gene_splits(experiment["perturbations"], n_folds=5, seed=42)
    val_sets = [set(fold["val"]) for fold in folds]
    test_sets = [set(fold["test"]) for fold in folds]
    for i in range(5):
        assert val_sets[i].isdisjoint(test_sets[i])
        assert set(folds[i]["train"]).isdisjoint(val_sets[i] | test_sets[i])
        for j in range(i + 1, 5):
            assert val_sets[i].isdisjoint(val_sets[j])
            assert test_sets[i].isdisjoint(test_sets[j])
    assert len(set.union(*val_sets)) == sum(len(v) for v in val_sets) == 675
    assert sorted(set.union(*test_sets)) == experiment["perturbations"]


def test_per_condition_control_sampling_avoids_sorted_prefix_bias_and_condition_cloning() -> None:
    split = {
        "perturbations": ["G1", "G2"],
        "folds": [
            {
                "id": "holdout-b",
                "test_context": "context-b",
                "train_contexts": ["context-a"],
            }
        ],
    }
    n_controls = 100
    rows = []
    expressions = []
    for index in range(n_controls):
        rows.append(
            {
                "context": "context-a",
                "model_perturbation": "control" if index < 20 else ("G1" if index < 60 else "G2"),
                "cell": f"context-a-cell-{index}",
            }
        )
        expressions.append([float(index), float(index + 1), float(index + 2)])
    for index in range(n_controls):
        rows.append(
            {
                "context": "context-b",
                "model_perturbation": "control",
                "cell": f"context-b-ctrl-{index:03d}",
            }
        )
        expressions.append([float(index), float(index * 2), float(index * 3)])
    for perturbation, size in [("G1", 20), ("G2", 20)]:
        for index in range(size):
            rows.append(
                {
                    "context": "context-b",
                    "model_perturbation": perturbation,
                    "cell": f"context-b-{perturbation}-{index}",
                }
            )
            expressions.append([10.0, 20.0, 30.0])

    obs = pd.DataFrame(rows).set_index("cell")
    data = AnnData(
        X=np.asarray(expressions, dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=["gene-0", "gene-1", "gene-2"]),
    )

    by_condition = sample_heldout_controls_by_condition(data, split, 0, seed=42)
    g1_sources = by_condition["G1"].obs["source_obs_name"].tolist()
    g2_sources = by_condition["G2"].obs["source_obs_name"].tolist()
    assert len(set(g1_sources)) == 20
    assert len(set(g2_sources)) == 20
    assert g1_sources != g2_sources
    # Neither sample is sorted nor restricted to the earliest row prefix.
    assert g1_sources != sorted(g1_sources)
    assert max(int(name.rsplit("-", 1)[-1]) for name in g1_sources) >= 50
    assert max(int(name.rsplit("-", 1)[-1]) for name in g2_sources) >= 50

    cpa_queries = build_counterfactual_queries(data, split, 0, seed=42)
    cpa_g1 = cpa_queries.obs.loc[cpa_queries.obs["perturbation"] == "context-b::G1", "source_obs_name"].tolist()
    cpa_g2 = cpa_queries.obs.loc[cpa_queries.obs["perturbation"] == "context-b::G2", "source_obs_name"].tolist()
    assert cpa_g1 == g1_sources
    assert cpa_g2 == g2_sources

    scdis_controls = select_scdisinfact_controls_by_condition(data, split, 0, seed=42)
    trvae_controls = select_trvae_controls_by_condition(data, split, 0, seed=42)
    assert scdis_controls["G1"].obs["source_obs_name"].tolist() == g1_sources
    assert scdis_controls["G2"].obs["source_obs_name"].tolist() == g2_sources
    assert trvae_controls["G1"].obs["source_obs_name"].tolist() == g1_sources
    assert trvae_controls["G2"].obs["source_obs_name"].tolist() == g2_sources

    biolord_pool_prediction = ad.concat(
        [
            AnnData(
                X=np.column_stack(
                    [
                        np.arange(n_controls, dtype=np.float32),
                        np.full(n_controls, offset, dtype=np.float32),
                        np.zeros(n_controls, dtype=np.float32),
                    ]
                ),
                obs=pd.DataFrame(
                    {"model_perturbation": [condition] * n_controls},
                    index=[f"pred-{condition}-{index}" for index in range(n_controls)],
                ),
                var=data.var.copy(),
            )
            for condition, offset in [("G1", 1.0), ("G2", 2.0)]
        ]
    )
    relabeled_biolord = relabel_biolord_predictions(
        biolord_pool_prediction,
        split,
        0,
        population_sizes={"G1": 20, "G2": 20},
        seed=42,
    )
    biolord_g1_idx = relabeled_biolord[relabeled_biolord.obs["perturbation"] == "context-b::G1"].X[:, 0].tolist()
    biolord_g2_idx = relabeled_biolord[relabeled_biolord.obs["perturbation"] == "context-b::G2"].X[:, 0].tolist()
    assert biolord_g1_idx != biolord_g2_idx
    assert biolord_g1_idx != sorted(biolord_g1_idx)
    assert max(biolord_g1_idx) >= 50

    pop_baselines = predict_context_baselines(data, split, 0, capability="population", seed=42)
    nc_g1 = np.asarray(pop_baselines["no-change"][pop_baselines["no-change"].obs["perturbation"] == "context-b::G1"].X)
    nc_g2 = np.asarray(pop_baselines["no-change"][pop_baselines["no-change"].obs["perturbation"] == "context-b::G2"].X)
    assert not np.array_equal(nc_g1, nc_g2)
    assert float(nc_g1[:, 0].max()) >= 50.0
    assert float(nc_g2[:, 0].max()) >= 50.0


def test_context_baselines_cli_materializes_point_and_lifted_population_bundles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = []
    expressions = []
    for context_idx, context in enumerate(["context-a", "context-b"]):
        for perturbation, shift in [("control", 0.0), ("G1", 1.5), ("G2", 2.5)]:
            for cell_idx in range(4):
                is_ctrl = perturbation == "control"
                rows.append(
                    {
                        "context": context,
                        "model_perturbation": perturbation,
                        "is_control": is_ctrl,
                        "evaluation_condition": "control" if is_ctrl else f"{context}::{perturbation}",
                        "cell": f"{context}-{perturbation}-{cell_idx}",
                    }
                )
                base = float(context_idx + 1 + cell_idx * 0.25 + shift)
                expressions.append([base, base + 0.5, base + 1.0])
    obs = pd.DataFrame(rows).set_index("cell")
    data = AnnData(
        X=np.asarray(expressions, dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=["gene-0", "gene-1", "gene-2"]),
    )
    data_path = tmp_path / "raw.h5ad"
    data.write_h5ad(data_path)
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    data_manifest = tmp_path / "raw.manifest.json"
    data_manifest.write_text(json.dumps({"artifact": {"sha256": data_sha}}) + "\n")

    split = {
        "id": "context-cli-test",
        "dataset": "context-cli-test",
        "contexts": ["context-a", "context-b"],
        "perturbations": ["G1", "G2"],
        "prediction_population_policy": {"mode": "match-observed", "control_sampling": "without-replacement"},
        "folds": [
            {
                "id": "holdout-b",
                "test_context": "context-b",
                "train_contexts": ["context-a"],
            }
        ],
    }
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split) + "\n")
    runs_root = tmp_path / "runs"

    monkeypatch.setattr(
        "sys.argv",
        [
            "context_baselines.py",
            "--data",
            str(data_path),
            "--split",
            str(split_path),
            "--fold",
            "0",
            "--runs-root",
            str(runs_root),
        ],
    )
    assert run_context_baselines_cli() == 0

    expected_ctrl_mean = data.X[
        (data.obs["context"] == "context-b") & (data.obs["model_perturbation"] == "control")
    ].mean(axis=0)
    for model in ["no-change", "fold-mean", "linear"]:
        pred_dir = runs_root / "context-cli-test" / model / "holdout-b" / "seed-42" / "predictions"
        point_path = pred_dir / "predictions.h5ad"
        lifted_path = pred_dir / "population-lifted.h5ad"
        assert point_path.is_file()
        assert lifted_path.is_file()
        point_manifest = json.loads(point_path.with_suffix(".manifest.json").read_text())
        lifted_manifest = json.loads(lifted_path.with_suffix(".manifest.json").read_text())
        assert point_manifest["capability"] == "point"
        assert lifted_manifest["capability"] == "population"
        point_adata = ad.read_h5ad(point_path)
        lifted_adata = ad.read_h5ad(lifted_path)
        assert point_adata.shape == (2, 3)
        assert lifted_adata.shape == (8, 3)
        if model == "no-change":
            np.testing.assert_allclose(point_adata.X[0], expected_ctrl_mean, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(point_adata.X[1], expected_ctrl_mean, rtol=1e-6, atol=1e-7)


def test_predict_biolord_populations_and_scdisinfact_mapping_totals_stream_per_condition() -> None:
    import torch

    split = {
        "perturbations": ["G1", "G2"],
        "folds": [{"id": "holdout-b", "test_context": "ctx-b", "train_contexts": ["ctx-a"]}],
    }
    rows = []
    counts_mat = []
    for i in range(6):
        rows.append({"context": "ctx-a", "model_perturbation": "control" if i < 2 else ("G1" if i < 4 else "G2")})
        counts_mat.append([float(i + 1), float(i + 2)])
    for i in range(10):
        rows.append({"context": "ctx-b", "model_perturbation": "control"})
        counts_mat.append([float(i + 1), float(2 * i + 1)])
    for cond, n in [("G1", 3), ("G2", 4)]:
        for i in range(n):
            rows.append({"context": "ctx-b", "model_perturbation": cond})
            counts_mat.append([5.0 + i, 6.0 + i])
    obs = pd.DataFrame(rows, index=[f"cell-{i}" for i in range(len(rows))])
    counts_adata = AnnData(X=np.asarray(counts_mat, dtype=np.float32), obs=obs, var=pd.DataFrame(index=["g0", "g1"]))
    raw_adata = AnnData(
        X=np.log1p(counts_adata.X * 100.0).astype(np.float32),
        obs=obs.copy(),
        var=counts_adata.var.copy(),
    )

    code_map = {"control": 0, "G1": 1, "G2": 2}

    class _StreamingBiolord:
        device = torch.device("cpu")
        max_batch_seen = 0

        class _Mod:
            def eval(self) -> None:
                return None

            def get_expression(self, ds):
                _StreamingBiolord.max_batch_seen = max(_StreamingBiolord.max_batch_seen, int(ds["X"].shape[0]))
                shift = ds["model_perturbation"].to(torch.float32) * 10.0
                return ds["X"] + shift, None

        module = _Mod()

        def get_dataset(self, adata: AnnData, indices=None):
            sub = adata if indices is None else adata[np.asarray(indices, dtype=np.int64)]
            codes = [code_map[str(lbl)] for lbl in sub.obs["model_perturbation"]]
            return {
                "X": torch.as_tensor(np.asarray(sub.X), dtype=torch.float32),
                "model_perturbation": torch.tensor(codes, dtype=torch.long)[:, None],
            }

    streamed = predict_biolord_populations(_StreamingBiolord(), raw_adata, split, 0, seed=42)
    assert _StreamingBiolord.max_batch_seen == 4
    assert streamed.obs["perturbation"].value_counts().to_dict() == {"ctx-b::G2": 4, "ctx-b::G1": 3}

    # scDisInFact per-condition mapping controls + panel target sums
    by_cond = select_scdisinfact_controls_by_condition(counts_adata, split, 0, seed=42)
    totals = heldout_control_panel_totals(raw_adata, by_cond)
    assert isinstance(totals, dict) and set(totals) == {"G1", "G2"}
    native = {"G1": np.asarray(by_cond["G1"].X) + 1.0, "G2": np.asarray(by_cond["G2"].X) + 2.0}
    scaled = scale_predictions_to_panel_log1p(native, totals)
    packaged = build_prediction_adata(
        scaled,
        counts_adata.var,
        test_context="ctx-b",
        population_sizes={"G1": 3, "G2": 4},
        controls=by_cond,
        panel_target_sums=totals,
    )
    assert packaged.shape == (7, 2)
    assert packaged.obs.loc[packaged.obs["perturbation"] == "ctx-b::G1", "source_obs_name"].tolist() == (
        by_cond["G1"].obs["source_obs_name"].tolist()
    )
