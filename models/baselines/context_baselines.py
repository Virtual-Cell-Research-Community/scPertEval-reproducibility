"""Leakage-free point baselines for leave-one-context-out experiments."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from workflows.population_lift import _rng, lift_prediction_population, lifted_manifest, manifest_is_current
from workflows.predictions import build_prediction_manifest, expected_test_conditions
from workflows.preparation_utils import file_checksum
from workflows.run_contract import begin_run, complete_run, repository_revision

HERE = Path(__file__).resolve().parent
ROOT = REPOSITORY_ROOT


def _mean(matrix) -> np.ndarray:
    """Match ``scperteval.dataset.Dataset.control_mean`` (float32 CSR mean) for exact zero PBULK deltas."""
    return np.asarray(matrix.mean(axis=0)).ravel()


def _mean_f64(matrix) -> np.ndarray:
    """Accumulate sparse or dense column means in float64 without sequential float32 drift."""
    if sp.issparse(matrix):
        return np.asarray(matrix.astype(np.float64).mean(axis=0)).ravel()
    return np.asarray(matrix, dtype=np.float64).mean(axis=0).ravel()


def _context_linear_prediction(
    data: ad.AnnData,
    *,
    train_contexts: list[str],
    test_context: str,
    model_conditions: list[str],
    ridge: float,
) -> list[np.ndarray]:
    """Joint ridge model of control-centered deltas over conditions and control-state PCs."""
    contexts = data.obs["context"].astype(str).to_numpy()
    perturbations = data.obs["model_perturbation"].astype(str).to_numpy()
    control_means = {
        context: _mean_f64(data.X[(contexts == context) & (perturbations == "control")])
        for context in [*train_contexts, test_context]
    }

    train_controls = np.vstack([control_means[context] for context in train_contexts])
    center = train_controls.mean(axis=0)
    centered_controls = train_controls - center
    _, _, components = np.linalg.svd(centered_controls, full_matrices=False)
    n_context_components = min(max(len(train_contexts) - 1, 0), components.shape[0])
    components = components[:n_context_components]

    n_conditions = len(model_conditions)
    design_rows = []
    response_rows = []
    for context_index, context in enumerate(train_contexts):
        context_scores = centered_controls[context_index] @ components.T
        for condition_index, condition in enumerate(model_conditions):
            condition_mask = (contexts == context) & (perturbations == condition)
            if not condition_mask.any():
                raise ValueError(f"training context {context!r} has no cells for {condition!r}")
            row = np.zeros(1 + n_conditions + n_context_components, dtype=np.float64)
            row[0] = 1.0
            row[1 + condition_index] = 1.0
            row[1 + n_conditions :] = context_scores
            design_rows.append(row)
            response_rows.append(_mean_f64(data.X[condition_mask]) - control_means[context])

    design = np.vstack(design_rows)
    response = np.vstack(response_rows)
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ response)

    test_scores = (control_means[test_context] - center) @ components.T
    predictions = []
    for condition_index in range(n_conditions):
        row = np.zeros(design.shape[1], dtype=np.float64)
        row[0] = 1.0
        row[1 + condition_index] = 1.0
        row[1 + n_conditions :] = test_scores
        predictions.append((control_means[test_context] + (row @ coefficients)).astype(np.float32))
    return predictions


def _truth_identity(truth_path: Path, data_manifest: Path) -> str:
    """Return a stable identity for prepared truth matching ``lift_production_predictions``."""
    if data_manifest.is_file():
        manifest = json.loads(data_manifest.read_text())
        for key in ("artifact", "output"):
            checksum = manifest.get(key, {}).get("sha256")
            if checksum:
                return f"sha256:{checksum}"
    status = truth_path.stat()
    return f"stat-v1:{status.st_size}:{status.st_mtime_ns}"


def _atomic_write_h5ad(data: ad.AnnData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".h5ad")
    os.close(descriptor)
    try:
        data.write_h5ad(temporary, compression="gzip")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def predict_context_baselines(
    data: ad.AnnData,
    split: dict,
    fold: int | str,
    *,
    capability: str = "point",
    population_size: int | None = None,
    seed: int = 42,
    linear_ridge: float = 1.0,
) -> dict[str, ad.AnnData]:
    """Predict held-out profiles or populations without using held-out treated cells."""
    fold_spec = (
        split["folds"][fold] if isinstance(fold, int) else next(item for item in split["folds"] if item["id"] == fold)
    )
    test_context = str(fold_spec["test_context"])
    train_contexts = list(map(str, fold_spec["train_contexts"]))
    expected = expected_test_conditions(split, fold, capability)
    model_conditions = [condition.removeprefix(f"{test_context}::") for condition in expected]

    contexts = data.obs["context"].astype(str).to_numpy()
    perturbations = data.obs["model_perturbation"].astype(str).to_numpy()
    test_control_mask = (contexts == test_context) & (perturbations == "control")
    control_indices = np.flatnonzero(test_control_mask)
    if not len(control_indices):
        raise ValueError(f"held-out context {test_context!r} has no controls")
    test_control = _mean(data.X[test_control_mask])
    linear_point_predictions = _context_linear_prediction(
        data,
        train_contexts=train_contexts,
        test_context=test_context,
        model_conditions=model_conditions,
        ridge=linear_ridge,
    )
    no_change_rows = []
    transfer_rows = []
    linear_rows = []
    if capability == "population":
        if population_size is None:
            population_sizes = {
                condition: int(((contexts == test_context) & (perturbations == condition)).sum())
                for condition in model_conditions
            }
        else:
            population_sizes = {condition: population_size for condition in model_conditions}
        if any(size <= 0 for size in population_sizes.values()):
            raise ValueError(f"held-out treated populations are empty: {population_sizes}")

    for condition_index, condition in enumerate(model_conditions):
        deltas = []
        for context in train_contexts:
            control = _mean_f64(data.X[(contexts == context) & (perturbations == "control")])
            treated_mask = (contexts == context) & (perturbations == condition)
            if not treated_mask.any():
                raise ValueError(f"training context {context!r} has no cells for {condition!r}")
            deltas.append(_mean_f64(data.X[treated_mask]) - control)
        mean_delta = np.mean(deltas, axis=0)
        linear_point = linear_point_predictions[condition_index]
        if capability == "population":
            size = population_sizes[condition]
            replace = len(control_indices) < size
            no_change_selected = _rng(seed, "no-change", test_context, condition).choice(
                control_indices,
                size,
                replace=replace,
            )
            transfer_selected = _rng(seed, "fold-mean", test_context, condition).choice(
                control_indices,
                size,
                replace=replace,
            )
            linear_selected = _rng(seed, "linear", test_context, condition).choice(
                control_indices,
                size,
                replace=replace,
            )
            no_change_rows.append(data.X[no_change_selected])
            transfer_controls = data.X[transfer_selected]
            transfer_dense = (
                transfer_controls.toarray() if sp.issparse(transfer_controls) else np.asarray(transfer_controls)
            )
            linear_controls = data.X[linear_selected]
            linear_dense = linear_controls.toarray() if sp.issparse(linear_controls) else np.asarray(linear_controls)
            transfer_rows.append(np.maximum(transfer_dense + mean_delta, 0.0))
            linear_rows.append(np.maximum(linear_dense + (linear_point - test_control), 0.0))
        elif capability == "point":
            no_change_rows.append(test_control)
            transfer_rows.append((_mean_f64(data.X[test_control_mask]) + mean_delta).astype(np.float32))
            linear_rows.append(linear_point)
        else:
            raise ValueError(f"unknown prediction capability: {capability}")

    def bundle(rows: list) -> ad.AnnData:
        if capability == "population":
            matrix = (
                sp.vstack(rows, format="csr")
                if rows and all(sp.issparse(row) for row in rows)
                else np.vstack([row.toarray() if sp.issparse(row) else row for row in rows]).astype(np.float32)
            )
            labels = [
                condition
                for condition, model_condition in zip(expected, model_conditions, strict=True)
                for _ in range(population_sizes[model_condition])
            ]
        else:
            matrix = np.vstack(rows).astype(np.float32)
            labels = expected
        result = ad.AnnData(
            X=matrix,
            obs=pd.DataFrame(
                {"perturbation": labels},
                index=[f"prediction-{index}" for index in range(len(labels))],
            ),
            var=pd.DataFrame(index=data.var_names.copy()),
        )
        return result

    return {
        "no-change": bundle(no_change_rows),
        "fold-mean": bundle(transfer_rows),
        "linear": bundle(linear_rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--data-manifest",
        type=Path,
        help="prepared model-view manifest (default: <data stem>.manifest.json)",
    )
    parser.add_argument("--capability", choices=["point", "population"], default="point")
    parser.add_argument(
        "--lift-population",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="materialize population-lifted.h5ad alongside point predictions (default: true)",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        help="fixed smoke-test override; default matches each observed treated population",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--linear-ridge", type=float, default=1.0)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["no-change", "fold-mean", "linear"],
        help="subset to materialize (default: no-change, fold-mean, and linear)",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    split = json.loads(args.split.read_text())
    fold: int | str = int(args.fold) if args.fold.isdigit() else args.fold
    fold_index = (
        fold
        if isinstance(fold, int)
        else next(index for index, item in enumerate(split["folds"]) if str(item.get("id")) == str(fold))
    )
    fold_spec = split["folds"][fold_index]
    fold_id = str(fold_spec.get("id", fold))
    data_manifest = args.data_manifest or args.data.with_suffix(".manifest.json")
    if not data_manifest.is_file():
        raise FileNotFoundError(data_manifest)
    models = args.models or ["no-change", "fold-mean", "linear"]
    should_lift = args.capability == "point" and args.lift_population and args.population_size is None
    revision = repository_revision(ROOT)
    handles = {
        model: begin_run(
            args.runs_root,
            experiment=split["id"],
            model=model,
            fold=fold_id,
            seed=args.seed,
            configuration={
                "capability": args.capability,
                "population_size": args.population_size or "match-observed",
                "linear_ridge": args.linear_ridge if model == "linear" else None,
            },
            inputs={"model_view_manifest": data_manifest, "split_manifest": args.split},
            command=[sys.executable, *sys.argv],
            repo_root=ROOT,
            force=args.force,
        )
        for model in models
    }

    truth_identity = _truth_identity(args.data, data_manifest)
    split_sha256 = file_checksum(args.split)

    def _lift_is_ready(model: str) -> bool:
        if not should_lift or args.force:
            return not should_lift
        pred_dir = handles[model].directory / "predictions"
        source_manifest_path = pred_dir / "predictions.manifest.json"
        if not source_manifest_path.is_file():
            return False
        source_sha256 = json.loads(source_manifest_path.read_text())["artifact"]["sha256"]
        return manifest_is_current(
            pred_dir / "population-lifted.manifest.json",
            source_prediction_sha256=source_sha256,
            truth_identity=truth_identity,
            split_manifest_sha256=split_sha256,
            model_id=model,
        )

    if all(handle.skipped and _lift_is_ready(model) for model, handle in handles.items()):
        print(f"all verified baseline runs already complete for {split['id']} {fold_id} seed {args.seed}")
        return 0

    data = ad.read_h5ad(args.data)
    predictions = (
        predict_context_baselines(
            data,
            split,
            fold_index,
            capability=args.capability,
            population_size=args.population_size,
            seed=args.seed,
            linear_ridge=args.linear_ridge,
        )
        if any(not handle.skipped for handle in handles.values())
        else {}
    )
    for model in models:
        handle = handles[model]
        output = handle.directory / "predictions" / "predictions.h5ad"
        manifest_path = output.with_suffix(".manifest.json")
        if handle.skipped:
            print(f"skipping verified completed run: {handle.directory}")
            prediction = ad.read_h5ad(output)
            manifest = json.loads(manifest_path.read_text())
        else:
            prediction = predictions[model]
            output.parent.mkdir(parents=True, exist_ok=True)
            prediction.write_h5ad(output, compression="gzip")
            manifest = build_prediction_manifest(
                prediction_path=output,
                truth_path=args.data,
                dataset_manifest_path=data_manifest,
                split_manifest_path=args.split,
                capability=args.capability,
                model_id=model,
                implementation_revision=revision,
                adapter_revision=revision,
                fold=fold_index,
                seed=args.seed,
                environment="uv.lock",
                command=" ".join([sys.executable, *sys.argv]),
                minimum_cells_per_condition=args.population_size if args.capability == "population" else None,
            )
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            complete_run(
                handle,
                {
                    "prediction": output,
                    "prediction_manifest": manifest_path,
                },
                precomputed_checksums={"prediction": manifest["artifact"]["sha256"]},
            )
            print(f"wrote {prediction.shape} {model} predictions to {output}")

        if should_lift and not _lift_is_ready(model):
            lifted_path = handle.directory / "predictions" / "population-lifted.h5ad"
            lifted_manifest_path = lifted_path.with_suffix(".manifest.json")
            lifted = lift_prediction_population(
                data,
                prediction,
                split,
                fold_index,
                seed=args.seed,
                model_id=model,
            )
            _atomic_write_h5ad(lifted, lifted_path)
            lift_record = lifted_manifest(
                output_path=lifted_path,
                source_prediction_path=output,
                truth_path=args.data,
                split_manifest_path=args.split,
                model_id=model,
                fold=fold_index,
                seed=args.seed,
                source_prediction_sha256=manifest["artifact"]["sha256"],
                truth_identity=truth_identity,
                split_manifest_sha256=split_sha256,
            )
            temporary_manifest = lifted_manifest_path.with_suffix(".tmp")
            temporary_manifest.write_text(json.dumps(lift_record, indent=2, sort_keys=True) + "\n")
            os.replace(temporary_manifest, lifted_manifest_path)
            print(f"lifted {lifted.shape} {model} population predictions to {lifted_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
