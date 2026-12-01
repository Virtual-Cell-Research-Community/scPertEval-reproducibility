"""Train the public STRING+GO TxPert variant on one frozen perturbation fold.

The public TxPert release contains the model, datasets, optimization logic, and inference
entry point, but omits its ``Trainer.fit`` entry point. This adapter reconstructs that small
piece from the released public checkpoint: 50 epochs, AdamW at 1e-3, five warm-up epochs,
cosine decay, and validation Pearson-delta selection with patience 40. Test responses are
never evaluated during training (the upstream validation hook evaluates both validation and
test on every epoch); only the frozen validation perturbations drive selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import types
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from workflows.model_runs import add_point_run_arguments, begin_point_model_run

IMPLEMENTATION_REVISION = "valence-labs/TxPert@08d82eea86746b044cf7531f4ec8c5f60e1cb73f"
ENVIRONMENT = "models/pixi.toml#txpert-public"

MODEL_ARGS = {
    "model_type": "txpert",
    "no_basal_model": False,
    "no_pert_model": False,
    "hidden_dim": 512,
    "latent_dim": 64,
    "dropout": 0.2,
    "use_batch_norm": True,
    "use_layer_norm": False,
    "omit_cntr": False,
    "mse_weight": 1.0,
    "slow_benchmark": False,
    "cntr_model": {
        "model_type": "mlp",
        "rank": 16,
        "decode_latent": False,
        "use_batch_norm": True,
        "use_layer_norm": False,
    },
    "pert_model": {
        "model_type": "exphormer",
        "layer_type": "exphormer_w_mpnn",
        "num_layers": 4,
        "hidden_dim": 128,
        "skip": "skip_cat",
        "dropout": 0.1,
        "num_heads": 2,
        "concat": True,
        "add_self_loops": True,
        "expander_degree": 3,
        "add_reverse_edges": True,
        "use_edge_weight": False,
        "use_struc_feat": False,
        "pos_enc": "none",
        "union_edge_type": "multihot",
        "edge_feat_map_type": "linear",
    },
}

GRAPH_ARGS = {
    "graph_cfg": {
        "graph0": {
            "graph_type": "string",
            "reduce2perts": True,
            "norm_weights": True,
            "mode": "top_20",
        },
        "graph1": {
            "graph_type": "go",
            "reduce2perts": True,
            "norm_weights": False,
            "mode": "top_20",
        },
    }
}


def txpert_annotations(data: ad.AnnData) -> None:
    """Add exactly the metadata fields used by the official TxPert dataset class."""
    labels = data.obs["perturbation"].astype(str)
    controls = data.obs["is_control"].astype(bool)
    conditions = labels.where(~controls, "ctrl") + np.where(controls, "", "+ctrl")
    data.obs["condition"] = conditions.to_numpy()
    data.obs["condition_name"] = ("K562_" + conditions + "_1+1").to_numpy()
    data.obs["control"] = controls.astype(np.int8).to_numpy()
    data.obs["cell_line"] = "K562"
    data.obs["batch"] = data.obs["batch"].astype(str).to_numpy()


def _split_data(data: ad.AnnData, fold: dict) -> tuple[ad.AnnData, ad.AnnData, ad.AnnData, ad.AnnData]:
    """Split development cells without touching held-out test treated cells."""
    labels = data.obs["perturbation"].astype(str)
    controls = data.obs["is_control"].astype(bool)
    control = data[controls.to_numpy()].copy()
    train = data[(~controls & labels.isin(fold["train"])).to_numpy()].copy()
    validation = data[(~controls & labels.isin(fold["val"])).to_numpy()].copy()
    development = data[(controls | labels.isin(fold["train"]) | labels.isin(fold["val"])).to_numpy()].copy()
    return train, validation, control, development


def _condition_ids(data: ad.AnnData, pert2id: dict[str, int]) -> pd.Series:
    return pd.Series([[pert2id[label]] for label in data.obs["perturbation"].astype(str)], index=data.obs_names)


def cache_matched_average_controls(dataset) -> None:
    """Cache TxPert's exact batch-matched average control tensors.

    Upstream recomputes the same mean over every control cell for every treated-cell
    ``__getitem__`` call when both ``match_cntr`` and ``avg_cntr`` are enabled. A K562 fold
    therefore performs the identical large GPU reduction hundreds of thousands of times.
    Cache one tensor per ``(cell type, batch)`` pair without changing which controls enter
    the mean or any downstream arithmetic.
    """
    if not (dataset.match_cntr and dataset.avg_cntr):
        return
    cache: dict[tuple[object, object], object] = {}

    def cached_control(self, idx: int):
        cell_type = self.treatment_cell_types.iloc[idx]
        batch = self.treatment_cell_batches.iloc[idx]
        key = (cell_type, batch)
        if key not in cache:
            indices = self.control_ct_batch_indices[cell_type][batch]
            if not len(indices):
                raise ValueError(f"no TxPert controls for cell_type={cell_type!r}, batch={batch!r}")
            cache[key] = self.control_data[indices, :].mean(0)
        return cache[key]

    dataset._get_control_data = types.MethodType(cached_control, dataset)
    dataset._matched_average_control_cache = cache


def build_control_batch_queries(
    controls: ad.AnnData,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Compute per-(cell_line, batch) control means and empirical control weights."""
    if controls.n_obs == 0:
        raise ValueError("TxPert prediction requires at least one control cell")
    if "is_control" in controls.obs and not controls.obs["is_control"].astype(bool).all():
        raise ValueError("TxPert control queries must contain control cells only")
    cell_lines = controls.obs["cell_line"].astype(str).to_numpy()
    batches = controls.obs["batch"].astype(str).to_numpy()
    pairs = sorted({(str(cell_line), str(batch)) for cell_line, batch in zip(cell_lines, batches, strict=True)})

    means: list[np.ndarray] = []
    counts: list[int] = []
    out_cell_lines: list[str] = []
    out_batches: list[str] = []
    for cell_line, batch in pairs:
        mask = (cell_lines == cell_line) & (batches == batch)
        subset = controls.X[mask]
        mean = np.asarray(subset.mean(axis=0)).ravel().astype(np.float32)
        means.append(mean)
        counts.append(int(mask.sum()))
        out_cell_lines.append(cell_line)
        out_batches.append(batch)

    weights = np.asarray(counts, dtype=np.float64) / float(controls.n_obs)
    return np.vstack(means).astype(np.float32), weights, out_cell_lines, out_batches


def checkpoint_callback_kwargs(checkpoint_dir: Path) -> dict[str, object]:
    """Return Lightning ModelCheckpoint settings aligned with per-epoch validation monitoring."""
    return {
        "dirpath": checkpoint_dir,
        "filename": "best-{epoch:02d}-{val_pearson_delta:.4f}",
        "monitor": "val_pearson_delta",
        "mode": "max",
        "save_top_k": 1,
        "save_last": True,
        "every_n_epochs": 1,
    }


def _make_dataset(data, controls, pert2id, *, device, include_controls):
    from gspp.constants import ObsmKey
    from gspp.data.datamodule import XcelltypePerturbDataset

    control_names = controls.obs["condition_name"] if include_controls else None
    dataset = XcelltypePerturbDataset(
        data,
        controls,
        _condition_ids(data, pert2id),
        data.obs["condition_name"],
        device=device,
        train_cond_names=control_names,
        match_cntr=True,
        avg_cntr=True,
        obsm_key=ObsmKey.RAW,
    )
    if include_controls:
        # The pinned upstream dataset extends the training set with literal ``["ctrl"]``
        # labels, while TxPert indexes the graph embedding tensor with every label. The
        # released public graph reserves the final numeric node for control, so restore that
        # intended ID here. Without this correction, upstream fails on its first control cell
        # by attempting to index a tensor with the characters in the string ``"ctrl"``.
        dataset.pert_conditions = pd.Series(
            list(dataset.pert_conditions.iloc[: data.n_obs]) + [[pert2id["ctrl"]]] * controls.n_obs
        )
    cache_matched_average_controls(dataset)
    return dataset


def _build_datamodule(data: ad.AnnData, fold: dict, pert2id: dict[str, int], batch_size: int, device: str):
    import lightning as light
    from gspp.data.data_utils import collate_fn
    from torch.utils.data import DataLoader

    train, validation, controls, development = _split_data(data, fold)

    class FrozenTxPertDataModule(light.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.adata = development
            self.control_data = controls
            self.id2pert = {value: key for key, value in pert2id.items()}
            self.subgroup = {"test_subgroup": {}}
            self.train_data = _make_dataset(train, controls, pert2id, device=device, include_controls=True)
            self.val_data = _make_dataset(validation, controls, pert2id, device=device, include_controls=False)

        def train_dataloader(self):
            return DataLoader(
                self.train_data,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_fn,
                drop_last=True,
            )

        def val_dataloader(self):
            return DataLoader(self.val_data, batch_size=batch_size, collate_fn=collate_fn)

    return FrozenTxPertDataModule()


def predict_test_centroids(
    model,
    controls: ad.AnnData,
    test_targets: list[str],
    pert2id: dict[str, int],
    *,
    device: str,
    batch_size: int = 64,
) -> ad.AnnData:
    """Predict one control-batch-weighted centroid per held-out test perturbation."""
    import torch

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    ordered_targets = sorted({str(target) for target in test_targets})
    if not ordered_targets:
        raise ValueError("test_targets must not be empty")
    control_means, weights, cell_lines, _ = build_control_batch_queries(controls)
    n_groups = len(weights)

    model.eval()
    model.to(device)
    centroids: list[np.ndarray] = []
    for target in ordered_targets:
        if target not in pert2id:
            raise ValueError(f"held-out perturbation {target!r} is absent from pert2id")
        pert_id = int(pert2id[target])
        group_outputs: list[np.ndarray] = []
        for start in range(0, n_groups, batch_size):
            stop = min(start + batch_size, n_groups)
            size = stop - start
            cntr_tensor = torch.as_tensor(control_means[start:stop], dtype=torch.float32, device=device)
            p_tensor = torch.zeros((size, 2), dtype=torch.float32, device=device)
            pert_idxs = [[pert_id] for _ in range(size)]
            batch_cell_types = cell_lines[start:stop]
            with torch.inference_mode():
                prediction = model.sample_inference(cntr_tensor, pert_idxs, p_tensor, batch_cell_types)
            group_outputs.append(prediction.detach().cpu().numpy().astype(np.float64, copy=False))
        stacked = np.concatenate(group_outputs, axis=0)
        centroids.append((weights @ stacked).astype(np.float32))

    obs = pd.DataFrame(
        {"perturbation": ordered_targets},
        index=[f"txpert-{target}" for target in ordered_targets],
    )
    return ad.AnnData(
        X=np.vstack(centroids).astype(np.float32, copy=False),
        obs=obs,
        var=pd.DataFrame(index=controls.var_names.copy()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="replogle22k562-essential")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--early-stop-patience", type=int, default=40)
    add_point_run_arguments(parser)
    args = parser.parse_args()

    import lightning as light
    import torch
    from gspp import constants
    from gspp.data.graphmodule import GSPGraph
    from gspp.predictor import PertPredictor
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    class ValidationOnlyPredictor(PertPredictor):
        def on_validation_epoch_end(self):
            self.general_validation_epoch(constants.VAL, self.trainer.datamodule.val_dataloader())

    # Preserve the released five-epoch warm-up for real 50-epoch runs while keeping deliberately
    # truncated smoke tests valid: SequentialLR cannot hand off to a zero-length cosine schedule.
    warmup_epochs = min(5, max(args.max_epochs - 1, 0))
    configuration = {
        "model": copy.deepcopy(MODEL_ARGS),
        "graphs": copy.deepcopy(GRAPH_ARGS),
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "early_stop_patience": args.early_stop_patience,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "scheduler": {
            "warmup_epochs": warmup_epochs,
            "type": "cosine",
            "total_epochs": args.max_epochs,
        },
        "native_input": "normalize_total_10000_log1p",
        "training_entry_point": "reconstructed from released checkpoint metadata",
        "matched_average_controls": "exact-per-cell-type-batch-cache",
        "checkpoint_every_n_epochs": 1,
        "test_prediction": "control-batch-weighted-centroids",
    }
    run = begin_point_model_run(
        args,
        repository_root=REPOSITORY_ROOT,
        model_id="txpert-public",
        environment=ENVIRONMENT,
        configuration=configuration,
    )
    if run.skipped:
        print(f"verified completed run; skipping {run.handle.directory}")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    light.seed_everything(args.seed, workers=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from gspp import metrics as gspp_metrics

    gspp_metrics.CELL_TYPE_MEAN_CONTROL.clear()
    gspp_metrics.PERT_MEANS.clear()

    data = ad.read_h5ad(run.raw_path)
    txpert_annotations(data)
    split = json.loads(run.split_manifest_path.read_text())
    fold = split["folds"][args.fold]
    targets = sorted(map(str, split["perturbations"]))
    pert2id = {gene: index for index, gene in enumerate(targets)}
    pert2id["ctrl"] = len(pert2id)
    datamodule = _build_datamodule(data, fold, pert2id, args.batch_size, device)
    graph = GSPGraph(
        pert2id=pert2id, gene2id={gene: index for index, gene in enumerate(data.var_names)}, **copy.deepcopy(GRAPH_ARGS)
    )

    init_args = {
        "input_dim": data.n_vars,
        "output_dim": data.n_vars,
        "adata_output_dim": data.n_vars,
        "graph": graph,
        "device": device,
        "lr": 0.001,
        "min_lr": 0.0,
        "weight_decay": 0.0,
        "lr_scheduler_args": {
            "warmup_epochs": warmup_epochs,
            "type": "cosine",
            "total_epochs": args.max_epochs,
        },
        "match_cntr_for_eval": True,
    }

    def predictor_args() -> dict:
        # PertPredictor destructively pops the nested model configuration during
        # construction, so every fresh model (including checkpoint reloads) needs a copy.
        return {**init_args, "model_args": copy.deepcopy(MODEL_ARGS)}

    run.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(**checkpoint_callback_kwargs(run.checkpoint_dir))
    trainer = light.Trainer(
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        max_epochs=args.max_epochs,
        deterministic=True,
        logger=False,
        callbacks=[
            checkpoint,
            EarlyStopping(
                monitor="val_pearson_delta",
                mode="max",
                patience=args.early_stop_patience,
            ),
        ],
    )
    model = ValidationOnlyPredictor(**predictor_args())
    trainer.fit(model, datamodule=datamodule)
    selected_path = Path(checkpoint.best_model_path or checkpoint.last_model_path)
    selected = ValidationOnlyPredictor.load_from_checkpoint(selected_path, **predictor_args())
    prediction = predict_test_centroids(
        selected,
        datamodule.control_data,
        list(map(str, fold["test"])),
        pert2id,
        device=device,
        batch_size=args.batch_size,
    )
    run.prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction.write_h5ad(run.prediction_path)
    run.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "selected_checkpoint": selected_path.name,
                "best_val_pearson_delta": float(checkpoint.best_model_score),
                "epochs_completed": int(trainer.current_epoch),
                "training_cells": len(datamodule.train_data),
                "validation_cells": len(datamodule.val_data),
                "test_perturbations": prediction.n_obs,
            }
        ]
    ).to_csv(run.metrics_path, index=False)
    run.complete(
        implementation_revision=IMPLEMENTATION_REVISION,
        checkpoints=[selected_path],
        evaluation_transform="identity",
    )
    print(f"completed {run.handle.directory}")


if __name__ == "__main__":
    main()
