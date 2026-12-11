"""Fit the pinned PerturBench LatentAdditive model on a frozen context fold."""
from __future__ import annotations

import argparse
import inspect
import json
import shutil
import sys
import tempfile
import time
import tomllib
from pathlib import Path

import anndata as ad
import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from omegaconf import OmegaConf
from perturbench.data.types import Batch
from perturbench.modelcore.models.latent_additive import LatentAdditive
from scipy import sparse
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.sams_vae_s.train_predict import context_split_masks
from models.state.context_config import control_sample_rng, model_conditions, observed_population_sizes
from models.trvae.context_config import build_prediction_adata
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import begin_run, complete_run, file_checksum, repository_revision

MODEL_ID = "latent-additive"
SEED = 42


def expression_tensor(matrix):
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return torch.as_tensor(matrix, dtype=torch.float32)


class ContextPairs:
    """Vectorize PerturBench's per-cell uniform, same-covariate control sampler."""

    def __init__(self, data, conditions, contexts, seed):
        self.expression = data.X
        self.rng = np.random.default_rng(seed)
        self.conditions = conditions
        self.contexts = contexts
        label_map = {name: index for index, name in enumerate(conditions)}
        label_map["control"] = -1
        self.labels = np.array([label_map[name] for name in data.obs.model_perturbation])
        self.lines = np.array([contexts.index(name) for name in data.obs.context])
        self.controls = [
            np.flatnonzero((self.lines == i) & (self.labels == -1)) for i in range(len(contexts))
        ]
        if any(len(pool) == 0 for pool in self.controls):
            raise ValueError("Missing context-specific controls")

    def __call__(self, rows):
        rows = np.asarray(rows)
        lines = self.lines[rows]
        controls = np.empty(len(rows), dtype=int)
        for i in np.unique(lines):
            mask = lines == i
            controls[mask] = self.rng.choice(self.controls[i], size=mask.sum())
        conditions = torch.zeros(len(rows), len(self.conditions))
        treated = self.labels[rows] >= 0
        conditions[np.flatnonzero(treated), self.labels[rows][treated]] = 1
        covariates = torch.nn.functional.one_hot(torch.from_numpy(lines), len(self.contexts)).float()
        return Batch(gene_expression=expression_tensor(self.expression[rows]),
                     controls=expression_tensor(self.expression[controls]), perturbations=conditions,
                     covariates={"context": covariates})


def main():
    conf_path = ROOT / "configs/models/latent-additive.toml"
    conf = tomllib.loads(conf_path.read_text())
    views = conf["input"]["views"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=views, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    impl, settings = conf["implementation"], conf["training"]
    model_file = Path(inspect.getfile(LatentAdditive))
    model_yaml = model_file.parents[2] / "configs/model/latent_additive.yaml"
    if file_checksum(model_yaml) != impl["model_config_sha256"] or file_checksum(model_file) != impl["source_sha256"]:
        raise ValueError("Installed model or defaults differ from pinned PerturBench source")
    model_settings = dict(OmegaConf.load(model_yaml))
    for key in ("_target_", "n_genes", "n_perts"):
        del model_settings[key]
    split_path = ROOT / "configs/experiments" / f"{args.dataset}.json"
    split = json.loads(split_path.read_text())
    if not 0 <= args.fold < len(split["folds"]):
        raise ValueError("Unknown fold")
    spec = split["folds"][args.fold]
    context = spec["test_context"]
    raw = ROOT / "models/data" / args.dataset / "raw.h5ad"
    meta = raw.with_suffix(".manifest.json")
    view = views[args.dataset]
    n_cells, n_genes = view["n_cells"], view["n_genes"]
    n_eval, raw_hash = view["n_evaluation_conditions"], view["raw_sha256"]
    if json.loads(meta.read_text())["output"]["sha256"] != raw_hash or file_checksum(raw) != raw_hash:
        raise ValueError("Prepared expression differs from the frozen model view")

    L.seed_everything(SEED, workers=True)
    started = time.monotonic()
    truth = ad.read_h5ad(raw, backed="r")
    try:
        sizes = observed_population_sizes(truth, split, args.fold)
        if truth.shape != (n_cells, n_genes) or len(sizes) != n_eval or min(sizes.values()) < 50:
            raise ValueError("Frozen population or gene coverage differs")
        if "time_hours" in view:
            if split.get("time_hours") != view["time_hours"]:
                raise ValueError("Frozen experiment and model view specify different exposure times")
            observed_hours = truth.obs["time"].astype(float)
            incompatible = observed_hours != float(split["time_hours"])
            if incompatible.any():
                counts = observed_hours[incompatible].value_counts(dropna=False).to_dict()
                raise ValueError(f"Frozen view includes exposure times outside {split['time_hours']} hours: {counts}")
        handle = begin_run(args.runs_root, experiment=args.dataset, model=MODEL_ID, fold=spec["id"], seed=SEED,
                           configuration={**settings, **model_settings}, inputs={"split_manifest": split_path,
                           "model_view_manifest": meta, "model_config": conf_path, "upstream_defaults": model_yaml},
                           command=[sys.executable, *sys.argv], repo_root=ROOT, force=args.force)
        if handle.skipped:
            print(f"Verified completed run {handle.directory}")
            return
        train, val = context_split_masks(truth, split, args.fold)
        permitted = train | val
        data = truth[permitted].to_memory()
        train, val = train[permitted], val[permitted]
    finally:
        truth.file.close()
    conditions = model_conditions(split, capability="point")
    contexts = sorted(split["contexts"])
    if set(data.obs.model_perturbation[train].astype(str)) != {*conditions, "control"}:
        raise ValueError("Training fold is missing a modeled perturbation")
    is_treated = data.obs.model_perturbation.astype(str).to_numpy() != "control"
    train_targets = np.flatnonzero(train & is_treated)
    val_targets = np.flatnonzero(val & is_treated)
    if len(train_targets) == 0 or len(val_targets) == 0:
        raise ValueError("Perturbed target partitions must be non-empty")
    if (data.obs.context.astype(str).to_numpy()[train_targets] == context).any():
        raise AssertionError("Leakage check failed: held-out context cell entered train_targets")
    train_pairs = ContextPairs(data, conditions, contexts, SEED)
    val_pairs = ContextPairs(data, conditions, contexts, SEED)
    train_loader = DataLoader(train_targets, batch_size=settings["batch_size"], shuffle=True,
                              collate_fn=train_pairs, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_targets, batch_size=settings["batch_size"], collate_fn=val_pairs)
    model = LatentAdditive(n_genes=n_genes, n_perts=len(conditions), transform=None,
                           context={"covariate_uniques": {"context": contexts}}, evaluation=OmegaConf.create({}),
                           **model_settings)
    local_checkpoint = tempfile.TemporaryDirectory(prefix="latent-additive-")
    checkpoint = ModelCheckpoint(dirpath=local_checkpoint.name, filename="best",
                                 monitor="val_loss", mode="min", save_weights_only=True)
    trainer = L.Trainer(accelerator="gpu", devices=1, max_epochs=settings["max_epochs"], min_epochs=settings["min_epochs"],
                        precision=settings["precision"], check_val_every_n_epoch=1, enable_progress_bar=False,
                        logger=False, callbacks=[checkpoint, EarlyStopping(monitor="val_loss", patience=settings["patience"])],
                        default_root_dir=handle.directory)
    torch.cuda.reset_peak_memory_stats()
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    torch.cuda.synchronize()
    fitted = time.monotonic()
    selected = Path(checkpoint.best_model_path)
    best_path = handle.directory / "checkpoints/best.ckpt"
    shutil.copyfile(selected, best_path)
    best = LatentAdditive.load_from_checkpoint(selected, map_location="cpu", weights_only=False).eval().cuda()
    local_checkpoint.cleanup()
    cell_line = contexts.index(context)
    pool = train_pairs.controls[cell_line]
    predictions = {}
    with torch.inference_mode():
        for label, count in sizes.items():
            rng = control_sample_rng(SEED, context, label)
            rows = rng.choice(pool, count, replace=count > len(pool))
            ctrl = expression_tensor(data.X[rows]).cuda()
            encoding = torch.zeros(count, len(conditions), device="cuda")
            encoding[:, conditions.index(label)] = 1
            covariate = torch.zeros(count, len(contexts), device="cuda")
            covariate[:, cell_line] = 1
            predictions[label] = best.predict(Batch(gene_expression=ctrl, perturbations=encoding,
                covariates={"context": covariate})).cpu().numpy()
    result = build_prediction_adata(predictions, data.var, test_context=context, population_sizes=sizes)
    output = handle.directory / "predictions/predictions.h5ad"
    _atomic_write_h5ad(result, output)
    manifest = build_prediction_manifest(prediction_path=output, truth_path=raw, dataset_manifest_path=meta,
        split_manifest_path=split_path, capability="population", model_id=MODEL_ID,
        implementation_revision=f"altoslabs/perturbench@{impl['revision']}", adapter_revision=repository_revision(ROOT),
        fold=args.fold, seed=SEED, environment="models/pixi.lock#sams-vae-s", command=" ".join([sys.executable, *sys.argv]),
        minimum_cells_per_condition=50)
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    measured = handle.directory / "logs/scaling.json"
    measured.write_text(json.dumps({"preparation_and_fit_seconds": fitted-started, "prediction_and_validation_seconds":
        time.monotonic()-fitted, "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "epochs": trainer.current_epoch, "min_validation_loss": checkpoint.best_model_score.item(),
        "training_cells": int(len(train_targets)), "validation_cells": int(len(val_targets)),
        "development_pool_cells": int(train.sum())}, indent=2) + "\n")
    complete_run(handle, {"prediction": output, "prediction_manifest": manifest_path, "checkpoint": best_path,
        "runtime": measured}, precomputed_checksums={"prediction": manifest["artifact"]["sha256"]})
    print(f"Wrote {result.shape} predictions to {output}")


if __name__ == "__main__":
    main()
