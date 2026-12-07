"""Fit PRnet's published sci-Plex recipe and sample a held-out cell line."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.sams_vae_s.train_predict import context_split_masks
from models.state.context_config import control_sample_rng, observed_population_sizes
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import begin_run, complete_run, file_checksum, repository_revision

DATASET = "sciplex3-nine-drug-context-transfer"
REV = "f19174bde3ed2633f54c7831799cc38c4ffc7a0d"
FROZEN = "f18d5db7df17a55d1b8bac8664ee68b2cb87dff76fea1812ed1a5ee780380143"
SOURCE_FILES = {
    "models/PRnet.py": "024f39a07e2887fea45a42f60b07b3ba17dc7501f134285ff72798eacb8bea3e",
    "trainer/PRnetTrainer.py": "0d0eb2d8e19ce284d56313667fc2ffb532050ede8b93b4a40bc5ffa6329e8038",
    "data/_utils.py": "b72ad61f7e4e1389a62ce50db144627e1d5d5f16fccee4c17f05ab29328d4b5e",
}

class ValidationBatches:
    """Freeze batch-normalization state and dropout during checkpoint selection."""

    def __init__(self, loader, model):
        self.loader = loader
        self.model = model

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        previously_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                yield from self.loader
        finally:
            self.model.train(previously_training)


def expression_data(raw, split, fold):
    truth = ad.read_h5ad(raw, backed="r")
    try:
        if truth.shape != (25861, 8694) or not (truth.obs["time"].astype(float) == 24).all():
            raise ValueError("Unexpected sci-Plex cohort")
        sizes = observed_population_sizes(truth, split, fold)
        train, valid = context_split_masks(truth, split, fold)
        allowed = train | valid
        data = truth[allowed].to_memory()
    finally:
        truth.file.close()
    if sparse.issparse(data.X):
        data.X = data.X.toarray()
    labels = data.obs["model_perturbation"].astype(str)
    controls = labels == "control"
    data.obs["prnet_split"] = np.where(controls, "control", np.where(valid[allowed], "valid", "train"))
    rng = np.random.default_rng(42)
    pairs = data.obs_names.to_numpy(copy=True)
    for context in data.obs["context"].unique():
        local = data.obs["context"] == context
        pairs[local & ~controls] = rng.choice(data.obs_names[local & controls], size=(local & ~controls).sum())
    data.obs["paired_control_index"] = pairs
    return data, sizes

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(3))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    args = parser.parse_args()
    raw = ROOT / "models/data" / DATASET / "raw.h5ad"
    meta = raw.with_suffix(".manifest.json")
    split_path = ROOT / "configs/experiments" / (DATASET + ".json")
    split = json.loads(split_path.read_text())
    spec = split["folds"][args.fold]
    source = args.upstream.resolve()
    for path, digest in SOURCE_FILES.items():
        if file_checksum(source / path) != digest:
            raise ValueError(f"PRnet source mismatch: {path}")
    if file_checksum(raw) != FROZEN or file_checksum(args.structures) != "7b58945a577b5a84f7da22d9ece1267d53cb6d3fe62dfdbc286ca339c2b3b79e":
        raise ValueError("Frozen expression or chemical structure table mismatch")
    params = dict(batch_size=512, comb_num=1, split_key="prnet_split", x_dimension=8694,
                  hidden_layer_sizes=[128], z_dimension=64, adaptor_layer_sizes=[128],
                  comb_dimension=64, drug_dimension=1024, dr_rate=0.05, loss=["GUSS"],
                  obs_key="model_perturbation", seed=42)
    fit = dict(n_epochs=100, lr=1e-3, weight_decay=1e-8, scheduler_factor=0.5, scheduler_patience=5)
    command = [sys.executable, *sys.argv]
    inputs = {"view_manifest": meta, "split": split_path, "structures": args.structures,
              "adapter": Path(__file__), "training_recipe": source / "train_sciplex.py",
              **{name: source / name for name in (*SOURCE_FILES, "data/Dataset.py", "trainer/_utils.py")}}
    handle = begin_run(args.runs_root, experiment=DATASET, model="prnet", fold=spec["id"],
                       seed=42, configuration={**params, **fit, "view_sha256": FROZEN}, inputs=inputs,
                       command=command, repo_root=ROOT)
    if handle.skipped:
        print("Verified completed fold", flush=True)
        return
    import models
    # PRnet uses absolute imports from a package also named models.
    models.__path__ = [*models.__path__, str(source / "models")]
    sys.path.insert(0, str(source))
    from trainer.PRnetTrainer import PRnetTrainer
    from data._utils import Drug_dose_encoder

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Assign exactly one GPU")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    data, sizes = expression_data(raw, split, args.fold)
    structures = pd.read_csv(args.structures).set_index("drug").smile
    smiles = {d["canonical_label"]: structures["TAK-901" if d["label"] == "TAK901" else d["label"]]
              for d in split["drugs"]}
    labels = data.obs["model_perturbation"].astype(str)
    dose_lookup = {"control": 0.0}
    smi_lookup = {"control": ""}
    for label in sorted(set(labels) - {"control"}):
        drug, level = label.rsplit("::", 1)
        dose_lookup[label] = float(level.removesuffix("nM"))
        smi_lookup[label] = smiles[drug]
    data.obs["dose"] = labels.map(dose_lookup).astype(float)
    data.obs["SMILES"] = labels.map(smi_lookup)
    checkpoint_dir = handle.directory / "checkpoints"
    trainer = PRnetTrainer(data, model_save_dir=str(checkpoint_dir) + "/", **params)
    # The reference writer explicitly saves modelPGM.module.state_dict().
    trainer.modelPGM = torch.nn.DataParallel(trainer.modelPGM, device_ids=[0])
    trainer.valid_dataloader = ValidationBatches(trainer.valid_dataloader, trainer.modelPGM)
    trainer.train(**fit)
    torch.cuda.synchronize()
    fitted = time.monotonic()
    checkpoint = checkpoint_dir / "prnet_split_best_epoch_all.pt"
    model = trainer.modelPGM.module
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    model.eval()
    held = spec["test_context"]
    controls = np.flatnonzero((labels == "control") & (data.obs["context"] == held))
    predictions, names = [], []
    with torch.inference_mode():
        for label, n in sorted(sizes.items()):
            rows = control_sample_rng(42, held, label).choice(controls, n, replace=n > len(controls))
            baseline = torch.as_tensor(data.X[rows], device="cuda", dtype=torch.float32)
            feature = Drug_dose_encoder([smi_lookup[label]], [dose_lookup[label]])
            encoded = torch.as_tensor(feature, device="cuda", dtype=torch.float32).expand(n, -1)
            noise = torch.randn(n, 10).cuda()
            mean, variance = model(baseline, encoded, noise).chunk(2, dim=1)
            sigma = torch.nn.functional.softplus(variance).sqrt().clamp(1e-3, 1e3)
            draw = torch.distributions.Normal(mean.clamp(1e-3, 1e3), sigma).sample()
            predictions.append(draw.cpu().numpy())
            names.extend([f"{held}::{label}"] * n)
    output = handle.directory / "predictions/predictions.h5ad"
    obs = pd.DataFrame({"perturbation": names}, index=[f"prnet-{i}" for i in range(len(names))])
    predicted = ad.AnnData(np.concatenate(predictions), obs=obs, var=data.var.copy())
    _atomic_write_h5ad(predicted, output)
    manifest = build_prediction_manifest(prediction_path=output, truth_path=raw, dataset_manifest_path=meta,
        split_manifest_path=split_path, capability="population", model_id="prnet",
        implementation_revision=f"PRnet@{REV}", adapter_revision=repository_revision(ROOT),
        fold=args.fold, seed=42, environment="models/pixi.lock#sams-vae-s + rdkit==2024.9.6",
        command=" ".join(command), minimum_cells_per_condition=50)
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    stats = handle.directory / "logs/runtime.json"
    torch.cuda.synchronize()
    stats.write_text(json.dumps(dict(preparation_and_fit_seconds=fitted-start,
        export_and_validation_seconds=time.monotonic()-fitted, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        epochs=trainer.epoch+1, minimum_validation_mse=trainer.best_mse,
        native_negative_fraction=float(np.mean(predicted.X < 0))), indent=2) + "\n")
    complete_run(handle, dict(prediction=output, prediction_manifest=manifest_path, checkpoint=checkpoint,
        metrics=checkpoint_dir / "prnet_splitmetrics_comb.csv", runtime=stats))
    print("Completed", handle.directory, flush=True)

if __name__ == "__main__":
    main()
