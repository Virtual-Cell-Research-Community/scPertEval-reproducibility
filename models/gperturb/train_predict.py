"""Fit Gaussian GPerturb on one complete genetic development pool."""
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.sams_vae_s.train_predict import context_split_masks
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import begin_run, complete_run, file_checksum, repository_revision

DATASET = "replogle-nadig-four-context-50-cell"
REV = "hwxing3259/GPerturb@05d5a431413ff9dc443c82b994b571ecc563426d"
SOURCE_HASH = "29ab3ef8f27e883d46e0a8e54b4783c6ea7fe677d73e04b873d74de90bcd100d"
SEED = 42
EPOCHS = 300
BATCH = 100

def cell_covariates(obs, contexts):
    """Cell-level basal covariates: log UMI count, detected genes per UMI, and one-hot cell-line context."""
    library = obs["total_counts"].to_numpy(dtype=np.float32)
    detected = obs["n_genes_by_counts"].to_numpy(dtype=np.float32)
    if np.any(library <= 0) or not np.isfinite(library + detected).all():
        raise ValueError("Invalid QC fields in permitted cells")
    ordered_contexts = [str(c) for c in contexts]
    ctx_idx = pd.Index(ordered_contexts).get_indexer(obs["context"].astype(str))
    if (ctx_idx < 0).any():
        raise ValueError("Unknown cell-line context in permitted cells")
    qc = np.stack((np.log(library), detected / library), axis=1)
    ctx_onehot = np.eye(len(ordered_contexts), dtype=np.float32)[ctx_idx]
    return torch.from_numpy(np.concatenate((qc, ctx_onehot), axis=1))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(4))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--timing-only", action="store_true", help="Measure the first 128 updates without publishing a fold")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if file_checksum(args.source) != SOURCE_HASH:
        raise ValueError("Installed GPerturb source mismatch")
    module_spec = importlib.util.spec_from_file_location("published_gperturb", args.source)
    upstream = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(upstream)
    raw = ROOT / "models/data" / DATASET / "raw.h5ad"
    meta = raw.with_suffix(".manifest.json")
    split_path = ROOT / "configs/experiments" / (DATASET + ".json")
    split = json.loads(split_path.read_text())
    spec = split["folds"][args.fold]
    if file_checksum(raw) != "b655adbf027eb3f5934297e85f77600dea79bbffbee4ebb773cfcba45d74e87b":
        raise ValueError("Frozen expression hash mismatch")
    command = [sys.executable, *sys.argv]
    root = args.runs_root / "timing" if args.timing_only else args.runs_root
    contexts = sorted(str(c) for c in split["contexts"])
    handle = begin_run(root, experiment=DATASET, model="gperturb", fold=spec["id"], seed=SEED,
        configuration=dict(source=REV, epochs=EPOCHS, batch=BATCH, learning_rate=0.001,
            hidden_node=1000, hidden_layers=4, kernel=[1, 0.1]*3, training_pool="full-development",
            covariates=["log(total_counts)", "n_genes_by_counts/total_counts", *[f"context=={c}" for c in contexts]],
            timing_only=args.timing_only),
        inputs={"adapter": Path(__file__), "implementation": args.source, "manifest": meta, "split": split_path},
        command=command, repo_root=ROOT, force=args.force)
    if handle.skipped:
        print("Verified completed fold", flush=True)
        return
    start = time.monotonic()
    truth = ad.read_h5ad(raw, backed="r")
    try:
        train, valid = context_split_masks(truth, split, args.fold)
        data = truth[train | valid].to_memory()
    finally:
        truth.file.close()
    targets = sorted(split["perturbations"])
    labels = data.obs.model_perturbation.astype(str)
    held = spec["test_context"]
    if ((data.obs.context.astype(str) == held) & (labels != "control")).any():
        raise AssertionError("Leakage check failed: held-out treated cells entered GPerturb development pool")
    index = {x:i for i,x in enumerate(targets)}
    index["control"] = len(targets)
    label_ids = torch.as_tensor(labels.map(index).to_numpy(dtype=np.int64))
    encoding = torch.vstack([torch.eye(len(targets)), torch.zeros(1, len(targets))]).cuda()
    covariates = cell_covariates(data.obs, contexts).cuda()
    if len(targets) != 480 or data.n_vars != 6640 or len(label_ids.unique()) != 481 or covariates.shape != (data.n_obs, 2 + len(contexts)):
        raise ValueError("Incomplete frozen genetic cohort")
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = upstream.GPerturb_Gaussian(conditioner_dim=len(targets), output_dim=data.n_vars,
        base_dim=covariates.shape[1], data_size=data.n_obs, hidden_node=1000, hidden_layer_1=4, hidden_layer_2=4,
        tau=torch.tensor(1., device="cuda")).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    steps_per_epoch = math.ceil(data.n_obs/BATCH)
    losses = []
    torch.cuda.reset_peak_memory_stats()
    dense_x = data.X.toarray() if hasattr(data.X, "toarray") else np.asarray(data.X)
    x_gpu = torch.as_tensor(dense_x, dtype=torch.float32, device="cuda")
    del dense_x
    label_ids_gpu = label_ids.cuda()
    trained_steps = 0
    torch.cuda.synchronize()
    fit_start = time.monotonic()
    for epoch in range(EPOCHS):
        total = 0.
        for idx in torch.randperm(data.n_obs, generator=gen).split(BATCH):
            idx_gpu = idx.cuda()
            loss = model.normal_loss(x_gpu[idx_gpu], encoding[label_ids_gpu[idx_gpu]],
                covariates[idx_gpu], nu_1=1., nu_2=0.1, nu_3=1., nu_4=0.1, nu_5=1., nu_6=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            value = loss.item()
            if not np.isfinite(value):
                raise ValueError("Nonfinite native training loss")
            total += value * len(idx)
            trained_steps += 1
            if args.timing_only and trained_steps == 128:
                break
        losses.append(total / data.n_obs)
        if args.timing_only:
            break
        print("epoch", epoch+1, "loss", losses[-1], flush=True)
    torch.cuda.synchronize()
    fit_seconds = time.monotonic()-fit_start
    ckpt = handle.directory / "checkpoints/model.pt"
    torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()
    del x_gpu
    controls = np.flatnonzero((labels == "control") & (data.obs.context == held))
    with torch.inference_mode():
        # Basal effects are additive and independent of the perturbation. Average over the
        # complete marginal control pool, then apply the native published conditional mean.
        base = torch.zeros(data.n_vars, device="cuda", dtype=torch.float64)
        for block in np.array_split(controls, math.ceil(len(controls)/BATCH)):
            base += (model.net_base(covariates[block]) + model.net_base_const).double().sum(0)
        base /= len(controls)
        predictions = []
        for batch in encoding[:-1].split(BATCH):
            mu, _, _, _, logit, _, _ = model(batch, None)
            predictions.append((base + logit.sigmoid()*mu).float().cpu().numpy())
    names = [f"{held}::{target}" for target in targets]
    predicted = ad.AnnData(np.vstack(predictions), obs=pd.DataFrame({"perturbation":names}, index=names),
                           var=pd.DataFrame(index=data.var_names))
    out = handle.directory / "predictions/predictions.h5ad"
    _atomic_write_h5ad(predicted, out)
    manifest = build_prediction_manifest(prediction_path=out, truth_path=raw, dataset_manifest_path=meta,
        split_manifest_path=split_path, capability="point", model_id="gperturb", implementation_revision=REV,
        adapter_revision=repository_revision(ROOT), fold=args.fold, seed=SEED, environment="models/pixi.lock#sams-vae-s",
        command=" ".join(command))
    mp = out.with_suffix(".manifest.json")
    mp.write_text(json.dumps(manifest, indent=2)+"\n")
    elapsed = time.monotonic()-start
    stats = dict(steps=trained_steps, steps_per_epoch=steps_per_epoch, fit_seconds=fit_seconds,
                 total_seconds=elapsed, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                 projected_hours=(elapsed-fit_seconds+fit_seconds/trained_steps*steps_per_epoch*EPOCHS)/3600)
    print(json.dumps(stats), flush=True)
    metrics = handle.directory / "logs/runtime.json"
    metrics.write_text(json.dumps(stats, indent=2)+"\n")
    if not args.timing_only:
        complete_run(handle, dict(checkpoint=ckpt, prediction=out, prediction_manifest=mp, runtime=metrics))

if __name__ == "__main__":
    main()
