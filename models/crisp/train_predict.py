"""Fit the published CRISP Sci-Plex model on one frozen 24-hour context fold."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.crisp.prepare_controls import DATASET, ENCODER, VIEW_SHA
from models.state.context_config import control_sample_rng, observed_population_sizes
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import begin_run, complete_run, file_checksum, repository_revision

REV = "512d04f95b10e780fef3245825884cb47e83e288"
HASHES = {"CRISP/model.py": "29bc8655e10530d82e00acea68c5fc12c736d79c730f31c91b9b7019db123ba4",
          "CRISP/losses.py": "fff8dc9d6fde6abccd870d8e12d8e707703be00a66292147c596185555c49cb7"}


def development(raw, split, fold):
    truth = ad.read_h5ad(raw, backed="r")
    held = split["folds"][fold]["test_context"]
    try:
        sizes = observed_population_sizes(truth, split, fold)
        if len(sizes) != 33 or set(truth.obs.time.astype(float)) != {24} or truth.n_vars != 8694:
            raise ValueError("Invalid 24-hour cohort")
        allowed = (truth.obs.context != held) | (truth.obs.model_perturbation == "control")
        return truth[allowed.to_numpy()].to_memory(), sizes
    finally:
        truth.file.close()


def training_tensors(data, features, compound_names, split, fold):
    labels = data.obs.model_perturbation.astype(str)
    drugs = labels.str.split("::").str[0]
    contexts = data.obs.context.astype(str)
    controls = labels == "control"
    indices = pd.Index(features["cells"]).get_indexer(data.obs_names[controls])
    if len(indices) != len(features["cells"]) or (indices < 0).any():
        raise ValueError("The encoder cache must cover exactly the frozen controls")
    paired = np.empty((len(data), features["vectors"].shape[1]), dtype=np.float32)
    paired[controls] = features["vectors"][indices]
    for ctx in contexts.unique():
        local = contexts == ctx
        paired[local & ~controls] = paired[local & controls].mean(axis=0)
    # The Sci-Plex recipe ranks the top 50 absolute t statistics per drug-dose against
    # local controls. All development pairs enter this final-epoch, fixed-budget fit.
    degs = np.zeros(data.shape, dtype=bool)
    for ctx in split["folds"][fold]["train_contexts"]:
        subset = data[(contexts == ctx).to_numpy()].copy()
        subset.obs["label"] = subset.obs.model_perturbation.astype("category").cat.remove_unused_categories()
        sc.tl.rank_genes_groups(subset, "label", reference="control", method="t-test", rankby_abs=True, n_genes=50)
        ranks = subset.uns["rank_genes_groups"]["names"]
        for label in ranks.dtype.names:
            rows = np.flatnonzero((contexts == ctx) & (labels == label))
            cols = data.var_names.get_indexer(ranks[label])
            if (cols < 0).any():
                raise ValueError("Unknown gene in training DE mask")
            degs[np.ix_(rows, cols)] = True
    neg_rng = random.Random(42)
    # Each cell gets one fixed negative with the same drug in another context.
    neg = np.empty(len(data), dtype=np.int64)
    for (ctx, drug), rows in data.obs.assign(drug=drugs).groupby(["context", "drug"], observed=True).indices.items():
        pool = np.flatnonzero((contexts != ctx) & (drugs == drug)).tolist()
        if not pool:
            raise ValueError(f"No cross-context negative for {drug} in {ctx}")
        for i in rows:
            neg[i] = neg_rng.choice(pool)
    levels = labels.map(lambda name: 0. if name == "control" else float(name.rsplit("::", 1)[1][:-2]) / 10000)
    drug_ids = pd.Index(compound_names).get_indexer(drugs)
    if (drug_ids < 0).any():
        raise ValueError("Missing drug descriptor")
    ct_ids = pd.Categorical(contexts, categories=sorted(contexts.unique())).codes.astype(np.int64)
    counts = data.X.toarray() if hasattr(data.X, "toarray") else np.asarray(data.X)
    arrays = [counts, paired, drug_ids, levels.to_numpy(dtype=np.float32), degs, ct_ids, neg]
    return [torch.as_tensor(x, device="cuda") for x in arrays]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(3))
    for arg in ("upstream", "features", "descriptors", "runs-root"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    raw = ROOT / "models/data" / DATASET / "raw.h5ad"
    meta = raw.with_suffix(".manifest.json")
    split_path = ROOT / "configs/experiments" / (DATASET + ".json")
    split = json.loads(split_path.read_text())
    spec = split["folds"][args.fold]
    if file_checksum(raw) != VIEW_SHA or file_checksum(args.descriptors) != "fce83184d36bca4c0d0e5680ce6948eccbc4e4e7b82e7c727f93702f5339c062":
        raise ValueError("Frozen cohort or descriptor checksum mismatch")
    sources = {k: args.upstream / k for k in HASHES}
    if any(file_checksum(p) != HASHES[k] for k, p in sources.items()):
        raise ValueError("CRISP implementation differs from the pinned release")
    command = [sys.executable, *sys.argv]
    run = begin_run(args.runs_root, experiment=DATASET, model="crisp", fold=spec["id"], seed=42,
                    configuration=dict(epochs=26, batch_size=128, mmd_co=0.0001, celltype_co=1,
                                       selection="fixed final epoch", reference=REV),
                    inputs=dict(adapter=Path(__file__), encoder_adapter=ROOT/"models/crisp/prepare_controls.py",
                                data_manifest=meta, split=split_path, features=args.features,
                                descriptors=args.descriptors, **sources), command=command, repo_root=ROOT)
    if run.skipped:
        print("Verified completed fold", run.directory)
        return
    sys.path.insert(0, str(args.upstream.resolve()))
    from CRISP.model import PertAE
    start = time.monotonic()
    data, sizes = development(raw, split, args.fold)
    with np.load(args.features, allow_pickle=False) as features, np.load(args.descriptors, allow_pickle=False) as desc:
        if features["checkpoint"].item() != ENCODER["best_model.pt"] or features["view_sha256"].item() != VIEW_SHA:
            raise ValueError("Control encoder provenance mismatch")
        drugs = desc["drugs"].tolist()
        emb = torch.nn.Embedding.from_pretrained(torch.from_numpy(desc["vectors"]), freeze=True)
        x, paired, drug, dose, deg, ct, neg = training_tensors(data, features, drugs, split, args.fold)
    model = PertAE(8694, len(drugs), len(split["contexts"]), [0], drug_embeddings=emb,
                   mmd_co=0.0001, celltype_co=1, device="cuda", seed=42, FM_ndim=paired.shape[1])
    batch = model.hparams["batch_size"]
    for epoch in range(26):
        model.train()
        order = torch.randperm(len(x))
        for idx in order[:len(order)//batch*batch].split(batch):
            n = neg[idx]
            stats = model.iter_update(x[idx], paired[idx], drug[idx], dose[idx], deg[idx], ct[idx],
                neg_genes=x[n], neg_cell_embeddings=paired[n], neg_drugs_idx=drug[n], neg_dosages=dose[n],
                neg_degs=deg[n], neg_celltype_idx=ct[n])
            if not np.isfinite(stats["loss"]):
                raise ValueError("Nonfinite CRISP training loss")
        for scheduler in (model.scheduler_autoencoder, model.scheduler_cell, model.scheduler_dosers):
            scheduler.step()
        print(f"epoch={epoch+1} loss={stats['loss']:.5f}", flush=True)
    checkpoint = run.directory / "checkpoints/final.pt"
    torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    model.eval()
    held = spec["test_context"]
    rows = np.flatnonzero((data.obs.context == held) & (data.obs.model_perturbation == "control"))
    results, names = [], []
    with torch.inference_mode():
        for label, count in sorted(sizes.items()):
            chosen = control_sample_rng(42, held, label).choice(rows, count, replace=count > len(rows))
            name, level = label.rsplit("::", 1)
            ids = torch.full((count,), drugs.index(name), device="cuda", dtype=torch.long)
            levels = torch.full((count,), float(level[:-2])/10000, device="cuda")
            pred = model.predict(x[chosen], paired[chosen], drugs_idx=ids, dosages=levels)[0].cpu().numpy()
            results.append(pred)
            names.extend([f"{held}::{label}"] * count)
    obs = pd.DataFrame({"perturbation": names}, index=[f"crisp-{i}" for i in range(len(names))])
    output = run.directory / "predictions/predictions.h5ad"
    _atomic_write_h5ad(ad.AnnData(np.concatenate(results), obs=obs, var=pd.DataFrame(index=data.var_names)), output)
    manifest = build_prediction_manifest(prediction_path=output, truth_path=raw, dataset_manifest_path=meta,
        split_manifest_path=split_path, capability="population", model_id="crisp", implementation_revision=f"ml4bio/CRISP@{REV}",
        adapter_revision=repository_revision(ROOT), fold=args.fold, seed=42, environment="scgpt + geomloss==0.2.6",
        command=" ".join(command), minimum_cells_per_condition=50)
    manifest_file = output.with_suffix(".manifest.json")
    manifest_file.write_text(json.dumps(manifest, indent=2))
    metrics = run.directory / "logs/runtime.json"
    metrics.write_text(json.dumps(dict(seconds=time.monotonic()-start, peak_reserved_bytes=torch.cuda.max_memory_reserved())))
    complete_run(run, dict(prediction=output, prediction_manifest=manifest_file, checkpoint=checkpoint, runtime=metrics))


if __name__ == "__main__":
    main()
