"""Export native cells from the matching completed scLAMBDA fold without retraining."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sclambda.model import Model
from sclambda.networks import Net

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.sclambda.genept import GENEPT_PICKLE, verify_population_inputs
from workflows.model_runs import add_point_run_arguments, begin_population_model_run
from workflows.run_contract import completed_run_is_valid, file_checksum, run_directory


REVISION = "gefeiwang/scLAMBDA@a5be849797eb26e098c7002b819a5261f51dbead"


def archive_checkpoint(source: Path, dataset: str, fold: int, seed: int, inputs: dict[str, Path]) -> Path:
    resolved_path = source / "resolved-run.json"
    resolved = json.loads(resolved_path.read_text())
    identity = {"experiment": dataset, "model": "sclambda", "fold": f"fold-{fold}", "training_seed": seed}
    if resolved["identity"] != identity or not completed_run_is_valid(source, resolved_sha256=file_checksum(resolved_path)):
        raise ValueError(f"Expected a verified scLAMBDA run for {identity}")
    for name, path in inputs.items():
        if file_checksum(path) != resolved["inputs"][name]["sha256"]:
            raise ValueError(f"scLAMBDA checkpoint has different {name}")
    completion = json.loads((source / "completion.json").read_text())
    manifest, = [source / item["path"] for item in completion["artifacts"] if item["role"] == "prediction_manifest"]
    if json.loads(manifest.read_text())["model"]["implementation_revision"] != REVISION:
        raise ValueError(f"Source checkpoint does not match the pinned scLAMBDA revision: {source}")
    paths = [source / item["path"] for item in completion["artifacts"] if item["role"] == "checkpoint_0"]
    if len(paths) != 1:
        raise ValueError("Expected exactly one archived scLAMBDA checkpoint")
    return paths[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--source-runs-root", type=Path, required=True)
    parser.add_argument("--embedding-path", type=Path, default=GENEPT_PICKLE)
    add_point_run_arguments(parser)
    args = parser.parse_args()
    verify_population_inputs(args.dataset, args.seed, args.embedding_path)
    directory = ROOT / "models/data" / args.dataset
    split_path = directory / "split_manifest.json"
    data_manifest = args.data_manifest or directory / "raw.manifest.json"
    if not data_manifest.is_file():
        data_manifest = split_path
    source = run_directory(args.source_runs_root, experiment=args.dataset, model="sclambda",
                           fold=f"fold-{args.fold}", seed=args.seed)
    checkpoint = archive_checkpoint(source, args.dataset, args.fold, args.seed, {
        "split_manifest": split_path, "model_view_manifest": data_manifest,
    })
    run = begin_population_model_run(args, repository_root=ROOT, model_id="sclambda-native",
        environment="models/pixi.lock#sclambda", configuration={"inference": "native-cells", "population_size": "match-observed"},
        additional_inputs={"source_checkpoint": checkpoint, "genept": args.embedding_path,
                           "source_run": source / "resolved-run.json"})
    if run.skipped:
        return
    split = json.loads(split_path.read_text())
    targets = split["folds"][args.fold]["test"]
    with args.embedding_path.open("rb") as stream:
        embeddings = pickle.load(stream)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = ad.read_h5ad(run.raw_path, backed="r")
    try:
        counts = data.obs["perturbation"].astype(str).value_counts()
        ctrl = data[data.obs["condition"].astype(str) == "ctrl"].X
        ctrl = np.asarray(ctrl.toarray() if sp.issparse(ctrl) else ctrl, dtype=np.float32)
        genes = data.var_names.copy()
    finally:
        data.file.close()
    if len(ctrl) == 0:
        raise ValueError("Missing control cells")
    # Reconstruct the inference state of the pinned, single-context Model.
    model = Model.__new__(Model)
    model.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.multi_gene = True
    model.use_tg_coord = False
    model.gene_emb = {g: np.asarray(embeddings[g], dtype=np.float32) for g in targets}
    dim = len(model.gene_emb[targets[0]])
    model.gene_emb["ctrl"] = np.zeros(dim, dtype=np.float32)
    model.ctrl_mean = ctrl.mean(axis=0, dtype=np.float64).astype(np.float32)
    ctrl -= model.ctrl_mean
    model.Net = Net(x_dim=len(genes), p_dim=dim, latent_dim=30, hidden_dim=512, use_tg_coord=False).to(model.device)
    model.Net.load_state_dict(torch.load(checkpoint, map_location=model.device, weights_only=True)["Net"])
    blocks, labels, centroids = [], [], []
    with torch.inference_mode():
        for g in targets:
            n = int(counts[g])
            idx = rng.choice(len(ctrl), size=n, replace=n > len(ctrl))
            values = model.predict(g + "+ctrl", ctrl_exp=ctrl[idx], return_type="cells")[g + "+ctrl"].X
            blocks.append(values)
            labels.extend([g] * n)
            centroids.append(values.mean(axis=0, dtype=np.float64))
    native = ad.AnnData(np.concatenate(blocks), obs={"perturbation": labels})
    native.var_names = genes
    _atomic_write_h5ad(native, run.prediction_path)
    means = ad.AnnData(np.asarray(centroids, dtype=np.float32), obs={"perturbation": targets})
    means.var_names = genes
    centroid_path = run.prediction_path.with_name("native-centroids.h5ad")
    _atomic_write_h5ad(means, centroid_path)
    pd.DataFrame({"perturbation": targets, "predicted_cells": [len(b) for b in blocks]}).to_csv(run.metrics_path, index=False)
    run.complete(implementation_revision=REVISION,
                 extra_artifacts={"native_centroids": centroid_path})


if __name__ == "__main__":
    main()
