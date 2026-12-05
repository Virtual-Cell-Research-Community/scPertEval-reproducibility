"""Scouter on the frozen K562 target split, using the benchmark GenePT table."""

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
from scouter import Scouter, ScouterData

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.sclambda.genept import GENEPT_PICKLE, verify_population_inputs
from models.scouter.loss import ConditionLoss
from workflows.model_runs import add_point_run_arguments, begin_population_model_run

REVISION = "PancakeZoy/scouter@fe2a73bdda02c9ec639bd55dabe758da2f7ff335"


def prepare(data, fold, embeddings):
    fit = [*fold["train"], *fold["val"]]
    targets = [*fit, *fold["test"]]
    if len(set(targets)) != len(targets):
        raise ValueError("Frozen target splits overlap")
    table = pd.DataFrame(np.stack([embeddings[g] for g in targets]), index=targets, dtype=np.float32)
    table.loc["ctrl"] = 0.
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Nonfinite GenePT embedding")
    # Backed input: only development cells and controls are materialized.
    labels = data.obs["perturbation"].astype(str)
    subset = data[labels.isin([*fit, "control"])].to_memory()
    subset.X = sp.csr_matrix(subset.X, dtype=np.float32)
    if set(subset.obs["perturbation"].astype(str)) != {*fit, "control"}:
        raise ValueError("Missing development condition")
    wrapper = ScouterData(subset, table, key_label="condition", key_var_genename="gene_name")
    wrapper.setup_ad(slim=False)
    if wrapper.adata.shape != subset.shape:
        raise ValueError("Scouter filtered the frozen development data")
    # Only these nonzero masks enter upstream gears_loss. Each group contributes
    # its own mask, so validation cells influence only their validation loss.
    masks = {}
    groups = wrapper.adata.obs.groupby("condition", observed=True).indices
    for condition, indices in groups.items():
        if condition != "ctrl":
            masks[condition] = np.flatnonzero(np.asarray(wrapper.adata.X[indices].sum(axis=0)).ravel())
            if not len(masks[condition]):
                raise ValueError(f"Empty expression mask for {condition}")
    wrapper.adata.uns["gene_idx_non_zeros"] = masks
    wrapper.split_Train_Val_Test(val_conds=[g + "+ctrl" for g in fold["val"]], if_test=False)
    return wrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--embedding-path", type=Path, default=GENEPT_PICKLE)
    add_point_run_arguments(parser)
    args = parser.parse_args()
    verify_population_inputs(args.dataset, args.seed, args.embedding_path)
    run = begin_population_model_run(args, repository_root=ROOT, model_id="scouter",
        environment="models/pixi.lock#scouter", configuration={"epochs": args.epochs, "batch_size": 256,
        "seed": args.seed, "validation": "checkpoint", "embedding": "GenePT-v2"},
        additional_inputs={"embedding": args.embedding_path})
    if run.skipped:
        return
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    fold = json.loads(run.split_manifest_path.read_text())["folds"][args.fold]
    with args.embedding_path.open("rb") as stream:
        embeddings = pickle.load(stream)
    data = ad.read_h5ad(run.raw_path, backed="r")
    try:
        sizes = data.obs["perturbation"].astype(str).value_counts()
        genes = data.var_names.copy()
        wrapper = prepare(data, fold, embeddings)
    finally:
        data.file.close()
    model = Scouter(wrapper)
    model.model_init()
    model.train(n_epochs=args.epochs, dataset_seed=args.seed,
                batch_loss=ConditionLoss(model, wrapper.adata.uns["gene_idx_non_zeros"]))
    checkpoint = run.checkpoint_dir / "best.pt"
    torch.save(model.network.state_dict(), checkpoint)
    pd.DataFrame(model.loss_history).to_csv(run.metrics_path, index=False)
    blocks, labels = [], []
    model.network.eval()
    with torch.inference_mode():
        for g in fold["test"]:
            n = int(sizes[g])
            ids = rng.choice(model.ctrl_adata.n_obs, size=n, replace=n > model.ctrl_adata.n_obs)
            control = torch.as_tensor(model.ctrl_adata.X[ids].toarray(), device=model.device)
            idx = torch.tensor([model.embd_idx_dict[g], model.embd_idx_dict["ctrl"]], device=model.device)
            cells = model.network(idx.expand(n, -1), control).cpu().numpy()
            blocks.append(cells)
            labels.extend([g] * n)
    prediction = ad.AnnData(np.concatenate(blocks), obs={"perturbation": labels})
    prediction.var_names = genes
    _atomic_write_h5ad(prediction, run.prediction_path)
    run.complete(implementation_revision=REVISION, checkpoints=[checkpoint])


if __name__ == "__main__":
    main()
