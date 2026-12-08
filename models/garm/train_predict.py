"""Fit GARM on the frozen K562 train targets using the authors' within-dataset recipe."""
import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from workflows.model_runs import add_point_run_arguments, begin_point_model_run
from workflows.run_contract import file_checksum


def development_means(path, labels):
    """Aggregate only selected CSR rows, using contiguous reads within each permitted interval."""
    truth = ad.read_h5ad(path, backed="r")
    try:
        genes = truth.var_names.copy()
        ids = pd.Index(labels).get_indexer(truth.obs.condition.astype(str))
    finally:
        truth.file.close()
    selected = np.flatnonzero(ids >= 0)
    counts = np.bincount(ids[selected], minlength=len(labels))
    if (counts == 0).any():
        raise ValueError("Missing development or control population")
    sums = np.zeros((len(labels), len(genes)), dtype=np.float64)
    with h5py.File(path) as handle:
        matrix = handle["X"]
        if matrix.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected the frozen Track 1 CSR expression matrix")
        pointers = matrix["indptr"][:]
        values, columns = matrix["data"], matrix["indices"]
        for offset in range(0, len(selected), 2048):
            rows = selected[offset:offset+2048]
            runs = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
            spans = [slice(pointers[run[0]], pointers[run[-1] + 1]) for run in runs]
            local_ptr = np.r_[0, np.cumsum(pointers[rows+1] - pointers[rows])]
            expression = sparse.csr_matrix((np.concatenate([values[span] for span in spans]),
                np.concatenate([columns[span] for span in spans]), local_ptr), shape=(len(rows), len(genes)))
            groups, inverse = np.unique(ids[rows], return_inverse=True)
            membership = sparse.csr_matrix((np.ones(len(rows)), (inverse, np.arange(len(rows)))),
                                           shape=(len(groups), len(rows)))
            sums[groups] += (membership @ expression).toarray()
    return (sums / counts[:, None]).astype(np.float32), counts, genes


def validation_correlation(predictions, observed):
    """Mean of the defined per-gene validation correlations, each over targets."""
    p = predictions.double() - predictions.double().mean(dim=0)
    y = observed.double() - observed.double().mean(dim=0)
    denom = torch.linalg.vector_norm(p, dim=0) * torch.linalg.vector_norm(y, dim=0)
    keep = denom > 0
    if not keep.any():
        raise ValueError("No defined gene-wise validation correlations")
    return ((p * y).sum(dim=0)[keep] / denom[keep]).mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset = "replogle-weissman-2022-k562-essential"
    parser.add_argument("--dataset", choices=[dataset], default=dataset)
    parser.add_argument("--fold", choices=range(5), type=int, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    add_point_run_arguments(parser)
    args = parser.parse_args()
    conf_path = ROOT / "configs/models/garm.toml"
    conf = tomllib.loads(conf_path.read_text())
    impl, settings = conf["implementation"], conf["training"]
    if args.seed != settings["seed"]:
        raise ValueError("The frozen training seed is 42")
    sources = {"model": args.upstream / "model.py", "loss": args.upstream / "loss.py", "features": args.features}
    for key, path in sources.items():
        if file_checksum(path) != impl[f"{key}_sha256"]:
            raise ValueError(f"{key} differs from the verified release")
    sys.path.insert(0, str(args.upstream.resolve()))
    from model import Perturb_NN_GARM
    from loss import GAR_mean, GAR_var, GAR_pearson

    experiment = ROOT / "configs/experiments" / f"{dataset}-perturbation-generalization.json"
    frozen = json.loads(experiment.read_text())
    run = begin_point_model_run(args, repository_root=ROOT, model_id="garm", environment="models/pixi.lock#gears",
        configuration=settings, additional_inputs={**sources, "config": conf_path, "adapter": Path(__file__),
                                                   "experiment": experiment})
    if run.skipped:
        print("Verified completed fold", run.handle.directory)
        return
    start = time.monotonic()
    split = json.loads(run.split_manifest_path.read_text())
    if not (file_checksum(run.raw_path) == split["model_view"]["sha256"] == frozen["model_view_artifact"]["sha256"]):
        raise ValueError("Incorrect Track 1 expression view")
    spec = split["folds"][args.fold]
    train, val, test = (spec[name] for name in ("train", "val", "test"))
    ordered = [*train, *val, *test]
    if len(ordered) != 1352 or set(ordered) != set(frozen["perturbations"]):
        raise ValueError("Fold partitions differ from the frozen target cohort")
    with np.load(args.features, allow_pickle=False) as archive:
        idx = pd.Index(archive["targets"]).get_indexer(ordered)
        if (idx < 0).any():
            raise ValueError("Released features are incomplete")
        go, genept = (torch.from_numpy(archive[k][idx]).cuda() for k in ("go", "genept"))

    labels = ["ctrl", *[name + "+ctrl" for name in [*train, *val]]]
    means, counts, genes = development_means(run.raw_path, labels)
    if len(genes) != 8563:
        raise ValueError("Unexpected gene axis")
    if len(train) % settings["batch_size"] == 1:
        raise ValueError("GARM's column standard deviation requires at least two targets per batch")
    control = means[0]
    response = torch.from_numpy(means[1:] - control).cuda()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    width = settings["width"]
    model = Perturb_NN_GARM(len(genes), [width] * settings["layers"], D_pert=3072, K=width).cuda()
    loss_mean = GAR_mean()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 200], gamma=0.1)
    checkpoint = run.checkpoint_dir / "selected.pt"
    best_score = -np.inf
    best_epoch = 0
    best_state = None
    n_train = len(train)
    n_dev = n_train + len(val)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        order = np.random.permutation(n_train)
        for start_idx in range(0, n_train, settings["batch_size"]):
            batch = order[start_idx:start_idx + settings["batch_size"]]
            y = response[batch]
            heads = model(genept[batch], go[batch])
            full, row, col = model.predict(*heads)
            mean, row_var, row_corr, col_var, col_corr = heads
            loss = (loss_mean(mean, y) + GAR_var(row_var, y, dim=1) + GAR_pearson(row_corr, y, dim=1)
                    + GAR_var(col_var, y, dim=0) + GAR_pearson(col_corr, y, dim=0)
                    + loss_mean(full, y) + loss_mean(row, y) + loss_mean(col, y))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
            optimizer.step()
        if epoch % settings["validation_interval"] == 0:
            with torch.inference_mode():
                model.eval()
                predictions = model.predict(*model(genept[n_train:n_dev], go[n_train:n_dev]))[0]
                if not torch.isfinite(predictions).all():
                    raise ValueError("Nonfinite validation prediction")
                score = validation_correlation(predictions, response[n_train:n_dev])
                print(f"epoch={epoch} validation_pearson={score:.6f}", flush=True)
                if score > best_score:
                    best_score, best_epoch = score, epoch
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        scheduler.step()
    if best_state is None:
        raise ValueError("No finite validation checkpoint")
    torch.save(best_state, checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    with torch.inference_mode():
        model.eval()
        # The column head normalizes over the entire requested target set.
        effect = model.predict(*model(genept[n_dev:], go[n_dev:]))[0].cpu().numpy()
    result = ad.AnnData(effect + control, obs=pd.DataFrame({"perturbation": test}, index=test),
                        var=pd.DataFrame(index=genes))
    _atomic_write_h5ad(result, run.prediction_path)
    pd.DataFrame([dict(seconds=time.monotonic()-start, best_epoch=best_epoch, validation_pearson=best_score,
        development_cells=int(counts.sum()), torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())]).to_csv(
            run.metrics_path, index=False)
    run.complete(implementation_revision=f"Jerby-Lab/GARM@{impl['revision']}", checkpoints=[checkpoint])


if __name__ == "__main__":
    main()
