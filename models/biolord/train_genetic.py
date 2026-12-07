"""Fit the published single-gene biolord recipe to permitted condition centroids."""
import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import biolord
import numpy as np
import pandas as pd
import torch
from lightning.pytorch import Callback
from scvi.train import SaveCheckpoint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.biolord.context_config import BestValidationStateTracker
from models.genepert.train_predict import grouped_expression_means
from workflows.model_runs import add_point_run_arguments, begin_point_model_run
from workflows.run_contract import file_checksum

DATASET = "replogle-weissman-2022-k562-essential"
MODULE = dict(attribute_nn_width=64, attribute_nn_depth=6, use_batch_norm=False, use_layer_norm=False,
              attribute_dropout_rate=0.1, seed=42, n_latent_attribute_ordered=512,
              n_latent_attribute_categorical=16, reconstruction_penalty=1000.0, unknown_attribute_penalty=10000.0,
              decoder_width=64, decoder_depth=1, decoder_activation=False, attribute_nn_activation=False,
              unknown_attributes=False)
PLAN = dict(n_epochs_warmup=0, latent_lr=0.0001, latent_wd=0.001, attribute_nn_lr=0.001,
            attribute_nn_wd=4e-8, step_size_lr=45, cosine_scheduler=True, scheduler_final_lr=1e-5,
            decoder_lr=0.001, decoder_wd=0.01)
REV = "nitzanlab/biolord@b7688790e49728d7f8d0906b980a629de484b19b"
RECIPE = "nitzanlab/biolord_reproducibility@16bfefccc0caa013b11d222f9b02aaf535807f85"
KEY = "perturbation_neighbors"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[DATASET], default=DATASET)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--neighbors", type=Path, required=True)
    add_point_run_arguments(parser)
    args = parser.parse_args()
    if args.seed != 42:
        raise ValueError("Frozen experiment requires seed 42")
    run = begin_point_model_run(args, repository_root=ROOT, model_id="biolord",
        environment="models/pixi.lock#biolord", configuration=dict(module=MODULE, trainer=PLAN,
        max_epochs=1000, batch_size=32, patience=10, validation_frequency=5, recipe=RECIPE),
        additional_inputs={"graph": args.neighbors, "adapter": Path(__file__)})
    if run.skipped:
        print("Verified completed fold", flush=True)
        return
    split = json.loads(run.split_manifest_path.read_text())
    if file_checksum(run.raw_path) != split["model_view"]["sha256"]:
        raise ValueError("Frozen expression hash mismatch")
    fold = split["folds"][args.fold]
    development = ["ctrl", *fold["train"], *fold["val"]]
    groups = ["ctrl", *[name + "+ctrl" for name in development[1:]]]
    start = time.monotonic()
    truth = ad.read_h5ad(run.raw_path, backed="r")
    try:
        means, counts = grouped_expression_means(truth, groups)
        genes = truth.var_names.copy()
    finally:
        truth.file.close()
    with np.load(args.neighbors, allow_pickle=False) as archive:
        graph = pd.DataFrame(archive["weights"], index=archive["targets"])
    if set(graph.index) != set(split["perturbations"]) or len(graph) != 1352 or len(genes) != 8563:
        raise ValueError("Invalid target or output gene coverage")
    graph.loc["ctrl"] = 0.0
    data = ad.AnnData(means, obs=pd.DataFrame(index=development), var=pd.DataFrame(index=genes))
    data.obsm[KEY] = graph.loc[development].to_numpy(dtype=np.float32)
    data.obs["split"] = np.where(data.obs_names.isin(fold["val"]), "valid", "train")
    biolord.Biolord.setup_anndata(data, ordered_attributes_keys=[KEY])
    model = biolord.Biolord(adata=data, n_latent=32, module_params=MODULE,
                            split_key="split", valid_split="valid", model_name="biolord-single-target")
    tracker = BestValidationStateTracker(monitor="val_biolord_metric", mode="max")

    class TrackCheckpoint(Callback):
        def on_validation_end(self, trainer, pl_module):
            if not trainer.sanity_checking:
                tracker.update_from_metrics(trainer.callback_metrics, pl_module.module, epoch=trainer.current_epoch)

    save = SaveCheckpoint(dirpath=str(run.checkpoint_dir / "best"), filename="best",
                          monitor="val_biolord_metric", mode="max", save_top_k=1)
    torch.cuda.reset_peak_memory_stats()
    model.train(max_epochs=1000, batch_size=32, plan_kwargs=PLAN, early_stopping=True,
                early_stopping_patience=10, check_val_every_n_epoch=5, accelerator="gpu", device=1,
                callbacks=[save, TrackCheckpoint()], enable_checkpointing=False, enable_progress_bar=False,
                num_workers=0, default_root_dir=str(run.handle.directory))
    best_epoch, score = tracker.restore(model.module)
    state_path = run.checkpoint_dir / "selected.pt"
    torch.save(model.module.state_dict(), state_path)
    model.module.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))
    model.module.eval()
    control = model.get_dataset(indices=[0])
    rows = []
    with torch.inference_mode():
        for target in fold["test"]:
            inputs = dict(control)
            inputs[KEY] = torch.from_numpy(graph.loc[[target]].to_numpy(dtype=np.float32))
            mean, _ = model.module.get_expression(inputs)
            rows.append(mean.detach().cpu().numpy().reshape(len(genes)))
    prediction = ad.AnnData(np.stack(rows), obs=pd.DataFrame({"perturbation": fold["test"]},
        index=["biolord-" + gene for gene in fold["test"]]), var=pd.DataFrame(index=genes))
    _atomic_write_h5ad(prediction, run.prediction_path)
    torch.cuda.synchronize()
    pd.DataFrame([dict(best_epoch=best_epoch, validation_score=score, seconds=time.monotonic()-start,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(), development_cells=int(counts.sum()))]).to_csv(
            run.metrics_path, index=False)
    run.complete(implementation_revision=REV, checkpoints=[state_path])

if __name__ == "__main__":
    main()
