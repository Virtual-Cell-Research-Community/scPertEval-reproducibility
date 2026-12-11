"""Fit Squidiff's chemical model and export matched populations on the 24-hour sci-Plex view."""
import argparse
import json
import random
import subprocess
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
from models.prnet.train_predict import DATASET, FROZEN, expression_data
from models.state.context_config import control_sample_rng
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import begin_run, complete_run, file_checksum, repository_revision

REV = "abdfc27d84947dcccd745d1067c0840a41d32eb8"
STRUCTURES = "7b58945a577b5a84f7da22d9ece1267d53cb6d3fe62dfdbc286ca339c2b3b79e"
STEPS = 100_000
BATCH = 64
LR = 1e-4


def chemical_codes(labels, split, structures, encoder):
    smiles = pd.read_csv(structures).set_index("drug").smile
    mol = {x["canonical_label"]: smiles["TAK-901" if x["label"] == "TAK901" else x["label"]]
           for x in split["drugs"]}
    codes = {"control": np.zeros(1024, dtype=np.float32)}
    for condition in sorted(set(labels) - {"control"}):
        name, dose = condition.rsplit("::", 1)
        codes[condition] = encoder([mol[name]], [float(dose.removesuffix("nM"))])[0].astype(np.float32)
    return codes


def fit(model, diffusion, sampler, expression, paired, features, conditions, treated, steps):
    from Squidiff.nn import update_ema

    if len(treated) < BATCH:
        raise ValueError(f"Need at least {BATCH} treated cells to sample minibatches without replacement")
    rng = np.random.default_rng(42)
    ema = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0)
    model.train()
    for step in range(steps):
        if step == 8:
            torch.cuda.synchronize()
            measured = time.monotonic()
        # Sample perturbed cells paired with same-context untreated controls (matching upstream scrna_datasets).
        idx = rng.choice(treated, size=BATCH, replace=False)
        x = torch.from_numpy(expression[idx]).cuda()
        baseline = torch.from_numpy(expression[paired[idx]]).cuda()
        chem = features[conditions[idx]]
        timesteps, weights = sampler.sample(BATCH, x.device)
        loss = (weights * diffusion.training_losses(model, x, timesteps, model_kwargs={
            "drug_dose": chem, "control_feature": baseline})["loss"]).mean()
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite diffusion loss at update {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        update_ema(ema, model.parameters(), rate=.9999)
        for group in optimizer.param_groups:
            group["lr"] = LR * (1 - step / STEPS)
        if (step + 1) % 5000 == 0:
            print("Minibatch", step+1, "loss", loss.item(), flush=True)
    torch.cuda.synchronize()
    return (time.monotonic()-measured)/(steps-8), ema


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(3))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    source = args.upstream.resolve()
    rev = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if rev != REV or subprocess.run(["git","-C",source,"diff","--quiet","HEAD","--","Squidiff"]).returncode:
        raise ValueError("Unexpected Squidiff source revision")
    raw = ROOT/"models/data"/DATASET/"raw.h5ad"
    meta = raw.with_suffix(".manifest.json")
    split_path = ROOT/"configs/experiments"/(DATASET+".json")
    split = json.loads(split_path.read_text())
    spec = split["folds"][args.fold]
    if file_checksum(raw) != FROZEN or file_checksum(args.structures) != STRUCTURES:
        raise ValueError("Unexpected sci-Plex expression or chemical structures")
    sys.path.insert(0, str(source))
    from Squidiff.script_util import model_and_diffusion_defaults, create_model_and_diffusion
    from Squidiff.resample import UniformSampler
    from Squidiff.scrna_datasets import Drug_dose_encoder

    config = model_and_diffusion_defaults()
    config.update(gene_size=8694, output_dim=8694, use_encoder=True, use_drug_structure=True)
    steps = 108 if args.timing_only else STEPS
    command = [sys.executable, *sys.argv]
    root = args.runs_root/"timing" if args.timing_only else args.runs_root
    handle = begin_run(root, experiment=DATASET, model="squidiff", fold=spec["id"], seed=42,
        configuration=dict(model=config, training_steps=steps, schedule_steps=STEPS, batch=BATCH, lr=LR,
                           ema_rate=.9999, sampling="DDIM", diffusion_steps=1000,
                           checkpoint="ema_0.9999", targets="treated_only"),
        inputs={"view_manifest": meta, "split": split_path, "structures": args.structures,
                "adapter": Path(__file__), "paired_data_adapter":ROOT/"models/prnet/train_predict.py",
                "training_recipe": source/"train_squidiff.py"},
        command=command, repo_root=ROOT, force=args.force)
    if handle.skipped:
        print("Verified completed fold", flush=True)
        return
    if torch.cuda.device_count() != 1:
        raise ValueError("One CUDA device required")
    start = time.monotonic()
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.reset_peak_memory_stats()
    data, sizes = expression_data(raw, split, args.fold)
    labels = data.obs.model_perturbation.astype(str)
    codes = chemical_codes(labels, split, args.structures, Drug_dose_encoder)
    ordered = list(codes)
    conditions = pd.Index(ordered).get_indexer(labels)
    paired = data.obs_names.get_indexer(data.obs.paired_control_index)
    if (paired < 0).any() or (conditions < 0).any() or not (labels.iloc[paired].to_numpy()=="control").all():
        raise ValueError("Invalid training pair")
    if not np.array_equal(data.obs.context.to_numpy(), data.obs.context.to_numpy()[paired]):
        raise ValueError("Control pairing crossed contexts")
    held = spec["test_context"]
    treated = np.flatnonzero(labels.to_numpy() != "control")
    if len(treated) == 0 or (data.obs.context.astype(str).to_numpy()[treated] == held).any():
        raise ValueError("Invalid treated training rows or held-out leakage")
    if (paired[treated] == treated).any():
        raise ValueError("Treated training row paired with itself instead of a control cell")
    features = torch.from_numpy(np.stack([codes[x] for x in ordered])).cuda()
    model, diffusion = create_model_and_diffusion(**config)
    model.cuda()
    per_step, ema = fit(model, diffusion, UniformSampler(diffusion), data.X, paired, features, conditions, treated, steps)
    print("Synchronized seconds per update", per_step, flush=True)
    master_ckpt = handle.directory/"checkpoints/master.pt"
    torch.save(model.state_dict(), master_ckpt)
    with torch.no_grad():
        for param, ema_param in zip(model.parameters(), ema, strict=True):
            param.copy_(ema_param)
    ckpt = handle.directory/"checkpoints/ema_0.9999.pt"
    torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()
    controls = np.flatnonzero((labels=="control") & (data.obs.context==held))
    arrays, names = [], []
    with torch.inference_mode():
        for label, count in sorted(sizes.items()):
            selected = control_sample_rng(42, held, label).choice(controls, count, replace=count>len(controls))
            for idx in np.array_split(selected, (count + BATCH - 1)//BATCH):
                base = torch.from_numpy(data.X[idx]).cuda()
                code = features[ordered.index(label)].expand(len(idx),-1)
                # The upstream chemical encoder consumes only the control cell and drug-dose.
                z = model.encoder(x_start=None, drug_dose=code, control_feature=base)
                sample = diffusion.ddim_sample_loop(model, (len(idx),8694), model_kwargs={"z_mod":z},
                                                    device=base.device, progress=False)
                arrays.append(sample.cpu().numpy())
                names.extend([f"{held}::{label}"]*len(idx))
    obs = pd.DataFrame({"perturbation":names},index=[f"squidiff-{i}" for i in range(len(names))])
    pred_matrix = np.vstack(arrays)
    out = handle.directory/"predictions/predictions.h5ad"
    _atomic_write_h5ad(ad.AnnData(pred_matrix,obs=obs,var=data.var.copy()),out)
    manifest = build_prediction_manifest(prediction_path=out, truth_path=raw, dataset_manifest_path=meta,
        split_manifest_path=split_path, capability="population", model_id="squidiff",
        implementation_revision=f"siyuh/Squidiff@{REV}", adapter_revision=repository_revision(ROOT),
        fold=args.fold, seed=42, environment="models/pixi.lock#sams-vae-s + rdkit==2024.9.6",
        command=" ".join(command), minimum_cells_per_condition=50)
    mp = out.with_suffix(".manifest.json")
    mp.write_text(json.dumps(manifest,indent=2)+"\n")
    elapsed = time.monotonic()-start
    stats = handle.directory/"logs/runtime.json"
    stats.write_text(json.dumps(dict(iterations_measured=steps,seconds_per_step=per_step,seconds=elapsed,
        projected_gpu_hours=(elapsed+(STEPS-steps)*per_step)/3600,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        n_treated_training_cells=int(len(treated)),
        pred_min=float(pred_matrix.min()),pred_max=float(pred_matrix.max()),
        pred_mean=float(pred_matrix.mean()),pred_std=float(pred_matrix.std())),indent=2)+"\n")
    complete_run(handle,dict(prediction=out,prediction_manifest=mp,checkpoint=ckpt,master_checkpoint=master_ckpt,runtime=stats))


if __name__ == "__main__":
    main()
