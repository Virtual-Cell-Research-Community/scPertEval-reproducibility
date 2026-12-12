"""Fit pinned Variational Causal Inference (VCI) on one frozen 24-hour Track 3 context fold."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import r2_score
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.state.context_config import (
    control_sample_rng,
    observed_population_sizes,
    validation_context_pairs,
)
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import (
    begin_run,
    complete_run,
    file_checksum,
    repository_revision,
    reproducible_command,
)

DATASET = "sciplex3-nine-drug-context-transfer"
VIEW_SHA256 = "f18d5db7df17a55d1b8bac8664ee68b2cb87dff76fea1812ed1a5ee780380143"
EXPECTED_SHAPE = (25861, 8694)
MAX_DOSE_NM = 10000.0
UPSTREAM_HASHES = {
    "vci/model/model.py": None,
    "vci/dataset/gene_dataset.py": None,
    "vci/evaluate/gene_evaluate.py": None,
}


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def verify_upstream_vci(upstream: Path, expected_revision: str) -> dict[str, Path]:
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_revision:
        raise ValueError(f"Expected VCI revision {expected_revision}, found {head}")
    diff = subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "vci"])
    if diff.returncode != 0:
        raise ValueError("Upstream VCI working tree has local modifications under vci/")
    sources = {rel.replace("/", "_"): upstream / rel for rel in UPSTREAM_HASHES}
    for src in sources.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    return sources


def parse_drug_and_scaled_dose(label: str) -> tuple[str, float]:
    """Parse canonical Track 3 model_perturbation into (drug_name, dose_nM / 10000.0)."""
    if label == "control":
        return "control", 0.0
    if "::" not in label or not label.endswith("nM"):
        raise ValueError(f"Malformed Track 3 perturbation label: {label!r}")
    drug, dose_str = label.rsplit("::", 1)
    dose_nm = float(dose_str[:-2])
    if dose_nm <= 0.0:
        raise ValueError(f"Non-positive treated dose in {label!r}")
    return drug, dose_nm / MAX_DOSE_NM


def build_treatment_lookup(split: dict) -> tuple[list[str], dict[str, np.ndarray]]:
    """Build VCI dose-scaled one-hot treatment vectors matching SciplexPrep.ipynb."""
    canonical_drugs = sorted(str(item["canonical_label"]) for item in split["drugs"])
    pert_categories = ["control", *canonical_drugs]
    eye = np.eye(len(pert_categories), dtype=np.float32)
    drug_to_idx = {name: idx for idx, name in enumerate(pert_categories)}

    lookup: dict[str, np.ndarray] = {"control": np.zeros(len(pert_categories), dtype=np.float32)}
    # Notice in VCI GeneDataset (gene_dataset.py#L1261-1267): control has dose 0.0, so 0.0 * onehot('control') == all zeros!
    # Verify whether upstream SciplexPrep sets control dose to 0.0: in raw.h5ad control has dose == 0.0, so float(0.0) * onehot == 0 vector!
    seen_vectors: set[tuple[float, ...]] = {tuple(lookup["control"].tolist())}
    for drug in canonical_drugs:
        for dose in sorted(float(d) for d in split["doses"]):
            label = f"{drug}::{dose:g}nM"
            _, scaled = parse_drug_and_scaled_dose(label)
            vec = scaled * eye[drug_to_idx[drug]]
            key = tuple(np.round(vec, 8).tolist())
            if key in seen_vectors:
                raise ValueError(f"Duplicate treatment vector encoding detected for {label}")
            seen_vectors.add(key)
            lookup[label] = vec
    if len(lookup) != 1 + 36:
        raise ValueError(f"Expected 37 distinct treatment encodings (control + 36 drug-doses), got {len(lookup)}")
    return pert_categories, lookup


def load_permitted_development(raw_path: Path, split: dict, fold: int) -> tuple[ad.AnnData, dict[str, int]]:
    """Load strictly permitted cells (training contexts + held-out marginal controls only)."""
    truth = ad.read_h5ad(raw_path, backed="r")
    held = str(split["folds"][fold]["test_context"])
    try:
        if truth.shape != EXPECTED_SHAPE:
            raise ValueError(f"Expected Track 3 shape {EXPECTED_SHAPE}, got {truth.shape}")
        if set(truth.obs["time"].astype(float).unique().tolist()) != {24.0}:
            raise ValueError("Track 3 raw.h5ad contains non-24-hour observations")
        sizes = observed_population_sizes(truth, split, fold)
        if len(sizes) != 33:
            raise ValueError(f"Expected 33 eligible population conditions, found {len(sizes)}")
        contexts = truth.obs["context"].astype(str)
        labels = truth.obs["model_perturbation"].astype(str)
        allowed = (contexts != held) | (labels == "control")
        dev = truth[allowed.to_numpy()].to_memory()
    finally:
        truth.file.close()

    # Double-check zero held-out treated leakage
    held_treated = (dev.obs["context"].astype(str) == held) & (dev.obs["model_perturbation"].astype(str) != "control")
    if bool(held_treated.any()):
        raise AssertionError("Leakage check failed: held-out treated cells entered development AnnData")
    return dev, sizes


def compute_fold_de_gene_indices(
    dev: ad.AnnData,
    train_contexts: list[str],
    n_genes: int = 50,
) -> dict[tuple[str, str], np.ndarray]:
    """Compute fold-local top-50 absolute t-test DEGs per (train_context, drug::dose) vs local controls."""
    de_indices: dict[tuple[str, str], np.ndarray] = {}
    contexts = dev.obs["context"].astype(str)
    for ctx in train_contexts:
        sub = dev[(contexts == ctx).to_numpy()].copy()
        sub.obs["cond_group"] = sub.obs["model_perturbation"].astype(str).astype("category")
        sc.tl.rank_genes_groups(
            sub,
            groupby="cond_group",
            reference="control",
            method="t-test",
            rankby_abs=True,
            n_genes=n_genes,
        )
        names = sub.uns["rank_genes_groups"]["names"]
        for label in names.dtype.names:
            idx = dev.var_names.get_indexer(list(names[label]))
            if (idx < 0).any():
                raise ValueError(f"Unknown DE gene ranked for ({ctx}, {label})")
            de_indices[(ctx, str(label))] = idx.astype(np.int64)
    return de_indices


class FoldVCIFitDataset(Dataset):
    """Leak-free VCI training dataset whose counterfactual pools draw strictly from fit treated cells."""

    def __init__(
        self,
        genes: torch.Tensor,
        treatments: torch.Tensor,
        covariate_onehot: torch.Tensor,
        contexts: np.ndarray,
        labels: np.ndarray,
        treated_treatment_catalog: torch.Tensor,
        treated_label_catalog: list[str],
        cf_samples: int = 20,
    ) -> None:
        self.genes = genes
        self.treatments = treatments
        self.covariate_onehot = covariate_onehot
        self.contexts = contexts
        self.labels = labels
        self.treated_treatment_catalog = treated_treatment_catalog
        self.treated_label_catalog = treated_label_catalog
        self.cf_samples = cf_samples

        # Build counterfactual reference pools ONLY from fit treated cells present in this dataset.
        self.pools: dict[tuple[str, str], np.ndarray] = {}
        self.pool_labels_by_context: dict[str, list[int]] = {}
        label_to_cat_idx = {lbl: idx for idx, lbl in enumerate(self.treated_label_catalog)}
        for idx, (ctx, lbl) in enumerate(zip(self.contexts, self.labels)):
            if lbl == "control":
                continue
            self.pools.setdefault((str(ctx), str(lbl)), []).append(idx)
        self.pools = {k: np.asarray(v, dtype=np.int64) for k, v in self.pools.items()}
        for (ctx, lbl) in self.pools:
            self.pool_labels_by_context.setdefault(ctx, []).append(label_to_cat_idx[lbl])

    def __len__(self) -> int:
        return int(self.genes.shape[0])

    def __getitem__(self, index: int):
        ctx = str(self.contexts[index])
        avail_cat_indices = self.pool_labels_by_context.get(ctx)
        if avail_cat_indices:
            # Draw counterfactual drug-dose from fit treated conditions observed in this cell's context
            cat_idx = avail_cat_indices[int(np.random.randint(len(avail_cat_indices)))]
            cf_label = self.treated_label_catalog[cat_idx]
            cf_treat = self.treated_treatment_catalog[cat_idx]
            pool = self.pools[(ctx, cf_label)]
            choose_n = min(len(pool), self.cf_samples)
            chosen = pool[np.random.randint(len(pool), size=choose_n)]
            cf_genes = self.genes[chosen]
        else:
            # Held-out context marginal controls have no treated cells in fit; cf_genes is None
            cat_idx = int(np.random.randint(len(self.treated_label_catalog)))
            cf_treat = self.treated_treatment_catalog[cat_idx]
            cf_genes = None

        return (
            self.genes[index],
            self.treatments[index],
            [self.covariate_onehot[index]],
            cf_treat,
            cf_genes,
        )


def evaluate_validation_pairs(
    model,
    *,
    dev_X: np.ndarray,
    dev_contexts: np.ndarray,
    dev_labels: np.ndarray,
    val_pairs: set[tuple[str, str]],
    treatment_lookup: dict[str, np.ndarray],
    context_to_onehot: dict[str, np.ndarray],
    de_indices: dict[tuple[str, str], np.ndarray],
    move_tensors_fn,
    batch_size: int,
) -> dict[str, float]:
    """Evaluate dose-aware validation R2 (all genes + top-50 DEGs) across frozen validation (context, drug::dose) pairs."""
    model.eval()
    r2_all_list: list[float] = []
    r2_de_list: list[float] = []
    ctrl_treat_vec = treatment_lookup["control"]

    with torch.no_grad():
        for ctx, cond_label in sorted(val_pairs):
            val_rows = np.flatnonzero((dev_contexts == ctx) & (dev_labels == cond_label))
            ctrl_rows = np.flatnonzero((dev_contexts == ctx) & (dev_labels == "control"))
            if len(val_rows) == 0 or len(ctrl_rows) == 0:
                raise ValueError(f"Empty validation or control rows for ({ctx}, {cond_label})")

            genes_ctrl = torch.from_numpy(dev_X[ctrl_rows])
            n_ctrl = genes_ctrl.shape[0]
            perts_ctrl = torch.from_numpy(np.repeat(ctrl_treat_vec[None, :], n_ctrl, axis=0))
            cov_ctrl = torch.from_numpy(np.repeat(context_to_onehot[ctx][None, :], n_ctrl, axis=0))
            cf_perts = torch.from_numpy(np.repeat(treatment_lookup[cond_label][None, :], n_ctrl, axis=0))

            preds = []
            for start in range(0, n_ctrl, batch_size):
                end = min(start + batch_size, n_ctrl)
                out = model.predict(
                    *move_tensors_fn(
                        genes_ctrl[start:end],
                        perts_ctrl[start:end],
                        [cov_ctrl[start:end]],
                        cf_perts[start:end],
                        device=model.device,
                    )
                )
                preds.append(out.detach().cpu().numpy())
            yp_mean = np.concatenate(preds, axis=0).mean(axis=0)
            yt_mean = dev_X[val_rows].mean(axis=0)

            r2_all_list.append(float(r2_score(yt_mean, yp_mean)))
            de_idx = de_indices[(ctx, cond_label)]
            r2_de_list.append(float(r2_score(yt_mean[de_idx], yp_mean[de_idx])))

    model.train()
    r2_all = float(np.mean(r2_all_list))
    r2_de50 = float(np.mean(r2_de_list))
    # R^2 on a 50-gene DE panel is unbounded below and can reach -10^3, drowning the
    # informative component; clamping to zero before averaging (the convention upstream
    # evaluate scripts and the cycleCDR adapter already use) keeps selection driven by
    # whichever component carries signal. Raw values stay in the metrics log.
    return {
        "val_r2_all": r2_all,
        "val_r2_de50": r2_de50,
        "val_score": 0.5 * (max(r2_all, 0.0) + max(r2_de50, 0.0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(3))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="run short timing/VRAM pilot on non-production runs-root")
    parser.add_argument("--pilot-epochs", type=int, help="override max_epochs in --pilot mode only")
    args = parser.parse_args()

    if args.pilot_epochs is not None and not args.pilot:
        raise ValueError("--pilot-epochs may only be used together with --pilot")
    if args.pilot and "pilot" not in str(args.runs_root).lower():
        raise ValueError("--pilot runs must target an isolated pilot --runs-root containing 'pilot'")

    declaration = ROOT / "configs/models/vci.toml"
    conf = tomllib.loads(declaration.read_text())
    settings = conf["training"]
    revision = conf["implementation"]["revision"]
    if args.seed != int(settings["seed"]):
        raise ValueError(f"Canonical seed is {settings['seed']}, got {args.seed}")

    upstream = args.upstream.resolve()
    upstream_sources = verify_upstream_vci(upstream, revision)

    raw_path = ROOT / "models/data" / DATASET / "raw.h5ad"
    data_manifest = raw_path.with_suffix(".manifest.json")
    split_path = ROOT / "configs/experiments" / f"{DATASET}.json"
    split = json.loads(split_path.read_text())
    fold_spec = split["folds"][args.fold]
    if file_checksum(raw_path) != VIEW_SHA256:
        raise ValueError("Frozen Track 3 raw.h5ad SHA-256 mismatch")

    max_epochs = int(args.pilot_epochs if (args.pilot and args.pilot_epochs is not None) else settings["max_epochs"])
    checkpoint_freq = 1 if args.pilot else int(settings["checkpoint_freq"])
    batch_size = int(settings["batch_size"])
    patience = int(settings["patience"])

    run_config = {
        **settings,
        "effective_max_epochs": max_epochs,
        "effective_checkpoint_freq": checkpoint_freq,
        "pilot": bool(args.pilot),
    }
    cmd = reproducible_command([sys.executable, *sys.argv])
    run = begin_run(
        args.runs_root,
        experiment=DATASET,
        model="vci",
        fold=fold_spec["id"],
        seed=args.seed,
        configuration=run_config,
        inputs={
            "adapter": Path(__file__),
            "declaration": declaration,
            "data_manifest": data_manifest,
            "split": split_path,
            **upstream_sources,
        },
        command=cmd,
        repo_root=ROOT,
        force=args.force,
    )
    if run.skipped:
        print(f"Verified completed fold {run.directory}", flush=True)
        return 0

    sys.path.insert(0, str(upstream))
    from vci.model.model import load_VCI
    from vci.utils.data_utils import data_collate, move_tensors

    if not torch.cuda.is_available():
        raise RuntimeError("VCI requires a CUDA GPU")
    device = "cuda"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.monotonic()

    t_prep0 = time.monotonic()
    dev, sizes = load_permitted_development(raw_path, split, args.fold)
    held = str(fold_spec["test_context"])
    train_contexts = [str(c) for c in fold_spec["train_contexts"]]
    all_contexts = sorted(str(c) for c in split["contexts"])
    ctx_eye = np.eye(len(all_contexts), dtype=np.float32)
    context_to_onehot = {ctx: ctx_eye[i] for i, ctx in enumerate(all_contexts)}

    pert_categories, treatment_lookup = build_treatment_lookup(split)
    treated_label_catalog = sorted(k for k in treatment_lookup if k != "control")
    treated_treatment_catalog = torch.from_numpy(
        np.stack([treatment_lookup[k] for k in treated_label_catalog], axis=0)
    )

    dev_X = dev.X.toarray().astype(np.float32) if sparse.issparse(dev.X) else np.asarray(dev.X, dtype=np.float32)
    dev_contexts = dev.obs["context"].astype(str).to_numpy()
    dev_labels = dev.obs["model_perturbation"].astype(str).to_numpy()

    val_pairs = validation_context_pairs(split, args.fold)
    if len(val_pairs) != 4:
        raise ValueError(f"Expected 4 frozen validation context pairs on Track 3, got {len(val_pairs)}")
    is_val = np.array([(c, lbl) in val_pairs for c, lbl in zip(dev_contexts, dev_labels)], dtype=bool)
    fit_mask = ~is_val

    # Verify zero validation or held-out treated rows enter fit_mask
    for ctx, lbl in zip(dev_contexts[fit_mask], dev_labels[fit_mask]):
        if (ctx, lbl) in val_pairs:
            raise AssertionError("Validation cell leaked into fit dataset")
        if ctx == held and lbl != "control":
            raise AssertionError("Held-out treated cell leaked into fit dataset")

    de_indices = compute_fold_de_gene_indices(dev, train_contexts, n_genes=50)

    fit_genes = torch.from_numpy(dev_X[fit_mask])
    fit_treatments = torch.from_numpy(np.stack([treatment_lookup[lbl] for lbl in dev_labels[fit_mask]], axis=0))
    fit_covars = torch.from_numpy(np.stack([context_to_onehot[ctx] for ctx in dev_contexts[fit_mask]], axis=0))
    fit_dataset = FoldVCIFitDataset(
        genes=fit_genes,
        treatments=fit_treatments,
        covariate_onehot=fit_covars,
        contexts=dev_contexts[fit_mask],
        labels=dev_labels[fit_mask],
        treated_treatment_catalog=treated_treatment_catalog,
        treated_label_catalog=treated_label_catalog,
        cf_samples=20,
    )
    train_loader = DataLoader(
        fit_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=lambda batch: data_collate(batch, nb_dims=1),
    )

    vci_args = {
        "data_name": "gene",
        "num_outcomes": dev.n_vars,
        "num_treatments": len(pert_categories),
        "num_covariates": [len(all_contexts)],
        "omega0": float(settings["omega0"]),
        "omega1": float(settings["omega1"]),
        "omega2": float(settings["omega2"]),
        "dist_outcomes": str(settings["dist_outcomes"]),
        "dist_mode": str(settings["dist_mode"]),
        "checkpoint_classifier": None,
        "hparams": {
            "outcome_emb_dim": int(settings["outcome_emb_dim"]),
            "treatment_emb_dim": int(settings["treatment_emb_dim"]),
            "covariate_emb_dim": int(settings["covariate_emb_dim"]),
            "latent_dim": int(settings["latent_dim"]),
            "encoder_width": int(settings["encoder_width"]),
            "encoder_depth": int(settings["encoder_depth"]),
            "decoder_width": int(settings["decoder_width"]),
            "decoder_depth": int(settings["decoder_depth"]),
            "generator_lr": float(settings["generator_lr"]),
            "generator_wd": float(settings["generator_wd"]),
            "opt_step_size": int(settings["opt_step_size"]),
            "patience": patience,
        },
    }
    model = load_VCI(vci_args, state_dict=None, device=device)
    prep_seconds = time.monotonic() - t_prep0

    last_ckpt = run.directory / "checkpoints/last.pt"
    selected_ckpt = run.directory / "checkpoints/selected.pt"
    start_epoch = 0
    best_score = -float("inf")
    best_epoch = 0
    patience_trials = 0
    history: list[dict] = []
    prior_train_seconds = 0.0

    if last_ckpt.is_file() and not args.force:
        state = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if state.get("resolved_sha256") != run.resolved_sha256:
            raise ValueError("Checkpoint resolved_sha256 mismatch")
        model.load_state_dict(state["model"])
        model.encoder_eval.load_state_dict(state["encoder_eval"])
        model.g_opt.load_state_dict(state["g_opt"])
        model.g_sch.load_state_dict(state["g_sch"])
        model.iteration = int(state["iteration"])
        start_epoch = int(state["epoch"])
        best_score = float(state["best_score"])
        best_epoch = int(state["best_epoch"])
        patience_trials = int(state["patience_trials"])
        history = list(state["history"])
        prior_train_seconds = float(state.get("elapsed_train_seconds", 0.0))
        random.setstate(state["py_rng"])
        np.random.set_state(state["np_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        if not selected_ckpt.is_file():
            raise FileNotFoundError(f"Missing selected checkpoint during resume: {selected_ckpt}")
        print(f"Resuming VCI fold={fold_spec['id']} from epoch={start_epoch} (best_epoch={best_epoch})", flush=True)

    print(
        f"VCI fold={fold_spec['id']} fit_cells={len(fit_dataset)} val_cells={int(is_val.sum())} "
        f"batches_per_epoch={len(train_loader)} start_epoch={start_epoch}/{max_epochs}",
        flush=True,
    )

    t_train0 = time.monotonic()
    val_eval_seconds_total = 0.0
    val_eval_count = 0
    for epoch in range(start_epoch, max_epochs):
        t_ep = time.monotonic()
        model.train()
        ep_indiv = 0.0
        ep_covar = 0.0
        ep_kl = 0.0
        for batch_idx, batch in enumerate(train_loader):
            # Guard in the astronomically unlikely event all 64 cells in a minibatch lack cf_outcomes
            if all(o is None for o in batch[4]):
                continue
            # Replace `o != None` ambiguity cleanly by keeping exact list of Tensors/Nones
            stats = model.update(move_tensors(*batch, device=device), batch_idx, writer=None)
            for k, v in stats.items():
                if not np.isfinite(v):
                    raise ValueError(f"Nonfinite VCI loss component {k}={v} at epoch {epoch + 1}")
            ep_indiv += float(stats["Indiv-spec NLLH"])
            ep_covar += float(stats["Covar-spec NLLH"])
            ep_kl += float(stats["KL Divergence"])
        model.step()
        denom = max(len(train_loader), 1)
        row = {
            "epoch": epoch + 1,
            "indiv_nllh": ep_indiv / denom,
            "covar_nllh": ep_covar / denom,
            "kl_div": ep_kl / denom,
            "val_r2_all": np.nan,
            "val_r2_de50": np.nan,
            "val_score": np.nan,
            "epoch_seconds": time.monotonic() - t_ep,
        }

        is_last = epoch == max_epochs - 1
        early_stop = False
        if (epoch % checkpoint_freq == 0) or is_last:
            t_val0 = time.monotonic()
            val_metrics = evaluate_validation_pairs(
                model,
                dev_X=dev_X,
                dev_contexts=dev_contexts,
                dev_labels=dev_labels,
                val_pairs=val_pairs,
                treatment_lookup=treatment_lookup,
                context_to_onehot=context_to_onehot,
                de_indices=de_indices,
                move_tensors_fn=move_tensors,
                batch_size=batch_size,
            )
            val_dt = time.monotonic() - t_val0
            val_eval_seconds_total += val_dt
            val_eval_count += 1
            row.update(val_metrics)
            score = val_metrics["val_score"]
            if score > best_score or not selected_ckpt.is_file():
                best_score = score
                best_epoch = epoch + 1
                patience_trials = 0
                atomic_torch_save(
                    selected_ckpt,
                    {
                        "resolved_sha256": run.resolved_sha256,
                        "epoch": best_epoch,
                        "val_score": best_score,
                        "model": model.state_dict(),
                        "encoder_eval": model.encoder_eval.state_dict(),
                    },
                )
            else:
                patience_trials += 1
                early_stop = patience_trials > patience
            print(
                f"epoch={epoch + 1}/{max_epochs} indiv={row['indiv_nllh']:.4f} covar={row['covar_nllh']:.4f} "
                f"val_r2_all={row['val_r2_all']:.4f} val_r2_de50={row['val_r2_de50']:.4f} "
                f"val_score={score:.4f} best={best_score:.4f}@{best_epoch} dt={row['epoch_seconds']:.2f}s",
                flush=True,
            )

        history.append(row)
        elapsed_train_seconds = prior_train_seconds + (time.monotonic() - t_train0)
        atomic_torch_save(
            last_ckpt,
            {
                "resolved_sha256": run.resolved_sha256,
                "epoch": epoch + 1,
                "iteration": model.iteration,
                "model": model.state_dict(),
                "encoder_eval": model.encoder_eval.state_dict(),
                "g_opt": model.g_opt.state_dict(),
                "g_sch": model.g_sch.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "patience_trials": patience_trials,
                "history": history,
                "elapsed_train_seconds": elapsed_train_seconds,
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            },
        )
        if early_stop:
            print(f"Early stopping VCI at epoch={epoch + 1} (patience={patience} exceeded)", flush=True)
            break

    train_seconds = prior_train_seconds + (time.monotonic() - t_train0)

    # Reload selected checkpoint for counterfactual inference on held-out marginal controls
    t_export0 = time.monotonic()
    best_state = torch.load(selected_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model"])
    model.encoder_eval.load_state_dict(best_state["encoder_eval"])
    model.eval()

    held_ctrl_rows = np.flatnonzero((dev_contexts == held) & (dev_labels == "control"))
    if len(held_ctrl_rows) == 0:
        raise ValueError(f"No held-out control cells found for {held}")

    ctrl_treat_vec = treatment_lookup["control"]
    held_cov_vec = context_to_onehot[held]
    pred_blocks: list[np.ndarray] = []
    pred_names: list[str] = []

    with torch.inference_mode():
        for label, count in sorted(sizes.items()):
            chosen = control_sample_rng(args.seed, held, label).choice(
                held_ctrl_rows, count, replace=count > len(held_ctrl_rows)
            )
            genes_ctrl = torch.from_numpy(dev_X[chosen])
            perts_ctrl = torch.from_numpy(np.repeat(ctrl_treat_vec[None, :], count, axis=0))
            cov_ctrl = torch.from_numpy(np.repeat(held_cov_vec[None, :], count, axis=0))
            cf_perts = torch.from_numpy(np.repeat(treatment_lookup[label][None, :], count, axis=0))

            chunks = []
            for start in range(0, count, batch_size):
                end = min(start + batch_size, count)
                out = model.predict(
                    *move_tensors(
                        genes_ctrl[start:end],
                        perts_ctrl[start:end],
                        [cov_ctrl[start:end]],
                        cf_perts[start:end],
                        device=device,
                    )
                )
                chunks.append(out.detach().cpu().numpy().astype(np.float32, copy=False))
            cond_pred = np.concatenate(chunks, axis=0)
            if cond_pred.shape != (count, dev.n_vars) or not np.isfinite(cond_pred).all():
                raise ValueError(f"Invalid VCI predictions for {held}::{label}: shape={cond_pred.shape}")
            pred_blocks.append(cond_pred)
            pred_names.extend([f"{held}::{label}"] * count)

    pred_matrix = np.concatenate(pred_blocks, axis=0)
    obs = pd.DataFrame(
        {"perturbation": pred_names},
        index=[f"vci-{fold_spec['id']}-{i}" for i in range(len(pred_names))],
    )
    output_path = run.directory / "predictions/predictions.h5ad"
    _atomic_write_h5ad(
        ad.AnnData(X=pred_matrix, obs=obs, var=pd.DataFrame(index=dev.var_names.copy())),
        output_path,
    )
    export_seconds = time.monotonic() - t_export0

    peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
    peak_reserved_mib = peak_reserved_bytes / (2**20)
    if peak_reserved_mib > 49152.0:
        raise RuntimeError(f"VCI exceeded 48 GiB memory ceiling: {peak_reserved_mib:.1f} MiB reserved")

    manifest = build_prediction_manifest(
        prediction_path=output_path,
        truth_path=raw_path,
        dataset_manifest_path=data_manifest,
        split_manifest_path=split_path,
        capability="population",
        model_id="vci",
        implementation_revision=f"yulun-rayn/variational-causal-inference@{revision}",
        adapter_revision=repository_revision(ROOT),
        fold=args.fold,
        seed=args.seed,
        environment=conf["adapter"]["environment"],
        command=" ".join(cmd),
        minimum_cells_per_condition=50,
    )
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    metrics_csv = run.directory / "logs/metrics.csv"
    pd.DataFrame(history).to_csv(metrics_csv, index=False)

    epochs_run = len(history)
    pure_train_seconds = max(train_seconds - val_eval_seconds_total, 0.0)
    sec_per_train_epoch = pure_train_seconds / max(epochs_run, 1)
    sec_per_val_eval = val_eval_seconds_total / max(val_eval_count, 1)
    # Full 1,000-epoch upper bound has 1,000 train epochs + 51 validation checks (every 20 epochs + final)
    projected_full_fold_seconds = prep_seconds + 1000.0 * sec_per_train_epoch + 51.0 * sec_per_val_eval + export_seconds

    runtime_path = run.directory / "logs/runtime.json"
    runtime_summary = {
        "model": "vci",
        "fold": fold_spec["id"],
        "fold_index": args.fold,
        "pilot": bool(args.pilot),
        "epochs_completed": epochs_run,
        "selected_epoch": best_epoch,
        "best_val_score": best_score,
        "prep_seconds": prep_seconds,
        "train_total_seconds": train_seconds,
        "val_eval_total_seconds": val_eval_seconds_total,
        "val_eval_count": val_eval_count,
        "sec_per_train_epoch": sec_per_train_epoch,
        "sec_per_val_eval": sec_per_val_eval,
        "export_seconds": export_seconds,
        "wall_seconds": time.monotonic() - t_start,
        "projected_full_1000ep_seconds": projected_full_fold_seconds,
        "projected_full_1000ep_gpu_hours": projected_full_fold_seconds / 3600.0,
        "peak_reserved_bytes": peak_reserved_bytes,
        "peak_reserved_mib": peak_reserved_mib,
        "peak_allocated_bytes": peak_allocated_bytes,
        "peak_allocated_mib": peak_allocated_bytes / (2**20),
        "n_predicted_cells": int(pred_matrix.shape[0]),
        "n_genes": int(pred_matrix.shape[1]),
        "gpu_name": torch.cuda.get_device_name(0),
    }
    runtime_path.write_text(json.dumps(runtime_summary, indent=2, sort_keys=True) + "\n")

    complete_run(
        run,
        {
            "prediction": output_path,
            "prediction_manifest": manifest_path,
            "selected_checkpoint": selected_ckpt,
            "last_checkpoint": last_ckpt,
            "metrics": metrics_csv,
            "runtime": runtime_path,
        },
        precomputed_checksums={"prediction": manifest["artifact"]["sha256"]},
    )
    print(
        f"Completed VCI fold={fold_spec['id']} wall={runtime_summary['wall_seconds']:.1f}s "
        f"peak_reserved_mib={peak_reserved_mib:.1f} projected_1000ep_gpu_h={runtime_summary['projected_full_1000ep_gpu_hours']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
