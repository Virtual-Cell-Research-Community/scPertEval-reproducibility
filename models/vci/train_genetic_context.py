"""Fit pinned Variational Causal Inference (VCI) on one frozen Track 2 genetic context-transfer fold."""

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
import torch
from scipy import sparse
from sklearn.metrics import r2_score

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

DATASET = "replogle-nadig-four-context-50-cell"
EXPECTED_SHAPE = (201043, 6640)
UPSTREAM_FILES = (
    "vci/model/model.py",
    "vci/dataset/gene_dataset.py",
    "vci/evaluate/gene_evaluate.py",
)


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def verify_upstream_vci(upstream: Path, expected_revision: str) -> dict[str, Path]:
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_revision:
        raise ValueError(f"Expected VCI revision {expected_revision}, found {head}")
    diff = subprocess.run(
        ["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "vci"],
        check=False,
    )
    if diff.returncode != 0:
        raise ValueError("Upstream VCI working tree has local modifications under vci/")
    sources = {rel.replace("/", "_"): upstream / rel for rel in UPSTREAM_FILES}
    for src in sources.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    return sources


def build_genetic_treatment_catalog(split: dict) -> tuple[list[str], dict[str, int], torch.Tensor]:
    """Build MarsonPrep.ipynb unit one-hot treatment indicators (dose = 1.0 for control + 480 targets)."""
    targets = sorted(map(str, split["perturbations"]))
    if len(targets) != 480 or len(set(targets)) != 480:
        raise ValueError(f"Expected 480 unique Track 2 perturbations, got {len(targets)}")
    categories = ["control", *targets]
    label_to_idx = {lbl: idx for idx, lbl in enumerate(categories)}
    eye = torch.eye(len(categories), dtype=torch.float32)
    return categories, label_to_idx, eye


def load_permitted_development(raw_path: Path, split: dict, fold: int) -> tuple[ad.AnnData, dict[str, int]]:
    """Load strictly permitted cells (training contexts + held-out marginal controls only)."""
    truth = ad.read_h5ad(raw_path, backed="r")
    held = str(split["folds"][fold]["test_context"])
    try:
        if truth.shape != EXPECTED_SHAPE:
            raise ValueError(f"Expected Track 2 shape {EXPECTED_SHAPE}, got {truth.shape}")
        sizes = observed_population_sizes(truth, split, fold)
        if len(sizes) != 480:
            raise ValueError(f"Expected 480 eligible population conditions, found {len(sizes)}")
        contexts = truth.obs["context"].astype(str)
        labels = truth.obs["model_perturbation"].astype(str)
        allowed = (contexts != held) | (labels == "control")
        dev = truth[allowed.to_numpy()].to_memory()
    finally:
        truth.file.close()

    held_treated = (dev.obs["context"].astype(str) == held) & (dev.obs["model_perturbation"].astype(str) != "control")
    if bool(held_treated.any()):
        raise AssertionError("Leakage check failed: held-out treated cells entered development AnnData")
    return dev, sizes


def compute_validation_de_gene_indices(
    dev: ad.AnnData,
    val_pairs: set[tuple[str, str]],
    n_genes: int = 50,
) -> dict[tuple[str, str], np.ndarray]:
    """Compute fold-local top-50 absolute t-test DEGs per validation (context, target) vs local controls."""
    de_indices: dict[tuple[str, str], np.ndarray] = {}
    contexts = dev.obs["context"].astype(str)
    by_ctx: dict[str, list[str]] = {}
    for ctx, lbl in sorted(val_pairs):
        by_ctx.setdefault(ctx, []).append(lbl)

    for ctx, targets in sorted(by_ctx.items()):
        keep_labels = {"control", *targets}
        mask = (contexts == ctx) & dev.obs["model_perturbation"].astype(str).isin(keep_labels)
        sub = dev[mask.to_numpy()].copy()
        sub.obs["cond_group"] = sub.obs["model_perturbation"].astype(str).astype("category")
        sc.tl.rank_genes_groups(
            sub,
            groupby="cond_group",
            groups=sorted(targets),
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
    if len(de_indices) != len(val_pairs):
        raise ValueError(f"Expected {len(val_pairs)} validation DE gene sets, got {len(de_indices)}")
    return de_indices


class GPUResidentVCIGeneticBatcher:
    """Zero-PCIe-bottleneck leak-free VCI batcher keeping fit_genes on GPU and gathering cf_genes on device.

    Mathematically identical to FoldVCIGeneticFitDataset + DataLoader(shuffle=True, drop_last=True),
    eliminating 80.5 GB/epoch of CPU fancy-indexing and host-to-device copies on 151k x 6,640 matrices.
    """

    def __init__(
        self,
        *,
        genes_cpu: np.ndarray,
        treatment_indices: np.ndarray,
        treatment_eye: torch.Tensor,
        covariate_onehot: np.ndarray,
        contexts: np.ndarray,
        batch_size: int,
        device: str,
        cf_samples: int = 20,
    ) -> None:
        self.n_cells = int(genes_cpu.shape[0])
        self.batch_size = int(batch_size)
        self.device = device
        self.cf_samples = int(cf_samples)

        self.genes_gpu = torch.as_tensor(genes_cpu, dtype=torch.float32, device=device)
        self.tidx_gpu = torch.as_tensor(treatment_indices, dtype=torch.long, device=device)
        self.treatment_eye_gpu = treatment_eye.to(device=device, dtype=torch.float32)
        self.covars_gpu = torch.as_tensor(covariate_onehot, dtype=torch.float32, device=device)
        self.contexts = np.asarray(contexts, dtype=str)
        self.n_treated_total = int(treatment_eye.shape[0]) - 1

        tmp_pools: dict[tuple[str, int], list[int]] = {}
        for row_idx, (ctx, tidx) in enumerate(zip(self.contexts, treatment_indices)):
            if int(tidx) == 0:
                continue
            tmp_pools.setdefault((str(ctx), int(tidx)), []).append(row_idx)
        self.pools: dict[tuple[str, int], np.ndarray] = {k: np.asarray(v, dtype=np.int64) for k, v in tmp_pools.items()}
        by_ctx: dict[str, list[int]] = {}
        for ctx, tidx in self.pools:
            by_ctx.setdefault(ctx, []).append(tidx)
        self.pool_tidx_by_context: dict[str, np.ndarray] = {
            ctx: np.asarray(sorted(vals), dtype=np.int64) for ctx, vals in by_ctx.items()
        }

    def __len__(self) -> int:
        return self.n_cells // self.batch_size

    def iter_epoch(self):
        perm = np.random.permutation(self.n_cells)
        n_batches = len(self)
        for b in range(n_batches):
            rows = perm[b * self.batch_size : (b + 1) * self.batch_size]
            cf_tidx = np.empty(self.batch_size, dtype=np.int64)
            flat_cf_rows: list[np.ndarray] = []
            cf_lengths: list[int] = []
            has_cf: list[bool] = []

            for k, r in enumerate(rows):
                ctx = str(self.contexts[r])
                avail = self.pool_tidx_by_context.get(ctx)
                if avail is not None and len(avail) > 0:
                    chosen_t = int(avail[int(np.random.randint(len(avail)))])
                    cf_tidx[k] = chosen_t
                    pool = self.pools[(ctx, chosen_t)]
                    choose_n = min(len(pool), self.cf_samples)
                    picked = pool[np.random.randint(len(pool), size=choose_n)]
                    flat_cf_rows.append(picked)
                    cf_lengths.append(choose_n)
                    has_cf.append(True)
                else:
                    cf_tidx[k] = 1 + int(np.random.randint(self.n_treated_total))
                    has_cf.append(False)

            if not any(has_cf):
                continue

            rows_gpu = torch.as_tensor(rows, dtype=torch.long, device=self.device)
            cf_tidx_gpu = torch.as_tensor(cf_tidx, dtype=torch.long, device=self.device)
            genes_b = self.genes_gpu[rows_gpu]
            treats_b = self.treatment_eye_gpu[self.tidx_gpu[rows_gpu]]
            covars_b = [self.covars_gpu[rows_gpu]]
            cf_treats_b = self.treatment_eye_gpu[cf_tidx_gpu]

            flat_idx_gpu = torch.as_tensor(np.concatenate(flat_cf_rows, axis=0), dtype=torch.long, device=self.device)
            gathered = self.genes_gpu[flat_idx_gpu]
            splits = list(torch.split(gathered, cf_lengths, dim=0))
            split_iter = iter(splits)
            cf_outcomes_b = [next(split_iter) if flag else None for flag in has_cf]

            yield (genes_b, treats_b, covars_b, cf_treats_b, cf_outcomes_b)


def evaluate_validation_pairs(
    model,
    *,
    dev_X: np.ndarray,
    dev_contexts: np.ndarray,
    dev_labels: np.ndarray,
    val_pairs: set[tuple[str, str]],
    label_to_idx: dict[str, int],
    treatment_eye: torch.Tensor,
    context_to_onehot: dict[str, np.ndarray],
    de_indices: dict[tuple[str, str], np.ndarray],
    move_tensors_fn,
    eval_batch_size: int = 1024,
    verify_equivalence: bool = False,
) -> dict[str, float]:
    """Evaluate validation R2 (all genes + top-50 DEGs) across the 48 frozen validation (context, target) pairs.

    Encodes each training context's controls once via model.encode(...) and decodes each validation target
    via model.decode(...), verifying exact equivalence to model.predict(...).
    """
    model.eval()
    r2_all_list: list[float] = []
    r2_de_list: list[float] = []
    ctrl_treat_vec = treatment_eye[label_to_idx["control"]]

    by_ctx: dict[str, list[str]] = {}
    for ctx, cond_label in sorted(val_pairs):
        by_ctx.setdefault(ctx, []).append(cond_label)

    checked_equiv = not verify_equivalence
    with torch.inference_mode():
        for ctx, targets in sorted(by_ctx.items()):
            ctrl_rows = np.flatnonzero((dev_contexts == ctx) & (dev_labels == "control"))
            if len(ctrl_rows) == 0:
                raise ValueError(f"Empty control rows for validation context {ctx}")
            genes_ctrl = torch.from_numpy(dev_X[ctrl_rows])
            n_ctrl = genes_ctrl.shape[0]
            perts_ctrl = ctrl_treat_vec.unsqueeze(0).expand(n_ctrl, -1)
            cov_ctrl = torch.from_numpy(context_to_onehot[ctx]).unsqueeze(0).expand(n_ctrl, -1)

            # Encode context controls once in chunks
            latent_chunks: list[list[torch.Tensor] | torch.Tensor] = []
            is_multi_latent = False
            for start in range(0, n_ctrl, eval_batch_size):
                end = min(start + eval_batch_size, n_ctrl)
                g_b, p_b, c_b = move_tensors_fn(
                    genes_ctrl[start:end],
                    perts_ctrl[start:end],
                    [cov_ctrl[start:end]],
                    device=model.device,
                )
                enc_out = model.encode(g_b, p_b, c_b)
                lat_dist = enc_out[0] if isinstance(enc_out, tuple) else enc_out
                if isinstance(lat_dist, (list, tuple)):
                    is_multi_latent = True
                    latent_chunks.append([d.mean for d in lat_dist])
                else:
                    latent_chunks.append(lat_dist.mean)

            if is_multi_latent:
                n_parts = len(latent_chunks[0])
                latents_full = [torch.cat([chunk[p] for chunk in latent_chunks], dim=0) for p in range(n_parts)]
            else:
                latents_full = torch.cat(latent_chunks, dim=0)

            for cond_label in targets:
                val_rows = np.flatnonzero((dev_contexts == ctx) & (dev_labels == cond_label))
                if len(val_rows) == 0:
                    raise ValueError(f"Empty validation rows for ({ctx}, {cond_label})")
                cf_vec = treatment_eye[label_to_idx[cond_label]].to(model.device)
                pred_sum = np.zeros(dev_X.shape[1], dtype=np.float64)
                for start in range(0, n_ctrl, eval_batch_size):
                    end = min(start + eval_batch_size, n_ctrl)
                    cf_b = cf_vec.unsqueeze(0).expand(end - start, -1)
                    lat_b = [lf[start:end] for lf in latents_full] if is_multi_latent else latents_full[start:end]
                    dec_out = model.decode(lat_b, cf_b)
                    out_dist = dec_out[0] if isinstance(dec_out, tuple) else dec_out
                    pred_sum += out_dist.mean.detach().cpu().numpy().astype(np.float64).sum(axis=0)
                yp_mean = (pred_sum / float(n_ctrl)).astype(np.float32)

                if not checked_equiv:
                    # Verify against direct model.predict on first 128 controls
                    n_chk = min(n_ctrl, 128)
                    cf_chk = treatment_eye[label_to_idx[cond_label]].unsqueeze(0).expand(n_chk, -1)
                    direct = (
                        model.predict(
                            *move_tensors_fn(
                                genes_ctrl[:n_chk],
                                perts_ctrl[:n_chk],
                                [cov_ctrl[:n_chk]],
                                cf_chk,
                                device=model.device,
                            )
                        )
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    lat_chk = [lf[:n_chk] for lf in latents_full] if is_multi_latent else latents_full[:n_chk]
                    dec_chk = model.decode(lat_chk, cf_vec.unsqueeze(0).expand(n_chk, -1))
                    cached = (dec_chk[0] if isinstance(dec_chk, tuple) else dec_chk).mean.detach().cpu().numpy()
                    max_diff = float(np.abs(direct - cached).max())
                    if max_diff > 1e-5:
                        raise AssertionError(f"Pre-encoded VCI validation differed from model.predict by {max_diff}")
                    checked_equiv = True

                yt_mean = dev_X[val_rows].mean(axis=0)
                r2_all_list.append(float(r2_score(yt_mean, yp_mean)))
                de_idx = de_indices[(ctx, cond_label)]
                r2_de_list.append(float(r2_score(yt_mean[de_idx], yp_mean[de_idx])))

    model.train()
    r2_all = float(np.mean(r2_all_list))
    r2_de50 = float(np.mean(r2_de_list))
    # R^2 on a 50-gene DE panel is unbounded below; clamp each component to zero before
    # averaging (upstream-evaluate / cycleCDR convention) so selection cannot be dominated
    # by a degenerate DE term. Raw values stay in the metrics log.
    return {
        "val_r2_all": r2_all,
        "val_r2_de50": r2_de50,
        "val_score": 0.5 * (max(r2_all, 0.0) + max(r2_de50, 0.0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(4))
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
    manifest_json = json.loads(data_manifest.read_text())
    expected_sha = manifest_json.get("artifact", {}).get("sha256") or manifest_json.get("output", {}).get("sha256")
    if expected_sha and file_checksum(raw_path) != expected_sha:
        raise ValueError("Frozen Track 2 raw.h5ad SHA-256 mismatch against raw.manifest.json")

    split_path = ROOT / "configs/experiments" / f"{DATASET}.json"
    split = json.loads(split_path.read_text())
    fold_spec = split["folds"][args.fold]

    max_epochs = int(args.pilot_epochs if (args.pilot and args.pilot_epochs is not None) else settings["max_epochs"])
    checkpoint_freq = 1 if args.pilot else int(settings["checkpoint_freq"])
    batch_size = int(settings["batch_size"])
    eval_batch_size = int(settings.get("eval_batch_size", 1024))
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
    from vci.utils.data_utils import move_tensors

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
    all_contexts = sorted(str(c) for c in split["contexts"])
    ctx_eye = np.eye(len(all_contexts), dtype=np.float32)
    context_to_onehot = {ctx: ctx_eye[i] for i, ctx in enumerate(all_contexts)}

    pert_categories, label_to_idx, treatment_eye = build_genetic_treatment_catalog(split)

    dev_X = dev.X.toarray().astype(np.float32) if sparse.issparse(dev.X) else np.asarray(dev.X, dtype=np.float32)
    dev_contexts = dev.obs["context"].astype(str).to_numpy()
    dev_labels = dev.obs["model_perturbation"].astype(str).to_numpy()

    val_pairs = validation_context_pairs(split, args.fold)
    if len(val_pairs) != 48:
        raise ValueError(f"Expected 48 frozen validation context pairs on Track 2, got {len(val_pairs)}")
    is_val = np.array([(c, lbl) in val_pairs for c, lbl in zip(dev_contexts, dev_labels)], dtype=bool)
    fit_mask = ~is_val

    for ctx, lbl in zip(dev_contexts[fit_mask], dev_labels[fit_mask]):
        if (ctx, lbl) in val_pairs:
            raise AssertionError("Validation cell leaked into fit dataset")
        if ctx == held and lbl != "control":
            raise AssertionError("Held-out treated cell leaked into fit dataset")

    de_indices = compute_validation_de_gene_indices(dev, val_pairs, n_genes=50)

    fit_tidx = np.array([label_to_idx[lbl] for lbl in dev_labels[fit_mask]], dtype=np.int64)
    fit_covars_np = np.stack([context_to_onehot[ctx] for ctx in dev_contexts[fit_mask]], axis=0)
    train_batcher = GPUResidentVCIGeneticBatcher(
        genes_cpu=dev_X[fit_mask],
        treatment_indices=fit_tidx,
        treatment_eye=treatment_eye,
        covariate_onehot=fit_covars_np,
        contexts=dev_contexts[fit_mask],
        batch_size=batch_size,
        device=device,
        cf_samples=20,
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
        print(
            f"Resuming Track 2 VCI fold={fold_spec['id']} from epoch={start_epoch} (best_epoch={best_epoch})",
            flush=True,
        )

    print(
        f"Track 2 VCI fold={fold_spec['id']} fit_cells={train_batcher.n_cells} val_cells={int(is_val.sum())} "
        f"batches_per_epoch={len(train_batcher)} start_epoch={start_epoch}/{max_epochs}",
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
        for batch_idx, gpu_batch in enumerate(train_batcher.iter_epoch()):
            stats = model.update(gpu_batch, batch_idx, writer=None)
            for k, v in stats.items():
                if not np.isfinite(v):
                    raise ValueError(f"Nonfinite VCI loss component {k}={v} at epoch {epoch + 1}")
            ep_indiv += float(stats["Indiv-spec NLLH"])
            ep_covar += float(stats["Covar-spec NLLH"])
            ep_kl += float(stats["KL Divergence"])
        model.step()
        denom = max(len(train_batcher), 1)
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
                label_to_idx=label_to_idx,
                treatment_eye=treatment_eye,
                context_to_onehot=context_to_onehot,
                de_indices=de_indices,
                move_tensors_fn=move_tensors,
                eval_batch_size=eval_batch_size,
                verify_equivalence=(val_eval_count == 0),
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
                f"val_score={score:.4f} best={best_score:.4f}@{best_epoch} train_dt={row['epoch_seconds']:.2f}s val_dt={val_dt:.2f}s",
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
                "np_rng": np.random.set_state if False else np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            },
        )
        if early_stop:
            print(f"Early stopping Track 2 VCI at epoch={epoch + 1} (patience={patience} exceeded)", flush=True)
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

    ctrl_treat_vec = treatment_eye[label_to_idx["control"]]
    held_cov_vec = torch.from_numpy(context_to_onehot[held])
    pred_blocks: list[np.ndarray] = []
    pred_names: list[str] = []

    with torch.inference_mode():
        for label, count in sorted(sizes.items()):
            chosen = control_sample_rng(args.seed, held, label).choice(
                held_ctrl_rows, count, replace=count > len(held_ctrl_rows)
            )
            genes_ctrl = torch.from_numpy(dev_X[chosen])
            perts_ctrl = ctrl_treat_vec.unsqueeze(0).expand(count, -1)
            cov_ctrl = held_cov_vec.unsqueeze(0).expand(count, -1)
            cf_perts = treatment_eye[label_to_idx[label]].unsqueeze(0).expand(count, -1)

            chunks = []
            for start in range(0, count, eval_batch_size):
                end = min(start + eval_batch_size, count)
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
                raise ValueError(f"Invalid Track 2 VCI predictions for {held}::{label}: shape={cond_pred.shape}")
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
        raise RuntimeError(f"Track 2 VCI exceeded 48 GiB memory ceiling: {peak_reserved_mib:.1f} MiB reserved")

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
    projected_full_fold_seconds = prep_seconds + 1000.0 * sec_per_train_epoch + 51.0 * sec_per_val_eval + export_seconds

    runtime_path = run.directory / "logs/runtime.json"
    runtime_summary = {
        "model": "vci",
        "experiment": DATASET,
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
        f"Completed Track 2 VCI fold={fold_spec['id']} wall={runtime_summary['wall_seconds']:.1f}s "
        f"peak_reserved_mib={peak_reserved_mib:.1f} projected_1000ep_gpu_h={runtime_summary['projected_full_1000ep_gpu_hours']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
