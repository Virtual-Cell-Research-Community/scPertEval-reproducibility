"""Fit pinned cycleCDR (RDKit SMILES GAT + dose MLP + cycle-consistent GAN/AE) on one frozen 24-hour Track 3 context fold."""

from __future__ import annotations

import argparse
import json
import math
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
import torch.nn.functional as F
from scipy import sparse
from sklearn.metrics import r2_score
from torch import nn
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
EXPR_SCALE = 1.0
UPSTREAM_FILES = (
    "cycleCDR/dataset/pre_smile_data.py",
    "cycleCDR/model/gat.py",
    "cycleCDR/model/model.py",
    "cycleCDR/model/sciplex3_model.py",
    "cycleCDR/model/utils.py",
    "configs/train_sciplex3_gat_row_optuna_fixed.yaml",
)


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def verify_upstream_cyclecdr(upstream: Path, expected_revision: str) -> dict[str, Path]:
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_revision:
        raise ValueError(f"Expected cycleCDR revision {expected_revision}, found {head}")
    diff = subprocess.run(
        ["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "cycleCDR", "configs"],
        check=False,
    )
    if diff.returncode != 0:
        raise ValueError("Upstream cycleCDR working tree has local modifications")
    sources = {rel.replace("/", "_"): upstream / rel for rel in UPSTREAM_FILES}
    for src in sources.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    return sources


def parse_drug_and_scaled_log_dose(label: str) -> tuple[str, float]:
    """Parse Track 3 drug::dose label into (drug_name, log10(dose_nM) / 4.0)."""
    if "::" not in label or not label.endswith("nM"):
        raise ValueError(f"Malformed Track 3 treated label: {label!r}")
    drug, dose_str = label.rsplit("::", 1)
    dose_nm = float(dose_str[:-2])
    if dose_nm <= 0.0:
        raise ValueError(f"Non-positive dose in {label!r}")
    return drug, math.log10(dose_nm) / 4.0


def load_permitted_development(raw_path: Path, split: dict, fold: int) -> tuple[ad.AnnData, dict[str, int]]:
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

    held_treated = (dev.obs["context"].astype(str) == held) & (dev.obs["model_perturbation"].astype(str) != "control")
    if bool(held_treated.any()):
        raise AssertionError("Leakage check failed: held-out treated cells entered development AnnData")
    return dev, sizes


def build_verified_smiles_graphs(dev: ad.AnnData, split: dict, smile_to_graph_fn):
    """Extract and InChIKey-verify canonical SMILES for all 9 drugs, returning PyG Data graphs."""
    from rdkit import Chem
    from torch_geometric.data import Data

    treated = dev.obs.loc[dev.obs["model_perturbation"].astype(str) != "control"].copy()
    treated["drug_name"] = treated["model_perturbation"].astype(str).str.split("::").str[0]
    records = treated[["drug_name", "canonical_smiles", "inchikey"]].drop_duplicates()

    expected_drugs = sorted(str(d["canonical_label"]) for d in split["drugs"])
    if sorted(records["drug_name"].unique().tolist()) != expected_drugs or len(records) != 9:
        raise ValueError(f"Expected 9 unique drug structures, found {len(records)}")

    graphs: dict[str, Data] = {}
    for row in records.itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.canonical_smiles))
        if mol is None or Chem.MolToInchiKey(mol) != str(row.inchikey):
            raise ValueError(f"InChIKey verification failed for {row.drug_name}")
        _, features, edge_index, _ = smile_to_graph_fn(str(row.canonical_smiles))
        x = torch.tensor(np.asarray(features, dtype=np.float32), dtype=torch.float32)
        if len(edge_index) > 0:
            ei = torch.tensor(np.asarray(edge_index, dtype=np.int64).T, dtype=torch.long)
        else:
            ei = torch.zeros((2, 0), dtype=torch.long)
        graphs[str(row.drug_name)] = Data(x=x, edge_index=ei)
    return graphs


def compute_fold_de_masks_and_weights(
    fit_ad: ad.AnnData,
    val_dev_ad: ad.AnnData,
    train_contexts: list[str],
    val_pairs: set[tuple[str, str]],
    lambda_de: float,
    lambda_other: float,
    n_de: int = 50,
) -> tuple[np.ndarray, dict[tuple[str, str], np.ndarray]]:
    """Compute leak-free global union DE weight vector on fit cells and per-pair top-50 DE indices for validation."""
    n_vars = fit_ad.n_vars
    fit_de_union: set[int] = set()
    fit_ctx = fit_ad.obs["context"].astype(str)
    for ctx in train_contexts:
        sub = fit_ad[(fit_ctx == ctx).to_numpy()].copy()
        sub.obs["cond_group"] = (
            sub.obs["model_perturbation"].astype(str).astype("category").cat.remove_unused_categories()
        )
        treated_groups = [g for g in sub.obs["cond_group"].cat.categories if g != "control"]
        sc.tl.rank_genes_groups(
            sub,
            groupby="cond_group",
            groups=treated_groups,
            reference="control",
            method="t-test",
            rankby_abs=True,
            n_genes=n_de,
        )
        names = sub.uns["rank_genes_groups"]["names"]
        for lbl in names.dtype.names:
            idx = fit_ad.var_names.get_indexer(list(names[lbl]))
            if (idx < 0).any():
                raise ValueError(f"Unknown DE gene in fit ({ctx}, {lbl})")
            fit_de_union.update(int(i) for i in idx)

    weights = np.full((1, n_vars), float(lambda_other), dtype=np.float32)
    for idx in sorted(fit_de_union):
        weights[0, idx] = float(lambda_de)

    # Validation top-50 DEGs for checkpoint selection (evaluated only on validation pairs, never used in gradient updates)
    val_de_indices: dict[tuple[str, str], np.ndarray] = {}
    dev_ctx = val_dev_ad.obs["context"].astype(str)
    by_ctx: dict[str, list[str]] = {}
    for ctx, lbl in sorted(val_pairs):
        by_ctx.setdefault(ctx, []).append(lbl)
    for ctx, targets in sorted(by_ctx.items()):
        keep = {"control", *targets}
        mask = (dev_ctx == ctx) & val_dev_ad.obs["model_perturbation"].astype(str).isin(keep)
        sub = val_dev_ad[mask.to_numpy()].copy()
        sub.obs["cond_group"] = sub.obs["model_perturbation"].astype(str).astype("category")
        sc.tl.rank_genes_groups(
            sub,
            groupby="cond_group",
            groups=sorted(targets),
            reference="control",
            method="t-test",
            rankby_abs=True,
            n_genes=n_de,
        )
        names = sub.uns["rank_genes_groups"]["names"]
        for lbl in names.dtype.names:
            idx = val_dev_ad.var_names.get_indexer(list(names[lbl]))
            val_de_indices[(ctx, str(lbl))] = idx.astype(np.int64)
    return weights, val_de_indices


class CycleCDRFitDataset(Dataset):
    """Pairs each fit treated cell with a randomly sampled fit control cell from its own context."""

    def __init__(
        self,
        treated_scaled: np.ndarray,
        treated_contexts: np.ndarray,
        treated_drug_idx: np.ndarray,
        treated_doses: np.ndarray,
        controls_by_context: dict[str, np.ndarray],
    ) -> None:
        self.treated_scaled = treated_scaled
        self.treated_contexts = treated_contexts
        self.treated_drug_idx = treated_drug_idx
        self.treated_doses = treated_doses
        self.controls_by_context = controls_by_context

    def __len__(self) -> int:
        return int(self.treated_scaled.shape[0])

    def __getitem__(self, idx: int):
        ctx = str(self.treated_contexts[idx])
        ctrl_pool = self.controls_by_context[ctx]
        c_row = ctrl_pool[int(np.random.randint(len(ctrl_pool)))]
        return (
            torch.from_numpy(c_row),
            torch.from_numpy(self.treated_scaled[idx]),
            int(self.treated_drug_idx[idx]),
            torch.tensor([float(self.treated_doses[idx])], dtype=torch.float32),
        )


def build_full_gene_cyclecdr(n_genes: int, settings: dict, upstream_utils, upstream_model, torch_geometric_nn):
    """Instantiate upstream cycleCDR sciplex3+cppa multi-dose architecture widened to n_genes with training-aware GAT dropout."""
    MLP = upstream_utils.MLP
    ResidualBlock = upstream_utils.ResidualBlock
    GANLoss = upstream_model.GANLoss
    FixedMSELoss = upstream_model.FixedMSELoss
    GATConv = torch_geometric_nn.GATConv
    gmp = torch_geometric_nn.global_max_pool

    class EvalSafeGATNet(nn.Module):
        def __init__(self, num_features: int = 78, output_dim: int = 128, dropout: float = 0.2):
            super().__init__()
            self.gat1 = GATConv(num_features, output_dim, heads=10, dropout=dropout)
            self.gat2 = GATConv(output_dim * 10, output_dim, dropout=dropout)
            self.gat_fc = nn.Linear(output_dim, output_dim)
            self.dropout = dropout

        def forward(self, data):
            x1, edge_index, batch = data.x, data.edge_index, data.batch
            x1, _ = self.gat1(x1, edge_index, return_attention_weights=True)
            x1 = F.elu(x1)
            x1 = F.dropout(x1, p=self.dropout, training=self.training)
            x1, _ = self.gat2(x1, edge_index, return_attention_weights=True)
            x1 = F.elu(x1)
            x1 = F.dropout(x1, p=self.dropout, training=self.training)
            x1 = gmp(x1, batch)
            return F.relu(self.gat_fc(x1))

    class FullGeneEncode(nn.Module):
        def __init__(self, dropout: float):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_genes, 1024),
                nn.Dropout(dropout),
                nn.ReLU(),
                nn.Linear(1024, 512),
                nn.Dropout(dropout),
                nn.ReLU(),
                ResidualBlock(512, False, dropout),
                nn.Linear(512, 256),
                nn.Dropout(dropout),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
            )

        def forward(self, x):
            return self.net(x)

    class FullGeneDecode(nn.Module):
        def __init__(self, dropout: float):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(128, 256),
                nn.Dropout(dropout),
                nn.ReLU(),
                nn.Linear(256, 512),
                nn.Dropout(dropout),
                nn.ReLU(),
                ResidualBlock(512, False, dropout),
                nn.Linear(512, 1024),
                nn.Dropout(dropout),
                nn.ReLU(),
                nn.Linear(1024, n_genes),
                nn.ReLU(),
            )

        def forward(self, x):
            return self.net(x)

    class FullGeneCycleCDR(nn.Module):
        def __init__(self, mse_weight_tensor: torch.Tensor):
            super().__init__()
            self.loss_autoencoder = FixedMSELoss()
            self.loss_gan = GANLoss("lsgan")
            self.register_buffer("mse_weight_buf", mse_weight_tensor)

            self.lambda_idt = float(settings["lambda_idt"])
            self.lambda_A = float(settings["lambda_A"])
            self.lambda_B = float(settings["lambda_B"])
            self.lambda_gen_A = float(settings["lambda_gen_A"])
            self.lambda_gen_B = float(settings["lambda_gen_B"])
            self.lambda_cycle_a_rec = float(settings["lambda_cycle_a_rec"])
            self.lambda_disc_A = float(settings["lambda_disc_A"])
            self.lambda_disc_B = float(settings["lambda_disc_B"])

            self.drug_encoder = EvalSafeGATNet(num_features=78, output_dim=128, dropout=0.2)
            self.dose_encoder = MLP([1, 128], batch_norm=False, dropout=0.0, last_activate=None)

            enc_drop = float(settings["encode_dropout"])
            dec_drop = float(settings["decode_dropout"])
            disc_drop = float(settings["discriminator_dropout"])
            self.encoderG_A = FullGeneEncode(enc_drop)
            self.decoderG_A = FullGeneDecode(dec_drop)
            self.encoderG_B = FullGeneEncode(enc_drop)
            self.decoderG_B = FullGeneDecode(dec_drop)
            self.discriminator_A = MLP(
                [n_genes, 1024, 512, 128, 1], batch_norm=False, last_activate="sigmoid", dropout=disc_drop
            )
            self.discriminator_B = MLP(
                [n_genes, 1024, 512, 128, 1], batch_norm=False, last_activate="sigmoid", dropout=disc_drop
            )

        def set_requires_grad(self, nets, requires_grad: bool = False) -> None:
            for net in nets:
                for param in net.parameters():
                    param.requires_grad = requires_grad

        def pert_encoder(
            self, drug_batch, dose: torch.Tensor, unique_drug_batch=None, drug_inv_idx=None
        ) -> torch.Tensor:
            if unique_drug_batch is not None and drug_inv_idx is not None:
                unique_emb = self.drug_encoder(unique_drug_batch)
                d_emb = unique_emb[drug_inv_idx]
            else:
                d_emb = self.drug_encoder(drug_batch)
            return d_emb * self.dose_encoder(dose)

        def netG_A(self, controls: torch.Tensor, drug_emb: torch.Tensor) -> torch.Tensor:
            return self.decoderG_A(self.encoderG_A(controls) + drug_emb)

        def netG_B(self, treats: torch.Tensor, drug_emb: torch.Tensor) -> torch.Tensor:
            return self.decoderG_B(self.encoderG_B(treats) - drug_emb)

        def idtG_A(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoderG_A(self.encoderG_A(x))

        def idtG_B(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoderG_B(self.encoderG_B(x))

        def step_G(
            self,
            controls: torch.Tensor,
            treats: torch.Tensor,
            unique_drug_batch,
            drug_inv_idx: torch.Tensor,
            dose: torch.Tensor,
        ):
            self.set_requires_grad([self.discriminator_A, self.discriminator_B], False)
            drug_emb = self.pert_encoder(None, dose, unique_drug_batch=unique_drug_batch, drug_inv_idx=drug_inv_idx)
            fake_treat = self.netG_A(controls, drug_emb)
            rec_control = self.netG_B(fake_treat, drug_emb)
            fake_control = self.netG_B(treats, drug_emb)
            rec_treat = self.netG_A(fake_control, drug_emb)

            w = self.mse_weight_buf
            loss_gen_A = torch.mean(w * torch.square(fake_treat - treats))
            loss_gen_B = torch.mean(w * torch.square(fake_control - controls))
            loss_idt_A = torch.mean(w * torch.square(self.idtG_A(treats) - treats))
            loss_idt_B = torch.mean(w * torch.square(self.idtG_B(controls) - controls))
            loss_D_A = self.loss_gan(self.discriminator_A(fake_treat), True)
            loss_D_B = self.loss_gan(self.discriminator_B(fake_control), True)
            loss_cycle_A = torch.mean(torch.square(rec_control - controls))
            loss_cycle_B = torch.mean(torch.square(rec_treat - treats))

            loss_G = (
                loss_gen_A * self.lambda_gen_A
                + loss_gen_B * self.lambda_gen_B
                + loss_idt_A * self.lambda_B * self.lambda_idt
                + loss_idt_B * self.lambda_A * self.lambda_idt
                + loss_D_A * self.lambda_disc_A
                + loss_D_B * self.lambda_disc_B
                + loss_cycle_A * self.lambda_A
                + loss_cycle_B * self.lambda_B
            )
            return (
                loss_G,
                fake_treat.detach(),
                fake_control.detach(),
                {
                    "loss_gen_A": float(loss_gen_A.item()),
                    "loss_cycle_A": float(loss_cycle_A.item()),
                    "loss_cycle_B": float(loss_cycle_B.item()),
                },
            )

        def step_D(
            self,
            controls: torch.Tensor,
            treats: torch.Tensor,
            fake_treat_det: torch.Tensor,
            fake_control_det: torch.Tensor,
        ):
            self.set_requires_grad([self.discriminator_A, self.discriminator_B], True)
            loss_D_A = 0.5 * (
                self.loss_gan(self.discriminator_A(treats), True)
                + self.loss_gan(self.discriminator_A(fake_treat_det), False)
            )
            loss_D_B = 0.5 * (
                self.loss_gan(self.discriminator_B(controls), True)
                + self.loss_gan(self.discriminator_B(fake_control_det), False)
            )
            return loss_D_A, loss_D_B

        def predict_treated(
            self, controls_scaled: torch.Tensor, unique_drug_batch, drug_inv_idx: torch.Tensor, dose: torch.Tensor
        ) -> torch.Tensor:
            drug_emb = self.pert_encoder(None, dose, unique_drug_batch=unique_drug_batch, drug_inv_idx=drug_inv_idx)
            return self.netG_A(controls_scaled, drug_emb) * EXPR_SCALE

    return FullGeneCycleCDR


def evaluate_validation(
    model,
    *,
    dev_X: np.ndarray,
    dev_contexts: np.ndarray,
    dev_labels: np.ndarray,
    val_pairs: set[tuple[str, str]],
    drug_to_idx: dict[str, int],
    unique_drug_batch,
    val_de_indices: dict[tuple[str, str], np.ndarray],
    device: str,
    batch_size: int = 512,
) -> dict[str, float]:
    model.eval()
    r2_all_list: list[float] = []
    r2_de_list: list[float] = []
    r2_all_raw_list: list[float] = []
    r2_de_raw_list: list[float] = []
    with torch.inference_mode():
        for ctx, cond_label in sorted(val_pairs):
            val_rows = np.flatnonzero((dev_contexts == ctx) & (dev_labels == cond_label))
            ctrl_rows = np.flatnonzero((dev_contexts == ctx) & (dev_labels == "control"))
            drug, scaled_dose = parse_drug_and_scaled_log_dose(cond_label)
            d_idx = drug_to_idx[drug]

            ctrl_scaled = torch.from_numpy(dev_X[ctrl_rows] / EXPR_SCALE)
            n_ctrl = ctrl_scaled.shape[0]
            preds = []
            for start in range(0, n_ctrl, batch_size):
                end = min(start + batch_size, n_ctrl)
                c_b = ctrl_scaled[start:end].to(device)
                inv_b = torch.full((end - start,), d_idx, dtype=torch.long, device=device)
                dose_b = torch.full((end - start, 1), scaled_dose, dtype=torch.float32, device=device)
                out = model.predict_treated(c_b, unique_drug_batch, inv_b, dose_b)
                preds.append(out.detach().cpu().numpy())
            yp_mean = np.concatenate(preds, axis=0).mean(axis=0)
            yt_mean = dev_X[val_rows].mean(axis=0)
            raw_all = float(r2_score(yt_mean, yp_mean))
            de_idx = val_de_indices[(ctx, cond_label)]
            raw_de = float(r2_score(yt_mean[de_idx], yp_mean[de_idx]))
            r2_all_raw_list.append(raw_all)
            r2_de_raw_list.append(raw_de)
            r2_all_list.append(max(raw_all, 0.0))
            r2_de_list.append(max(raw_de, 0.0))
    model.train()
    r2_all = float(np.mean(r2_all_list))
    r2_de50 = float(np.mean(r2_de_list))
    return {
        "val_r2_all": r2_all,
        "val_r2_de50": r2_de50,
        "val_r2_all_unclamped": float(np.mean(r2_all_raw_list)),
        "val_r2_de50_unclamped": float(np.mean(r2_de_raw_list)),
        "val_score": 0.5 * (r2_all + r2_de50),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(3))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-epochs", type=int)
    args = parser.parse_args()

    if args.pilot_epochs is not None and not args.pilot:
        raise ValueError("--pilot-epochs may only be used together with --pilot")
    if args.pilot and "pilot" not in str(args.runs_root).lower():
        raise ValueError("--pilot runs must target an isolated pilot --runs-root containing 'pilot'")

    declaration = ROOT / "configs/models/cyclecdr.toml"
    conf = tomllib.loads(declaration.read_text())
    settings = conf["training"]
    revision = conf["implementation"]["revision"]
    if args.seed != int(settings["seed"]):
        raise ValueError(f"Canonical seed is {settings['seed']}, got {args.seed}")

    upstream = args.upstream.resolve()
    upstream_sources = verify_upstream_cyclecdr(upstream, revision)

    raw_path = ROOT / "models/data" / DATASET / "raw.h5ad"
    data_manifest = raw_path.with_suffix(".manifest.json")
    split_path = ROOT / "configs/experiments" / f"{DATASET}.json"
    split = json.loads(split_path.read_text())
    fold_spec = split["folds"][args.fold]
    if file_checksum(raw_path) != VIEW_SHA256:
        raise ValueError("Frozen Track 3 raw.h5ad SHA-256 mismatch")

    max_epochs = int(args.pilot_epochs if (args.pilot and args.pilot_epochs is not None) else settings["epochs"])
    batch_size = int(settings["batch_size"])

    run_config = {**settings, "effective_epochs": max_epochs, "pilot": bool(args.pilot)}
    cmd = reproducible_command([sys.executable, *sys.argv])
    run = begin_run(
        args.runs_root,
        experiment=DATASET,
        model="cyclecdr",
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
    import importlib

    import torch_geometric.nn as pyg_nn
    from cycleCDR.dataset.pre_smile_data import smile_to_graph
    from torch_geometric.data import Batch

    upstream_utils = importlib.import_module("cycleCDR.model.utils")
    upstream_model = importlib.import_module("cycleCDR.model.model")

    if not torch.cuda.is_available():
        raise RuntimeError("cycleCDR requires a CUDA GPU")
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

    drug_graphs = build_verified_smiles_graphs(dev, split, smile_to_graph)
    ordered_drugs = sorted(drug_graphs.keys())
    drug_to_idx = {d: idx for idx, d in enumerate(ordered_drugs)}
    unique_drug_batch = Batch.from_data_list([drug_graphs[d] for d in ordered_drugs]).to(device)

    dev_X = dev.X.toarray().astype(np.float32) if sparse.issparse(dev.X) else np.asarray(dev.X, dtype=np.float32)
    dev_contexts = dev.obs["context"].astype(str).to_numpy()
    dev_labels = dev.obs["model_perturbation"].astype(str).to_numpy()

    val_pairs = validation_context_pairs(split, args.fold)
    if len(val_pairs) != 4:
        raise ValueError(f"Expected 4 frozen validation pairs on Track 3, got {len(val_pairs)}")
    is_val = np.array([(c, lbl) in val_pairs for c, lbl in zip(dev_contexts, dev_labels)], dtype=bool)
    fit_mask = ~is_val

    fit_ad = dev[fit_mask].copy()
    mse_weights_np, val_de_indices = compute_fold_de_masks_and_weights(
        fit_ad,
        dev,
        train_contexts=train_contexts,
        val_pairs=val_pairs,
        lambda_de=float(settings["lambda_mse_de_gene"]),
        lambda_other=float(settings["lambda_mse_other_gene"]),
        n_de=50,
    )

    controls_by_context: dict[str, np.ndarray] = {}
    for ctx in train_contexts:
        c_rows = np.flatnonzero((dev_contexts == ctx) & (dev_labels == "control") & fit_mask)
        if len(c_rows) == 0:
            raise ValueError(f"No fit controls for training context {ctx}")
        controls_by_context[ctx] = (dev_X[c_rows] / EXPR_SCALE).astype(np.float32)

    fit_treated_rows = np.flatnonzero(fit_mask & (dev_labels != "control") & np.isin(dev_contexts, train_contexts))
    treated_scaled = (dev_X[fit_treated_rows] / EXPR_SCALE).astype(np.float32)
    treated_contexts = dev_contexts[fit_treated_rows]
    parsed = [parse_drug_and_scaled_log_dose(lbl) for lbl in dev_labels[fit_treated_rows]]
    treated_drug_idx = np.array([drug_to_idx[d] for d, _ in parsed], dtype=np.int64)
    treated_doses = np.array([ds for _, ds in parsed], dtype=np.float32)

    fit_dataset = CycleCDRFitDataset(
        treated_scaled=treated_scaled,
        treated_contexts=treated_contexts,
        treated_drug_idx=treated_drug_idx,
        treated_doses=treated_doses,
        controls_by_context=controls_by_context,
    )
    train_loader = DataLoader(fit_dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    ModelCls = build_full_gene_cyclecdr(dev.n_vars, settings, upstream_utils, upstream_model, pyg_nn)
    model = ModelCls(torch.from_numpy(mse_weights_np)).to(device)

    g_params = (
        list(model.encoderG_A.parameters())
        + list(model.decoderG_A.parameters())
        + list(model.encoderG_B.parameters())
        + list(model.decoderG_B.parameters())
    )
    d_params = list(model.discriminator_A.parameters()) + list(model.discriminator_B.parameters())
    drug_params = list(model.drug_encoder.parameters()) + list(model.dose_encoder.parameters())

    opt_G = torch.optim.Adam(g_params, lr=float(settings["g_lr"]), weight_decay=float(settings["g_weight_decay"]))
    opt_D = torch.optim.Adam(d_params, lr=float(settings["d_lr"]), weight_decay=float(settings["d_weight_decay"]))
    opt_DRUG = torch.optim.Adam(
        drug_params, lr=float(settings["drug_lr"]), weight_decay=float(settings["drug_weight_decay"])
    )

    sch_G = torch.optim.lr_scheduler.StepLR(
        opt_G, step_size=int(settings["g_step_size"]), gamma=float(settings["g_gamma"])
    )
    sch_D = torch.optim.lr_scheduler.StepLR(
        opt_D, step_size=int(settings["d_step_size"]), gamma=float(settings["d_gamma"])
    )
    sch_DRUG = torch.optim.lr_scheduler.StepLR(
        opt_DRUG, step_size=int(settings["drug_step_size"]), gamma=float(settings["drug_gamma"])
    )
    prep_seconds = time.monotonic() - t_prep0

    last_ckpt = run.directory / "checkpoints/last.pt"
    selected_ckpt = run.directory / "checkpoints/selected.pt"
    start_epoch = 0
    best_score = -float("inf")
    best_epoch = 0
    history: list[dict] = []
    prior_train_seconds = 0.0

    if last_ckpt.is_file() and not args.force:
        state = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if state.get("resolved_sha256") != run.resolved_sha256:
            raise ValueError("Checkpoint resolved_sha256 mismatch")
        model.load_state_dict(state["model"])
        opt_G.load_state_dict(state["opt_G"])
        opt_D.load_state_dict(state["opt_D"])
        opt_DRUG.load_state_dict(state["opt_DRUG"])
        sch_G.load_state_dict(state["sch_G"])
        sch_D.load_state_dict(state["sch_D"])
        sch_DRUG.load_state_dict(state["sch_DRUG"])
        start_epoch = int(state["epoch"])
        best_score = float(state["best_score"])
        best_epoch = int(state["best_epoch"])
        history = list(state["history"])
        prior_train_seconds = float(state.get("elapsed_train_seconds", 0.0))
        random.setstate(state["py_rng"])
        np.random.set_state(state["np_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Resuming cycleCDR fold={fold_spec['id']} from epoch={start_epoch}", flush=True)

    t_train0 = time.monotonic()
    for epoch in range(start_epoch, max_epochs):
        t_ep = time.monotonic()
        model.train()
        ep_gen_a = 0.0
        ep_cyc_a = 0.0
        ep_d_a = 0.0
        n_batches = 0
        for ctrl_b, treat_b, d_idx_b, dose_b in train_loader:
            ctrl_b = ctrl_b.to(device)
            treat_b = treat_b.to(device)
            d_idx_b = d_idx_b.to(device, dtype=torch.long)
            dose_b = dose_b.to(device)

            opt_G.zero_grad()
            opt_DRUG.zero_grad()
            loss_G, fake_t, fake_c, stats = model.step_G(ctrl_b, treat_b, unique_drug_batch, d_idx_b, dose_b)
            if not torch.isfinite(loss_G):
                raise ValueError(f"Nonfinite cycleCDR generator loss at epoch {epoch + 1}")
            loss_G.backward()
            opt_G.step()
            opt_DRUG.step()

            opt_D.zero_grad()
            loss_D_A, loss_D_B = model.step_D(ctrl_b, treat_b, fake_t, fake_c)
            (loss_D_A + loss_D_B).backward()
            opt_D.step()

            ep_gen_a += stats["loss_gen_A"]
            ep_cyc_a += stats["loss_cycle_A"]
            ep_d_a += float(loss_D_A.item())
            n_batches += 1

        sch_G.step()
        sch_DRUG.step()
        sch_D.step()

        val_metrics = evaluate_validation(
            model,
            dev_X=dev_X,
            dev_contexts=dev_contexts,
            dev_labels=dev_labels,
            val_pairs=val_pairs,
            drug_to_idx=drug_to_idx,
            unique_drug_batch=unique_drug_batch,
            val_de_indices=val_de_indices,
            device=device,
            batch_size=batch_size,
        )
        score = val_metrics["val_score"]
        if score > best_score or not selected_ckpt.is_file():
            best_score = score
            best_epoch = epoch + 1
            atomic_torch_save(
                selected_ckpt,
                {
                    "resolved_sha256": run.resolved_sha256,
                    "epoch": best_epoch,
                    "val_score": best_score,
                    "model": model.state_dict(),
                },
            )

        row = {
            "epoch": epoch + 1,
            "loss_gen_A": ep_gen_a / max(n_batches, 1),
            "loss_cycle_A": ep_cyc_a / max(n_batches, 1),
            "loss_D_A": ep_d_a / max(n_batches, 1),
            **val_metrics,
            "epoch_seconds": time.monotonic() - t_ep,
        }
        history.append(row)
        print(
            f"cycleCDR epoch={epoch + 1}/{max_epochs} genA={row['loss_gen_A']:.5f} cycA={row['loss_cycle_A']:.5f} "
            f"val_r2_all={row['val_r2_all']:.4f} val_r2_de50={row['val_r2_de50']:.4f} best={best_score:.4f}@{best_epoch} dt={row['epoch_seconds']:.2f}s",
            flush=True,
        )
        atomic_torch_save(
            last_ckpt,
            {
                "resolved_sha256": run.resolved_sha256,
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "opt_G": opt_G.state_dict(),
                "opt_D": opt_D.state_dict(),
                "opt_DRUG": opt_DRUG.state_dict(),
                "sch_G": sch_G.state_dict(),
                "sch_D": sch_D.state_dict(),
                "sch_DRUG": sch_DRUG.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "history": history,
                "elapsed_train_seconds": prior_train_seconds + (time.monotonic() - t_train0),
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            },
        )

    train_seconds = prior_train_seconds + (time.monotonic() - t_train0)

    t_export0 = time.monotonic()
    best_state = torch.load(selected_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model"])
    model.eval()

    held_ctrl_rows = np.flatnonzero((dev_contexts == held) & (dev_labels == "control"))
    if len(held_ctrl_rows) == 0:
        raise ValueError(f"No held-out controls found for {held}")

    pred_blocks: list[np.ndarray] = []
    pred_names: list[str] = []
    with torch.inference_mode():
        for label, count in sorted(sizes.items()):
            chosen = control_sample_rng(args.seed, held, label).choice(
                held_ctrl_rows, count, replace=count > len(held_ctrl_rows)
            )
            drug, scaled_dose = parse_drug_and_scaled_log_dose(label)
            d_idx = drug_to_idx[drug]
            ctrl_scaled = torch.from_numpy(dev_X[chosen] / EXPR_SCALE)

            chunks = []
            for start in range(0, count, batch_size):
                end = min(start + batch_size, count)
                c_b = ctrl_scaled[start:end].to(device)
                inv_b = torch.full((end - start,), d_idx, dtype=torch.long, device=device)
                dose_b = torch.full((end - start, 1), scaled_dose, dtype=torch.float32, device=device)
                out = model.predict_treated(c_b, unique_drug_batch, inv_b, dose_b)
                chunks.append(out.detach().cpu().numpy().astype(np.float32, copy=False))
            cond_pred = np.concatenate(chunks, axis=0)
            if cond_pred.shape != (count, dev.n_vars) or not np.isfinite(cond_pred).all():
                raise ValueError(f"Invalid cycleCDR predictions for {held}::{label}: shape={cond_pred.shape}")
            pred_blocks.append(cond_pred)
            pred_names.extend([f"{held}::{label}"] * count)

    pred_matrix = np.concatenate(pred_blocks, axis=0)
    obs = pd.DataFrame(
        {"perturbation": pred_names},
        index=[f"cyclecdr-{fold_spec['id']}-{i}" for i in range(len(pred_names))],
    )
    output_path = run.directory / "predictions/predictions.h5ad"
    _atomic_write_h5ad(ad.AnnData(X=pred_matrix, obs=obs, var=pd.DataFrame(index=dev.var_names.copy())), output_path)
    export_seconds = time.monotonic() - t_export0

    peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
    peak_reserved_mib = peak_reserved_bytes / (2**20)
    if peak_reserved_mib > 49152.0:
        raise RuntimeError(f"cycleCDR exceeded 48 GiB ceiling: {peak_reserved_mib:.1f} MiB")

    manifest = build_prediction_manifest(
        prediction_path=output_path,
        truth_path=raw_path,
        dataset_manifest_path=data_manifest,
        split_manifest_path=split_path,
        capability="population",
        model_id="cyclecdr",
        implementation_revision=f"hliulab/cycleCDR@{revision}",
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

    sec_per_epoch = train_seconds / max(len(history), 1)
    projected_full_seconds = prep_seconds + float(settings["epochs"]) * sec_per_epoch + export_seconds
    runtime_path = run.directory / "logs/runtime.json"
    runtime_summary = {
        "model": "cyclecdr",
        "experiment": DATASET,
        "fold": fold_spec["id"],
        "fold_index": args.fold,
        "pilot": bool(args.pilot),
        "epochs_completed": len(history),
        "selected_epoch": best_epoch,
        "best_val_score": best_score,
        "prep_seconds": prep_seconds,
        "train_seconds": train_seconds,
        "sec_per_epoch": sec_per_epoch,
        "export_seconds": export_seconds,
        "wall_seconds": time.monotonic() - t_start,
        "projected_full_60ep_seconds": projected_full_seconds,
        "projected_full_60ep_gpu_hours": projected_full_seconds / 3600.0,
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
        f"Completed cycleCDR fold={fold_spec['id']} wall={runtime_summary['wall_seconds']:.1f}s "
        f"peak_reserved_mib={peak_reserved_mib:.1f} projected_60ep_gpu_h={runtime_summary['projected_full_60ep_gpu_hours']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
