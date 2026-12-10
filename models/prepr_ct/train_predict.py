"""Fit pinned PrePR-CT (dose-conditioned control-coexpression GNN) on one frozen 24-hour Track 3 context fold."""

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
import torch
from scipy import sparse
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.state.context_config import (
    control_sample_rng,
    observed_population_sizes,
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
UPSTREAM_FILES = (
    "model.py",
    "utils.py",
    "training/config_train_NeurIPS.yaml",
)


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def verify_upstream_prepr_ct(upstream: Path, expected_revision: str) -> dict[str, Path]:
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_revision:
        raise ValueError(f"Expected PrePR-CT revision {expected_revision}, found {head}")
    diff = subprocess.run(
        ["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "model.py", "utils.py"],
        check=False,
    )
    if diff.returncode != 0:
        raise ValueError("Upstream PrePR-CT working tree has local modifications")
    sources = {rel.replace("/", "_"): upstream / rel for rel in UPSTREAM_FILES}
    for src in sources.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    return sources


def parse_drug_and_scaled_log_dose(label: str) -> tuple[str, float]:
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


def build_rdkit_dose_features(dev: ad.AnnData, split: dict) -> tuple[dict[str, np.ndarray], int]:
    """Compute standardized finite RDKit2D descriptors + log10(dose_nM)/4.0 across all 36 drug-dose conditions."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    treated = dev.obs.loc[dev.obs["model_perturbation"].astype(str) != "control"].copy()
    treated["drug_name"] = treated["model_perturbation"].astype(str).str.split("::").str[0]
    records = treated[["drug_name", "canonical_smiles", "inchikey"]].drop_duplicates().sort_values("drug_name")
    expected_drugs = sorted(str(d["canonical_label"]) for d in split["drugs"])
    if records["drug_name"].tolist() != expected_drugs:
        raise ValueError("Unexpected Track 3 drug set")

    desc_fns = [fn for _, fn in Descriptors._descList]
    raw_rows = []
    for row in records.itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.canonical_smiles))
        if mol is None or Chem.MolToInchiKey(mol) != str(row.inchikey):
            raise ValueError(f"InChIKey verification failed for {row.drug_name}")
        vals = []
        for fn in desc_fns:
            try:
                v = float(fn(mol))
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                v = 0.0
            vals.append(v if np.isfinite(v) else 0.0)
        raw_rows.append(vals)

    mat = np.asarray(raw_rows, dtype=np.float64)
    std = mat.std(axis=0, ddof=1)
    keep = std > 1e-6
    norm_mat = ((mat[:, keep] - mat[:, keep].mean(axis=0)) / std[keep]).astype(np.float32)
    drug_vecs = {drug: norm_mat[i] for i, drug in enumerate(expected_drugs)}

    cond_lookup: dict[str, np.ndarray] = {}
    seen: set[tuple[float, ...]] = set()
    for drug in expected_drugs:
        for dose in sorted(float(d) for d in split["doses"]):
            label = f"{drug}::{dose:g}nM"
            _, scaled_dose = parse_drug_and_scaled_log_dose(label)
            vec = np.concatenate([drug_vecs[drug], np.array([scaled_dose], dtype=np.float32)], axis=0)
            key = tuple(np.round(vec, 6).tolist())
            if key in seen:
                raise ValueError(f"Duplicate PrePR-CT drug-dose vector for {label}")
            seen.add(key)
            cond_lookup[label] = vec
    return cond_lookup, int(norm_mat.shape[1] + 1)


def build_control_coexpression_graphs(
    dev_X: np.ndarray,
    dev_contexts: np.ndarray,
    dev_labels: np.ndarray,
    all_contexts: list[str],
    top_directed_edges: int = 250000,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build leak-free untreated-control coexpression graph (x=[mean, std], top |r| non-self edges) per cell line."""
    graphs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    n_genes = dev_X.shape[1]
    for ctx in all_contexts:
        ctrl_rows = np.flatnonzero((dev_contexts == ctx) & (dev_labels == "control"))
        if len(ctrl_rows) < 10:
            raise ValueError(f"Insufficient untreated controls ({len(ctrl_rows)}) for {ctx}")
        X_ctrl = dev_X[ctrl_rows].astype(np.float32)
        mean = X_ctrl.mean(axis=0)
        std = X_ctrl.std(axis=0, ddof=1)
        node_x = torch.from_numpy(np.stack([mean, std], axis=1).astype(np.float32))

        # Vectorized Pearson |r| on GPU or float32 centered matrix
        centered = X_ctrl - mean[None, :]
        norms = np.linalg.norm(centered, axis=0)
        valid = norms > 1e-8
        unit = np.zeros_like(centered, dtype=np.float32)
        unit[:, valid] = centered[:, valid] / norms[None, valid]
        corr_abs = np.abs(unit.T @ unit)
        np.fill_diagonal(corr_abs, -1.0)

        flat = corr_abs.ravel()
        k = min(int(top_directed_edges), n_genes * (n_genes - 1))
        top_flat = np.argpartition(flat, -k)[-k:]
        # Keep only strictly positive correlations and sort deterministically
        top_flat = top_flat[flat[top_flat] > 0.0]
        order = np.argsort(-flat[top_flat], kind="mergesort")
        top_flat = top_flat[order]
        src = top_flat // n_genes
        dst = top_flat % n_genes
        edge_index = torch.from_numpy(np.stack([src, dst], axis=0).astype(np.int64))
        graphs[ctx] = (node_x, edge_index)
    return graphs


class PrePRCTFitDataset(Dataset):
    """Fixed-budget development dataset pairing each permitted treated cell with a control from its own context."""

    def __init__(
        self,
        treated_X: np.ndarray,
        paired_ctrl_X: np.ndarray,
        context_ids: np.ndarray,
        pert_vectors: np.ndarray,
        group_keys: np.ndarray,
    ) -> None:
        self.treated_X = treated_X
        self.paired_ctrl_X = paired_ctrl_X
        self.context_ids = context_ids
        self.pert_vectors = pert_vectors
        self.group_keys = group_keys

    def __len__(self) -> int:
        return int(self.treated_X.shape[0])

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.paired_ctrl_X[idx]),
            torch.from_numpy(self.treated_X[idx]),
            int(self.context_ids[idx]),
            torch.from_numpy(self.pert_vectors[idx]),
            int(self.group_keys[idx]),
        )


def build_prepr_ct_gnn(total_genes: int, pert_input_dim: int, hidden_channels: int, in_head: int, upstream_model):
    """Build PrePR-CT GNN reusing upstream MLP and TransformerConv+max-pool architecture with dose-aware pert_input_dim."""
    from torch_geometric.nn import Linear, TransformerConv

    UpstreamMLP = upstream_model.MLP

    class DoseAwarePrePRCTGNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.total_genes = total_genes
            self.hid = hidden_channels
            self.in_head = in_head
            self.conv1 = TransformerConv(2, hidden_channels, heads=in_head)
            self.lin1 = Linear(2, hidden_channels * in_head)
            self.embd_pert = UpstreamMLP([pert_input_dim, 124], "Sigmoid")
            self.lin_predict = UpstreamMLP(
                [total_genes + (hidden_channels * in_head) + 124, 1024, total_genes],
                "Sigmoid",
            )

        def encode_context_graphs(
            self, graphs_gpu: dict[int, tuple[torch.Tensor, torch.Tensor]], unique_cids: list[int]
        ) -> dict[int, torch.Tensor]:
            pooled: dict[int, torch.Tensor] = {}
            for cid in unique_cids:
                gx, ge = graphs_gpu[cid]
                h = self.conv1(gx, ge) + self.lin1(gx)
                pooled[cid] = torch.max(h, dim=0)[0]
            return pooled

        def forward(
            self,
            graphs_gpu: dict[int, tuple[torch.Tensor, torch.Tensor]],
            context_ids: torch.Tensor,
            ctrl: torch.Tensor,
            pert: torch.Tensor,
        ) -> torch.Tensor:
            unique_cids = sorted({int(c) for c in context_ids.tolist()})
            pooled = self.encode_context_graphs(graphs_gpu, unique_cids)
            ctx_feat = torch.stack([pooled[int(c)] for c in context_ids.tolist()], dim=0)
            p_emb = self.embd_pert(pert)
            return self.lin_predict(torch.cat([ctrl, ctx_feat, p_emb], dim=1))

    return DoseAwarePrePRCTGNN()


def emd_condition_loss(pred: torch.Tensor, target: torch.Tensor, group_ids: torch.Tensor, ot_mod) -> torch.Tensor:
    """Exact PrePR-CT utils.py:loss_fct Earth Mover's Distance grouped by (context, drug::dose) condition."""
    unique_groups = torch.unique(group_ids)
    total = torch.tensor(0.0, device=pred.device)
    for g in unique_groups:
        mask = group_ids == g
        p_g = pred[mask]
        y_g = target[mask]
        n = int(y_g.shape[0])
        if n == 1:
            total = total + torch.sqrt(torch.sum(torch.square(p_g - y_g)) + 1e-12)
        else:
            ab = torch.full((n,), 1.0 / float(n), device=pred.device, dtype=pred.dtype)
            cost = ot_mod.dist(p_g, y_g, metric="euclidean")
            total = total + ot_mod.lp.emd2(ab, ab, cost)
    return total / float(len(unique_groups))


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

    declaration = ROOT / "configs/models/prepr-ct.toml"
    conf = tomllib.loads(declaration.read_text())
    settings = conf["training"]
    revision = conf["implementation"]["revision"]
    if args.seed != int(settings["seed"]):
        raise ValueError(f"Canonical seed is {settings['seed']}, got {args.seed}")

    upstream = args.upstream.resolve()
    upstream_sources = verify_upstream_prepr_ct(upstream, revision)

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
        model="prepr-ct",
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

    import ot

    upstream_model = importlib.import_module("model")

    if not torch.cuda.is_available():
        raise RuntimeError("PrePR-CT requires a CUDA GPU")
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
    ctx_to_id = {c: idx for idx, c in enumerate(all_contexts)}

    dev_X = dev.X.toarray().astype(np.float32) if sparse.issparse(dev.X) else np.asarray(dev.X, dtype=np.float32)
    dev_contexts = dev.obs["context"].astype(str).to_numpy()
    dev_labels = dev.obs["model_perturbation"].astype(str).to_numpy()

    cond_lookup, pert_input_dim = build_rdkit_dose_features(dev, split)
    raw_graphs = build_control_coexpression_graphs(
        dev_X,
        dev_contexts,
        dev_labels,
        all_contexts=all_contexts,
        top_directed_edges=int(settings["top_directed_edges_per_context"]),
    )
    graphs_gpu = {ctx_to_id[ctx]: (gx.to(device), ge.to(device)) for ctx, (gx, ge) in raw_graphs.items()}

    # Fixed-budget fit uses 100% of permitted development treated rows paired within-context with untreated controls
    rng_pair = np.random.default_rng(args.seed)
    treated_rows = np.flatnonzero((dev_labels != "control") & np.isin(dev_contexts, train_contexts))
    paired_ctrl_rows = np.empty(len(treated_rows), dtype=np.int64)
    for ctx in train_contexts:
        c_pool = np.flatnonzero((dev_contexts == ctx) & (dev_labels == "control"))
        t_local = np.flatnonzero(dev_contexts[treated_rows] == ctx)
        paired_ctrl_rows[t_local] = rng_pair.choice(c_pool, size=len(t_local), replace=True)

    t_contexts = np.array([ctx_to_id[c] for c in dev_contexts[treated_rows]], dtype=np.int64)
    t_pert_vecs = np.stack([cond_lookup[lbl] for lbl in dev_labels[treated_rows]], axis=0)
    cov_drug_strs = [f"{dev_contexts[r]}::{dev_labels[r]}" for r in treated_rows]
    _, group_keys = np.unique(cov_drug_strs, return_inverse=True)

    fit_dataset = PrePRCTFitDataset(
        treated_X=dev_X[treated_rows],
        paired_ctrl_X=dev_X[paired_ctrl_rows],
        context_ids=t_contexts,
        pert_vectors=t_pert_vecs,
        group_keys=group_keys.astype(np.int64),
    )
    train_loader = DataLoader(fit_dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model = build_prepr_ct_gnn(
        total_genes=dev.n_vars,
        pert_input_dim=pert_input_dim,
        hidden_channels=int(settings["hidden_channels"]),
        in_head=int(settings["in_head"]),
        upstream_model=upstream_model,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    prep_seconds = time.monotonic() - t_prep0

    last_ckpt = run.directory / "checkpoints/last.pt"
    final_ckpt = run.directory / "checkpoints/final.pt"
    start_epoch = 0
    history: list[dict] = []
    prior_train_seconds = 0.0

    if last_ckpt.is_file() and not args.force:
        state = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if state.get("resolved_sha256") != run.resolved_sha256:
            raise ValueError("Checkpoint resolved_sha256 mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
        history = list(state["history"])
        prior_train_seconds = float(state.get("elapsed_train_seconds", 0.0))
        random.setstate(state["py_rng"])
        np.random.set_state(state["np_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Resuming PrePR-CT fold={fold_spec['id']} from epoch={start_epoch}", flush=True)

    t_train0 = time.monotonic()
    for epoch in range(start_epoch, max_epochs):
        t_ep = time.monotonic()
        model.train()
        running_loss = 0.0
        n_batches = 0
        for ctrl_b, treat_b, cid_b, pert_b, grp_b in train_loader:
            ctrl_b = ctrl_b.to(device)
            treat_b = treat_b.to(device)
            cid_b = cid_b.to(device, dtype=torch.long)
            pert_b = pert_b.to(device)
            grp_b = grp_b.to(device, dtype=torch.long)

            optimizer.zero_grad()
            out = model(graphs_gpu, cid_b, ctrl_b, pert_b)
            loss = emd_condition_loss(out, treat_b, grp_b, ot)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite PrePR-CT EMD loss at epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        row = {
            "epoch": epoch + 1,
            "train_emd_loss": running_loss / max(n_batches, 1),
            "epoch_seconds": time.monotonic() - t_ep,
        }
        history.append(row)
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == max_epochs - 1:
            print(
                f"PrePR-CT epoch={epoch + 1}/{max_epochs} train_emd={row['train_emd_loss']:.4f} dt={row['epoch_seconds']:.2f}s",
                flush=True,
            )
        atomic_torch_save(
            last_ckpt,
            {
                "resolved_sha256": run.resolved_sha256,
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "elapsed_train_seconds": prior_train_seconds + (time.monotonic() - t_train0),
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            },
        )

    train_seconds = prior_train_seconds + (time.monotonic() - t_train0)
    atomic_torch_save(
        final_ckpt,
        {"resolved_sha256": run.resolved_sha256, "epoch": len(history), "model": model.state_dict()},
    )

    t_export0 = time.monotonic()
    final_state = torch.load(final_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(final_state["model"])
    model.eval()

    held_ctrl_rows = np.flatnonzero((dev_contexts == held) & (dev_labels == "control"))
    held_cid = ctx_to_id[held]
    pred_blocks: list[np.ndarray] = []
    pred_names: list[str] = []

    with torch.inference_mode():
        for label, count in sorted(sizes.items()):
            chosen = control_sample_rng(args.seed, held, label).choice(
                held_ctrl_rows, count, replace=count > len(held_ctrl_rows)
            )
            ctrl_mat = torch.from_numpy(dev_X[chosen])
            pert_vec = torch.from_numpy(cond_lookup[label]).unsqueeze(0).expand(count, -1)
            chunks = []
            for start in range(0, count, batch_size):
                end = min(start + batch_size, count)
                c_b = ctrl_mat[start:end].to(device)
                p_b = pert_vec[start:end].to(device)
                cid_b = torch.full((end - start,), held_cid, dtype=torch.long, device=device)
                out = model(graphs_gpu, cid_b, c_b, p_b)
                chunks.append(out.detach().cpu().numpy().astype(np.float32, copy=False))
            cond_pred = np.concatenate(chunks, axis=0)
            if cond_pred.shape != (count, dev.n_vars) or not np.isfinite(cond_pred).all():
                raise ValueError(f"Invalid PrePR-CT predictions for {held}::{label}: shape={cond_pred.shape}")
            pred_blocks.append(cond_pred)
            pred_names.extend([f"{held}::{label}"] * count)

    pred_matrix = np.concatenate(pred_blocks, axis=0)
    obs = pd.DataFrame(
        {"perturbation": pred_names},
        index=[f"prepr-ct-{fold_spec['id']}-{i}" for i in range(len(pred_names))],
    )
    output_path = run.directory / "predictions/predictions.h5ad"
    _atomic_write_h5ad(ad.AnnData(X=pred_matrix, obs=obs, var=pd.DataFrame(index=dev.var_names.copy())), output_path)
    export_seconds = time.monotonic() - t_export0

    peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
    peak_reserved_mib = peak_reserved_bytes / (2**20)
    if peak_reserved_mib > 49152.0:
        raise RuntimeError(f"PrePR-CT exceeded 48 GiB ceiling: {peak_reserved_mib:.1f} MiB")

    manifest = build_prediction_manifest(
        prediction_path=output_path,
        truth_path=raw_path,
        dataset_manifest_path=data_manifest,
        split_manifest_path=split_path,
        capability="population",
        model_id="prepr-ct",
        implementation_revision=f"reem12345/Cell-Type-Specific-Graphs@{revision}",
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
        "model": "prepr-ct",
        "experiment": DATASET,
        "fold": fold_spec["id"],
        "fold_index": args.fold,
        "pilot": bool(args.pilot),
        "epochs_completed": len(history),
        "prep_seconds": prep_seconds,
        "train_seconds": train_seconds,
        "sec_per_epoch": sec_per_epoch,
        "export_seconds": export_seconds,
        "wall_seconds": time.monotonic() - t_start,
        "projected_full_100ep_seconds": projected_full_seconds,
        "projected_full_100ep_gpu_hours": projected_full_seconds / 3600.0,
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
            "final_checkpoint": final_ckpt,
            "last_checkpoint": last_ckpt,
            "metrics": metrics_csv,
            "runtime": runtime_path,
        },
        precomputed_checksums={"prediction": manifest["artifact"]["sha256"]},
    )
    print(
        f"Completed PrePR-CT fold={fold_spec['id']} wall={runtime_summary['wall_seconds']:.1f}s "
        f"peak_reserved_mib={peak_reserved_mib:.1f} projected_100ep_gpu_h={runtime_summary['projected_full_100ep_gpu_hours']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
