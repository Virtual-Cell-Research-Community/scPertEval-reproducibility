"""Train pinned TxPert cross-cell-line STRING GATv2 (configs/config-x-cell-gat.yaml) on one frozen Track 2 context fold."""

from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
import time
import tomllib
import types
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.state.context_config import validation_context_pairs
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import (
    begin_run,
    complete_run,
    file_checksum,
    repository_revision,
    reproducible_command,
)

DATASET = "replogle-nadig-four-context-50-cell"
MODEL_ID = "txpert-xcell-gat"
EXPECTED_SHAPE = (201043, 6640)

MODEL_ARGS = {
    "model_type": "txpert",
    "no_basal_model": True,
    "no_pert_model": False,
    "hidden_dim": 512,
    "latent_dim": 64,
    "dropout": 0.2,
    "use_batch_norm": True,
    "use_layer_norm": False,
    "omit_cntr": False,
    "mse_weight": 1.0,
    "slow_benchmark": False,
    "cntr_model": {
        "model_type": "mlp",
        "rank": 16,
        "decode_latent": False,
        "use_batch_norm": True,
        "use_layer_norm": False,
    },
    "pert_model": {
        "model_type": "gnn",
        "layer_type": "gat_v2",
        "num_layers": 4,
        "hidden_dim": 128,
        "skip": "skip_cat",
        "dropout": 0.0,
        "num_heads": 2,
        "concat": True,
        "add_self_loops": True,
        "use_edge_weight": False,
        "use_struc_feat": False,
    },
}

GRAPH_ARGS = {
    "graph_cfg": {
        "graph1": {
            "graph_type": "string",
            "reduce2perts": True,
            "norm_weights": False,
            "mode": "top_20",
            "p_downsample": 1.0,
            "p_rewire_src": 0.0,
            "p_rewire_tgt": 0.0,
        }
    }
}


def verify_upstream_txpert(upstream: Path, expected_revision: str) -> dict[str, Path]:
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_revision:
        raise ValueError(f"Expected TxPert revision {expected_revision}, found {head}")
    diff = subprocess.run(
        ["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "gspp", "configs/config-x-cell-gat.yaml"],
        check=False,
    )
    if diff.returncode != 0:
        raise ValueError(
            "Upstream TxPert working tree has local modifications under gspp/ or configs/config-x-cell-gat.yaml"
        )
    sources = {
        "txpert_model": upstream / "gspp/models/txpert.py",
        "txpert_graph": upstream / "gspp/data/graphmodule.py",
        "txpert_datamodule": upstream / "gspp/data/datamodule.py",
        "txpert_predictor": upstream / "gspp/predictor.py",
        "txpert_xcell_config": upstream / "configs/config-x-cell-gat.yaml",
    }
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return sources


def verify_audit_and_load_target_map(
    audit_report_path: Path,
    target_mapping_path: Path,
    graph_dir: Path,
    frozen_targets: list[str],
) -> tuple[dict[str, str], dict[str, int]]:
    """Enforce the mandatory Track 2 TxPert vocabulary + STRING v11.5 audit gate."""
    if not audit_report_path.is_file():
        raise FileNotFoundError(f"Missing mandatory Track 2 vocabulary audit report: {audit_report_path}")
    audit = json.loads(audit_report_path.read_text())
    if not audit.get("audit_passed"):
        raise RuntimeError(f"TxPert Track 2 audit did not pass: {audit_report_path}")
    if int(audit.get("n_frozen_targets", -1)) != 480 or int(audit.get("n_frozen_readout_genes", -1)) != 6640:
        raise ValueError("Audit report target/readout dimensions do not match frozen Track 2 (480 x 6640)")
    if int(audit.get("active_string_resolved_targets", -1)) < 479:
        raise ValueError(
            f"Expected >=479/480 official STRING v11.5 resolved targets, got {audit.get('active_string_resolved_targets')}"
        )
    if set(audit.get("active_string_unmapped_targets", [])) - {"C16orf86"}:
        raise ValueError(f"Unexpected unmapped STRING targets: {audit.get('active_string_unmapped_targets')}")
    if set(audit.get("zero_edge_targets_among_480", [])) - {"C16orf86", "FAM229A"}:
        raise ValueError(f"Unexpected isolated subgraph targets: {audit.get('zero_edge_targets_among_480')}")
    if not audit.get("forward_tensor_audit", {}).get("self_loop_grad_verified"):
        raise ValueError(
            "Audit report did not verify self-loop + skip_cat gradient learnability for C16orf86 and FAM229A"
        )

    expected_csv_sha = audit["artifacts"]["target_mapping_sha256"]
    if file_checksum(target_mapping_path) != expected_csv_sha:
        raise ValueError("txpert-xcell-target-mapping.csv checksum differs from audit report")

    string_parquet = graph_dir / "string" / "v11.5.parquet"
    if not string_parquet.is_file():
        raise FileNotFoundError(f"Expected STRING v11.5 parquet under graph_dir: {string_parquet}")
    expected_parquet_sha = (
        audit.get("extended_string_parquet_sha256") or audit["asset_sha256"]["data/graphs/string/v11.5.parquet"]
    )
    if file_checksum(string_parquet) != expected_parquet_sha:
        raise ValueError("Active STRING v11.5 parquet checksum differs from audit report")

    df = pd.read_csv(target_mapping_path)
    if len(df) != 480 or set(df["frozen_target"].astype(str)) != set(frozen_targets):
        raise ValueError("Target mapping CSV does not cover the exact 480 frozen Track 2 targets")

    frozen_to_graph_symbol: dict[str, str] = {}
    pert2id: dict[str, int] = {}
    for _, row in df.fillna("").iterrows():
        ft = str(row["frozen_target"])
        raw_gs = str(row["active_graph_symbol"] if "active_graph_symbol" in row else row["string_graph_symbol"]).strip()
        gs = raw_gs if raw_gs else ft
        nid = int(row["graph_node_id"])
        if nid < 0 or gs in pert2id:
            raise ValueError(f"Invalid or colliding graph node mapping for {ft} -> {gs} ({nid})")
        frozen_to_graph_symbol[ft] = gs
        pert2id[gs] = nid
    pert2id["ctrl"] = len(pert2id)
    if len(pert2id) != 481:
        raise ValueError(f"Expected 481 perturbation graph nodes (480 targets + ctrl), got {len(pert2id)}")
    return frozen_to_graph_symbol, pert2id


def annotate_txpert_context_obs(data: ad.AnnData, frozen_to_graph_symbol: dict[str, str]) -> None:
    """Annotate development AnnData with exact fields expected by XcelltypePerturbDataset and gspp.metrics."""
    raw_labels = data.obs["model_perturbation"].astype(str)
    controls = raw_labels == "control"
    mapped_symbols = raw_labels.map(lambda lbl: "ctrl" if lbl == "control" else frozen_to_graph_symbol[lbl])
    if mapped_symbols.isna().any():
        raise ValueError("Unmapped perturbation encountered in development obs")

    contexts = data.obs["context"].astype(str)
    if contexts.str.contains("_").any() or mapped_symbols.str.contains("_").any():
        raise ValueError("TxPert condition_name delimiter '_' must not appear in context or graph symbol names")

    conditions = mapped_symbols.where(controls, mapped_symbols + "+ctrl")
    data.obs["perturbation_graph_symbol"] = mapped_symbols.to_numpy()
    data.obs["condition"] = conditions.to_numpy()
    data.obs["condition_name"] = (contexts + "_" + conditions + "_1+1").to_numpy()
    data.obs["control"] = controls.astype(np.int8).to_numpy()
    data.obs["cell_line"] = contexts.to_numpy()
    data.obs["cell_type"] = contexts.to_numpy()
    data.obs["batch"] = data.obs["batch"].astype(str).to_numpy()


def cache_matched_average_controls(dataset) -> None:
    """Cache TxPert's exact per-(cell_type, batch) average control tensor."""
    if not (dataset.match_cntr and dataset.avg_cntr):
        return
    cache: dict[tuple[object, object], object] = {}

    def cached_control(self, idx: int):
        cell_type = self.treatment_cell_types.iloc[idx]
        batch = self.treatment_cell_batches.iloc[idx]
        key = (cell_type, batch)
        if key not in cache:
            indices = self.control_ct_batch_indices[cell_type][batch]
            if not len(indices):
                raise ValueError(f"No TxPert controls for cell_type={cell_type!r}, batch={batch!r}")
            cache[key] = self.control_data[indices, :].mean(0)
        return cache[key]

    dataset._get_control_data = types.MethodType(cached_control, dataset)
    dataset._matched_average_control_cache = cache


def make_txpert_dataset(
    data: ad.AnnData, controls: ad.AnnData, pert2id: dict[str, int], *, device: str, include_controls: bool
):
    from gspp.constants import ObsmKey
    from gspp.data.datamodule import XcelltypePerturbDataset

    cond_ids = pd.Series(
        [[pert2id[sym]] for sym in data.obs["perturbation_graph_symbol"].astype(str)],
        index=data.obs_names,
    )
    control_names = controls.obs["condition_name"] if include_controls else None
    dataset = XcelltypePerturbDataset(
        data,
        controls,
        cond_ids,
        data.obs["condition_name"],
        device=device,
        train_cond_names=control_names,
        match_cntr=True,
        avg_cntr=True,
        obsm_key=ObsmKey.RAW,
    )
    if include_controls:
        dataset.pert_conditions = pd.Series(
            list(dataset.pert_conditions.iloc[: data.n_obs]) + [[pert2id["ctrl"]]] * controls.n_obs
        )
    cache_matched_average_controls(dataset)
    return dataset


def load_fold_splits(
    raw_path: Path,
    split: dict,
    fold: int,
    frozen_to_graph_symbol: dict[str, str],
) -> tuple[ad.AnnData, ad.AnnData, ad.AnnData, ad.AnnData, np.ndarray, list[str]]:
    """Load training-context fit/val/control AnnDatas and compute marginal held-out control mean without reading held-out treated cells."""
    fold_spec = split["folds"][fold]
    held = str(fold_spec["test_context"])
    train_contexts = set(map(str, fold_spec["train_contexts"]))
    val_pairs = validation_context_pairs(split, fold)
    if len(val_pairs) != 48:
        raise ValueError(f"Expected 48 frozen validation pairs on Track 2, got {len(val_pairs)}")

    truth = ad.read_h5ad(raw_path, backed="r")
    try:
        if truth.shape != EXPECTED_SHAPE:
            raise ValueError(f"Expected Track 2 shape {EXPECTED_SHAPE}, got {truth.shape}")
        genes = list(map(str, truth.var_names))
        contexts = truth.obs["context"].astype(str)
        labels = truth.obs["model_perturbation"].astype(str)

        # Load strictly training-context cells into development memory
        in_train_ctx = contexts.isin(train_contexts)
        dev = truth[in_train_ctx.to_numpy()].to_memory()

        # Held-out context: read ONLY marginal controls (never held-out treated cells or batch proportions!)
        held_ctrl_mask = (contexts == held) & (labels == "control")
        if int(held_ctrl_mask.sum()) == 0:
            raise ValueError(f"No held-out control cells found for {held}")
        held_ctrl_ad = truth[held_ctrl_mask.to_numpy()].to_memory()
        if not (held_ctrl_ad.obs["model_perturbation"].astype(str) == "control").all():
            raise AssertionError("Non-control cell leaked into held-out control slice")
        held_ctrl_mean = np.asarray(held_ctrl_ad.X.mean(axis=0)).ravel().astype(np.float32)
        del held_ctrl_ad
    finally:
        truth.file.close()

    if bool((dev.obs["context"].astype(str) == held).any()):
        raise AssertionError("Held-out context cell leaked into development AnnData")

    annotate_txpert_context_obs(dev, frozen_to_graph_symbol)
    dev_labels = dev.obs["model_perturbation"].astype(str)
    dev_contexts = dev.obs["context"].astype(str)
    is_ctrl = dev_labels == "control"
    is_val = np.array([(c, lbl) in val_pairs for c, lbl in zip(dev_contexts, dev_labels)], dtype=bool)
    is_train = (~is_ctrl) & (~is_val)

    controls_ad = dev[is_ctrl.to_numpy()].copy()
    train_ad = dev[is_train].copy()
    val_ad = dev[is_val].copy()
    return train_ad, val_ad, controls_ad, dev, held_ctrl_mean, genes


def predict_heldout_context_centroids(
    model,
    *,
    held_context: str,
    held_ctrl_mean: np.ndarray,
    frozen_targets: list[str],
    frozen_to_graph_symbol: dict[str, str],
    pert2id: dict[str, int],
    ordered_genes: list[str],
    device: str,
    batch_size: int = 64,
) -> tuple[ad.AnnData, float]:
    """Predict marginal-heldout-control-shifted centroids across all 480 frozen targets."""
    import torch

    ordered_targets = sorted(str(t) for t in frozen_targets)
    model.eval()
    model.to(device)

    centroids: list[np.ndarray] = []
    max_additive_diff = 0.0
    for start in range(0, len(ordered_targets), batch_size):
        chunk = ordered_targets[start : start + batch_size]
        size = len(chunk)
        cntr_tensor = torch.as_tensor(
            np.repeat(held_ctrl_mean[None, :], size, axis=0),
            dtype=torch.float32,
            device=device,
        )
        zero_tensor = torch.zeros_like(cntr_tensor)
        p_tensor = torch.zeros((size, 2), dtype=torch.float32, device=device)
        pert_idxs = [[int(pert2id[frozen_to_graph_symbol[t]])] for t in chunk]
        cell_types = [held_context] * size
        with torch.inference_mode():
            pred = model.sample_inference(cntr_tensor, pert_idxs, p_tensor, cell_types)
            pred_zero = model.sample_inference(zero_tensor, pert_idxs, p_tensor, cell_types)
            diff = float((pred - (pred_zero + cntr_tensor)).abs().max().item())
            max_additive_diff = max(max_additive_diff, diff)
        centroids.append(pred.detach().cpu().numpy().astype(np.float32, copy=False))

    if max_additive_diff > 1e-4:
        raise ValueError(f"no_basal_model additivity check exceeded tolerance: {max_additive_diff}")

    matrix = np.concatenate(centroids, axis=0)
    if matrix.shape != (len(ordered_targets), len(ordered_genes)) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid TxPert prediction matrix: shape={matrix.shape}")

    cond_names = [f"{held_context}::{t}" for t in ordered_targets]
    obs = pd.DataFrame({"perturbation": cond_names}, index=cond_names)
    return ad.AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=ordered_genes)), max_additive_diff


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(4))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--graph-dir", type=Path, required=True, help="directory containing string/v11.5.parquet")
    parser.add_argument(
        "--audit-report",
        type=Path,
        default=ROOT / "analyses/ranking_sensitivity/round5-audits/txpert-xcell-vocabulary-audit.json",
    )
    parser.add_argument(
        "--target-mapping",
        type=Path,
        default=ROOT / "analyses/ranking_sensitivity/round5-audits/txpert-xcell-target-mapping.csv",
    )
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

    declaration = ROOT / "configs/models/txpert-xcell-gat.toml"
    conf = tomllib.loads(declaration.read_text())
    settings = conf["training"]
    revision = conf["implementation"]["revision"]
    if args.seed != int(settings["seed"]):
        raise ValueError(f"Canonical seed is {settings['seed']}, got {args.seed}")

    upstream = args.upstream.resolve()
    upstream_sources = verify_upstream_txpert(upstream, revision)

    raw_path = ROOT / "models/data" / DATASET / "raw.h5ad"
    data_manifest = raw_path.with_suffix(".manifest.json")
    manifest_json = json.loads(data_manifest.read_text())
    expected_raw_sha = manifest_json.get("artifact", {}).get("sha256") or manifest_json.get("output", {}).get("sha256")
    if expected_raw_sha and file_checksum(raw_path) != expected_raw_sha:
        raise ValueError("Frozen Track 2 raw.h5ad SHA-256 mismatch against raw.manifest.json")

    split_path = ROOT / "configs/experiments" / f"{DATASET}.json"
    split = json.loads(split_path.read_text())
    fold_spec = split["folds"][args.fold]
    frozen_targets = sorted(map(str, split["perturbations"]))

    graph_dir = args.graph_dir.resolve()
    audit_report = args.audit_report.resolve()
    target_mapping = args.target_mapping.resolve()
    frozen_to_graph_symbol, pert2id = verify_audit_and_load_target_map(
        audit_report, target_mapping, graph_dir, frozen_targets
    )

    max_epochs = int(args.pilot_epochs if (args.pilot and args.pilot_epochs is not None) else settings["epochs"])
    batch_size = int(settings["batch_size"])
    patience = int(settings["early_stop_patience"])
    warmup_epochs = min(int(settings["warmup_epochs"]), max(max_epochs - 1, 0))

    configuration = {
        "model": copy.deepcopy(MODEL_ARGS),
        "graphs": copy.deepcopy(GRAPH_ARGS),
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "early_stop_patience": patience,
        "optimizer": "AdamW",
        "learning_rate": float(settings["learning_rate"]),
        "weight_decay": 0.0,
        "scheduler": {
            "warmup_epochs": warmup_epochs,
            "type": "cosine",
            "total_epochs": max_epochs,
        },
        "pilot": bool(args.pilot),
        "test_prediction": "marginal-heldout-control-mean-plus-predicted-delta",
    }

    cmd = reproducible_command([sys.executable, *sys.argv])
    run = begin_run(
        args.runs_root,
        experiment=DATASET,
        model=MODEL_ID,
        fold=fold_spec["id"],
        seed=args.seed,
        configuration=configuration,
        inputs={
            "adapter": Path(__file__),
            "declaration": declaration,
            "data_manifest": data_manifest,
            "split": split_path,
            "audit_report": audit_report,
            "target_mapping": target_mapping,
            "string_parquet": graph_dir / "string/v11.5.parquet",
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
    import lightning as light
    import torch
    from gspp import constants
    from gspp import metrics as gspp_metrics
    from gspp.data.data_utils import collate_fn
    from gspp.data.graphmodule import GSPGraph
    from gspp.predictor import PertPredictor
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from torch.utils.data import DataLoader

    if not torch.cuda.is_available():
        raise RuntimeError("txpert-xcell-gat requires a CUDA GPU")
    device = "cuda"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    light.seed_everything(args.seed, workers=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.monotonic()

    gspp_metrics.CELL_TYPE_MEAN_CONTROL.clear()
    gspp_metrics.PERT_MEANS.clear()

    t_prep0 = time.monotonic()
    train_ad, val_ad, controls_ad, dev_ad, held_ctrl_mean, ordered_genes = load_fold_splits(
        raw_path, split, args.fold, frozen_to_graph_symbol
    )

    class FrozenXCellDataModule(light.LightningDataModule):
        def __init__(self) -> None:
            super().__init__()
            self.adata = dev_ad
            self.control_data = controls_ad
            self.id2pert = {v: k for k, v in pert2id.items()}
            self.subgroup = {"test_subgroup": {}}
            self.train_data = make_txpert_dataset(train_ad, controls_ad, pert2id, device=device, include_controls=True)
            self.val_data = make_txpert_dataset(val_ad, controls_ad, pert2id, device=device, include_controls=False)

        def train_dataloader(self):
            return DataLoader(
                self.train_data,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_fn,
                drop_last=True,
            )

        def val_dataloader(self):
            return DataLoader(self.val_data, batch_size=batch_size, collate_fn=collate_fn)

    class ValidationOnlyPredictor(PertPredictor):
        def on_validation_epoch_end(self):
            self.general_validation_epoch(constants.VAL, self.trainer.datamodule.val_dataloader())

    epoch_history: list[dict] = []

    class EpochTimingCallback(Callback):
        def __init__(self) -> None:
            self._t0 = 0.0

        def on_train_epoch_start(self, trainer, pl_module) -> None:
            self._t0 = time.monotonic()

        def on_validation_epoch_end(self, trainer, pl_module) -> None:
            val_pd = trainer.callback_metrics.get("val_pearson_delta")
            train_loss = trainer.callback_metrics.get("train_loss")
            epoch_history.append(
                {
                    "epoch": int(trainer.current_epoch) + 1,
                    "train_loss": float(train_loss.item()) if train_loss is not None else np.nan,
                    "val_pearson_delta": float(val_pd.item()) if val_pd is not None else np.nan,
                    "epoch_seconds": time.monotonic() - self._t0 if self._t0 > 0 else np.nan,
                }
            )

    datamodule = FrozenXCellDataModule()
    graph = GSPGraph(
        pert2id=pert2id,
        gene2id={g: i for i, g in enumerate(ordered_genes)},
        cache_dir=str(graph_dir),
        **copy.deepcopy(GRAPH_ARGS),
    )

    init_args = {
        "input_dim": len(ordered_genes),
        "output_dim": len(ordered_genes),
        "adata_output_dim": len(ordered_genes),
        "graph": graph,
        "device": device,
        "lr": float(settings["learning_rate"]),
        "min_lr": 0.0,
        "weight_decay": 0.0,
        "lr_scheduler_args": {
            "warmup_epochs": warmup_epochs,
            "type": "cosine",
            "total_epochs": max_epochs,
        },
        "match_cntr_for_eval": True,
    }

    def predictor_args() -> dict:
        return {**init_args, "model_args": copy.deepcopy(MODEL_ARGS)}

    prep_seconds = time.monotonic() - t_prep0

    ckpt_dir = run.directory / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best-{epoch:02d}-{val_pearson_delta:.4f}",
        monitor="val_pearson_delta",
        mode="max",
        save_top_k=1,
        save_last=True,
        every_n_epochs=1,
    )
    trainer = light.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=max_epochs,
        deterministic=True,
        logger=False,
        enable_progress_bar=False,
        callbacks=[
            checkpoint_cb,
            EarlyStopping(monitor="val_pearson_delta", mode="max", patience=patience),
            EpochTimingCallback(),
        ],
    )

    last_ckpt = ckpt_dir / "last.ckpt"
    resume_ckpt = str(last_ckpt) if (last_ckpt.is_file() and not args.force) else None
    if resume_ckpt:
        print(f"Resuming txpert-xcell-gat fold={fold_spec['id']} from {resume_ckpt}", flush=True)

    t_train0 = time.monotonic()
    model = ValidationOnlyPredictor(**predictor_args())
    trainer.fit(model, datamodule=datamodule, ckpt_path=resume_ckpt)
    train_seconds = time.monotonic() - t_train0

    selected_path = Path(checkpoint_cb.best_model_path or checkpoint_cb.last_model_path)
    if not selected_path.is_file():
        raise FileNotFoundError(f"Selected TxPert checkpoint missing: {selected_path}")

    t_export0 = time.monotonic()
    selected = ValidationOnlyPredictor.load_from_checkpoint(selected_path, **predictor_args())
    held_context = str(fold_spec["test_context"])
    prediction, max_additive_diff = predict_heldout_context_centroids(
        selected,
        held_context=held_context,
        held_ctrl_mean=held_ctrl_mean,
        frozen_targets=frozen_targets,
        frozen_to_graph_symbol=frozen_to_graph_symbol,
        pert2id=pert2id,
        ordered_genes=ordered_genes,
        device=device,
        batch_size=batch_size,
    )
    output_path = run.directory / "predictions/predictions.h5ad"
    _atomic_write_h5ad(prediction, output_path)
    export_seconds = time.monotonic() - t_export0

    peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
    peak_reserved_mib = peak_reserved_bytes / (2**20)
    if peak_reserved_mib > 49152.0:
        raise RuntimeError(f"txpert-xcell-gat exceeded 48 GiB memory ceiling: {peak_reserved_mib:.1f} MiB reserved")

    manifest = build_prediction_manifest(
        prediction_path=output_path,
        truth_path=raw_path,
        dataset_manifest_path=data_manifest,
        split_manifest_path=split_path,
        capability="point",
        model_id=MODEL_ID,
        implementation_revision=f"valence-labs/TxPert@{revision}",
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
    if epoch_history:
        pd.DataFrame(epoch_history).to_csv(metrics_csv, index=False)
    else:
        pd.DataFrame(
            [
                {
                    "selected_checkpoint": selected_path.name,
                    "best_val_pearson_delta": float(checkpoint_cb.best_model_score)
                    if checkpoint_cb.best_model_score is not None
                    else np.nan,
                    "epochs_completed": int(trainer.current_epoch),
                }
            ]
        ).to_csv(metrics_csv, index=False)

    valid_ep_times = [r["epoch_seconds"] for r in epoch_history if np.isfinite(r.get("epoch_seconds", np.nan))]
    sec_per_epoch = float(np.mean(valid_ep_times)) if valid_ep_times else (train_seconds / max(max_epochs, 1))
    projected_full_50ep_seconds = prep_seconds + 50.0 * sec_per_epoch + export_seconds

    runtime_path = run.directory / "logs/runtime.json"
    runtime_summary = {
        "model": MODEL_ID,
        "fold": fold_spec["id"],
        "fold_index": args.fold,
        "pilot": bool(args.pilot),
        "epochs_completed": int(trainer.current_epoch),
        "selected_checkpoint": selected_path.name,
        "best_val_pearson_delta": float(checkpoint_cb.best_model_score)
        if checkpoint_cb.best_model_score is not None
        else None,
        "no_basal_additive_max_abs_diff": max_additive_diff,
        "prep_seconds": prep_seconds,
        "train_seconds": train_seconds,
        "sec_per_epoch": sec_per_epoch,
        "export_seconds": export_seconds,
        "wall_seconds": time.monotonic() - t_start,
        "projected_full_50ep_seconds": projected_full_50ep_seconds,
        "projected_full_50ep_gpu_hours": projected_full_50ep_seconds / 3600.0,
        "peak_reserved_bytes": peak_reserved_bytes,
        "peak_reserved_mib": peak_reserved_mib,
        "peak_allocated_bytes": peak_allocated_bytes,
        "peak_allocated_mib": peak_allocated_bytes / (2**20),
        "training_rows_with_controls": len(datamodule.train_data),
        "validation_rows": len(datamodule.val_data),
        "test_conditions": int(prediction.n_obs),
        "n_genes": int(prediction.n_vars),
        "gpu_name": torch.cuda.get_device_name(0),
    }
    runtime_path.write_text(json.dumps(runtime_summary, indent=2, sort_keys=True) + "\n")

    artifacts = {
        "prediction": output_path,
        "prediction_manifest": manifest_path,
        "selected_checkpoint": selected_path,
        "metrics": metrics_csv,
        "runtime": runtime_path,
    }
    if last_ckpt.is_file():
        artifacts["last_checkpoint"] = last_ckpt

    complete_run(
        run,
        artifacts,
        precomputed_checksums={"prediction": manifest["artifact"]["sha256"]},
    )
    print(
        f"Completed {MODEL_ID} fold={fold_spec['id']} wall={runtime_summary['wall_seconds']:.1f}s "
        f"peak_reserved_mib={peak_reserved_mib:.1f} projected_50ep_gpu_h={runtime_summary['projected_full_50ep_gpu_hours']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
