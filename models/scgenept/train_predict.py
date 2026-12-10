"""Fine-tune scGenePT (scgenept_ncbi+uniprot_gpt) on one frozen Track 1 K562 essential fold.

Adapts czi-ai/scGenePT@5847c57e4ccc (`scgenept_ncbi+uniprot_gpt`: pretrained `scGPT_human`
encoder/value_encoder/transformer_encoder + trainable `GenePTEncoder` over 1,536-dim NCBI+UniProt
GPT-3.5 text embeddings + `LayerNorm` + `ExprDecoder`) to the frozen 5-fold Track 1 contract with
three bug/fidelity fixes matching `models/scgpt/train_predict.py`:
  1. Uses `GeneVocab.from_file` (skipping broken `torchtext` C++ ABI imports) and FlashAttention-2
     (`use_fast_transformer=True, fast_transformer_backend="flash"`).
  2. Fixes upstream `utils/data_loading.py:create_embs_w`, where `vocab.lookup_indices(mapped_genes)`
     maps any gene present in `NCBI+UniProt_embeddings-gpt3.5-ada.pkl` (33,703 genes) that is absent
     from the scGPT vocabulary onto `vocab["<pad>"]`, corrupting the `<pad>` row. Our
     `build_safe_genept_embedding_matrix` assigns only `g in vocab and g != "<pad>"` and explicitly
     zeros `embeds_m[vocab["<pad>"]] = 0.0`.
  3. Uses target-preserving `slice_training_sequences` (`max_seq_len = 1536`, `pert_pad_id = 2`) so
     single-gene perturbation tokens (`pert_flags == 1`) are never dropped when `8,563 > 1,536`, and
     exports predictions from `selected.pt` (upstream `train.py:365` accidentally evaluated the
     last-epoch `model` instead of `best_model`).
"""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # Python 3.10 in scgpt pixi env
    try:
        import tomli as tomllib  # type: ignore[import-not-found,no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

ad.settings.allow_write_nullable_strings = True

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from workflows.model_runs import add_point_run_arguments, begin_point_model_run
from workflows.run_contract import file_checksum

PAD_TOKEN = "<pad>"
SPECIAL_TOKENS = [PAD_TOKEN, "<cls>", "<eoc>"]
PAD_VALUE = 0
PERT_PAD_ID = 2
INCLUDE_ZERO_GENE = "all"
LOAD_PARAM_PREFIXES = ["encoder", "value_encoder", "transformer_encoder"]
GENEPT_EMBED_DIM = 1536
EXPECTED_REVISION_PREFIX = "5847c57e4ccc"
EXPECTED_EMBEDDINGS_SHA256 = "16b51762028d1212a7aaea7573ac9e3bf80e2e43d19727a4ca5767edd8506df9"
UPSTREAM_FILES = (
    "models/scGenePT.py",
    "utils/data_loading.py",
    "utils/scgpt_config.py",
    "train.py",
)


def atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def verify_upstream_scgenept(upstream: Path, expected_prefix: str) -> dict[str, Path]:
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if not head.startswith(expected_prefix):
        raise ValueError(f"Expected scGenePT revision prefix {expected_prefix}, found {head}")
    diff = subprocess.run(
        ["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "models", "utils", "train.py"],
        check=False,
    )
    if diff.returncode != 0:
        raise ValueError("Upstream scGenePT working tree has local modifications")
    sources = {f"upstream_{rel.replace('/', '_')}": upstream / rel for rel in UPSTREAM_FILES}
    for src in sources.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    return sources


def build_safe_genept_embedding_matrix(
    genes: list[str],
    vocab: Any,
    gene_embeddings: Mapping[str, Any],
    *,
    embed_dim: int = GENEPT_EMBED_DIM,
    init_value: float = 0.1,
    pad_token: str = PAD_TOKEN,
    seed: int = 42,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Build `(len(vocab), embed_dim)` float32 GenePT lookup matrix without corrupting `<pad>`.

    Upstream `create_embs_w` runs `vocab.lookup_indices(mapped_genes)` after `vocab.set_default_index(pad_id)`,
    so any gene present in `gene_embeddings` (33,703 NCBI+UniProt symbols) but absent from `vocab` maps to
    `pad_id` and overwrites `<pad>`. Here we only write rows for `g in vocab and g != pad_token`, and
    explicitly zero `embeds_m[pad_id] = 0.0`.
    """
    pad_id = int(vocab[pad_token])
    rng = np.random.default_rng(seed)
    embeds_m = rng.uniform(-init_value, init_value, size=(len(vocab), embed_dim)).astype(np.float32)

    mapped_in_vocab: list[str] = []
    skipped_not_in_vocab: list[str] = []
    for gene in genes:
        if gene not in gene_embeddings:
            continue
        vec = np.asarray(gene_embeddings[gene], dtype=np.float32)
        if vec.shape != (embed_dim,):
            raise ValueError(f"Gene {gene!r} has GenePT embedding shape {vec.shape}, expected {(embed_dim,)}")
        if gene in vocab and gene != pad_token:
            idx = int(vocab[gene])
            if idx == pad_id:
                skipped_not_in_vocab.append(gene)
                continue
            embeds_m[idx] = vec
            mapped_in_vocab.append(gene)
        else:
            skipped_not_in_vocab.append(gene)

    embeds_m[pad_id] = 0.0
    return embeds_m, mapped_in_vocab, skipped_not_in_vocab


class GenePTEncoder(nn.Module):
    """Matches `czi-ai/scGenePT/models/scGenePT.py:GenePTEncoder`."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        padding_idx: int,
        genept_lookup_embed: np.ndarray,
        genept_embs_size: int = GENEPT_EMBED_DIM,
    ) -> None:
        super().__init__()
        if genept_lookup_embed.shape != (num_embeddings, genept_embs_size):
            raise ValueError(
                f"Expected genept_lookup_embed shape {(num_embeddings, genept_embs_size)}, "
                f"got {genept_lookup_embed.shape}"
            )
        weight = torch.as_tensor(genept_lookup_embed, dtype=torch.float32).clone()
        weight[padding_idx] = 0.0
        self.embedding = nn.Embedding.from_pretrained(weight, freeze=False, padding_idx=padding_idx)
        self.proj_layer = nn.Linear(genept_embs_size, embedding_dim)
        self.enc_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: Tensor) -> Tensor:
        out = self.embedding(x).float()
        out = self.proj_layer(out)
        return self.enc_norm(out)


def default_checkpoint_dir() -> Path:
    sds_ckpt = Path("/tmp/sds-hd/sd22b002/projects/scPertEval-reproducibility/models/scgpt/checkpoints/scGPT_human")
    if (sds_ckpt / "best_model.pt").is_file():
        return sds_ckpt
    return REPOSITORY_ROOT / "models" / "scgpt" / "checkpoints" / "scGPT_human"


def default_pert_data_dir() -> Path:
    nvme_cache = Path("/tmp/pschaefer-scperteval-round6/scgenept_pert_data")
    if (nvme_cache / "replogle-weissman-2022-k562-essential" / "data_pyg" / "cell_graphs.pkl").is_file():
        return nvme_cache
    sds_cache = Path("/tmp/sds-hd/sd22b002/projects/scPertEval-reproducibility/models/scgpt/pert_data")
    if (sds_cache / "replogle-weissman-2022-k562-essential" / "data_pyg" / "cell_graphs.pkl").is_file():
        return sds_cache
    return REPOSITORY_ROOT / "models" / "scgpt" / "pert_data"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="replogle-weissman-2022-k562-essential",
        help="models/data/<dataset>/{raw.h5ad,folds/} to train/predict on",
    )
    parser.add_argument("--fold", type=int, default=0, help="which fold_<i>.pkl to train/predict on")
    parser.add_argument("--epochs", type=int, default=15, help="fine-tuning epochs (default: 15)")
    parser.add_argument("--batch-size", type=int, default=64, help="training batch size (default: 64)")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="eval batch size (default: 64)")
    parser.add_argument("--dropout", type=float, default=0.2, help="dropout matching upstream scGenePT train.py (0.2)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate (default: 1e-4)")
    parser.add_argument("--max-seq-len", type=int, default=1536, help="training sequence length (default: 1536)")
    parser.add_argument("--early-stop", type=int, default=10, help="early-stopping patience (default: 10)")
    parser.add_argument("--checkpoint-dir", type=Path, default=default_checkpoint_dir())
    parser.add_argument(
        "--genept-embeddings",
        type=Path,
        default=Path("/tmp/pschaefer-scperteval-round5/caches/scgenept/NCBI+UniProt_embeddings-gpt3.5-ada.pkl"),
    )
    parser.add_argument("--pert-data-dir", type=Path, default=default_pert_data_dir())
    parser.add_argument(
        "--upstream-dir",
        type=Path,
        default=Path("/tmp/pschaefer-scperteval-round5/upstream/scGenePT"),
    )
    parser.add_argument("--pilot", action="store_true", help="run short Stage 1 pilot and project 15-epoch runtime")
    parser.add_argument("--pilot-epochs", type=int, default=1, help="number of epochs when --pilot is set")
    add_point_run_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t_wall0 = time.monotonic()
    args = parse_args(argv)

    toml_text = (REPOSITORY_ROOT / "configs/models/scgenept.toml").read_text()
    if tomllib is not None:
        decl = tomllib.loads(toml_text)
        expected_rev_prefix = str(decl["implementation"]["revision"])
        expected_emb_sha = str(decl["implementation"]["genept_embeddings_sha256"])
    else:
        if EXPECTED_REVISION_PREFIX not in toml_text or EXPECTED_EMBEDDINGS_SHA256 not in toml_text:
            raise ValueError("configs/models/scgenept.toml drifted from pinned scGenePT revision/checksum")
        expected_rev_prefix = EXPECTED_REVISION_PREFIX
        expected_emb_sha = EXPECTED_EMBEDDINGS_SHA256

    upstream_sources = verify_upstream_scgenept(args.upstream_dir, expected_rev_prefix)
    if not args.genept_embeddings.is_file():
        raise FileNotFoundError(f"Missing GenePT embeddings file: {args.genept_embeddings}")
    actual_emb_sha = file_checksum(args.genept_embeddings)
    if actual_emb_sha != expected_emb_sha:
        raise ValueError(f"GenePT embeddings SHA-256 mismatch: expected {expected_emb_sha}, got {actual_emb_sha}")

    checkpoint_dir = args.checkpoint_dir.resolve()
    model_config_file = checkpoint_dir / "args.json"
    model_file = checkpoint_dir / "best_model.pt"
    vocab_file = checkpoint_dir / "vocab.json"
    for required in (model_config_file, model_file, vocab_file):
        if not required.is_file():
            raise FileNotFoundError(f"Missing scGPT_human checkpoint file: {required}")

    effective_epochs = int(args.pilot_epochs if args.pilot else args.epochs)
    additional_inputs = {
        **upstream_sources,
        "genept_embeddings": args.genept_embeddings.resolve(),
        "scgpt_args": model_config_file,
        "scgpt_vocab": vocab_file,
    }

    run = begin_point_model_run(
        args,
        repository_root=REPOSITORY_ROOT,
        model_id="scgenept",
        environment="models/pixi.lock#scgpt",
        configuration={
            "model_type": "scgenept_ncbi+uniprot_gpt",
            "epochs": effective_epochs,
            "full_target_epochs": int(args.epochs),
            "pilot": bool(args.pilot),
            "batch_size": int(args.batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "dropout": float(args.dropout),
            "learning_rate": float(args.lr),
            "schedule_interval": 1,
            "schedule_gamma": 0.9,
            "max_sequence_length": int(args.max_seq_len),
            "early_stop_patience": int(args.early_stop),
            "pert_pad_id": PERT_PAD_ID,
            "genept_embeddings_sha256": actual_emb_sha,
        },
        additional_inputs=additional_inputs,
    )
    if run.skipped:
        print(f"skipping verified completed run: {run.handle.directory}")
        return 0

    scgpt_adapter_dir = REPOSITORY_ROOT / "models" / "scgpt"
    if str(scgpt_adapter_dir) not in sys.path:
        sys.path.insert(0, str(scgpt_adapter_dir))

    import patch as _patch
    from anndata_compat import register_null_encoding_reader
    from gears import PertData
    from sequence_sampling import slice_training_sequences
    from torch_geometric.loader import DataLoader

    _patch.apply()

    import scgpt as scg
    from scgpt.loss import masked_mse_loss
    from scgpt.model import ExprDecoder, TransformerGenerator
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    from scgpt.utils import (
        compute_perturbation_metrics,
        load_pretrained,
        map_raw_id_to_vocab_id,
        set_seed,
    )

    class ScGenePTGenerator(TransformerGenerator):
        """`TransformerGenerator` augmented with `GenePTEncoder`, `LayerNorm`, and `ExprDecoder`."""

        def __init__(
            self,
            *t_args: Any,
            genept_embs: np.ndarray,
            genept_emb_size: int = GENEPT_EMBED_DIM,
            explicit_zero_prob: bool = False,
            **t_kwargs: Any,
        ) -> None:
            super().__init__(*t_args, explicit_zero_prob=explicit_zero_prob, **t_kwargs)
            d_model = self.d_model
            ntoken = genept_embs.shape[0]
            self.genept_encoder = GenePTEncoder(
                ntoken,
                d_model,
                padding_idx=self.pad_token_id,
                genept_lookup_embed=genept_embs,
                genept_embs_size=genept_emb_size,
            )
            self.ln = nn.LayerNorm(d_model)
            # Upstream czi-ai/scGenePT/models/scGenePT.py:324 uses ExprDecoder(d_model),
            # not AffineExprDecoder(d_model).
            self.decoder = ExprDecoder(d_model, explicit_zero_prob=explicit_zero_prob)

        def _encode(
            self,
            src: Tensor,
            values: Tensor,
            input_pert_flags: Tensor,
            src_key_padding_mask: Tensor,
        ) -> Tensor:
            src_scgpt = self.encoder(src)
            self.cur_gene_token_embs = src_scgpt
            val_embs = self.value_encoder(values)
            src_genept = self.genept_encoder(src)
            pert_embs = self.pert_encoder(input_pert_flags)
            total_embs = (src_scgpt + val_embs + src_genept + pert_embs).to(torch.float32)
            total_embs = self.ln(total_embs)
            return self.transformer_encoder(total_embs, src_key_padding_mask=src_key_padding_mask)

        def forward(
            self,
            src: Tensor,
            values: Tensor,
            input_pert_flags: Tensor,
            src_key_padding_mask: Tensor,
            CLS: bool = False,
            CCE: bool = False,
            MVC: bool = False,
            ECS: bool = False,
            do_sample: bool = False,
        ) -> Mapping[str, Tensor]:
            transformer_output = self._encode(src, values, input_pert_flags, src_key_padding_mask)
            mlm_output = self.decoder(transformer_output)
            return {"mlm_output": mlm_output["pred"]}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    amp = device.type == "cuda"

    set_seed(args.seed)
    register_null_encoding_reader()

    t_prep0 = time.monotonic()
    raw = run.raw_path
    fold_path = REPOSITORY_ROOT / "models" / "data" / args.dataset / "folds" / f"fold_{args.fold}.pkl"
    out_path = run.prediction_path

    pert_data_dir = args.pert_data_dir.resolve()
    pert_data_dir.mkdir(parents=True, exist_ok=True)
    pert_data = PertData(str(pert_data_dir))
    cache_graphs = pert_data_dir / args.dataset.lower() / "data_pyg" / "cell_graphs.pkl"
    cache_adata = pert_data_dir / args.dataset.lower() / "perturb_processed.h5ad"
    raw_adata = None if (cache_graphs.is_file() and cache_adata.is_file()) else ad.read_h5ad(raw)
    _patch.load_or_build_pert_data(pert_data, args.dataset, raw_adata)
    pert_data.split = "custom"
    with open(fold_path, "rb") as f:
        pert_data.set2conditions = pickle.load(f)
    pert_data.get_dataloader(batch_size=args.batch_size, test_batch_size=args.eval_batch_size)

    vocab = GeneVocab.from_file(vocab_file)
    for token in SPECIAL_TOKENS:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab[PAD_TOKEN])

    genes = pert_data.adata.var["gene_name"].astype(str).tolist()
    gene_ids_in_vocab = np.array([1 if g in vocab else -1 for g in genes])
    n_in_scgpt_vocab = int(np.sum(gene_ids_in_vocab >= 0))
    scg.logger.info(f"match {n_in_scgpt_vocab}/{len(genes)} genes in scGPT vocab")
    gene_ids = np.array([vocab[g] if g in vocab else vocab[PAD_TOKEN] for g in genes], dtype=int)
    n_genes = len(genes)

    with open(args.genept_embeddings, "rb") as fp:
        raw_genept_dict = pickle.load(fp)
    genept_matrix, mapped_in_vocab, skipped_not_in_vocab = build_safe_genept_embedding_matrix(
        genes,
        vocab,
        raw_genept_dict,
        embed_dim=GENEPT_EMBED_DIM,
        init_value=0.1,
        pad_token=PAD_TOKEN,
        seed=args.seed,
    )
    del raw_genept_dict
    scg.logger.info(
        f"GenePT NCBI+UniProt matched {len(mapped_in_vocab)}/{n_genes} dataset genes in scGPT vocab "
        f"(skipped {len(skipped_not_in_vocab)} non-vocab genes to preserve <pad>)"
    )

    model_configs = json.loads(model_config_file.read_text())
    embsize = int(model_configs["embsize"])
    nhead = int(model_configs["nheads"])
    d_hid = int(model_configs["d_hid"])
    nlayers = int(model_configs["nlayers"])
    n_layers_cls = int(model_configs["n_layers_cls"])

    model = ScGenePTGenerator(
        len(vocab),
        embsize,
        nhead,
        d_hid,
        nlayers,
        nlayers_cls=n_layers_cls,
        n_cls=1,
        vocab=vocab,
        dropout=args.dropout,
        pad_token=PAD_TOKEN,
        pad_value=PAD_VALUE,
        pert_pad_id=PERT_PAD_ID,
        use_fast_transformer=True,
        fast_transformer_backend="flash",
        genept_embs=genept_matrix,
        genept_emb_size=GENEPT_EMBED_DIM,
    )
    pretrained_dict = torch.load(model_file, map_location=device, weights_only=True)
    model = load_pretrained(model, pretrained_dict, prefix=LOAD_PARAM_PREFIXES, verbose=True)
    model.to(device)

    criterion = masked_mse_loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    prep_seconds = time.monotonic() - t_prep0

    fold_dir = run.checkpoint_dir
    fold_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = fold_dir / "last.pt"
    selected_ckpt_path = fold_dir / "selected.pt"

    start_epoch = 1
    best_val_corr = -float("inf")
    best_epoch = 0
    patience = 0
    metrics_rows: list[dict[str, Any]] = []

    if last_ckpt_path.is_file() and selected_ckpt_path.is_file() and not args.force:
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_corr = float(ckpt["best_val_corr"])
        best_epoch = int(ckpt["best_epoch"])
        patience = int(ckpt["patience"])
        metrics_rows = list(ckpt.get("metrics_rows", []))
        scg.logger.info(
            f"Resumed scGenePT fold={args.fold} from epoch {start_epoch - 1} "
            f"(best_val_pearson={best_val_corr:.4f}@{best_epoch})"
        )

    def train_one_epoch(epoch: int) -> float:
        model.train()
        total_loss, n_batches = 0.0, 0
        for batch_data in pert_data.dataloader["train_loader"]:
            bs = len(batch_data.y)
            batch_data.to(device)
            x = batch_data.x
            ori_gene_values = x[:, 0].view(bs, n_genes)
            pert_flags = x[:, 1].long().view(bs, n_genes)
            target_values = batch_data.y

            input_gene_ids, input_values, input_pert_flags, sliced_targets = slice_training_sequences(
                ori_gene_values,
                pert_flags,
                target_values,
                args.max_seq_len,
            )
            mapped_input_gene_ids = map_raw_id_to_vocab_id(input_gene_ids.reshape(-1), gene_ids).view_as(input_gene_ids)
            src_key_padding_mask = torch.zeros_like(input_values, dtype=torch.bool, device=device)

            with torch.cuda.amp.autocast(enabled=amp):
                output_dict = model(
                    mapped_input_gene_ids,
                    input_values,
                    input_pert_flags,
                    src_key_padding_mask=src_key_padding_mask,
                    CLS=False,
                    CCE=False,
                    MVC=False,
                    ECS=False,
                )
                loss = criterion(
                    output_dict["mlm_output"],
                    sliced_targets,
                    torch.ones_like(input_values, dtype=torch.bool),
                )

            model.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            n_batches += 1
        return total_loss / max(n_batches, 1)

    def eval_perturb(loader: DataLoader) -> dict[str, np.ndarray]:
        model.eval()
        pert_cat, pred, truth, pred_de, truth_de = [], [], [], [], []
        with torch.no_grad():
            for batch_data in loader:
                batch_data.to(device)
                pert_cat.extend(batch_data.pert)
                p = model.pred_perturb(batch_data, INCLUDE_ZERO_GENE, gene_ids=gene_ids, amp=amp)
                t = batch_data.y
                pred.extend(p.cpu())
                truth.extend(t.cpu())
                for i, de_idx in enumerate(batch_data.de_idx):
                    pred_de.append(p[i, de_idx])
                    truth_de.append(t[i, de_idx])
        pred_t, truth_t = torch.stack(pred), torch.stack(truth)
        pred_de_t, truth_de_t = torch.stack(pred_de), torch.stack(truth_de)
        return {
            "pert_cat": np.array(pert_cat),
            "pred": pred_t.numpy().astype(np.float64),
            "truth": truth_t.numpy().astype(np.float64),
            "pred_de": pred_de_t.cpu().numpy().astype(np.float64),
            "truth_de": truth_de_t.cpu().numpy().astype(np.float64),
        }

    ctrl_adata = pert_data.adata[pert_data.adata.obs["condition"] == "ctrl"]
    t_train0 = time.monotonic()
    train_epoch_times: list[float] = []
    val_eval_times: list[float] = []

    for epoch in range(start_epoch, effective_epochs + 1):
        t_ep0 = time.monotonic()
        train_loss = train_one_epoch(epoch)
        dt_train = time.monotonic() - t_ep0
        train_epoch_times.append(dt_train)

        t_val0 = time.monotonic()
        val_res = eval_perturb(pert_data.dataloader["val_loader"])
        val_metrics = compute_perturbation_metrics(val_res, ctrl_adata)
        val_score = float(val_metrics["pearson"])
        val_score_delta = float(val_metrics.get("pearson_delta", float("nan")))
        dt_val = time.monotonic() - t_val0
        val_eval_times.append(dt_val)

        metrics_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_pearson": val_score,
                "val_pearson_delta": val_score_delta,
                "train_seconds": dt_train,
                "val_seconds": dt_val,
            }
        )
        if val_score > best_val_corr or not selected_ckpt_path.is_file():
            best_val_corr = val_score
            best_epoch = epoch
            patience = 0
            atomic_torch_save(
                selected_ckpt_path,
                {
                    "epoch": epoch,
                    "best_val_corr": best_val_corr,
                    "model_state_dict": model.state_dict(),
                },
            )
        else:
            patience += 1

        scheduler.step()
        atomic_torch_save(
            last_ckpt_path,
            {
                "epoch": epoch,
                "best_val_corr": best_val_corr,
                "best_epoch": best_epoch,
                "patience": patience,
                "metrics_rows": metrics_rows,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if amp else {},
            },
        )
        print(
            f"scGenePT fold={args.fold} epoch={epoch}/{effective_epochs} "
            f"train_loss={train_loss:.4f} val_pearson={val_score:.4f} "
            f"val_pearson_delta={val_score_delta:.4f} best={best_val_corr:.4f}@{best_epoch} "
            f"dt_train={dt_train:.1f}s dt_val={dt_val:.1f}s",
            flush=True,
        )
        if patience >= args.early_stop:
            scg.logger.info(f"early stop at epoch {epoch}")
            break

    train_total_seconds = time.monotonic() - t_train0
    metrics_path = run.metrics_path
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)

    # Reload best validation checkpoint (`selected.pt`) before test prediction export
    selected_payload = torch.load(selected_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(selected_payload["model_state_dict"])
    model.eval()

    set_seed(args.seed)

    def predict(pert_list: list[list[str]], pool_size: int = 300) -> dict[str, np.ndarray]:
        ctrl_sub = pert_data.adata[pert_data.adata.obs["condition"] == "ctrl"]
        ctrl_X = ctrl_sub.X
        ctrl_dense = np.asarray(ctrl_X.todense() if hasattr(ctrl_X, "todense") else ctrl_X, dtype=np.float32)
        n_ctrl = ctrl_dense.shape[0]
        gene_to_idx = {str(g): idx for idx, g in enumerate(pert_data.gene_names.values.tolist())}
        mapped_full_ids = torch.as_tensor(gene_ids, dtype=torch.long, device=device).unsqueeze(0)

        model.eval()
        results: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for pert in pert_list:
                sample_idx = np.random.randint(0, n_ctrl, pool_size)
                xs = torch.from_numpy(ctrl_dense[sample_idx])
                p_indices = [gene_to_idx[p] for p in pert]
                preds_sum = np.zeros(n_genes, dtype=np.float64)
                for start in range(0, pool_size, args.eval_batch_size):
                    end = min(start + args.eval_batch_size, pool_size)
                    bs = end - start
                    input_values = xs[start:end].to(device, non_blocking=True)
                    input_pert_flags = torch.zeros((bs, n_genes), dtype=torch.long, device=device)
                    for pidx in p_indices:
                        input_pert_flags[:, pidx] = 1
                    src_ids = mapped_full_ids.expand(bs, -1)
                    pad_mask = torch.zeros((bs, n_genes), dtype=torch.bool, device=device)
                    with torch.cuda.amp.autocast(enabled=amp):
                        out = model(
                            src_ids,
                            input_values,
                            input_pert_flags,
                            src_key_padding_mask=pad_mask,
                            CLS=False,
                            CCE=False,
                            MVC=False,
                            ECS=False,
                            do_sample=True,
                        )["mlm_output"].float()
                    preds_sum += out.detach().cpu().numpy().astype(np.float64).sum(axis=0)
                results["_".join(pert)] = (preds_sum / float(pool_size)).astype(np.float32)
        return results

    t_exp0 = time.monotonic()
    test_perts = sorted(pert_data.set2conditions["test"])
    single_gene_perts = [c.split("+")[0] for c in test_perts if c != "ctrl"]
    preds = predict([[g] for g in single_gene_perts])

    rows = [preds[gene] for gene in single_gene_perts]
    pred_matrix = np.vstack(rows).astype(np.float32)
    if not np.isfinite(pred_matrix).all():
        raise FloatingPointError("Non-finite values detected in scGenePT predictions")

    pred_adata = ad.AnnData(X=pred_matrix, obs={"perturbation": single_gene_perts})
    pred_adata.var_names = pd.Index(np.asarray(pert_data.gene_names.values))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.h5ad")
    pred_adata.write_h5ad(tmp_out, compression="gzip")
    tmp_out.replace(out_path)
    export_seconds = time.monotonic() - t_exp0

    peak_alloc = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    peak_res = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    sec_per_train = float(np.mean(train_epoch_times)) if train_epoch_times else 0.0
    sec_per_val = float(np.mean(val_eval_times)) if val_eval_times else 0.0
    sec_per_full_epoch = sec_per_train + sec_per_val
    projected_15ep_sec = prep_seconds + float(args.epochs) * sec_per_full_epoch + export_seconds
    wall_seconds = time.monotonic() - t_wall0

    upstream_head = subprocess.check_output(
        ["git", "-C", str(args.upstream_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    runtime_path = run.handle.directory / "logs" / "runtime.json"
    runtime_payload = {
        "model": "scgenept",
        "model_type": "scgenept_ncbi+uniprot_gpt",
        "dataset": args.dataset,
        "fold": f"fold-{args.fold}",
        "fold_index": int(args.fold),
        "pilot": bool(args.pilot),
        "epochs_completed": int(metrics_rows[-1]["epoch"]) if metrics_rows else 0,
        "selected_epoch": int(best_epoch),
        "best_val_pearson": float(best_val_corr),
        "n_genes": int(n_genes),
        "n_test_targets": len(single_gene_perts),
        "scgpt_vocab_matched_genes": int(n_in_scgpt_vocab),
        "genept_matched_in_vocab": len(mapped_in_vocab),
        "genept_skipped_not_in_vocab": len(skipped_not_in_vocab),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_allocated_bytes": peak_alloc,
        "peak_allocated_mib": peak_alloc / (1024.0 * 1024.0),
        "peak_reserved_bytes": peak_res,
        "peak_reserved_mib": peak_res / (1024.0 * 1024.0),
        "prep_seconds": prep_seconds,
        "train_total_seconds": train_total_seconds,
        "sec_per_train_epoch": sec_per_train,
        "sec_per_val_eval": sec_per_val,
        "sec_per_epoch": sec_per_full_epoch,
        "export_seconds": export_seconds,
        "wall_seconds": wall_seconds,
        "projected_full_15ep_seconds": projected_15ep_sec,
        "projected_full_15ep_gpu_hours": projected_15ep_sec / 3600.0,
    }
    atomic_write_json(runtime_path, runtime_payload)

    run.complete(
        implementation_revision=f"czi-ai/scGenePT@{upstream_head}",
        checkpoints=[selected_ckpt_path, last_ckpt_path],
        extra_artifacts={"runtime": runtime_path},
    )
    print(
        f"Completed scGenePT fold={args.fold} shape={pred_adata.shape} wall={wall_seconds:.1f}s "
        f"peak_reserved_mib={runtime_payload['peak_reserved_mib']:.1f} "
        f"projected_15ep_gpu_h={runtime_payload['projected_full_15ep_gpu_hours']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    raise SystemExit(main())
