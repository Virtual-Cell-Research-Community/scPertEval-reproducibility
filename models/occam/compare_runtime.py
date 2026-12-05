"""Compare a scratch response checkpoint's forward pass and gradients across CUDA stacks."""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import torch
import torch.nn.functional as F
from occam.api import load_virtual_cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--require-exact", action="store_true",
                        help="Require a bit-identical replay when comparing the same GPU family")
    args = parser.parse_args()
    if args.require_exact and not args.reference:
        parser.error("--require-exact requires --reference")
    model = load_virtual_cell(str(args.checkpoint), device="cuda")
    data = ad.read_h5ad(args.fold / "train.h5ad", backed="r")
    try:
        labels = data.obs.target_gene.astype(str).to_numpy()
        targets = sorted(set(labels) - {"non-targeting"})[:8]
        target_rows = [int(np.flatnonzero(labels == g)[0]) for g in targets]
        cell_lines = data.obs.cell_line.astype(str).to_numpy()
        is_ctrl = data.obs.is_control.to_numpy()
        contexts = cell_lines[target_rows]
        rng = np.random.default_rng(42)
        ctrl_rows = [rng.choice(np.flatnonzero(is_ctrl & (cell_lines == context))) for context in contexts]
        controls = torch.tensor(np.stack([data.X[i] for i in ctrl_rows]), device="cuda")
        treated = torch.tensor(np.stack([data.X[i] for i in target_rows]), device="cuda")
    finally:
        data.file.close()
    with np.load(args.fold / "cache/pert_means/train.npz", allow_pickle=False) as cache:
        keys = cache["keys"].tolist()
        rows = [keys.index(c + "|" + g) for c, g in zip(contexts, targets)]
        mean = torch.tensor(cache["means"][rows], device="cuda")
        ctrl_rows = [cache["ctrl_keys"].tolist().index(c) for c in contexts]
        baseline = torch.tensor(cache["ctrl_means"][ctrl_rows], device="cuda")
    indices = [model.resolve(g) for g in targets]
    arrays = {}
    for precision in ("fp32", "bf16"):
        model.model.eval()
        model.model._gnn_cache = None
        model.model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            out = model.model(controls, indices)["prediction"].float()
            loss = F.smooth_l1_loss(out, treated, beta=2.0) + 0.5 * (
                1.0 - F.cosine_similarity(out - baseline, mean - baseline).mean())
        loss.backward()
        arrays[precision + "_prediction"] = out.detach().cpu().numpy()
        arrays[precision + "_loss"] = np.asarray([loss.item()])
        for name, parameter in model.model.named_parameters():
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach().reshape(-1)
            step = max(1, grad.numel() // 64)
            arrays[precision + "_gradient_" + name] = grad[::step].float().cpu().numpy()
    np.savez(args.output, **arrays)
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            if set(ref.files) != set(arrays):
                raise ValueError("Gradient or forward-output tensors differ")
            exact = all(ref[k].dtype == a.dtype and ref[k].shape == a.shape
                        and ref[k].tobytes() == a.tobytes() for k, a in arrays.items())
            metrics = {}
            for precision in ("fp32", "bf16"):
                for kind in ("prediction", "loss", "gradient"):
                    names = [k for k in arrays if k.startswith(precision + "_" + kind)]
                    a = np.concatenate([ref[k].ravel() for k in names]).astype(np.float64)
                    b = np.concatenate([arrays[k].ravel() for k in names]).astype(np.float64)
                    metrics[precision + "_" + kind] = {
                        "max_abs": float(np.max(np.abs(a-b))),
                        "relative_l2": float(np.linalg.norm(a-b) / max(np.linalg.norm(a), 1e-12))}
        print(json.dumps(metrics, indent=2))
        if any(not np.isfinite(m["relative_l2"]) for m in metrics.values()):
            raise ValueError("Nonfinite cross-runtime comparison")
        if args.require_exact and not exact:
            raise ValueError("Same-hardware replay changed the forward pass, loss or gradients")


if __name__ == "__main__":
    main()
