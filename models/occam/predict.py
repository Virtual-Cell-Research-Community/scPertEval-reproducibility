"""Export a native Occam population from held-out condition sizes and control cells."""
import argparse
import json
import os
import tempfile
import time
import zlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from occam.api import load_virtual_cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The timed export requires CUDA")
    torch.manual_seed(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    roles = json.loads(args.roles.read_text())
    context = roles.get("held_out_context")
    sizes = roles["population_sizes"]
    controls = ad.read_h5ad(args.controls)
    if not controls.n_obs or not controls.obs.is_control.to_numpy().all():
        raise ValueError("The inference file must exclusively contain controls")
    if context and set(controls.obs.cell_line.astype(str)) != {context}:
        raise ValueError("The inference controls must all be from the held-out context")
    model = load_virtual_cell(str(args.checkpoint), device="cuda")
    if model.gene_names != controls.var_names.astype(str).tolist() or model.target_sum != 10000.0:
        raise ValueError("Checkpoint gene order or target sum differs from the frozen view")
    # Upstream records the effective transform in decoder_config but the public
    # loader reads training_config, which omits these flags in vcell checkpoints.
    flags = model._ckpt["decoder_config"]
    if not (flags.get("skip_normalize") and flags.get("skip_log1p")):
        raise ValueError("Checkpoint was not trained on the supplied log-normalized view")
    model.gene_space.skip_normalize = True
    model.gene_space.skip_log1p = True
    if len(model._ckpt["gnn_config"]["pert_embedding_concat"]["tables"]) != 2:
        raise ValueError("Expected both frozen perturbation embedding tables")
    missing = [g for g in sizes if model.resolve(g) is None]
    if missing:
        raise ValueError(f"Unknown targets in checkpoint: {missing}")
    rows = sum(sizes.values())
    x = np.empty((rows, controls.n_vars), dtype=np.float32)
    labels = []
    pos = 0
    for target, n in sorted(sizes.items()):
        if not isinstance(n, int) or n < 50:
            raise ValueError(f"Invalid condition size for {target}: {n}")
        entropy = [42, zlib.crc32(str(context or "K562").encode()), zlib.crc32(target.encode())]
        rng = np.random.default_rng(entropy)
        ids = rng.choice(controls.n_obs, size=n, replace=n > controls.n_obs)
        pred = model.predict(controls[ids], target, counts=False)
        if pred.shape != (n, controls.n_vars) or not np.isfinite(pred.X).all():
            raise ValueError(f"Invalid predictions for {target}")
        x[pos:pos+n] = pred.X
        labels.extend([f"{context}::{target}" if context else target] * n)
        pos += n
    obs = pd.DataFrame({"perturbation": labels}, index=[f"occam_{i}" for i in range(rows)])
    out = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=controls.var_names.copy()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".h5ad", delete=False) as tmp:
        name = tmp.name
    try:
        out.write_h5ad(name, compression="lzf")
        os.replace(name, args.output)
    finally:
        if os.path.isfile(name):
            os.unlink(name)
    torch.cuda.synchronize()
    args.timing.write_text(json.dumps({
        "stage": "export", "duration_seconds": time.perf_counter() - start,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "n_obs": rows, "n_vars": out.n_vars, "n_conditions": len(sizes),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
