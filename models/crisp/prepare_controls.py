"""Encode only marginal 24-hour controls with the published pan-cancer scGPT checkpoint."""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workflows.run_contract import file_checksum

DATASET = "sciplex3-nine-drug-context-transfer"
VIEW_SHA = "f18d5db7df17a55d1b8bac8664ee68b2cb87dff76fea1812ed1a5ee780380143"
ENCODER = {
    "args.json": "2e2e0fe15132ab16dde73d3b688ce48e18b14cacb125991d12863e281ad8c304",
    "best_model.pt": "9192da0a69b99f7904c2074a7ecec92c11424a5839ae486774b9b0e095c0b300",
    "vocab.json": "ee2b2c90158eedb97c2318e49abaaed0a02c6fdf7e3f7ca6a821906413c4d2a4",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = ROOT / "models/data" / DATASET / "raw.h5ad"
    if file_checksum(raw) != VIEW_SHA or any(file_checksum(args.checkpoint / k) != v for k, v in ENCODER.items()):
        raise ValueError("Frozen cohort or encoder checksum mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the resource gate")
    # The reference DataLoader sizes its worker pool from CPU affinity.
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    from scgpt.tasks import embed_data
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    truth = ad.read_h5ad(raw, backed="r")
    try:
        controls = truth[(truth.obs.model_perturbation == "control").to_numpy()].to_memory()
    finally:
        truth.file.close()
    if set(controls.obs.time.astype(float)) != {24.0} or controls.n_vars != 8694:
        raise ValueError("Invalid control panel")
    start = time.monotonic()
    encoded = embed_data(controls, args.checkpoint, "gene_name", return_new_adata=True, obs_to_save=["context"])
    if not encoded.obs_names.equals(controls.obs_names) or not np.isfinite(encoded.X).all():
        raise ValueError("Encoder changed the observation axis or produced nonfinite features")
    temp = args.output.with_suffix(".tmp.npz")
    np.savez(temp, cells=controls.obs_names.to_numpy(dtype=str), vectors=encoded.X,
             checkpoint=ENCODER["best_model.pt"], view_sha256=VIEW_SHA,
             seconds=time.monotonic()-start, peak_reserved_bytes=torch.cuda.max_memory_reserved())
    os.replace(temp, args.output)
    print("Encoded", encoded.shape, flush=True)


if __name__ == "__main__":
    main()
