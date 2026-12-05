"""Time a single upstream Occam stage with the benchmark seed."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from occam.train import main as upstream_main



def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("pretrain", "finetune", "decoder", "vcell"), required=True)
    parser.add_argument("--timing", type=Path, required=True)
    args = parser.parse_args()
    args.config = args.config.resolve()
    args.timing = args.timing.resolve()
    cfg = yaml.safe_load(args.config.read_text())
    ledger = Path(cfg["run"]["root"]) / cfg["name"] / "ledger.json"
    before = json.loads(ledger.read_text())["stages"].get(args.stage, {}) if ledger.exists() else {}
    selected = {"pretrain": "final_model", "finetune": "final_model",
                "decoder": "best_decoder", "vcell": "best_model"}[args.stage]
    old = json.loads(args.timing.read_text()) if args.timing.exists() else {}
    if before.get("status") == "completed":
        old_hashes = old.get("checkpoint_sha256s", {})
        if old.get("checkpoint_sha256"):
            old_hashes[selected] = old["checkpoint_sha256"]
        for name, path in before["artifacts"].items():
            if not Path(path).is_file() or (name in old_hashes and digest(path) != old_hashes[name]):
                raise ValueError(f"{args.stage}/{name} checkpoint is absent or differs from its record")
        if not old and cfg["name"] == "production":
            raise ValueError(f"Existing {args.stage} has no original timing record at {args.timing}")
    os.chdir(args.config.parent)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("The Occam scaling probe requires CUDA")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    status = upstream_main(["--config", str(args.config), "--stages", args.stage])
    torch.cuda.synchronize()
    measurements = {
        "stage": args.stage,
        "duration_seconds": time.perf_counter() - start,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "exit_status": status,
    }
    if status:
        raise SystemExit(status)
    after = json.loads(ledger.read_text())["stages"][args.stage]
    if before == after and old:
        print(f"Verified reuse of {args.stage}; original timing preserved")
        return
    if after["status"] != "completed":
        raise RuntimeError(f"No completed {args.stage} stage in ledger")
    measurements["checkpoint_sha256s"] = {name: digest(path) for name, path in after["artifacts"].items()}
    measurements["checkpoint_sha256"] = measurements["checkpoint_sha256s"][selected]
    measurements["stage_config_hash"] = after["config_hash"]
    temporary = args.timing.with_suffix(".tmp")
    temporary.write_text(json.dumps(measurements, indent=2) + "\n")
    temporary.replace(args.timing)


if __name__ == "__main__":
    main()
