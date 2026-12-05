"""Validate the full-size Occam timing fold and report a conservative production projection."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import repository_revision

REVISION = "IhabBendidi/Occam@9ddb890e65ca1ec2f81882c78311002a75b52f67"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Verified timing run directory")
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--gpu-log", action="append", type=Path, required=True)
    args = parser.parse_args()
    f = args.prepared
    if args.archive:
        from workflows.run_contract import completed_run_is_valid
        if not completed_run_is_valid(args.archive):
            raise ValueError("Timing run archive is incomplete")
    roles = json.loads((f / "roles.json").read_text())
    spec = yaml.safe_load((f / "production.yaml").read_text())
    ledger = json.loads((f / "timing/ledger.json").read_text())["stages"]
    durations = {}
    projected = {}
    peaks = {}
    previous = None
    for stage, key in [("pretrain", "final_model"), ("finetune", "final_model"),
                       ("decoder", "best_decoder"), ("vcell", "best_model"), ("export", None)]:
        stat = args.archive / "logs" / (stage + ".json") if args.archive else f / f"timing-{stage}.json"
        measurement = json.loads(stat.read_text())
        duration = measurement["duration_seconds"]
        if duration <= 0 or measurement.get("exit_status", 0):
            raise ValueError(f"{stage} did not complete successfully")
        durations[stage] = duration
        peaks[stage] = measurement["peak_cuda_reserved_bytes"]
        epochs = 1
        if key:
            row = ledger[stage]
            path = Path(row["artifacts"][key])
            if not path.is_file() or row["status"] != "completed" or (previous and row["init_from"] != str(previous)):
                raise ValueError(f"Invalid scratch checkpoint chain for {stage}")
            if row["config"]["optim"]["epochs"] != 1:
                raise ValueError(f"Expected a single measured epoch for {stage}")
            previous = path
            epochs = spec["stages"][stage]["optim"]["epochs"]
        projected[stage] = duration * epochs
    device_peak = 0
    for log in args.gpu_log:
        with log.open() as stream:
            for row in csv.DictReader(stream, skipinitialspace=True):
                value = row["memory.used [MiB]"].split()[0]
                device_peak = max(device_peak, int(value) * 1024**2)
    if not device_peak:
        raise ValueError("Missing GPU memory telemetry")
    prediction = args.archive / "predictions/predictions.h5ad" if args.archive else f / "timing-predictions.h5ad"
    manifest = build_prediction_manifest(
        prediction_path=prediction, truth_path=args.view, dataset_manifest_path=args.data_manifest or args.split,
        split_manifest_path=args.split, capability="population", model_id="occam-timing",
        implementation_revision=REVISION, adapter_revision=repository_revision(ROOT), fold=roles["fold"],
        seed=42, environment=str(args.environment), command=" ".join(sys.argv), minimum_cells_per_condition=50,
        dataset_id=roles["dataset"])
    if not args.archive:
        prediction.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    hours = sum(projected.values()) / 3600
    passed = hours <= 24 and max(device_peak, max(peaks.values())) <= 48_000_000_000
    report = {"pass": passed, "duration_seconds": durations, "peak_cuda_reserved_bytes": peaks,
              "sampled_device_peak_bytes": device_peak, "production_seconds_by_stage": projected,
              "projected_gpu_hours": hours, "artifact": manifest["artifact"]}
    (f / "timing-gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
