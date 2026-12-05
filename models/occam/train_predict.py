"""Run four scratch Occam stages in the reference environment and archive a fold."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workflows.model_runs import PopulationModelRun, add_point_run_arguments
from workflows.run_contract import begin_run, file_checksum, reproducible_command

REVISION = "IhabBendidi/Occam@9ddb890e65ca1ec2f81882c78311002a75b52f67"
STAGES = {"pretrain": "final_model", "finetune": "final_model", "decoder": "best_decoder", "vcell": "best_model"}
TRACK1 = "replogle-weissman-2022-k562-essential"
TRACK2 = "replogle-nadig-four-context-50-cell"


def verified_copy(source, destination):
    if destination.exists() and file_checksum(destination) == file_checksum(source):
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        shutil.copyfile(source, path)
        os.replace(path, destination)
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[TRACK1, TRACK2], required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--timing-probe", action="store_true", help="Archive the full-size one-epoch gate separately")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True, help="Reference Occam environment")
    parser.add_argument("--environment-lock", type=Path, required=True)
    add_point_run_arguments(parser)
    args = parser.parse_args()
    if args.seed != 42:
        raise ValueError("The frozen Occam benchmark uses seed 42")
    upstream = args.upstream.resolve()
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != REVISION.split("@")[1]:
        raise ValueError(f"Unexpected Occam source revision {commit}")
    subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "src", "configs"], check=True)
    fold = args.prepared.resolve()
    name = "timing" if args.timing_probe else "production"
    model_id = "occam-timing" if args.timing_probe else "occam"
    config_path = fold / (name + ".yaml")
    roles_path = fold / "roles.json"
    cfg = yaml.safe_load(config_path.read_text())
    roles = json.loads(roles_path.read_text())
    data_dir = ROOT / "models" / "data" / args.dataset
    raw = data_dir / "raw.h5ad"
    split = (data_dir / "split_manifest.json" if args.dataset == TRACK1
             else ROOT / "configs" / "experiments" / (args.dataset + ".json"))
    manifest = args.data_manifest or data_dir / "raw.manifest.json"
    if not manifest.is_file() and args.dataset == TRACK1 and args.data_manifest is None:
        manifest = split
    expected_role = {"dataset": args.dataset, "fold": args.fold,
                     "split_sha256": file_checksum(split), "view_sha256": file_checksum(raw)}
    if any(roles.get(key) != value for key, value in expected_role.items()):
        raise ValueError(f"Prepared fold provenance differs from the requested {args.dataset} fold {args.fold}")
    specification = json.loads(split.read_text())["folds"][args.fold]
    if roles.get("held_out_context") != specification.get("test_context"):
        raise ValueError("Prepared held-out context differs from the frozen fold")
    if args.dataset == TRACK1 and set(roles["population_sizes"]) != set(specification["test"]):
        raise ValueError("Prepared held-out targets differ from the frozen fold")
    inputs = {key: fold / name for key, name in {
        "config": name + ".yaml", "training": "train.h5ad", "validation": "val.h5ad",
        "control_population": "inference-controls.h5ad", "population_sizes": "roles.json",
        "source_partitions": "response-splits.json", "response_training_means": "cache/pert_means/train.npz",
    }.items()}
    inputs["environment"] = args.environment_lock
    graph = Path(cfg["paths"]["kg_graph_dir"])
    for filename in ["master_gene_set_sorted.csv", "go/go_essential_all.csv", "string/v11.5.parquet"]:
        inputs[filename] = graph / filename
    for i, table in enumerate(cfg["stages"]["vcell"]["graph"]["pert_embedding_paths"]):
        inputs[f"features_{i}"] = Path(table)
        inputs[f"features_{i}_provenance"] = Path(table + ".json")
    if args.dataset == TRACK2:
        inputs["graph_extension"] = graph / "extension.json"
    if cfg["seed"] != 42 or cfg["stages"]["vcell"]["init_from"] != "${stages.decoder.artifacts.best_decoder}":
        raise ValueError("Unexpected seed or response model initialization")
    inputs.update(model_view_manifest=manifest, split_manifest=split)
    command = reproducible_command([sys.executable, *sys.argv])
    handle = begin_run(args.runs_root or ROOT / "runs", experiment=args.dataset, model=model_id,
                       fold=(f"fold-{args.fold}" if args.dataset == TRACK1 else specification["id"]),
                       seed=42, inputs=inputs, command=command,
                       repo_root=ROOT, force=args.force, configuration={
                           "upstream": REVISION, "stages": list(STAGES), "seed": 42, "from_scratch": True,
                           "response_selection": "validation_pearson_delta", "output_transform": "identity"})
    run = PopulationModelRun(handle=handle, repository_root=ROOT, raw_path=raw, split_manifest_path=split,
                             data_manifest_path=manifest, prediction_path=handle.directory / "predictions/predictions.h5ad",
                             metrics_path=handle.directory / "logs/metrics.csv", checkpoint_dir=handle.directory / "checkpoints",
                             model_id=model_id, dataset=args.dataset, fold=args.fold, seed=42,
                             environment=str(args.environment_lock.resolve()), command=" ".join(command))
    if run.skipped:
        print(f"Verified completed Occam fold {args.fold}")
        return
    scripts = Path(__file__).resolve().parent
    worker = scripts / ("train_context_stage.py" if args.dataset == TRACK2 else "train_stage.py")
    ledger_path = fold / name / "ledger.json"
    logs = run.metrics_path.parent
    env = dict(os.environ, PYTHONPATH=str(args.upstream.resolve() / "src"), PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", WANDB_MODE="disabled", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    checkpoints = []
    metrics = []
    extras = {"ledger": logs / "ledger.json"}
    previous_checkpoint = None
    for stage, key in STAGES.items():
        timing = logs / f"{stage}.json"
        stage_log = logs / f"{stage}.log"
        original_timing = fold / f"{stage}-{name}.json"
        if not timing.exists() and original_timing.is_file():
            verified_copy(original_timing, timing)
        original_log = fold / f"{stage}-{name}.log"
        if not stage_log.exists() and original_log.is_file():
            verified_copy(original_log, stage_log)
        with stage_log.open("a") as out:
            subprocess.run([str(args.python), str(worker), "--config", str(config_path),
                            "--stage", stage, "--timing", str(timing)], env=env, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
        ledger = json.loads(ledger_path.read_text())["stages"]
        entry = ledger[stage]
        if entry["status"] != "completed" or (previous_checkpoint is not None and
                Path(entry["init_from"]).resolve() != previous_checkpoint.resolve()):
            raise ValueError(f"Unverified checkpoint chain for {stage}")
        previous_checkpoint = Path(entry["artifacts"][key])
        checkpoint = run.checkpoint_dir / f"{stage}.pth"
        verified_copy(previous_checkpoint, checkpoint)
        checkpoints.append(checkpoint)
        metrics.append(json.loads(timing.read_text()))
        extras[stage + "_log"] = stage_log
    verified_copy(ledger_path, extras["ledger"])
    export_timing, export_log = logs / "export.json", logs / "export.log"
    with export_log.open("a") as out:
        subprocess.run([str(args.python), str(scripts / "predict.py"), "--checkpoint", str(checkpoints[-1]),
                        "--roles", str(roles_path), "--controls", str(inputs["control_population"]),
                        "--output", str(run.prediction_path), "--timing", str(export_timing)],
                       env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    metrics.append(json.loads(export_timing.read_text()))
    extras["export_log"] = export_log
    columns = ["stage", "duration_seconds", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "gpu", "torch"]
    with run.metrics_path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metrics)
    run.complete(implementation_revision=REVISION, checkpoints=checkpoints, extra_artifacts=extras)


if __name__ == "__main__":
    main()
