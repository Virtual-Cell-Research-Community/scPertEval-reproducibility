"""Train native within-dataset PIE with a frozen fold and export its log-expression centroid."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.pie.prepare_fold import CONTEXT, DATASET, DIGESTS
from models.state.context_config import validation_context_pairs
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import begin_run, complete_run, file_checksum, repository_revision

REV = "e6eae9f78a05961edd6e090183e3bccb15950e8c"


def check_prepared(path, spec, fold, raw):
    held = spec["folds"][fold]["test_context"]
    truth = ad.read_h5ad(raw, backed="r")
    try:
        labels = truth.obs.model_perturbation.astype(str)
        allowed = truth.obs.context.isin(spec["folds"][fold]["train_contexts"])
        targets = sorted(set(labels[allowed]) - {"control"})
        genes = truth.var_names.tolist()
        # Metadata and marginal controls are the only held-out inputs.
        control_mask = (truth.obs.context == held) & (labels == "control")
        ctrl = np.asarray(truth[control_mask.to_numpy()].X.mean(axis=0)).ravel()
    finally:
        truth.file.close()
    wanted_val = validation_context_pairs(spec, fold)
    for part in ("train", "val"):
        expected = {}
        for ctx in spec["folds"][fold]["train_contexts"]:
            subset = [p for p in targets if ((ctx,p) in wanted_val) == (part == "val")]
            if subset:
                expected[f"replogle.{CONTEXT[ctx]}"] = subset
        if json.loads((path / (part + ".json")).read_text()) != expected:
            raise ValueError(f"{part} split differs from the frozen context split")
    if json.loads((path / "query.json").read_text()) != {f"replogle.{CONTEXT[held]}":targets}:
        raise ValueError("Invalid held-out queries")
    for folder in ("development", "query-controls"):
        meta = json.loads((path / folder / "meta.json").read_text())
        if meta["genes"] != genes or len(genes) != 6640 or len(targets) != 480:
            raise ValueError("Invalid PIE output panel")
        for file, digest in meta["array_sha256"].items():
            if file_checksum(path / folder / file) != digest:
                raise ValueError(f"Incorrect prepared input {file}")
    query = np.load(path / "query-controls/ctrl_means.npy", allow_pickle=False)
    if query.shape != (1, len(ctrl)) or not np.allclose(query[0], ctrl, rtol=2e-4, atol=2e-5):
        raise ValueError("PIE query mean differs from marginal held-out controls")
    return held, targets, genes, query[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(4))
    for arg in ("upstream", "prepared", "runs-root"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    src, prepared = args.upstream.resolve(), args.prepared.resolve()
    git = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
    if git != REV or subprocess.run(["git","-C",src,"diff","--quiet","HEAD","--","src/pie","uv.lock"]).returncode:
        raise ValueError("PIE source or locked environment differs from the pinned revision")
    raw = ROOT / "models/data" / DATASET / "raw.h5ad"
    meta = raw.with_suffix(".manifest.json")
    split_path = ROOT / "configs/experiments" / (DATASET + ".json")
    spec = json.loads(split_path.read_text())
    if file_checksum(raw) != DIGESTS["raw"]:
        raise ValueError("Frozen expression hash mismatch")
    inputs = {k: prepared/k for k in ("train.json", "val.json", "query.json", "development/meta.json", "query-controls/meta.json")}
    cmd = [sys.executable, *sys.argv]
    run = begin_run(args.runs_root, experiment=DATASET, model="pie", fold=spec["folds"][args.fold]["id"], seed=42,
                    configuration=dict(recipe="replogle_wdataset", max_steps=5000, batch_per_device=16,
                                       devices=1, accumulate_grad_batches=8, selection="best validation AUPRC"),
                    inputs=dict(adapter=Path(__file__), preparation=ROOT/"models/pie/prepare_fold.py",
                                experiment=split_path, data_manifest=meta, lock=src/"uv.lock", **inputs),
                    command=cmd, repo_root=ROOT)
    if run.skipped:
        print("Verified completed fold", run.directory)
        return
    start = time.monotonic()
    held, targets, genes, control = check_prepared(prepared, spec, args.fold, raw)
    native = (run.directory / "checkpoints/native").resolve()
    cli = src / ".venv/bin/pie"
    env = dict(os.environ, PIE_RUNS_ROOT=str(native.parent))
    # Preserve the authors' effective batch of 128 and all 5,000 optimizer updates.
    fit = [cli, "train", "experiment=replogle_wdataset", f"vars.fold={CONTEXT[held]}", "trainer.devices=1",
           "trainer.accumulate_grad_batches=8", "logger.enabled=false", f"run_dir={native}",
           f"data.preprocessed_dirs=[{prepared / 'development'}]", f"data.split_dir={prepared}"]
    subprocess.run(fit, check=True, env=env)
    fitted = time.monotonic()
    parquet = run.directory / "predictions/pie-native.parquet"
    subprocess.run([cli, "infer", f"experiment_name={CONTEXT[held]}", f"run_dir={native}", "ckpt=best_auprc",
                    f"preprocessed_dirs=[{prepared / 'query-controls'}]", "rows_kind=query",
                    f"rows_path={prepared / 'query.json'}", f"output_path={parquet}"], check=True, env=env)
    parquet_file = pq.ParquetFile(parquet)
    axis = json.loads(parquet_file.schema_arrow.metadata[b"pie"])["genes"]["replogle"]
    by_gene = pd.Index(axis).get_indexer(genes)
    df = parquet_file.read().to_pandas().set_index("perturbation", verify_integrity=True)
    if (by_gene < 0).any() or len(axis)!=len(genes) or set(df.index)!=set(targets) or set(df.context)!={CONTEXT[held]}:
        raise ValueError("PIE output coverage differs from the frozen task")
    delta = np.stack(df.loc[targets].delta_p_pred)[:,by_gene]
    names = [f"{held}::{p}" for p in targets]
    obs = pd.DataFrame({"perturbation":names}, index=names)
    output = run.directory/"predictions/predictions.h5ad"
    _atomic_write_h5ad(ad.AnnData(delta + control, obs=obs, var=pd.DataFrame(index=genes)),output)
    manifest = build_prediction_manifest(prediction_path=output, truth_path=raw, dataset_manifest_path=meta,
        split_manifest_path=split_path, capability="point", model_id="pie", implementation_revision=f"ArcInstitute/pie@{REV}",
        adapter_revision=repository_revision(ROOT), fold=args.fold, seed=42, environment=f"PIE uv.lock@{REV}",
        command=" ".join(cmd), minimum_cells_per_condition=50)
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest,indent=2))
    metrics = run.directory/"logs/runtime.json"
    metrics.write_text(json.dumps(dict(preflight_and_fit_seconds=fitted-start, export_seconds=time.monotonic()-fitted)))
    complete_run(run, dict(prediction=output, prediction_manifest=manifest_path, checkpoint=native/"best_auprc.ckpt",
                           native_config=native/"config.yaml", native_predictions=parquet, runtime=metrics))


if __name__ == "__main__":
    main()
