"""Fit the published CellFlow context-transfer architectures on a frozen full-data fold."""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import anndata as ad
import jax
import numpy as np
import optax
import pandas as pd
from cellflow.data._dataloader import TrainSampler
from cellflow.model import CellFlow
from cellflow.utils import match_linear
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.cellflow.train_predict import _atomic_write_h5ad
from models.sams_vae_s.train_predict import context_split_masks
from models.state.context_config import control_sample_rng, observed_population_sizes
from workflows.predictions import build_prediction_manifest
from workflows.run_contract import begin_run, complete_run, file_checksum, repository_revision

PAPER = "b93f5d4e1c46b52166d025257cce4782359c362b"
LIBRARY = "0f55ba20c49bcee60da979bd5a9fb4ab16420b1e"
DATASETS = {
    "chemical": ("sciplex3-nine-drug-context-transfer", 8694,
                 "f18d5db7df17a55d1b8bac8664ee68b2cb87dff76fea1812ed1a5ee780380143"),
    "genetic": ("replogle-nadig-four-context-50-cell", 6640,
                "b655adbf027eb3f5934297e85f77600dea79bbffbee4ebb773cfcba45d74e87b"),
}
ITERATIONS = 500_000
BATCH = 1024
SEED = 42


def chemical_features(split, structures):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    if file_checksum(structures) != "7b58945a577b5a84f7da22d9ece1267d53cb6d3fe62dfdbc286ca339c2b3b79e":
        raise ValueError("Unexpected chemical structure table")
    table = pd.read_csv(structures).set_index("drug").smile
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=4, fpSize=1024)
    features = {"control": np.zeros(1024, dtype=np.float32)}
    for entry in split["drugs"]:
        key = entry["label"]
        mol = Chem.MolFromSmiles(table["TAK-901" if key == "TAK901" else key])
        features[entry["canonical_label"]] = generator.GetCountFingerprintAsNumPy(mol).astype(np.float32)
    return features


def condition_columns(labels, chemical):
    if not chemical:
        return {"gene": list(labels)}
    drug, log_dose = [], []
    for label in labels:
        if label == "control":
            drug.append("control")
            log_dose.append(0.)
        else:
            name, dose = label.rsplit("::", 1)
            drug.append(name)
            log_dose.append(np.log10(float(dose.removesuffix("nM"))))
    return {"drug": drug, "log_dose": log_dose}


def verified_genetic_features(path, targets):
    """Require a checksummed, accession-resolved row for every frozen target."""
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if (manifest["sha256"] != file_checksum(path) or manifest["model"] != "esm2_t33_650M_UR50D"
            or manifest["weights_sha256"] != "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"):
        raise ValueError("Unexpected ESM2 model weights or feature artifact")
    with np.load(path, allow_pickle=False) as archive:
        names = archive["genes"].tolist()
        vectors = archive["embeddings"]
    records = manifest["targets"]
    if (len(names) != 480 or set(names) != set(targets) or set(records) != set(targets)
            or vectors.shape != (480, 1280) or not np.isfinite(vectors).all()
            or np.any(~vectors.any(axis=1))):
        raise ValueError("Track 2 requires 480 complete, finite ESM2 target vectors")
    for target in names:
        record = records[target]
        if not record["accession"] or not record["ensembl"] or len(record["sequence_sha256"]) != 64:
            raise ValueError(f"Missing target or sequence provenance for {target}")
    return {**dict(zip(names, vectors, strict=True)), "control": np.zeros(1280, dtype=np.float32)}


def setup(raw, split, fold, chemical, structures, esm2):
    original = ad.read_h5ad(raw, backed="r")
    try:
        if chemical and not (original.obs.time.astype(float) == 24).all():
            raise ValueError("Unexpected exposure duration")
        sizes = observed_population_sizes(original, split, fold)
        train, valid = context_split_masks(original, split, fold)
        permitted = original[train | valid].to_memory()
    finally:
        original.file.close()
    obs = permitted.obs[["context", "model_perturbation"]].copy()
    obs["control"] = obs.model_perturbation.astype(str) == "control"
    for column, values in condition_columns(obs.model_perturbation.astype(str), chemical).items():
        obs[column] = values
    context_features = {}
    for context in obs.context.unique():
        keep = (obs.control & (obs.context == context)).to_numpy()
        context_features[str(context)] = np.asarray(permitted.X[keep].mean(axis=0)).ravel().astype(np.float32)
    # ARPACK supports centered sparse PCA without a dense cells-by-genes copy.
    pca = PCA(n_components=100, svd_solver="arpack", random_state=SEED)
    values = np.asarray(pca.fit_transform(permitted.X), dtype=np.float32)
    view = ad.AnnData(X=values, obs=obs)
    view.uns["control_profiles"] = context_features
    if chemical:
        view.uns["morgan_counts"] = chemical_features(split, structures)
    else:
        view.uns["esm2"] = verified_genetic_features(esm2, split["perturbations"])
    # The unseen context has controls for prediction and no permitted target
    # distribution to sample during OT training.
    training = view[view.obs.context != split["folds"][fold]["test_context"]].copy()
    model = CellFlow(training, solver="otfm")
    model.prepare_data(sample_rep="X", control_key="control",
        perturbation_covariates={"drugs": ("drug",), "dose": ("log_dose",)} if chemical else {"gene": ("gene",)},
        perturbation_covariate_reps={"drugs": "morgan_counts"} if chemical else {"gene": "esm2"},
        sample_covariates=["context"], sample_covariate_reps={"context": "control_profiles"},
        split_covariates=["context"], max_combination_length=1)
    return model, view, sizes, pca, permitted.var.copy()


def prepare_model(model, chemical):
    def mlp(width, dropout):
        return [{"layer_type": "mlp", "dims": (width, width), "dropout_rate": dropout}]

    before = ({"drugs": mlp(1024, .5), "dose": mlp(256, 0), "context": mlp(1024, .2)}
              if chemical else {"gene": mlp(512, .5), "context": mlp(512, .5)})
    model.prepare_model(condition_mode="deterministic", regularization=0.,
        condition_embedding_dim=1024 if chemical else 256, cond_output_dropout=.9 if chemical else .5,
        pooling="attention_token", layers_before_pool=before,
        layers_after_pool=mlp(1024, .2) if chemical else mlp(512, 0), time_freqs=1024,
        time_encoder_dims=[2048 if chemical else 1024]*3, time_encoder_dropout=0.,
        hidden_dims=[4096 if chemical else 2048]*3, hidden_dropout=0.,
        decoder_dims=[4096]*3, decoder_dropout=.2, conditioning="concatenation",
        probability_path={"constant_noise": 1.},
        match_fn=functools.partial(match_linear, epsilon=1. if chemical else .5, scale_cost="mean",
                                   tau_a=1., tau_b=1. if chemical else .98),
        optimizer=optax.MultiSteps(optax.adam(5e-5), 20 if chemical else 50),
        linear_projection_before_concatenation=False, layer_norm_before_concatenation=False, seed=SEED)


def fit(model, iterations):
    # The library trainer hardcodes sampling seeds to zero. Use the same native
    # sampler and optimizer step with the benchmark's seed and no outcome callbacks.
    sampler = TrainSampler(data=model.train_data, batch_size=BATCH)
    solver = model.trainer.solver
    numpy_rng = np.random.default_rng(SEED)
    key = jax.random.PRNGKey(SEED)
    warmup = 8
    for step in range(iterations):
        if step == warmup:
            started = time.monotonic()
        key, subkey = jax.random.split(key)
        loss = float(solver.step_fn(subkey, sampler.sample(numpy_rng)))
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        if (step + 1) % 5000 == 0:
            print("Minibatch", step+1, "loss", loss, flush=True)
    solver.is_trained = True
    model._solver = solver
    return (time.monotonic() - started) / (iterations - warmup)


def export(model, view, held, sizes, pca, genes, chemical):
    positions = np.flatnonzero(view.obs.control & (view.obs.context == held))
    batch = max(sizes.values())
    values, labels = [], []
    for target, n_cells in sorted(sizes.items()):
        selected = control_sample_rng(SEED, held, target).choice(positions, batch, replace=batch > len(positions))
        # Equal traced shape prevents separate ODE solver compilation for every group size.
        conditions = pd.DataFrame({"condition": [target], "context": [held], "control": [False],
                                   **condition_columns([target], chemical)})
        predicted = model.predict(adata=view[selected].copy(), sample_rep="X", condition_id_key="condition",
                                  covariate_data=conditions)
        pcs = np.asarray(predicted[target]).reshape((batch, 100))[:n_cells]
        values.append(pca.inverse_transform(pcs).astype(np.float32))
        labels.extend([held + "::" + target] * n_cells)
    obs = pd.DataFrame({"perturbation": labels}, index=[f"cellflow-{i}" for i in range(len(labels))])
    return ad.AnnData(np.vstack(values), obs=obs, var=genes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=DATASETS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--structures", type=Path)
    parser.add_argument("--esm2", type=Path, help="Track 2 ESM2 NPZ with accession and sequence-hash manifest")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    dataset, n_vars, digest = DATASETS[args.track]
    chemical = args.track == "chemical"
    raw = ROOT / "models/data" / dataset / "raw.h5ad"
    meta = raw.with_suffix(".manifest.json")
    split_path = ROOT / "configs/experiments" / (dataset + ".json")
    split = json.loads(split_path.read_text())
    spec = split["folds"][args.fold]
    inputs = {"view_manifest": meta, "split": split_path, "adapter": Path(__file__)}
    if chemical:
        inputs["structures"] = args.structures
    elif args.esm2 is None:
        parser.error("Genetic context transfer requires a verified 480-target --esm2 table")
    else:
        inputs.update(esm2=args.esm2, esm2_manifest=args.esm2.with_suffix(".manifest.json"))
    config = dict(library=LIBRARY, recipe=PAPER, architecture="declared YAML layers", batch=BATCH,
                  iterations=ITERATIONS, context_features="mean untreated log expression",
                  perturbation_features="radius-4 Morgan counts and log10 dose" if chemical else "ESM2-650M",
                  timing_only=args.timing_only)
    command = [sys.executable, *sys.argv]
    root = args.runs_root/"timing" if args.timing_only else args.runs_root
    handle = begin_run(root, experiment=dataset, model="cellflow", fold=spec["id"], seed=SEED,
                       configuration=config, inputs=inputs, command=command, repo_root=ROOT)
    if handle.skipped:
        print("Verified completed fold", flush=True)
        return
    if file_checksum(raw) != digest or jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise ValueError("Expected the frozen expression view and one GPU")
    started = time.monotonic()
    model, view, sizes, pca, genes = setup(raw, split, args.fold, chemical, args.structures, args.esm2)
    if len(genes) != n_vars or len(sizes) != (33 if chemical else 480):
        raise ValueError("Frozen experiment coverage mismatch")
    prepare_model(model, chemical)
    iterations = 108 if args.timing_only else ITERATIONS
    per_step = fit(model, iterations)
    print("Synchronized seconds per minibatch", per_step, flush=True)
    ckpts = handle.directory / "checkpoints"
    model.save(str(ckpts), file_prefix="cellflow", overwrite=True)
    basis = ckpts / "pca.npz"
    np.savez(basis, mean=pca.mean_, components=pca.components_, genes=genes.index.to_numpy(dtype=str))
    prediction = export(model, view, spec["test_context"], sizes, pca, genes, chemical)
    output = handle.directory / "predictions/predictions.h5ad"
    _atomic_write_h5ad(prediction, output)
    manifest = build_prediction_manifest(prediction_path=output, truth_path=raw, dataset_manifest_path=meta,
        split_manifest_path=split_path, capability="population", model_id="cellflow",
        implementation_revision=f"theislab/CellFlow@{LIBRARY}", adapter_revision=repository_revision(ROOT),
        fold=args.fold, seed=SEED, environment="models/pixi.lock#cellflow + rdkit==2025.9.3",
        command=" ".join(command), minimum_cells_per_condition=50)
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    elapsed = time.monotonic()-started
    runtime = handle.directory / "logs/runtime.json"
    runtime.write_text(json.dumps(dict(iterations_measured=iterations, seconds_per_step=per_step, seconds=elapsed,
        projected_gpu_hours=(elapsed+(ITERATIONS-iterations)*per_step)/3600), indent=2)+"\n")
    complete_run(handle, dict(prediction=output, prediction_manifest=manifest_path, runtime=runtime,
                              checkpoint=ckpts/"cellflow_CellFlow.pkl", pca=basis))


if __name__ == "__main__":
    main()
