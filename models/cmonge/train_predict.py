"""Fit a fold-local full-gene AE and a single chemical conditional Monge map."""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import anndata as ad
import flax.serialization as serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
import scipy.sparse as sp
from cmonge.metrics import fitting_loss, regularizer
from cmonge.models.nn import ConditionalPerturbationNetwork
from cmonge.trainers.ae_trainer import AETrainerModule
from dotmap import DotMap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.state.context_config import model_conditions, observed_population_sizes, validation_context_pairs
from workflows.predictions import build_prediction_manifest, ordered_strings_sha256
from workflows.run_contract import begin_run, complete_run, file_checksum, repository_revision

MODEL = "cmonge-rdkit"
DATASET = "sciplex3-nine-drug-context-transfer"
REV = "AI4SCR/conditional-monge-gap@195f5cd1822e7c7de7c7ee842a7e4082992ccc04"
BATCH = 256
SEED = 42
STEPS = 10000


def fit_autoencoder(x, train_rows, out, rng):
    cfg = DotMap(dict(model=dict(hidden_dims=[512, 512], latent_dim=50, data_dim=x.shape[1],
                            seed=SEED, act_fn="gelu"),
                 optim=dict(optimizer="adamw", lr=1e-4, kwargs=dict(weight_decay=1e-5)),
                 training=dict(model_dir=str(out), n_epochs=50)))
    ae = AETrainerModule(cfg)
    for epoch in range(50):
        order = rng.permutation(train_rows)
        for start in range(0, len(order), BATCH):
            rows = order[start:start + BATCH]
            ae.state, loss = ae.train_step(ae.state, x[rows])
        if not np.isfinite(float(loss)):
            raise ValueError(f"Nonfinite AE loss at epoch {epoch}")
        if (epoch + 1) % 10 == 0:
            print(f"AE epoch {epoch + 1}, loss {float(loss):.5f}", flush=True)
    checkpoint = out / "checkpoints/autoencoder.msgpack"
    checkpoint.write_bytes(serialization.to_bytes(ae.state.params))
    params = serialization.from_bytes(ae.state.params, checkpoint.read_bytes())
    return ae.model.bind({"params": params})


def condition_vectors(table, conditions):
    vectors = {}
    for condition in conditions:
        drug, dose = condition.rsplit("::", 1)
        features = table.loc[drug].to_numpy(dtype=np.float32)
        vectors[condition] = jnp.asarray(np.append(features, np.log(float(dose.removesuffix("nM")))),
                                         dtype=jnp.float32)
    return vectors


def fit_transport(z, groups, controls, diagnostic_pairs, vectors, out, rng):
    width = len(next(iter(vectors.values())))
    network = ConditionalPerturbationNetwork(dim_hidden=[64] * 4, dim_data=50,
        dim_cond=width, dim_cond_map=(50, 1),
        context_entity_bonds=((0, width - 1), (width - 1, width)))
    schedule = optax.cosine_decay_schedule(1e-4, STEPS, alpha=0.01)
    state = network.create_train_state(jax.random.PRNGKey(SEED), optax.adamw(schedule, weight_decay=1e-5))

    def loss(params, source, target, cond):
        pred = network.apply({"params": params}, source, jnp.broadcast_to(cond, (len(source), width)), 2)
        return fitting_loss(target, pred, epsilon_fitting=1.0) + regularizer(source, pred, 1e-2, "euclidean")

    @jax.jit
    def step(state, source, target, cond):
        value, grads = jax.value_and_grad(loss)(state.params, source, target, cond)
        return state.apply_gradients(grads=grads), value

    def batch(pair, generator):
        context, condition = pair
        return (z[generator.choice(controls[context], BATCH)],
                z[generator.choice(groups[pair], BATCH)], vectors[condition])

    diagnostic_rng = np.random.default_rng(SEED)
    diagnostics = [batch(pair, diagnostic_rng) for pair in sorted(diagnostic_pairs)]
    diagnostic_loss = jax.jit(loss)
    pairs = sorted(groups)
    ckpt = out / "checkpoints/transport.msgpack"
    rows = []
    start = time.monotonic()
    for i in range(1, STEPS + 1):
        inputs = batch(pairs[rng.integers(len(pairs))], rng)
        state, train_loss = step(state, *inputs)
        train_value = float(train_loss)  # block on the OT calculation every step
        if not np.isfinite(train_value):
            raise ValueError(f"Nonfinite Monge loss at step {i}")
        if i % 100 == 0:
            score = float(np.mean([float(diagnostic_loss(state.params, *values)) for values in diagnostics]))
            if not np.isfinite(score):
                raise ValueError(f"Nonfinite Monge diagnostic loss at step {i}")
            elapsed = time.monotonic() - start
            rows.append(dict(step=i, elapsed_seconds=elapsed, train_loss=train_value, development_diagnostic_loss=score))
            print(f"OT step {i}, elapsed {elapsed:.1f}s, development diagnostic {score:.5g}", flush=True)
            if i == 200 and elapsed * (STEPS / i) > 24 * 3600:
                raise RuntimeError(f"OT alone exceeds gate: {elapsed * (STEPS / i) / 3600:.2f} GPU-hours")
    pd.DataFrame(rows).to_csv(out / "logs/transport.csv", index=False)
    ckpt.write_bytes(serialization.to_bytes(state.params))
    params = serialization.from_bytes(state.params, ckpt.read_bytes())
    return jax.jit(lambda source, cond: network.apply({"params": params}, source,
        jnp.broadcast_to(cond, (len(source), width)), 2))


def validate_model_view(raw: Path, manifest_path: Path, split_path: Path, split: dict):
    """Reject alternate exposure times, panels, and preprocessing declarations before creating a run."""
    manifest = json.loads(manifest_path.read_text())
    output = manifest["output"]
    expected = tomllib.loads((ROOT / "configs/models/cmonge-rdkit.toml").read_text())["input"]["model_view"]
    truth = ad.read_h5ad(raw, backed="r")
    try:
        problems = []
        if truth.shape != (expected["n_obs"], expected["n_vars"]):
            problems.append(f"model-view dimensions differ from the frozen {(expected['n_obs'], expected['n_vars'])} panel")
        if ordered_strings_sha256(truth.var_names) != expected["genes_sha256"]:
            problems.append("ordered gene identifiers differ from the frozen panel")
        times = pd.to_numeric(truth.obs["time"], errors="raise")
        if split["time_hours"] != expected["time_hours"] or not times.eq(expected["time_hours"]).all():
            problems.append(f"expected only {expected['time_hours']} h, found {times.value_counts(dropna=False).to_dict()}")
        if not (manifest["experiment"] == split["id"] == expected["experiment"] and
                manifest["config_sha256"] == file_checksum(split_path) == expected["experiment_sha256"]):
            problems.append("model-view provenance does not match the frozen experiment")
        if (truth.shape != (output["n_obs"], output["n_vars"]) or
                not output["sha256"] == file_checksum(raw) == expected["raw_sha256"]):
            problems.append("model-view content does not match the frozen artifact and its manifest")
        if problems:
            raise ValueError(", ".join(problems))
    finally:
        truth.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(3))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    raw = args.data_dir / "raw.h5ad"
    manifest_path = raw.with_suffix(".manifest.json")
    split_path = ROOT / "configs/experiments" / f"{DATASET}.json"
    split = json.loads(split_path.read_text())
    spec = split["folds"][args.fold]
    validate_model_view(raw, manifest_path, split_path, split)
    contract = tomllib.loads((ROOT / "configs/models/cmonge-rdkit.toml").read_text())["input"]
    if file_checksum(args.descriptors) != contract["descriptors_sha256"]:
        raise ValueError("The RDKit table differs from the frozen chemical descriptors")
    inputs = {"model_view_manifest": manifest_path, "split_manifest": split_path,
              "rdkit_features": args.descriptors, "model": ROOT / "configs/models/cmonge-rdkit.toml",
              "environment": ROOT / "models/cmonge/requirements-linux.txt"}
    handle = begin_run(args.runs_root, experiment=DATASET, model=MODEL, fold=spec["id"], seed=SEED,
        configuration={"model_view": contract["model_view"], "autoencoder_epochs": 50, "transport_steps": STEPS, "batch_size": BATCH,
                       "development_pool": "all training-context cells and held-out-context controls",
                       "checkpoint_selection": "fixed budget, final weights",
                       "diagnostic_pairs": sorted(validation_context_pairs(split, args.fold))},
        inputs=inputs, command=[sys.executable, *sys.argv], repo_root=ROOT, force=args.force)
    if handle.skipped:
        print("Skipped checksum-verified completed fold")
        return
    if jax.default_backend() != "gpu":
        raise RuntimeError("The full-fold resource probe requires a GPU")
    out = handle.directory
    start = time.monotonic()
    truth = ad.read_h5ad(raw, backed="r")
    held = spec["test_context"]
    try:
        sizes = observed_population_sizes(truth, split, args.fold)
        if len(sizes) != contract["model_view"]["evaluation_conditions"] or min(sizes.values()) < split["population_minimum_cells_per_context"]:
            raise ValueError("Unexpected frozen chemical cohort")
        obs = truth.obs
        allowed = obs.context.isin(spec["train_contexts"]) | ((obs.context == held) & (obs.model_perturbation == "control"))
        x = truth[allowed.to_numpy()].X
        var = pd.DataFrame(index=truth.var_names.copy())
        obs = obs.loc[allowed, ["context", "model_perturbation"]].reset_index(drop=True)
    finally:
        truth.file.close()
    diagnostic_pairs = validation_context_pairs(split, args.fold)
    groups = obs.groupby(["context", "model_perturbation"], observed=True).indices
    controls = {c: groups[(c, "control")] for c in split["contexts"]}
    groups = {pair: idx for pair, idx in groups.items() if pair[1] != "control"}
    point_conditions = model_conditions(split, capability="point")
    if set(groups) != {(c, p) for c in spec["train_contexts"] for p in point_conditions}:
        raise ValueError("Incomplete context-by-condition training cohort")
    train_rows = np.arange(len(obs))
    x = jnp.asarray(x.toarray() if sp.issparse(x) else x, dtype=jnp.float32)
    rng = np.random.default_rng(SEED)
    t = time.monotonic()
    ae = fit_autoencoder(x, train_rows, out, rng)
    ae_seconds = time.monotonic() - t
    t = time.monotonic()
    encode = jax.jit(lambda batch: ae.encoder(batch))
    cached = np.concatenate([np.asarray(encode(x[i:i+BATCH])) for i in range(0, len(obs), BATCH)])
    cache = out / "checkpoints/frozen-latents.npy"
    np.save(cache, cached, allow_pickle=False)
    z = jax.device_put(np.load(cache, allow_pickle=False))
    cache_seconds = time.monotonic() - t
    del x
    table = pd.read_csv(args.descriptors, index_col="drug")
    vectors = condition_vectors(table, point_conditions)
    t = time.monotonic()
    transport = fit_transport(z, groups, controls, diagnostic_pairs, vectors, out, rng)
    ot_seconds = time.monotonic() - t
    t = time.monotonic()
    decode = jax.jit(lambda batch: ae.decoder(batch))
    predictions, labels = [], []
    for condition in sorted(sizes):
        n = sizes[condition]
        sample = rng.choice(controls[held], n, replace=n > len(controls[held]))
        values = np.asarray(decode(transport(z[sample], vectors[condition])))
        predictions.append(values)
        labels.extend([f"{held}::{condition}"] * n)
    output = out / "predictions/predictions.h5ad"
    predicted = ad.AnnData(np.concatenate(predictions), obs=pd.DataFrame({"perturbation": labels},
                            index=[f"pred-{i}" for i in range(len(labels))]), var=var)
    predicted.write_h5ad(output, compression="gzip")
    manifest = build_prediction_manifest(prediction_path=output, truth_path=raw, dataset_manifest_path=manifest_path,
        split_manifest_path=split_path, capability="population", model_id=MODEL, implementation_revision=REV,
        adapter_revision=repository_revision(ROOT), fold=args.fold, seed=SEED, environment="models/cmonge/requirements-linux.txt",
        command=" ".join([sys.executable, *sys.argv]))
    archived = output.with_suffix(".manifest.json")
    archived.write_text(json.dumps(manifest, indent=2) + "\n")
    timing = dict(autoencoder_seconds=ae_seconds, cache_seconds=cache_seconds, transport_seconds=ot_seconds,
                  export_seconds=time.monotonic()-t, total_seconds=time.monotonic()-start,
                  gpu_stats=jax.devices()[0].memory_stats())
    times = out / "logs/timing.json"
    times.write_text(json.dumps(timing, indent=2) + "\n")
    complete_run(handle, {"prediction": output, "prediction_manifest": archived, "latent_cache": cache,
        "autoencoder": out / "checkpoints/autoencoder.msgpack", "transport": out / "checkpoints/transport.msgpack",
        "metrics": out / "logs/transport.csv", "timing": times}, precomputed_checksums={"prediction": manifest["artifact"]["sha256"]})
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
