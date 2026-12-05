"""Stage the frozen Occam genetic context fold with disjoint physical role files."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from group_means import write_group_means
from prepare_fold import configure
from models.state.context_config import observed_population_sizes, validation_context_pairs
from workflows.predictions import ordered_strings_sha256
from workflows.run_contract import file_checksum

DATASET = "replogle-nadig-four-context-50-cell"
SPLIT_SHA = "ac9000d03e379a8c05fd696cfbff41e090e6b0c1044827e070fc8dd97698fe00"
GENEPT_SHA = "244495d6b4cf7f186c64e07a4cc51f6c67da16a46be9816ae6130dbbb5391711"
ESM2_SHA = "875c4597e52b1d8a61c4127567cf7065ccd08a56b6cdedcde2d3221b0cf8a98e"
RAW_SHA = "b655adbf027eb3f5934297e85f77600dea79bbffbee4ebb773cfcba45d74e87b"


def write_roles(view, split, fold, output):
    spec = split["folds"][fold]
    held = spec["test_context"]
    labels = view.obs["model_perturbation"].astype(str)
    contexts = view.obs["context"].astype(str)
    controls = labels.eq("control")
    if set(labels) != set(split["perturbations"]) | {"control"} or not np.array_equal(controls, view.obs.is_control):
        raise ValueError("Invalid frozen Track 2 perturbation or control labels")
    if not view.var_names.is_unique or view.n_vars != 6640 or len(split["perturbations"]) != 480:
        raise ValueError("Expected the frozen 480-target, 6640-gene Track 2 view")
    val_pairs = validation_context_pairs(split, fold)
    row_pairs = pd.MultiIndex.from_arrays([contexts, labels])
    is_validation = row_pairs.isin(val_pairs)
    training = (contexts.isin(spec["train_contexts"]) | controls).to_numpy() & ~is_validation
    if np.any(training & is_validation) or np.any((training | is_validation) & contexts.eq(held) & ~controls):
        raise ValueError("Invalid validation or held-out treated row in fold")
    training_pairs = set(zip(contexts[training & ~controls], labels[training & ~controls]))
    expected = {(c, p) for c in spec["train_contexts"] for p in split["perturbations"]}
    if training_pairs != expected - val_pairs or set(zip(contexts[is_validation], labels[is_validation])) != val_pairs:
        raise ValueError("Context-condition pairs differ from the frozen fold")
    var = pd.DataFrame({"gene_id": view.var_names.astype(str)}, index=view.var_names.copy())
    records = {}
    for role, mask in (("train", training), ("val", is_validation), ("inference-controls", contexts.eq(held) & controls)):
        # Inference files contain neither treated cells nor held-out batch metadata.
        obs = pd.DataFrame(index=view.obs_names[mask].copy())
        obs["cell_line"] = contexts[mask].to_numpy()
        obs["is_control"] = controls[mask].to_numpy()
        obs["target_gene"] = labels[mask].replace("control", "non-targeting").to_numpy()
        if role != "inference-controls":
            obs["batch"] = contexts[mask].to_numpy()
        x = view[np.asarray(mask)].X
        x = x.toarray() if sp.issparse(x) else np.asarray(x)
        if not np.isfinite(x).all():
            raise ValueError(f"{role} has nonfinite expression")
        path = output / f"{role}.h5ad"
        tmp = path.with_suffix(".tmp.h5ad")
        ad.AnnData(x.astype(np.float32, copy=False), obs=obs, var=var.copy()).write_h5ad(tmp)
        os.replace(tmp, path)
        records[role] = {"n_obs": len(obs), "rows_sha256": ordered_strings_sha256(obs.index),
                         "sha256": file_checksum(path)}
        del x
    sizes = observed_population_sizes(view, split, fold)
    if len(sizes) != 480 or min(sizes.values()) < 50:
        raise ValueError("Invalid sizing data")
    return {"dataset": split["id"], "fold": fold, "held_out_context": held, "roles": records,
            "gene_order_sha256": ordered_strings_sha256(view.var_names), "population_sizes": sizes,
            "validation_pairs": sorted(val_pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=range(4))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs-only", action="store_true", help="Reuse verified physical role files")
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    if split["id"] != DATASET or file_checksum(args.split) != SPLIT_SHA or file_checksum(args.view) != RAW_SHA:
        raise ValueError("Unexpected model view or split identity")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    extension_sha = file_checksum(args.graphs / "extension.json")
    roles_path = output / "roles.json"
    means = output / "cache/pert_means/train.npz"
    if args.configs_only:
        roles = json.loads(roles_path.read_text())
        if (roles["view_sha256"], roles["split_sha256"], roles["feature_extension_sha256"], roles["fold"]) != (
            RAW_SHA, SPLIT_SHA, extension_sha, args.fold
        ):
            raise ValueError("The staged fold identity has changed")
        for role, record in roles["roles"].items():
            if file_checksum(output / f"{role}.h5ad") != record["sha256"]:
                raise ValueError(f"Corrupt physical role file for {role}")
        if file_checksum(means) != roles["training_group_means_sha256"]:
            raise ValueError("Corrupt training-group means")
    else:
        view = ad.read_h5ad(args.view, backed="r")
        try:
            roles = write_roles(view, split, args.fold, output)
        finally:
            view.file.close()
        roles.update(view_sha256=RAW_SHA, split_sha256=SPLIT_SHA, feature_extension_sha256=extension_sha)
        write_group_means(output / "train.h5ad", means)
        roles["training_group_means_sha256"] = file_checksum(means)
        roles_path.write_text(json.dumps(roles, indent=2) + "\n")
    tables = [args.assets.resolve() / "assets" / name for name in (
        "genept_v2_hgnc.npz", "esm2_t33_650M_UR50D_context.npz")]
    for table, checksum in zip(tables, (GENEPT_SHA, ESM2_SHA)):
        if file_checksum(table) != checksum or json.loads(Path(str(table) + ".json").read_text())["sha256"] != checksum:
            raise ValueError(f"Unexpected frozen feature asset {table}")
    spec = split["folds"][args.fold]
    # The reference split is on perturbation names. The role hook additionally
    # filters metadata files, so that each validation gene may train in other contexts.
    for probe in (True, False):
        name = "timing" if probe else "production"
        configure(args.upstream.resolve(), args.assets.resolve(), output,
                  {"train": split["perturbations"], "val": split["validation_conditions"]}, probe)
        path = output / f"{name}.yaml"
        cfg = yaml.safe_load(path.read_text())
        cfg["paths"]["kg_graph_dir"] = str(args.graphs.resolve())
        cfg["stages"]["vcell"]["graph"]["pert_embedding_paths"] = [str(table) for table in tables]
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    split_file = output / "response-splits.json"
    occam_split = json.loads(split_file.read_text())
    occam_split["cell_lines_train"] = [*spec["train_contexts"], spec["test_context"]]
    split_file.write_text(json.dumps(occam_split, indent=2))
    print(json.dumps({k: v["n_obs"] for k, v in roles["roles"].items()}))


if __name__ == "__main__":
    main()
