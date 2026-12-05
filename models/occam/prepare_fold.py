"""Prepare the published Occam training stages from a frozen K562 fold."""
import argparse
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

from group_means import write_group_means
from feature_tables import checksum


def prepare(view, fold, output):
    labels = view.obs["perturbation"].astype(str)
    targets = [name for partition in ("train", "val", "test") for name in fold[partition]]
    if len(set(targets)) != 1352 or len(targets) != 1352 or view.n_vars != 8563:
        raise ValueError("Expected the frozen 1,352-target, 8,563-gene K562 fold")
    if not view.var_names.is_unique or set(labels) != set(targets) | {"control"}:
        raise ValueError("Unexpected gene or condition vocabulary")
    genes = pd.DataFrame({"gene_id": view.var_names.astype(str)}, index=view.var_names)
    # The upstream chunked loader expects dense X. Write only permitted cells to
    # each input file, retaining every column in the frozen expression space.
    for partition in ("train", "val"):
        selected = labels.isin(fold[partition])
        if partition == "train":
            selected |= labels.eq("control")
        obs = view.obs.loc[selected, ["batch"]].copy()
        obs["cell_line"] = "K562"
        obs["is_control"] = labels[selected].eq("control")
        obs["target_gene"] = labels[selected].replace("control", "non-targeting")
        matrix = view[selected.to_numpy()].X
        array = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
        data = ad.AnnData(X=array.astype(np.float32, copy=False), obs=obs, var=genes)
        temporary = output / f".{partition}.h5ad"
        data.write_h5ad(temporary)
        os.replace(temporary, output / f"{partition}.h5ad")
    write_inference_inputs(view, fold, output)


def write_inference_inputs(view, fold, output):
    labels = view.obs.perturbation.astype(str)
    mask = labels.eq("control").to_numpy()
    controls = view[mask].to_memory()
    obs = pd.DataFrame({"is_control": True}, index=controls.obs_names.copy())
    var = pd.DataFrame(index=controls.var_names.copy())
    data = ad.AnnData(controls.X, obs=obs, var=var)
    temporary = output / ".inference-controls.h5ad"
    data.write_h5ad(temporary)
    os.replace(temporary, output / "inference-controls.h5ad")
    counts = labels.value_counts()
    sizes = {g: int(counts[g]) for g in fold["test"]}
    (output / "roles.json").write_text(json.dumps({"population_sizes": sizes}, indent=2) + "\n")


def configure(upstream, assets, output, fold, probe, esm2="esm2_t33_650M_UR50D_uniprot.npz"):
    rep = yaml.safe_load((upstream / "configs/representation.yaml").read_text())
    vc = yaml.safe_load((upstream / "configs/virtual_cell.yaml").read_text())
    rep["run"]["root"] = str(output)
    rep["name"] = "timing" if probe else "production"
    rep["data"].update(train=str(output / "train.h5ad"), val=str(output / "val.h5ad"),
                       train_gene_col="gene_id", val_gene_col="gene_id")
    stages = rep["stages"]
    stages["pretrain"]["data"].update(skip_normalize=True, skip_log1p=True,
                                      data_mode="optim", target_sum=10000.0)
    stages["finetune"]["runtime"]["data_mode"] = "optim"
    stages["decoder"]["data"].update(data_mode="optim", train_gene_col="gene_id",
                                      eval_gene_col="gene_id")
    stages["decoder"]["encoder"].update(skip_normalize=True, skip_log1p=True)
    rep["paths"] = {"kg_graph_dir": str(assets / "graphs")}
    stages["vcell"] = vc["stages"]["vcell"]
    stages["vcell"]["init_from"] = "${stages.decoder.artifacts.best_decoder}"
    stages["vcell"]["data"].update(paths=[str(output / "train.h5ad"), str(output / "val.h5ad")],
                                    target_sum=10000.0)
    stages["vcell"]["graph"]["pert_embedding_paths"] = [
        str(assets / "assets" / filename)
        for filename in ("genept_v2_hgnc.npz", esm2)
    ]
    # No held-out expression is available to the trainer, including its
    # optional final test pass. Export is a separate control-only operation.
    split = dict(train=fold["train"], val=fold["val"], test_unseen_pert=[],
                 test_unseen_cell=[], cell_lines_train=["K562"], cell_lines_test=[])
    split_path = output / "response-splits.json"
    split_path.write_text(json.dumps(split, indent=2))
    stages["vcell"]["split"]["json"] = str(split_path)
    rep["run"]["stages"].append("vcell")
    if probe:
        for stage in rep["run"]["stages"]:
            stages[stage]["optim"]["epochs"] = 1
    (output / (rep["name"] + ".yaml")).write_text(yaml.safe_dump(rep, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs-only", action="store_true")
    args = parser.parse_args()
    raw_digest, split_digest = checksum(args.view), checksum(args.split)
    if raw_digest != "673ed91b5ad7bd04b16422a1273ed2e095d5670acefa130c414df9efdc97b70a":
        raise ValueError("Unexpected frozen K562 model view")
    if split_digest != "b7ffe1eeccff636a61a59974fe8b7f17c09c038470cf92c3c525395eba04015f":
        raise ValueError("Unexpected frozen K562 split manifest")
    fold = json.loads(args.split.read_text())["folds"][args.fold]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.configs_only:
        view = ad.read_h5ad(args.view, backed="r")
        try:
            prepare(view, fold, output)
        finally:
            view.file.close()
        write_group_means(output / "train.h5ad", output / "cache/pert_means/train.npz")
    if (output / "roles.json").exists():
        roles = json.loads((output / "roles.json").read_text())
        if set(roles["population_sizes"]) != set(fold["test"]):
            raise ValueError("Existing prepared data belongs to a different fold")
        roles.update(dataset="replogle-weissman-2022-k562-essential", fold=args.fold,
                     view_sha256=raw_digest, split_sha256=split_digest)
        (output / "roles.json").write_text(json.dumps(roles, indent=2) + "\n")
    for probe in (True, False):
        configure(args.upstream.resolve(), args.assets.resolve(), output, fold, probe,
                  esm2="esm2_t33_650M_UR50D_track1.npz")


if __name__ == "__main__":
    main()
