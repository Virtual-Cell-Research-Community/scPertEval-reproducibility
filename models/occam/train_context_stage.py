"""Restrict the upstream response trainer and validation loader to their own fold files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def role_file(metas, folder, role):
    expected = {folder / "train.h5ad", folder / "val.h5ad"}
    if {Path(meta.path).resolve() for meta in metas} != expected or len(metas) != len(expected):
        raise ValueError("Unexpected expression file supplied to Occam response training")
    return [meta for meta in metas if Path(meta.path).resolve() == folder / (role + ".h5ad")]


def check_context_roles(metas, folder, roles):
    reserved = {tuple(pair) for pair in roles["validation_pairs"]}
    for role in ("train", "val"):
        meta, = role_file(metas, folder, role)
        if meta.n_obs != roles["roles"][role]["n_obs"] or not bool(meta.gene_mask.all()):
            raise ValueError("Occam metadata omitted fold rows or output genes")
        mask = ~np.asarray(meta.is_control, dtype=bool)
        pairs = set(zip(np.asarray(meta.obs_cell_lines)[mask], np.asarray(meta.pert_gene_names)[mask]))
        if role == "val" and (pairs != reserved or not mask.all()):
            raise ValueError("Unexpected validation context-condition pairs")
        if role == "train" and (pairs.intersection(reserved)
                               or any(c == roles["held_out_context"] for c, _ in pairs)):
            raise ValueError("Disallowed treated cells in response training")


def main():
    from train_stage import main as run_stage

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    args, _ = parser.parse_known_args()
    if args.stage != "vcell":
        run_stage()
        return

    from occam.vcell import pipeline

    folder = args.config.resolve().parent
    roles = json.loads((folder / "roles.json").read_text())
    stream = pipeline.VirtualCellTrainer._build_stream_v2
    eval_dataset = pipeline.build_eval_dataset

    def train_stream(instance, config, file_metas, control_matcher, train_perts, train_cell_lines, extra):
        check_context_roles(file_metas, folder, roles)
        train = role_file(file_metas, folder, "train")
        for entries in control_matcher.pending_pools.values():
            if any(meta is not train[0] for meta, _ in entries):
                raise ValueError("Response control pool contains cells outside the training file")
        return stream(instance, config, train, control_matcher, train_perts, train_cell_lines, extra)

    def validation_dataset(**kwargs):
        # Upstream also calls this loader with *all* training targets for its
        # optional training-set baseline. The two target sets overlap by design.
        targets = set(kwargs["split_pert_names"])
        if targets == {target for _, target in roles["validation_pairs"]}:
            role = "val"
        elif targets == set(roles["population_sizes"]):
            role = "train"
        else:
            raise ValueError("Unexpected split supplied to the response evaluation loader")
        meta, = role_file(kwargs["file_metas"], folder, role)
        kwargs["file_metas"] = [meta]
        dataset = eval_dataset(**kwargs)
        if len(dataset) != int((~np.asarray(meta.is_control, dtype=bool)).sum()):
            raise ValueError(f"The response {role} loader omitted treated cells")
        return dataset

    with patch.object(pipeline.VirtualCellTrainer, "_build_stream_v2", train_stream), \
         patch.object(pipeline, "build_eval_dataset", validation_dataset):
        run_stage()


if __name__ == "__main__":
    main()
