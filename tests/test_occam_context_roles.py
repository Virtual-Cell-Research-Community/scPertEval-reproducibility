"""Regression checks for repeated target labels in a leave-context-out Occam fold."""
from types import SimpleNamespace

import numpy as np
import pytest

from models.occam.train_context_stage import check_context_roles, role_file


def metadata(path, pairs):
    return SimpleNamespace(
        path=str(path), n_obs=len(pairs), gene_mask=np.full(2, True),
        obs_cell_lines=[context for context, _ in pairs],
        pert_gene_names=[gene for _, gene in pairs],
        is_control=[gene == "non-targeting" for _, gene in pairs],
    )


def test_response_files_distinguish_same_target_across_contexts(tmp_path):
    train = metadata(tmp_path / "train.h5ad", [("A", "non-targeting"), ("B", "X"), ("C", "non-targeting")])
    val = metadata(tmp_path / "val.h5ad", [("A", "X")])
    roles = {"held_out_context": "C", "validation_pairs": [["A", "X"]],
             "roles": {"train": {"n_obs": 3}, "val": {"n_obs": 1}}}
    check_context_roles([train, val], tmp_path, roles)
    assert role_file([val, train], tmp_path, "train") == [train]
    for forbidden_context in ("A", "C"):
        train.obs_cell_lines[1] = forbidden_context
        with pytest.raises(ValueError, match="Disallowed treated"):
            check_context_roles([train, val], tmp_path, roles)
    with pytest.raises(ValueError, match="Unexpected expression file"):
        role_file([val, metadata(tmp_path / "inference-controls.h5ad", [])], tmp_path, "train")
