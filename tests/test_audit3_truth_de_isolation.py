"""Audit F-1 (2026-12-11): truth-side per-condition DE rankings must not reach model views.

Two guards:
1. No model adapter references the embedded DE payload key.
2. The context preparation drops the payload from the AnnData before the model-facing
   h5ad views are written (it survives only in the ``*.gene-panel-de.tsv`` sidecar).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_KEY = "gene_panel_de_by_condition"
ALLOWED = {ROOT / "models" / "data" / "prepare_context.py"}


def _load_prepare_context():
    path = ROOT / "models" / "data" / "prepare_context.py"
    spec = importlib.util.spec_from_file_location("prepare_context_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_adapter_reads_truth_de_payload():
    offenders = []
    for path in (ROOT / "models").rglob("*.py"):
        if "__pycache__" in path.parts or path in ALLOWED:
            continue
        if FORBIDDEN_KEY in path.read_text(errors="ignore"):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"model code must not read {FORBIDDEN_KEY!r}: {offenders}"


def test_gene_panel_metadata_strips_payload(tmp_path):
    module = _load_prepare_context()
    genes = [f"G{i}" for i in range(6)]
    result = ad.AnnData(
        X=np.zeros((2, len(genes)), dtype=np.float32),
        obs=pd.DataFrame(index=["c0", "c1"]),
        var=pd.DataFrame(
            {
                "gene_panel_hvg": [True, True, False, False, True, False],
                "gene_panel_de": [False, True, True, False, False, False],
                "gene_panel_selected": [True, True, True, False, True, False],
            },
            index=genes,
        ),
    )
    result.uns["gene_panel"] = {"differential_expression": {"method": "t-test"}}
    result.uns[FORBIDDEN_KEY] = {"drugA::10nM": ["G1", "G2"]}
    output = tmp_path / "raw.h5ad"

    metadata = module._write_gene_panel_metadata(output, result, {"drugs": ["drugA"]})

    assert FORBIDDEN_KEY not in result.uns, "payload must be stripped before the h5ad views are written"
    assert (tmp_path / "raw.gene-panel-de.tsv").is_file()
    assert metadata["differential_expression"]["assignments"]["n_rows"] == 2


def test_payload_strip_happens_before_views_are_written():
    source = (ROOT / "models" / "data" / "prepare_context.py").read_text()
    metadata_call = source.index("_write_gene_panel_metadata(args.output")
    first_view_write = source.index("_atomic_write_h5ad(result, args.output)")
    if metadata_call > first_view_write:
        pytest.fail("_write_gene_panel_metadata must run before the model-facing h5ad is written")
