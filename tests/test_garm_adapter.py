"""Regression tests for the GARM fold reader and validation selection statistic."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import pearsonr

torch = pytest.importorskip("torch")
from models.garm.train_predict import development_means, validation_correlation


def test_development_means_across_csr_blocks_exclude_heldout_expression(tmp_path):
    rng = np.random.default_rng(42)
    condition = np.resize(["ctrl", "test", "train", "val", "train"], 5207)
    values = rng.uniform(size=(len(condition), 4)).astype(np.float32)
    values[values < 0.3] = 0
    values[condition == "test"] = np.nan
    ordered_genes = ["D", "B", "A", "C"]
    table = ad.AnnData(sparse.csr_matrix(values), obs=pd.DataFrame({"condition": condition},
                       index=[f"cell-{i}" for i in range(len(values))]), var=pd.DataFrame(index=ordered_genes))
    filename = tmp_path / "view.h5ad"
    table.write_h5ad(filename)
    labels = ["val", "ctrl", "train"]
    means, counts, genes = development_means(filename, labels)
    np.testing.assert_array_equal(counts, [(condition == key).sum() for key in labels])
    np.testing.assert_allclose(means, [values[condition == key].mean(axis=0, dtype=np.float64) for key in labels])
    assert list(genes) == ordered_genes


def test_garm_selection_averages_defined_gene_wise_correlations():
    rng = np.random.default_rng(42)
    prediction, response = rng.normal(size=(2, 13, 6))
    prediction[:, 1] = 0
    response[:, 4] = 1
    expected = np.mean([pearsonr(prediction[:, i], response[:, i]).statistic for i in (0, 2, 3, 5)])
    score = validation_correlation(torch.from_numpy(prediction), torch.from_numpy(response))
    assert score == pytest.approx(expected, abs=1e-14)
