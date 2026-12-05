"""Write Occam's delta-loss targets from the fold training view on its existing scale."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np


def write_group_means(path: Path, destination: Path) -> None:
    data = ad.read_h5ad(path, backed="r")
    try:
        labels = data.obs["target_gene"].astype(str).to_numpy(copy=True)
        contexts = data.obs["cell_line"].astype(str).to_numpy()
        labels[data.obs["is_control"].astype(bool).to_numpy()] = "__CTRL__"
        keys, group = np.unique([f"{c}|{p}" for c, p in zip(contexts, labels)], return_inverse=True)
        counts = np.bincount(group)
        sums = np.zeros((len(keys), data.n_vars), dtype=np.float64)
        for start in range(0, data.n_obs, 1024):
            chunk = data.X[start:start + 1024]
            ids = group[start:start + len(chunk)]
            order = np.argsort(ids, kind="stable")
            values, first = np.unique(ids[order], return_index=True)
            sums[values] += np.add.reduceat(chunk[order], first, axis=0, dtype=np.float64)
        means = (sums / counts[:, None]).astype(np.float32)
        if not np.isfinite(means).all():
            raise ValueError("Nonfinite fold-local mean")
        controls = np.array([label.endswith("|__CTRL__") for label in keys])
        ctrl_keys = [key.split("|", 1)[0] for key in keys[controls]]
        ctrl_row = {c: i for i, c in enumerate(ctrl_keys)}
        lines = [ctrl_row[key.split("|", 1)[0]] for key in keys[~controls]]
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez(destination, keys=keys[~controls], means=means[~controls],
                 n_cells=counts[~controls], group_line=np.array(lines),
                 ctrl_keys=np.array(ctrl_keys), ctrl_means=means[controls],
                 gene_mask=np.ones(data.n_vars, dtype=bool))
    finally:
        data.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("npz", type=Path)
    args = parser.parse_args()
    write_group_means(args.train, args.npz)
