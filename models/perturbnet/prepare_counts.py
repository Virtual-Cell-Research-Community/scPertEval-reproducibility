"""Align raw counts to the frozen Track 1 axes and cache only a fold's development cells."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = json.loads((args.view.parent / "split_manifest.json").read_text())["folds"][args.fold]
    conditions = ["ctrl", *[g + "+ctrl" for g in spec["train"] + spec["val"]]]
    with h5py.File(args.source) as source, h5py.File(args.view) as view:
        genes = source["var/gene_name"][:]
        if len(genes) != 8563 or not np.array_equal(genes, view["var/gene_name"][:]):
            raise ValueError("Count gene order differs from frozen view")
        barcodes = source["obs/cell_barcode"][:]
        index = {x: i for i, x in enumerate(barcodes)}
        frozen = view["obs/cell_barcode"][:]
        if len(index) != len(barcodes) or len(set(frozen)) != 198346:
            raise ValueError("Unexpected or ambiguous cell axis")
        col = view["obs/condition"]
        labels = col["categories"].asstr()[:][col["codes"][:]]
        keep = np.isin(labels, conditions)
        indices = np.array([index[b] for b in frozen[keep]])
        order = np.argsort(indices)
        ix = indices[order]
        cache = np.lib.format.open_memmap(args.output/"counts.tmp.npy", mode="w+", dtype="uint16",
                                          shape=(len(ix), len(genes)))
        matrix = source["X"]
        for start in range(0, matrix.shape[0], 1024):
            end = min(start + 1024, matrix.shape[0])
            lo, hi = ix.searchsorted([start, end])
            if lo == hi:
                continue
            block = matrix[start:end][ix[lo:hi]-start]
            if not (np.isfinite(block).all() and (block >= 0).all() and
                    (block <= 65535).all() and (block == np.floor(block)).all()):
                raise ValueError("Invalid count values")
            cache[lo:hi] = block
        cache.flush()
        # Verify the original log1p-normalized scale using matched, permitted cells.
        rng = np.random.default_rng(42)
        loc = np.sort(rng.choice(len(ix), 32, replace=False))
        frozen_rows = np.flatnonzero(keep)[order][loc]
        got = np.asarray(cache[loc], dtype=np.float64)
        got = np.log1p(10000 * got / got.sum(axis=1, keepdims=True))
        for row, expected in zip(frozen_rows, got):
            a, b = view["X/indptr"][row:row+2]
            readback = np.zeros(len(genes))
            readback[view["X/indices"][a:b]] = view["X/data"][a:b]
            np.testing.assert_allclose(readback, expected, atol=2e-5, rtol=2e-5)
        np.save(args.output/"conditions.npy", labels[keep][order].astype(str))
        (args.output/"counts.tmp.npy").replace(args.output/"counts.npy")
        print("Verified development count matrix", cache.shape, "held-out targets",len(spec["test"]),flush=True)


if __name__ == "__main__":
    main()
