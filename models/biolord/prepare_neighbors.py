"""Build the published top-21 GO-neighbor representation for the frozen genetic panel."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["coverage", "edges", "vocabulary", "output"]:
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    targets = json.loads(args.coverage.read_text())["final_targets"]
    with args.vocabulary.open("rb") as stream:
        vocabulary = list(pickle.load(stream))
    pieces = []
    for frame in pd.read_csv(args.edges, chunksize=500000):
        selected = frame[frame.target.isin(targets)]
        if len(selected):
            pieces.append(selected)
    edges = pd.concat(pieces, ignore_index=True)
    top = edges.groupby("target", sort=False).importance.nlargest(21)
    filtered = edges.loc[top.index.get_level_values(1)]
    filtered = filtered[filtered.source.isin(vocabulary)]
    table = filtered.pivot(index="target", columns="source", values="importance")
    included = [key for key in vocabulary if key in table.columns]
    table = table.reindex(index=targets, columns=included).fillna(0)
    values = table.to_numpy(dtype=np.float32)
    missing = table.index[~values.any(axis=1)].tolist()
    if missing or not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid frozen GO features: {missing}")
    hashes = {}
    for key in ["coverage", "edges", "vocabulary"]:
        digest = hashlib.sha256()
        with getattr(args, key).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[key] = digest.hexdigest()
    np.savez_compressed(args.output, targets=np.array(targets), source_genes=np.array(included),
                        weights=values, input_hashes=json.dumps(hashes))
    print("Nonempty target rows and retained columns", values.shape)

if __name__ == "__main__":
    main()
