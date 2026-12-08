"""Extract the two published, expression-independent GARM feature tables for Track 1."""
import argparse
import hashlib
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Figshare 29947694.v3 data.zip")
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "8ba173aaa6c4230d7ae719d4f5a8fc5a":
            raise ValueError("Unexpected Figshare archive")
    targets = json.loads(args.coverage.read_text())["final_targets"]
    if len(set(targets)) != 1352 or len(targets) != 1352:
        raise ValueError("Expected the frozen Track 1 target list")
    result = {}
    with zipfile.ZipFile(args.archive) as archive:
        for key, name, width in [("go", "gene2GO_feature_D=256.pkl", 256),
                                 ("genept", "GenePT_gene_protein_embedding_model_3_text.pickle", 3072)]:
            with archive.open("data/" + name) as stream:
                table = pickle.load(stream)
            missing = [target for target in targets if target not in table]
            if missing:
                raise ValueError(f"{key} lacks released features for {missing}")
            matrix = np.stack([np.asarray(table[target]).reshape(-1) for target in targets]).astype(np.float32)
            if matrix.shape != (len(targets), width) or not np.isfinite(matrix).all() or not matrix.any(axis=1).all():
                raise ValueError(f"Invalid {key} feature table")
            result[key] = matrix
            del table
    np.savez_compressed(args.output, targets=np.array(targets), **result)
    print("Verified", {key: value.shape for key, value in result.items()})


if __name__ == "__main__":
    main()
