"""Build fold-local PIE labels and controls from the two frozen genetic views."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.state.context_config import validation_context_pairs
from workflows.run_contract import file_checksum

DATASET = "replogle-nadig-four-context-50-cell"
DIGESTS = {"counts": "cd51dc2ad98bf73e73eb45ee08bf1a73072197f1c14bce7edafd6256a69888a8",
           "raw": "b655adbf027eb3f5934297e85f77600dea79bbffbee4ebb773cfcba45d74e87b"}


CONTEXT = {"replogle-weissman-2022-k562-essential": "k562", "replogle-weissman-2022-rpe1": "rpe1",
           "nadig-oconner-2024-hepg2": "hepg2", "nadig-oconner-2024-jurkat": "jurkat"}


def export_view(view, mask, path):
    subset = view[mask]
    labels = subset.obs.model_perturbation.astype(str).replace("control", "non-targeting")
    obs = pd.DataFrame({"gene": labels, "target_gene": labels,
                        "cell_line": subset.obs.context.astype(str).map(CONTEXT),
                        "gene_id": subset.obs.target_gene_ensembl.astype(str)}, index=subset.obs_names)
    ad.AnnData(subset.X, obs=obs, var=pd.DataFrame(index=view.var_names)).write_h5ad(path)


def prepare(fold, dest, pie):
    dest.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "configs/experiments" / (DATASET + ".json")).read_text())
    spec = split["folds"][fold]
    val_pairs = validation_context_pairs(split, fold)
    for name in ("counts", "raw"):
        path = ROOT / "models/data" / DATASET / (name + ".h5ad")
        if file_checksum(path) != DIGESTS[name]:
            raise ValueError(f"Incorrect frozen {name} view")
        view = ad.read_h5ad(path, backed="r")
        try:
            if view.shape != (201043, 6640):
                raise ValueError("Unexpected gene or cell count")
            labels, contexts = view.obs.model_perturbation.astype(str), view.obs.context.astype(str)
            ctrl = labels == "control"
            if name == "raw":
                (dest / "genes.txt").write_text("\n".join(view.var_names) + "\n")
                held = spec["test_context"]
                export_view(view, (ctrl & (contexts == held)).to_numpy(), dest / "query-controls.h5ad")
                targets = sorted(set(labels[contexts.isin(spec["train_contexts"])]) - {"control"})
                if len(targets) != 480:
                    raise ValueError("Invalid training target vocabulary")
                (dest / "query.json").write_text(json.dumps({f"replogle.{CONTEXT[held]}": targets}))
            training, validation = {}, {}
            for context in spec["train_contexts"]:
                local = contexts == context
                val = sorted(t for c, t in val_pairs if c == context)
                all_targets = set(labels[local & ~ctrl])
                training[f"replogle.{CONTEXT[context]}"] = sorted(all_targets - set(val))
                validation[f"replogle.{CONTEXT[context]}"] = val
                if name == "raw":
                    export_view(view, local.to_numpy(), dest / f"expression-{context}.h5ad")
                else:
                    for part, selected in (("train", ~labels.isin(val)), ("val", labels.isin(val))):
                        if part == "val" and not val:
                            continue
                        export_view(view, (local & (ctrl | selected)).to_numpy(), dest / f"{part}-{CONTEXT[context]}.h5ad")
        finally:
            view.file.close()
    for part, sets in (("train", training), ("val", validation)):
        (dest / (part + ".json")).write_text(json.dumps({k:v for k,v in sets.items() if v}))
        files = sorted(dest.glob(part + "-*.h5ad"))
        for path in files:
            subprocess.run([pie, "process", "dataset=replogle", f"input={path}", "normalize.enabled=false",
                            f"de.output_dir={dest / ('de-' + part)}", "overwrite=true"], check=True)
    package(spec, dest, pie)


def package(spec, dest, pie):
    """Package verified training and validation DE outputs and marginal query controls."""
    labels_dir = dest / "labels"
    labels_dir.mkdir(exist_ok=True)
    for context in spec["train_contexts"]:
        paths = [dest / ("de-" + s) / (CONTEXT[context] + ".parquet") for s in ("train", "val")]
        table = pd.concat([pd.read_parquet(p) for p in paths if p.exists()])
        native = CONTEXT[context]
        expected = set()
        for part in ("train", "val"):
            frozen = json.loads((dest / (part + ".json")).read_text())
            expected.update(frozen.get(f"replogle.{native}", []))
        if set(table.target) != expected:
            raise ValueError(f"{native}: diagnostic and training labels do not cover the frozen targets")
        if table.duplicated(["target", "feature"]).any():
            raise ValueError("Training and validation label rows overlap")
        table.to_parquet(labels_dir / (CONTEXT[context] + ".parquet"), index=False)
    args = ["dataset=replogle", "obs.context_map=null", "label_format=pie_process", f"genes={dest / 'genes.txt'}", "overwrite=true"]
    subprocess.run([pie, "prep", *args, f"labels={labels_dir}/*.parquet", f"h5ad={dest}/expression-*.h5ad",
                    f"output_dir={dest}/development"], check=True)
    subprocess.run([pie, "prep", *args, "controls_only=true", f"h5ad={dest}/query-controls.h5ad",
                    f"output_dir={dest}/query-controls"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", required=True, choices=range(4), type=int)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--pie", required=True, type=Path)
    p.add_argument("--from-labels", action="store_true", help="Resume at packaging after all native DE stages")
    a = p.parse_args()
    if a.from_labels:
        experiment = json.loads((ROOT / "configs/experiments" / (DATASET + ".json")).read_text())
        package(experiment["folds"][a.fold], a.output.resolve(), a.pie.resolve())
    else:
        prepare(a.fold, a.output.resolve(), a.pie.resolve())
