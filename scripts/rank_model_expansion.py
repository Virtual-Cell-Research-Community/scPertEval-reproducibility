"""Recompute the atlas sensitivity analysis for a track after a candidate passes every fold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyses.ranking_sensitivity.atlas_analysis import analyse
from analyses.ranking_sensitivity.engine import expected_scperteval_revision
from scripts.evaluate_atlas_production_benchmark import EXPANSION_CANDIDATES, _evaluator_sha256, tracks
from workflows.preparation_utils import file_checksum


def assemble_panel(track, model_roots, staging):
    """Require the complete frozen folds and matching data/evaluator identities before joining."""
    expected_inputs = {
        "evaluator_sha256": _evaluator_sha256(ROOT),
        "scperteval_revision": expected_scperteval_revision(ROOT),
        "eligible_families_sha256": file_checksum(ROOT / "configs/evaluation/atlas-protocol-eligibility.csv"),
        "task_protocol_manifest_sha256": file_checksum(ROOT / "configs/evaluation/atlas-task-protocol-manifest.csv"),
        "split_manifest_sha256": file_checksum(track.split_manifest),
        "experiment_manifest_sha256": file_checksum(track.experiment_manifest),
    }
    sources = {}
    for model, detail_root in model_roots.items():
        bundles = {}
        for fold in track.fold_ids:
            source = detail_root / track.task / model / fold / "seed-42.csv"
            record = json.loads(source.with_suffix(".complete.json").read_text())
            if (record["task"], record["model"], record["fold"], record["training_seed"]) != (track.task, model, fold, 42):
                raise ValueError(f"Incorrect score identity: {source}")
            if record["status"] != "complete" or record["output_sha256"] != file_checksum(source):
                raise ValueError(f"Incomplete or changed score table: {source}")
            for key, value in expected_inputs.items():
                if record["inputs"][key] != value:
                    raise ValueError(f"Incompatible {key}: {source}")
            bundles[fold] = record["output_sha256"]
            target = staging / track.task / model / fold
            target.mkdir(parents=True, exist_ok=True)
            for artifact in (source, source.with_suffix(".complete.json")):
                link = target / artifact.name
                if not link.is_symlink():
                    link.symlink_to(artifact.resolve())
                if link.resolve() != artifact.resolve():
                    raise ValueError(f"Stale staged artifact: {link}")
        sources[model] = bundles
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=EXPANSION_CANDIDATES, required=True)
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--baseline-details", type=Path, required=True)
    parser.add_argument("--candidate-details", type=Path, required=True)
    parser.add_argument("--coverage-root", type=Path, required=True)
    parser.add_argument("--model-data-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    track = tracks(ROOT, args.model_data_root)[args.track]
    if set(args.candidate) - EXPANSION_CANDIDATES[args.track]:
        parser.error(f"unexpected candidates for {args.track}")
    roots = dict.fromkeys(track.models, args.baseline_details)
    if "sclambda-native" in args.candidate:
        del roots["sclambda"]
    roots.update(dict.fromkeys(args.candidate, args.candidate_details))
    stage = args.output / "inputs"
    details = stage / "details"
    existing = {p.name for p in (details / track.task).glob("*")}
    if existing - roots.keys():
        parser.error("output already contains a different model panel")
    sources = assemble_panel(track, roots, details)
    (stage / "score-checksums.json").write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n")

    config = ROOT / "configs/evaluation"
    inputs = {}
    for path in (args.coverage_root / "availability.csv", args.coverage_root / "pairwise-coverage-summary.csv",
                 config / "atlas-task-protocol-manifest.csv"):
        frame = pd.read_csv(path, keep_default_na=False)
        selected = frame[frame.task == track.task]
        if selected.empty:
            raise ValueError(f"No {track.task} inputs in {path}")
        inputs[path.name] = stage / path.name
        selected.to_csv(inputs[path.name], index=False)
    analyse(details_root=details, availability_path=inputs["availability.csv"],
            pair_coverage_path=inputs["pairwise-coverage-summary.csv"],
            families_path=config / "atlas-protocol-eligibility.csv",
            task_manifest_path=inputs["atlas-task-protocol-manifest.csv"], examples_path=None,
            output=args.output, coverage_threshold=0.75)


if __name__ == "__main__":
    main()
