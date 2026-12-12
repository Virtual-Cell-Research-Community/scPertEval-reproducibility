"""Verify that every scored prediction artifact still exists (and optionally re-hashes).

The 2026-12-11 independent audit found scored artifacts deleted from the SDS archive
(recoverable for all but two cellflow Track 2 folds). This tool walks a canonical results
directory's ``details/<task>/<model>/<fold>/seed-42.complete.json`` receipts, locates the
producing run directory across the given run roots, and reports whether the files whose
sha256 values were scored are still present.

Usage (on a host with the SDS mount):
    python scripts/verify_scored_artifact_retention.py \
        --results-dir /path/to/results/ranking-sensitivity-... \
        --runs-root /path/to/runs --runs-root /path/to/runs-round6-... [--hash]

Exit status is non-zero when any scored artifact is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TASK_RUN_IDS = {
    "essential_perturbation_generalization": "replogle-weissman-2022-k562-essential",
    "genetic_context_transfer": "replogle-nadig-four-context-50-cell",
    "chemical_context_transfer": "sciplex3-nine-drug-context-transfer",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_run_dirs(runs_roots: list[Path], run_id: str, model: str, fold: str, seed: int) -> list[Path]:
    found = []
    for root in runs_roots:
        direct = root / run_id / model / fold / f"seed-{seed}"
        if direct.is_dir():
            found.append(direct)
        # workstation expansion roots nest run ids one or two levels down
        # (e.g. <root>/runs/<run_id>/... or <root>/scPertEval-*/approved-runs/<run_id>/...)
        for pattern in (f"*/{run_id}", f"*/*/{run_id}"):
            for nested in root.glob(f"{pattern}/{model}/{fold}/seed-{seed}"):
                if nested.is_dir() and nested not in found:
                    found.append(nested)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, action="append", required=True, dest="runs_roots")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hash", action="store_true", help="re-hash found artifacts against the scored sha256")
    args = parser.parse_args()

    details = args.results_dir / "details"
    if not details.is_dir():
        raise FileNotFoundError(details)

    missing = 0
    verified = 0
    rows = []
    for receipt in sorted(details.glob("*/*/*/seed-*.complete.json")):
        record = json.loads(receipt.read_text())
        task = record["task"]
        model = record["model"]
        fold = receipt.parent.name
        run_id = TASK_RUN_IDS[task]
        expected = {
            "population": record["inputs"].get("prediction_sha256"),
            "profile": record["inputs"].get("profile_prediction_sha256"),
        }
        run_dirs = _candidate_run_dirs(args.runs_roots, run_id, model, fold, args.seed)
        statuses = {}
        for role, sha in expected.items():
            if sha in (None, "", "None"):
                continue
            status = "RUN_DIR_NOT_FOUND" if not run_dirs else "FILE_MISSING"
            for run_dir in run_dirs:
                for name in ("population-lifted.h5ad", "predictions.h5ad"):
                    artifact = run_dir / "predictions" / name
                    if not artifact.is_file():
                        continue
                    if args.hash:
                        if _sha256(artifact) == sha:
                            status = "FOUND_VERIFIED"
                            break
                    else:
                        status = "FOUND_UNHASHED"
                        break
                if status.startswith("FOUND"):
                    break
            statuses[role] = status
            if status.startswith("FOUND"):
                verified += 1
            else:
                missing += 1
                rows.append((task, model, fold, role, status, sha))
    for row in rows:
        print("MISSING", *row)
    print(f"artifact roles present: {verified}; missing: {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
