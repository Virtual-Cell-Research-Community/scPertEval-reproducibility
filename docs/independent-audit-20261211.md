# Independent audit (2026-12-11) — findings and remediation

A full independent audit of the benchmark (repo `f9fcc11`, Atlas `6ecd92a`, scPertEval
`a957c57`; 54 model-track entries, 222 scored fold bundles) found **no critical issues**:
no leakage path in any entry, a 54/54-consistent training-pool policy, bit-exact baseline
recomputation, 222/222 score-bundle checksums verified, and the full aggregation pipeline
reproduced to numerical precision (chemical task end-to-end to ≤1.8e-12). The squidiff
exclusion was confirmed justified, consistently applied, and absent from the canonical
analysis. 220/222 scored prediction tensors were re-diagnosed empirically against truth;
the two exceptions are noted under F-5.

This document records the material findings and what was done about each (remediated
2026-12-12). Severity: MAJOR = affects how a score should be interpreted or the archive's
verifiability; MINOR = config/doc/reproducibility hygiene.

## MAJOR findings

| id | finding | disposition |
|---|---|---|
| F-1 | Track 3 gene panel is outcome-informed (HVG + per-condition DE across all three cell lines, disclosed in the experiment config), and the ranked truth-side DE lists were embedded in the model-facing `raw.h5ad` (`uns['gene_panel_de_by_condition']`). Grep-verified that no adapter reads them. | **Fixed forward**: `models/data/prepare_context.py` now strips the payload before the model-facing views are written (sidecar TSV only); guarded by `tests/test_audit3_truth_de_isolation.py`. Existing frozen views are unchanged (regeneration would change pinned checksums); the outcome-informed panel itself remains a disclosed design simplification. |
| F-2 | CPA (Track 2) scored an effectively pre-adversarial model: early stopping fired at epochs 29–34 and cpa-tools' global `SaveBestState` restored epoch 4–9 weights, inside the 30-epoch AE pretrain — the adversarial objective never engaged (delta-centroid r 0.027/−0.045/0.031/0.059). | **Adapter fixed, rerun pending**: `models/cpa/train_predict.py` now trains with `min_epochs` and selects the best `cpa_metric` among epochs ≥ `selection_start_epoch` (default 80, after pretrain + adversarial warm-up), overriding the global restore; `configs/models/cpa.toml` documents both the policy and the scored runs' provenance. Scored Track 2 bundles predate the fix. |
| F-3 | VCI checkpoint selection used `mean(R2_all, R2_de50)` with the DE component unbounded below (−1,400…−1,900 on two chemical folds), making selection degenerate; separately, VCI's native "population" output is a per-condition point mass (within-condition variance ≤ 5.9e-9). | **Adapter fixed, rerun pending**: both VCI adapters clamp each R² component at zero before averaging (upstream-evaluate / cycleCDR convention); raw components stay logged. The point-mass population is upstream `predict` semantics (decoder mean) and is documented here as an interpretation caveat for distributional protocols. |
| F-4 | bioLORD (Track 1) trains on ~1,082 condition-mean profiles instead of the recipe's single cells — a disclosed adaptation that changes the statistical sample unit. | **Disclosure strengthened** (`configs/models/biolord.toml` `canonical_paper_difference`). A per-cell retrain at recipe settings (1,000 epochs, batch 32, ~160k cells) is computationally prohibitive without deviating from the recipe elsewhere; rerun optional. |
| F-5 | Two scored artifacts are unrecoverable: cellflow Track 2 `holdout-rpe1` / `holdout-jurkat` prediction files were deleted after scoring (identity attested by recorded manifest/completion checksums matching the scoring receipts; `holdout-hepg2` re-hashed and matches). | **Documented; retention tooling added** (`scripts/verify_scored_artifact_retention.py`). Regeneration would require retraining and would not reproduce the scored bytes; the two bundles remain checksum-attested only. |

## Empirical model pathologies (valid runs, correctly ranked — interpretation notes)

- cycleCDR (T3): near-total condition-variance collapse (pred/truth between-centroid
  variance 0.003–0.008; raw centroid r 0.51–0.68). Faithful post-fix run; rank 16/17 is
  genuine model failure.
- scDisInFact (T2): negative delta-centroid r on all four folds (−0.061…−0.085).
- trVAE (T3): between-condition variance 0.2–0.5% of truth (upstream trvaep has no
  best-state restore; final-epoch semantics verified).
- STATE (T2/T3): negative delta r on 2/4 and 2/3 folds.
- Native single-cell models generally under-disperse within condition (0.0001–0.01 vs
  truth 0.12–0.18) while lifted centroid models inherit truth-calibrated control
  residuals — a declared, uniform design asymmetry relevant to SC/DE-protocol ranks.
- Several native models emit negative values in the non-negative log1p space (up to 47%
  of entries for PRnet's native Gaussian sampling); profile protocols score them
  unclipped while the lift clips at zero — uniform across models.

## MINOR findings and dispositions

- **Archival retention (F-6)**: scored artifacts missing from SDS were restored on
  2026-12-12 with sha256 gating against the scoring receipts — morph folds 0–2 and
  perturbnet fold 4 (byte-exact `/home` working copies), scelmo-gears lifted folds
  0/1/3/4 and PIE `holdout-k562-essential`/`holdout-jurkat` (byte-exact deterministic
  lift regenerations), biolord lifted folds 0–3, garm lifted folds 0–2 and attentionpert
  lifted fold 0 (regenerated via `workflows/population_lift.py`, sha-verified before
  placement). The lift's determinism was independently proven twice during the audit
  (seven byte-identical regenerations). After restoration,
  `scripts/verify_scored_artifact_retention.py` reports 338/340 scored artifact roles
  present on SDS; the only absences are the two cellflow files under F-5. STATE's
  missing `resolved-run.json` receipts are
  prevented going forward (`models/state/train_predict.py` snapshots the receipt around
  the `state tx train` subprocess, which recreates the output directory).
- **Config/doc desyncs (F-7)**: fixed — `cellflow.toml` Track 1 validation/dev-pool wording
  and per-track context-transfer hyperparameters; `squidiff.toml` denoiser width (2,048,
  not 1,024); `docs/study-design.md` Track 3 frozen-view dimensions; dangling
  `round6-audits/` references annotated as unretained; duplicate JSON keys removed from
  the Track 2 experiment manifest (identical values; future receipts will record the new
  manifest sha); `OBSOLETE.md` marker placed in the stale 60-cell SDS view.
- **Adaptation fidelity nits (F-8)**: disclosed where they weren't — latent-additive
  trainer-schedule provenance note; fMLP checkpoint-selection label corrected to
  "minimum-validation-mse-mean-over-batches"; scgpt `best_model` initialization guard;
  GEARS-family expansion runs now record the `--processed` reference in the receipt
  inputs. Remaining items (PrePR-CT std-vs-var node feature, cmonge dropout/batch/rng,
  cycleCDR eval-safe dropout and adapter dose scaling, genepert alpha provenance,
  perturbnet 45-epoch flow budget, occam epoch-1 response peak) were already disclosed in
  TOMLs/docs and stand as documented deviations.
- **Scoring-policy caveats (F-9, F-10, F-12)**: prespecified and empirically symmetric —
  constant-prediction correlation→0.0 mapping (zero occurrences in the 222-bundle sweep),
  pooled-across-folds bootstrap resampling on Track 1 (declared supplementary), lift
  zero-shift snap (triggers only for no-change, by design), unclipped-profile vs
  clipped-lift representation difference (uniform). No code change; recorded here.
- **F-11**: cellflow (T2) and tabicl ran against the pre-val-rotation split manifest —
  proven immaterial (identical test sets; both fit the merged train+val pool).

## Rerun queue implied by this audit

Superseding runs are required for the fixes to take effect in scores: **cpa Track 2**
(4 folds) and **vci Track 3** (3 folds) under the fixed selection policies; optionally
**cpa Track 3** (3 folds) and **vci Track 2** (4 folds) for policy consistency, and
**biolord Track 1** (5 folds) if a per-cell variant is ever budgeted. Rescoring and a
refreshed ranking-sensitivity analysis must follow the usual audit-fix wave pattern
(`runs-round6-audit-fixes-20261211` precedent).
