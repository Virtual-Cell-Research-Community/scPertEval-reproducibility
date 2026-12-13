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
| F-2 | CPA (Track 2) scored an effectively pre-adversarial model: early stopping fired at epochs 29–34 and cpa-tools' global `SaveBestState` restored epoch 4–9 weights, inside the 30-epoch AE pretrain — the adversarial objective never engaged (delta-centroid r 0.027/−0.045/0.031/0.059). | **Fixed, rerun and rescored**: `models/cpa/train_predict.py` now trains with `min_epochs` and selects the best `cpa_metric` among epochs ≥ `selection_start_epoch` (default 80, after pretrain + adversarial warm-up), overriding the global restore. Tracks 2 and 3 were rerun (selected epochs 94–99 and 84) and rescored; see *Reruns and rescoring* below. |
| F-3 | VCI checkpoint selection used `mean(R2_all, R2_de50)` with the DE component unbounded below (−1,400…−1,900 on two chemical folds), making selection degenerate; separately, VCI's native "population" output is a per-condition point mass (within-condition variance ≤ 5.9e-9). | **Fixed, rerun and rescored**: both VCI adapters clamp each R² component at zero before averaging (upstream-evaluate / cycleCDR convention); raw components stay logged. Tracks 2 and 3 were rerun and rescored (see below). The point-mass population is upstream `predict` semantics (decoder mean) and is documented here as an interpretation caveat for distributional protocols. |
| F-4 | bioLORD (Track 1) trains on ~1,082 condition-mean profiles instead of the recipe's single cells — a disclosed adaptation that changes the statistical sample unit. | **Disclosure strengthened** (`configs/models/biolord.toml` `canonical_paper_difference`). A per-cell retrain at recipe settings (1,000 epochs, batch 32, ~160k cells) is computationally prohibitive without deviating from the recipe elsewhere; rerun optional. |
| F-5 | Two scored artifacts are unrecoverable: cellflow Track 2 `holdout-rpe1` / `holdout-jurkat` prediction files were deleted after scoring (identity attested by recorded manifest/completion checksums matching the scoring receipts; `holdout-hepg2` re-hashed and matches). | **Regenerated and rescored; retention tooling added** (`scripts/verify_scored_artifact_retention.py`). Both folds were retrained from the same configuration (full 500k iterations) and rescored; the new predictions differ in bytes from the deleted ones, so the original bundles stay checksum-attested only. The rescored bundles barely move cellflow's Track 2 rank (mean 8.10 → 8.27), consistent with the deleted predictions having been reproducible. |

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

## Reruns and rescoring (2026-12-12 / 2026-12-13)

Sixteen folds were rerun on beauty from commit `11c1faf` (seed 42): CPA Track 2 (4) and
Track 3 (3) with windowed checkpoint selection, VCI Track 2 (4) and Track 3 (3) with
clamped R² selection, and cellflow Track 2 `holdout-rpe1` / `holdout-jurkat`. All exited
cleanly with complete receipts and were archived sha-verified to
`runs-audit-reruns-20261212/` on SDS. bioLORD Track 1 (F-4) was not rerun.

The 16 bundles were scored with the unchanged evaluator (`evaluator_sha256`
`cfde351b…`, scPertEval `a957c57`) and overlaid on the otherwise unchanged 222-bundle
details. Before the overlay, the analysis and interval code were rerun on the frozen
details and reproduced every frozen output byte-for-byte (one gzip file differs only in
its header timestamp). After the overlay, every model that was not rerun kept
identical scores. The Track 2 experiment manifest's checksum differs between old and new
receipts only because F-7 removed a duplicated key block; both versions parse to the
same JSON. Results: `results/ranking-sensitivity-audit-reruns-atlas-6ecd92a-scperteval-a957c57/`
on SDS (repinned analysis with identical rankings at
`results/ranking-sensitivity-atlas-d2b3bcb-scperteval-a957c57/`), mirrored in `analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/`
(with `audit-rerun-ranking-comparison.csv` for every model).

Headline-eligible protocols, mean aggregation:

| Track | Model | Median rank | Mean rank | Top-3 | Wins |
|---|---|---|---|---|---|
| Genetic context transfer | CPA | 11 → 9 | 10.10 → 9.05 | 2 → 2 | 2 → 2 |
| Genetic context transfer | VCI | 7 → 6 | 6.96 → 6.56 | 1 → 2 | 0 → 0 |
| Genetic context transfer | cellflow | 8 → 8 | 8.10 → 8.27 | 1 → 0 | 0 → 0 |
| Chemical context transfer | CPA | 6 → 5 | 5.92 → 5.48 | 25 → 25 | 0 → 0 |
| Chemical context transfer | VCI | 10 → 11 | 10.18 → 11.57 | 0 → 0 | 0 → 0 |

No winner of a headline (mean-aggregated) protocol changed in any task, so the
winner shares are unchanged (`winner-shares.csv` is byte-identical), and Track 1 is
unaffected. Among the supplementary median-aggregated protocols, seven winners changed,
all involving CPA (six chemical, one genetic); this moves the chemical-task
mean-vs-median winner-change count from 43/104 to 44/104 (`factor-sensitivity.csv`). CPA improves on both tracks once its
adversarial training is actually used. VCI on Track 3 ranks lower: with the unbounded DE
term clamped at zero, selection there reduces to `R²_all` and picks early checkpoints
(epochs 61–141). The fix makes selection well-defined; it does not make VCI better.
