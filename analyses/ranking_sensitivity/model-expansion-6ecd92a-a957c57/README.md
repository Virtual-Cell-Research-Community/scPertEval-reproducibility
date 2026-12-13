# Primary manuscript ranking analysis

The primary analysis is pinned to Atlas revision `d2b3bcb` (repinned from `6ecd92a`, against whose identical 124-family task manifest the 222 bundles were scored), scPertEval revision `a957c57`, and seed 42. All 222 model–fold score tables passed identity and checksum verification. The `biolord` identifier denotes biolord (GO-conditioned) in perturbation generalization and the categorical perturbation/context model in context transfer. The chemical track uses the 24-hour cohort with 8,694 genes (`squidiff` excluded after `8,694`-gene DDIM reverse-diffusion divergence under its fixed 2,048-unit MLP denoiser). Sixteen of the 222 bundles — CPA on Tracks 2 and 3, VCI on Tracks 2 and 3, and cellflow Track 2 `holdout-rpe1`/`holdout-jurkat` — come from runs repeated after the 2026-12-11 independent audit (corrected CPA and VCI checkpoint selection; regeneration of two deleted cellflow predictions) and were rescored with the unchanged evaluator. [Audit dispositions](../../../docs/independent-audit-20261211.md) · [Rank changes](audit-rerun-ranking-comparison.csv)

| Task | Models | Eligible protocols | Models winning at least once | Pairs selecting different winners |
|---|---:|---:|---:|---:|
| Perturbation generalization | 23 | 124 | 8 | 5,103/7,626 (66.92%) |
| Genetic context transfer | 14 | 124 | 7 | 5,087/7,626 (66.71%) |
| Chemical context transfer | 17 | 104 | 10 | 3,275/5,356 (61.15%) |

Within each task, protocols receive equal weight and tied winners share one vote. The primary ranking averages condition scores within each fold and then weights folds equally. Pairwise comparisons use matched truth-defined conditions and require at least 75% coverage in every fold.

The paired score intervals use 1,000 resamples of perturbation identities, retaining all contexts of each sampled identity. The resampling code verifies that the unresampled means reproduce every eligible primary model score. [Bootstrap implementation](../paired_score_intervals.py) · [Protocol rankings](protocol-rankings.csv) · [Score intervals](paired-score-intervals.csv) · [Provenance](provenance.json)
