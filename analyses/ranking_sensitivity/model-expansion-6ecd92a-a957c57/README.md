# Primary manuscript ranking analysis

The model expansion uses Atlas revision `6ecd92a`, scPertEval revision `a957c57`, and seed 42. All 222 model–fold score tables passed identity and checksum verification. The `biolord` identifier denotes biolord (GO-conditioned) in perturbation generalization and the categorical perturbation/context model in context transfer. The chemical track uses the 24-hour cohort with 8,694 genes (`squidiff` excluded after `8,694`-gene DDIM reverse-diffusion divergence under its fixed 1,024-unit MLP denoiser).

| Task | Models | Eligible protocols | Models winning at least once | Pairs selecting different winners |
|---|---:|---:|---:|---:|
| Perturbation generalization | 23 | 124 | 8 | 5,103/7,626 (66.92%) |
| Genetic context transfer | 14 | 124 | 7 | 5,087/7,626 (66.71%) |
| Chemical context transfer | 17 | 104 | 10 | 3,275/5,356 (61.15%) |

Within each task, protocols receive equal weight and tied winners share one vote. The primary ranking averages condition scores within each fold and then weights folds equally. Pairwise comparisons use matched truth-defined conditions and require at least 75% coverage in every fold.

The paired score intervals use 1,000 resamples of perturbation identities, retaining all contexts of each sampled identity. The resampling code verifies that the unresampled means reproduce every eligible primary model score. [Bootstrap implementation](../paired_score_intervals.py) · [Protocol rankings](protocol-rankings.csv) · [Score intervals](paired-score-intervals.csv) · [Provenance](provenance.json)
