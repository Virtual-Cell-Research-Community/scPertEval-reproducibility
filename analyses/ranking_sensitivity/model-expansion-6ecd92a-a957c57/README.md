# Primary manuscript ranking analysis

The model expansion uses Atlas revision `6ecd92a`, scPertEval revision `a957c57`, and seed 42. All 203 model–fold score tables passed identity and checksum verification. The `biolord` identifier denotes biolord (GO-conditioned) in perturbation generalization and the categorical perturbation/context model in context transfer. The chemical track uses the 24-hour cohort with 8,694 genes.

| Task | Models | Eligible protocols | Models winning at least once | Pairs selecting different winners |
|---|---:|---:|---:|---:|
| Perturbation generalization | 22 | 124 | 7 | 4,937/7,626 (64.74%) |
| Genetic context transfer | 12 | 124 | 7 | 4,838/7,626 (63.44%) |
| Chemical context transfer | 15 | 104 | 10 | 3,198/5,356 (59.71%) |

Within each task, protocols receive equal weight and tied winners share one vote. The primary ranking averages condition scores within each fold and then weights folds equally. Pairwise comparisons use matched truth-defined conditions and require at least 75% coverage in every fold.

The paired score intervals use 1,000 resamples of perturbation identities, retaining all contexts of each sampled identity. The resampling code verifies that the unresampled means reproduce every eligible primary model score. [Bootstrap implementation](../paired_score_intervals.py) · [Protocol rankings](protocol-rankings.csv) · [Score intervals](paired-score-intervals.csv) · [Provenance](provenance.json)
