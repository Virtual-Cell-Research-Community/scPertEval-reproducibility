# Manuscript figures

Composite figures for the Metrics Paper, built only from the exported source
data of the underlying analyses. Shared style, colours and labels come from
`analyses/figure_style.py` and `analyses/vocabulary.py`.

## Fig. 2: literature census (`evaluation_practice.py`)

Evaluation practice differs widely across the literature.

| Panel | Content | Source data |
|---|---|---|
| A | Workflow: literature corpus → taxonomy annotation → within-task census | `corpus-summary.csv`, `task-summary.csv` |
| B | Schematic comparison of two works reporting multiple evaluation protocols | — |
| C | Pairs of works within each task that disagree on each evaluation choice or on the full protocol | `taxonomy-choice-agreement.csv` |
| D | Marginal prevalence across the 2,405 reported protocols (2.5 split into operator & reference) | `marginal-choice-prevalence.csv` |

Regenerate the census source data first (`analyses/protocol_diversity`), then,
from the repository root:

```bash
uv run python -m analyses.manuscript_figures.evaluation_practice
```

Writes `figures/evaluation-practice/evaluation-practice-{light,dark}.{png,pdf,svg}`
and `figure-manifest.json`. The light PDF is the manuscript asset (`fig-evaluation-practice.pdf`).

## Fig. 3: ranking sensitivity (`ranking_sensitivity.py`)

Evaluation choices change which model performs best.

| Panel | Content | Source data |
|---|---|---|
| A | Workflow: recurring literature protocols → scPertEval implementation → benchmark tasks & pairs | `corpus-summary.csv`, `winner-shares.csv`, `task-protocol-disagreement.csv`, `configs/evaluation/atlas-protocol-scope-audit.csv` |
| B | All protocol pairs selecting a different winning model, per benchmark task | `task-protocol-disagreement.csv` |
| C | Single-choice pairs selecting a different winning model (`3 × 5` matrix aligned with B) | `factor-sensitivity.csv`, `concrete-factor-contrasts.csv` |
| D | Selected single-choice option pairs across the three tasks | `concrete-factor-contrasts.csv` |
| E | Two model rank-reversal bump plots | `bump-plot-source.csv` |

```bash
uv run python -m analyses.manuscript_figures.ranking_sensitivity \
  --ranking analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57
```

Writes `figures/ranking-sensitivity/ranking-sensitivity-{light,dark}.{png,pdf,svg}`
and `figure-manifest.json`. The light PDF is the manuscript asset (`fig-ranking-sensitivity.pdf`).

## Supplementary ranking figures (`ranking_supplement.py`)

| Figure | Content | Source data |
|---|---|---|
| `ranking-winner-shares` | Share of protocols won by each model, per benchmark task (tied winners share credit) | `winner-shares.csv` |
| `ranking-level-contrasts` | Winner-change rate for specific switches of one evaluation choice (e.g. 2,000 HVGs ↔ top-50 DEGs): grey bar pooled over tasks, points per task with ≥ 3 matched pairs; switches with ≥ 15 matched pairs over all tasks | `concrete-factor-contrasts.csv` |
| `ranking-bump-examples` | Model ranks under two protocols that differ in one choice, for the four selected examples | `bump-plot-source.csv`, `configs/evaluation/atlas-protocol-eligibility.csv` |

```bash
uv run python -m analyses.manuscript_figures.ranking_supplement \
  --ranking analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57
```

Writes `figures/ranking-supplement/ranking-{name}-{light,dark}.{png,pdf,svg}` and
`figure-manifest.json`. Benchmark tasks are named by their census task, as in Fig. 2.
`ranking-winner-shares` (tag A) and `ranking-level-contrasts` (tag B) are the two panels of one
supplementary figure; the manuscript stacks the two files so that each keeps its own height.

## Protocol-behavior tables and figures (`protocol_behavior.py`)

| Figure | Manuscript | Source data |
|---|---|---|
| `drf-table-mean` | Main-text table of dynamic range fraction (DRF) per protocol and analysis unit (`tab:drf-empirical`) | `drf_table_mean.csv` |
| `drf-table-median` | The same table with the median over perturbations | `drf_table_median.csv` |
| `deg-method-comparison` | Supplementary figure: (A) concordance at k between Welch t-test and MWU rankings, (B) Jaccard index between DEG sets (`fig:deg-comparison`) | `deg_concordance.csv`, `deg_jaccard_with_counts.csv` |
| `runtime-table` | Supplementary runtime table | `metric_timing_table.csv` |
| `deg-set-sizes.tex` | Supplementary table of median DEG-set sizes (`tab:deg-set-sizes`) | `deg_jaccard_with_counts.csv` |

The source CSVs are the `figures/` folder of the production-v2 result of
`analyses/protocol_behavior`. The configuration columns of the DRF table come from
scPertEval's concrete protocols and default calibration controls, and are also
written to `protocol-configuration.csv`.

```bash
uv run python -m analyses.manuscript_figures.protocol_behavior \
  --source figures/protocol-behavior
```

Writes `figures/protocol-behavior-manuscript/{name}-{light,dark}.{png,pdf}`,
`deg-set-sizes.tex`, `protocol-configuration.csv` and `figure-manifest.json`
(SHA-256 of every input). The light PDFs are the manuscript assets.
