# Round 5 Model Expansion: VCI, scDFM, and TxPert Cross-Cell-Line STRING GAT

Round 5 evaluated three candidate additions to the `22 / 12 / 15` primary ranking-sensitivity panels under Perturbation Evaluation Atlas revision `6ecd92a`, pinned `scPertEval@a957c5760754b6290f5baf2683447419274acbdb`, and seed `42`:

1. **VCI (`yulun-rayn/variational-causal-inference@e1983cacab8495c7c387d77ae604ff67cfd67720`, Track 3 chemical context transfer) — ACCEPTED (`3/3` folds verified and scored):** Expands the primary Track 3 panel from `15` to **`16` models** (`206` total verified score bundles across `22 / 12 / 16` models and `124 / 124 / 104` headline-eligible protocols).
2. **scDFM (`AI4Science-WestlakeU/scDFM@8de47e7d3d443939f93f768f7902c66e0e82eda2`, Track 1 unseen genetic targets) — STOPPED AT STAGE 1 (`>24 GPU-hour` single-fold budget gate):** Full-data `fold-0` timing on `8,563` genes projected **`286.14 GPU-hours/fold`** on NVIDIA RTX PRO 6000 Blackwell Max-Q (`51.47h` training + `164.32h` validation + `70.29h` 20-step RK4 ODE export across `36,972` test cells; `37,814 MiB` peak VRAM) and **`991.58 GPU-hours/fold`** on NVIDIA RTX A6000 (`11.9×` and `41.3×` over the `24 GPU-hour` single-fold limit).
3. **TxPert Cross-Cell-Line STRING GAT (`valence-labs/TxPert@08d82eea86746b044cf7531f4ec8c5f60e1cb73f`, `configs/config-x-cell-gat.yaml`, Track 2 genetic context transfer) — STOPPED AT PRE-PILOT COHORT AUDIT GATE:** Out-of-the-box `PertDataModule` drops `8/480` targets via `gears_gene_set.csv` (`472/480`). Shipped `v11.5.parquet` resolves `453/480` exact symbols and `465/480` after Ensembl+HGNC reconciliation (`469/480` with the 3 Track 2 Occam STRING v11.5 supplements, leaving 11 `master_gene_set_sorted.csv` targets omitted from `v11.5.parquet` plus `FAM229A` with 0 edges inside the 480-target `reduce2perts=True` subgraph). Direct official STRING v11.5 Ensembl audit resolves 10 of the 11 parquet omissions (`479/480`), but **`C16orf86` (`ENSG00000159761` / `9606.ENSP00000384117`)**—also one of the 48 frozen validation targets—has **`0` functional and `0` physical interaction edges anywhere in STRING v11.5 (`required_score = 0`)**, while `configs/config-x-cell-gat.yaml` relies exclusively on a single STRING v11.5 graph (`no_basal_model: true`, no GO, GenePT, or ESM2).

## Verified Model–Track Summary (`22 / 12 / 16` Primary Panels)

| Candidate | Track | Status | Folds | Median rank | Best–worst | Outright wins |
|---|---|---|---:|---:|---:|---:|
| VCI (`vci`) | Track 3 · Chemical context transfer (`16` models) | Accepted & scored | 3/3 | 9.0 | 4–13 | 0/104 |
| scDFM (`scdfm`) | Track 1 · Unseen genetic targets (`22` models retained) | Stopped at Stage 1 (`286.14 GPU-h/fold` on Blackwell > `24 GPU-h`) | 0/5 | — | — | — |
| TxPert cross-line GAT (`txpert-xcell-gat`) | Track 2 · Genetic context transfer (`12` models retained) | Stopped at pre-pilot STRING v11.5 cohort audit (`C16orf86` zero STRING v11.5 edges; `FAM229A` zero 480-subgraph edges) | 0/4 | — | — | — |

Across the updated `22 / 12 / 16` primary panels (`124 / 124 / 104` headline-eligible protocols, within-fold condition mean and equal fold weighting):

- **Distinct sole protocol winners:** `7/22` (Track 1), `7/12` (Track 2), and `10/16` (Track 3).
- **Matched-pair winner disagreement (`>=75%` common truth-defined coverage in every fold):**
  - **Track 1 (Perturbation generalization, 22 models):** `4,937 / 7,626` protocol pairs (**`64.74%`**), mean pairwise rank-reversal fraction `25.55%` (median `26.84%`).
  - **Track 2 (Genetic context transfer, 12 models):** `4,838 / 7,626` protocol pairs (**`63.44%`**), mean pairwise rank-reversal fraction `29.32%` (median `28.79%`).
  - **Track 3 (Chemical context transfer, 16 models):** `3,198 / 5,356` protocol pairs (**`59.71%`**), mean pairwise rank-reversal fraction `34.73%` (median `35.00%`).

## VCI Production Fold Receipts, Runtime, Peak Memory, and Score Checksums

All three VCI folds fit one joint variational counterfactual model (`omega0=1.0`, `omega1=1.7`, `omega2=0.1`, `dist_outcomes="normal"`, `dist_mode="match"`, `batch_size=64`, `max_epochs=1000`, `checkpoint_freq=20`, `patience=20`, `seed=42`) on the frozen 24-hour sci-Plex3 view (`raw.h5ad` SHA-256 `f18d5db7df17a55d1b8bac8664ee68b2cb87dff76fea1812ed1a5ee780380143`, `25,861 × 8,694`).

| Fold | Host & GPU | Epochs (selected) | Wall time (GPU-h) | Peak reserved VRAM | Predicted cells × genes | Prediction SHA-256 | Score CSV SHA-256 |
|---|---|---:|---:|---:|---:|---|---|
| `holdout-a549` | `beast` `cuda:0` (`RTX A6000`) | 1000 (981) | 8,587.7 s (`2.385 h`) | 1,194.0 MiB (`1.17 GiB`) | `3,288 × 8,694` | `4dc4d3b8cbe237d83cb9f3a3225323d767893ad21950b6d5118e47c599b435f4` | `a44a1ec36dee3b12d2bc663943f4daf01264beef5ac7b3cccb7cff566ce6003a` |
| `holdout-k562` | `beauty` `cuda:0` (`RTX PRO 6000 Blackwell`) | 721 (301) | 3,613.3 s (`1.004 h`) | 1,194.0 MiB (`1.17 GiB`) | `3,262 × 8,694` | `ddc496b046c69bd5d81e1a036c0f7314a3e659283783b56c2a54b2c79a8c90ab` | `b9f6c7293b9958a8c46ba1cc35a28438d53910afa1906022afda117eb8916119` |
| `holdout-mcf7` | `beauty` `cuda:1` (`RTX PRO 6000 Blackwell`) | 441 (21) | 2,329.4 s (`0.647 h`) | 1,186.0 MiB (`1.16 GiB`) | `3,297 × 8,694` | `c44d7d3e45ff662e1f4082730ee7d0e46e7efb1cceaaf9d7bfe4fec69ad7a5cd` | `f2b7d6168ef8da73502394b47019e6f4f2b41b7774dd6964f0f8c5d15c0f20ad` |

All three score completion records bind the exact manuscript Track 3 hashes (`eligible_families_sha256: 024a96f3ecb95a904cc199c80bfd5e3f153fc861c5a71dd6a4cc466f0f3900b2`, `evaluator_sha256: cfde351bfef7152f2526a206c43f6ffb73bd6c4ea7395598c956468d34522af2`, `task_protocol_manifest_sha256: 5e5de2ceb538836d0366e795cd798ebc40b85e3c0092238762cc4530b56464d0`, `experiment_manifest_sha256: 2074254479ff7f912e3ccdbfe3fafdfca8983af4675349c6640416d06d74960c`, `split_manifest_sha256: 2074254479ff7f912e3ccdbfe3fafdfca8983af4675349c6640416d06d74960c`, `scperteval_revision: a957c5760754b6290f5baf2683447419274acbdb`).

## Adapter Decisions Affecting Interpretation

1. **VCI dose-aware conditioning, leak-free counterfactual reference pools, and native Normal decoder output:**
   - Following `datasets/SciplexPrep.ipynb`, drug–dose inputs multiply the 10-dimensional one-hot treatment indicator (`["control", *9 canonical drugs]`) by `dose_nM / 10000.0` (`0.0` for control; `0.001, 0.01, 0.1, 1.0` for `10..10000` nM) with `embed_treatments = False`.
   - Counterfactual distribution-matching pools (`sample_cf = True, cf_samples = 20`) draw strictly from `fit` treated cells within each cell's own context; frozen validation `(context, drug, dose)` pairs and held-out treated cells never enter counterfactual pools. Marginal held-out controls enter `fit` (with `cf_genes = None`) so the context covariate embedding learns all three cell lines without seeing any held-out treated cells or batch proportions.
   - Upstream `gene_evaluate_r2_classic` groups multi-dose predictions by `cov_pert` (collapsing doses); our adapter evaluates validation `mean(R2_all, R2_de50)` grouped by `(context, drug, dose)` across the 4 frozen round-robin validation pairs. On folds where `MCF7` is in training (`holdout-a549`, `holdout-k562`), `MCF7::Flavopiridol HCl::10nM` has 50 downregulated t-test DEGs with near-zero treated variance (`std = 6.93e-4`), yielding negative `R2_de50` magnitudes that remain strictly monotonic with MSE on those 50 DEGs.
   - As in upstream `vci/model/model.py:predict` and `gene_evaluate.py` (`--dist_outcomes normal`), counterfactual queries emit unclamped `outcomes_dist.mean` on the `log1p` expression scale (`evaluation_transform = "identity"`), transforming independently sampled marginal held-out controls (`control_sample_rng(42, held_out, condition)`) to exact observed condition sizes (`9,847` total cells across the 3 folds).
2. **scDFM full-panel scaling bottleneck (`8,563` genes vs upstream `1,000` inference genes):**
   - Even after replacing upstream's materialized `(B, 8, L, L)` differential attention tensors with an exact fused `F.scaled_dot_product_attention` algebraic identity (`(A1 - lambda*A2)V = SDPA(Q1,K1,V) - lambda*SDPA(Q2,K2,V)`, `max_abs_diff = 1.55e-6`, reducing inference VRAM by `36×` to `37,814 MiB`) and caching $t$-invariant `GeneEncoder` and control embeddings across the 76 RK4 function evaluations per cell (`max_abs_diff = 5.96e-7`), quadratic attention over all `8,563` genes (`73.3×` more token pairs per layer than upstream's `1,000`-gene default) requires `6.84 s/cell` on RTX PRO 6000 Blackwell (`70.29 GPU-h` for test export alone, `164.32 GPU-h` for 40 validation checks, and `51.47 GPU-h` for 200,000 training steps = `286.14 GPU-h/fold`).
3. **TxPert Cross-Cell-Line single-graph STRING v11.5 limitation:**
   - Unlike Track 1 `txpert-public` (`STRING + GO`) and Track 2 `occam` (`GO + STRING + GenePT + ESM2`), `configs/config-x-cell-gat.yaml` uses exclusively a single `reduce2perts=True` STRING v11.5 graph (`no_basal_model: true`). Because `C16orf86` (`ENSG00000159761`) has zero functional or physical edges in STRING v11.5 (`required_score = 0`) and `FAM229A` has zero edges within the 480-target subgraph, running `txpert-xcell-gat` would require either dropping frozen targets or inventing non-STRING edges/priors.

## Artifact Locations

- **Adapters & Declarations:**
  - `configs/models/vci.toml`, `models/vci/train_predict.py`
  - `configs/models/scdfm.toml`, `models/scdfm/train_predict.py`
  - `configs/models/txpert-xcell-gat.toml`, `models/txpert_xcell/audit_cohort.py`, `models/txpert_xcell/train_predict.py`
  - `configs/models/envs/{vci,scdfm,txpert-xcell,eval}.requirements.lock.txt`
  - `scripts/supervise_round5.py`, `tests/test_round5_adapters.py`
- **Local Audit, Receipt & Combined Ranking Tables:**
  - `analyses/ranking_sensitivity/round5-audits/{txpert-xcell-vocabulary-audit.json,txpert-xcell-target-mapping.csv,txpert-xcell-readout-mapping.csv}`
  - `analyses/ranking_sensitivity/round5/{pilot-projections.json,verified-folds.json,score-checksums.json,all-206-score-checksums.json,provenance.json,analysis-manifest.json,paired-score-intervals.csv,protocol-rankings.csv,protocol-winners.csv,winner-shares.csv,task-protocol-disagreement.csv,factor-sensitivity.csv,concrete-factor-contrasts.csv,aggregation-comparisons.csv,bump-plot-source.csv,bump-plot-candidates.csv}`
- **Shared SDS Production & Results Roots (`/tmp/sds-hd/sd22b002/projects/scPertEval-reproducibility/`):**
  - Production VCI runs: `runs-round5-20261209/sciplex3-nine-drug-context-transfer/vci/{holdout-a549,holdout-k562,holdout-mcf7}/seed-42/`
  - Pilot runs & receipts: `runs-round5-pilots-beast/`, `runs-round5-pilots-beauty/`, `runs-round5-pilots-restart-drill/`
  - Combined `22 / 12 / 16` (`206`-bundle) score details & analysis: `results/ranking-sensitivity-round5-atlas-6ecd92a-scperteval-a957c57/`
