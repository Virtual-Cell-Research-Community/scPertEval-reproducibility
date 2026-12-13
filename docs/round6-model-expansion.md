# Round 6 Model Expansion: scGenePT, TxPert Cross-Cell-Line STRING GAT, Track 2 VCI, cycleCDR, and PrePR-CT

Round 6 (together with post-audit adapter fixes for `cycleCDR`, `LatentAdditive`, and `GPerturb`, and exclusion of `Squidiff` after `8,694`-gene DDIM reverse-diffusion divergence) expanded the three primary ranking-sensitivity panels from Round 5's `22 / 12 / 16` models (`206` bundles) to **`23 / 14 / 17` models (`222` verified score bundles)** under Perturbation Evaluation Atlas revision `6ecd92a`, pinned `scPertEval@a957c5760754b6290f5baf2683447419274acbdb` (`evaluator_sha256: cfde351bfef7152f2526a206c43f6ffb73bd6c4ea7395598c956468d34522af2`), and seed `42`:

1. **scGenePT (`czi-ai/scGenePT@5847c57e4cccd9949a7f0b5f3775d5dcae5a5eac`, `scgenept_ncbi+uniprot_gpt`, Track 1 unseen genetic targets) — ACCEPTED (`5/5` folds verified, lifted, and scored):** Expands the primary Track 1 panel from `22` to **`23` models**. Outperforms base `scgpt` in median rank (`11.5` vs `13.5`) and mean rank (`10.97` vs `11.97`) and wins **`10 / 124` headline-eligible protocols outright** (`8.06%` winner share).
2. **TxPert Cross-Cell-Line STRING GAT (`valence-labs/TxPert@08d82eea86746b044cf7531f4ec8c5f60e1cb73f`, `configs/config-x-cell-gat.yaml`, Track 2 genetic context transfer) — ACCEPTED (`4/4` folds verified, lifted, and scored):** Unblocked from Round 5 via official Ensembl-verified STRING v11.5 edge supplementation (`479/480` targets resolved) plus a learned `nn.Embedding(481, 128)` perturbation node representation with `GATv2Conv(add_self_loops=True)` and `skip_cat`, expanding Track 2 alongside VCI from `12` to **`14` models**. Achieves **median rank `5.0` (mean `4.49`, top-3 on `48 / 124` protocols)**—the highest-ranking non-baseline / foundation-graph model on Track 2—and wins **`6 / 124` protocols outright** (`4.84%` winner share).
3. **VCI (`yulun-rayn/variational-causal-inference@e1983cacab8495c7c387d77ae604ff67cfd67720`, Track 2 genetic context transfer) — ACCEPTED (`4/4` folds verified and scored):** Extends VCI from Track 3 to Track 2 using `MarsonPrep.ipynb` `481`-dimensional unit one-hot genetic treatment vectors, `4`-way context covariates, leak-free `fit`-only counterfactual pools (`cf_samples = 20`), and GPU-resident counterfactual batching. Achieves **median rank `6.0` (mean `6.56`, range `3–12`, top-3 on `2 / 124` protocols; post-audit rerun with zero-clamped selection $R^2$)**—second among all deep distributional/generative models on Track 2.
4. **cycleCDR (`hliulab/cycleCDR@0e4db79469882c898410a1111f9ce229a9f1ef4b`, Track 3 chemical context transfer) — ACCEPTED (`3/3` folds verified and re-scored on unscaled `log1p` with zero-clamped validation $R^2$):** Combines RDKit SMILES molecular graphs (`EvalSafeGATNet`) scaled by a learned dose `MLP([1, 128])` on `log10(dose_nM) / 4.0` with cycle-consistent `encoderG_A/B`, `decoderG_A/B`, and `discriminator_A/B` networks across `8,694` genes (`EXPR_SCALE = 1.0`, matching upstream single-cell `Sciplex3Dataset`). Achieves median rank `14.0` (mean `11.30`, top-3 on `16 / 104` protocols) and wins **`2 / 104` protocols outright** (`1.92%` winner share).
5. **PrePR-CT (`reem12345/Cell-Type-Specific-Graphs@85bed3085cc1e1385a0e9675468b5527413b8d81`, Track 3 chemical context transfer) — ACCEPTED (`3/3` folds verified and scored):** Trains condition-grouped exact Earth Mover's Distance (`ot.lp.emd2`) over per-cell-line untreated-control coexpression graphs (`[mean, std]` node features, top `250,000` `|r|` non-self directed edges), control expression profiles, and standardized RDKit 2D descriptors concatenated with `log10(dose_nM) / 4.0`, bringing Track 3 (after excluding `Squidiff`) to **`17` models**. Achieves **median rank `12.0` (mean `10.78`, range `2–17`, top-3 on `6 / 104` protocols)**.
6. **Post-Audit Re-Runs (`GPerturb` Track 2, `LatentAdditive` Tracks 2 & 3, and `Squidiff` Track 3 Exclusion):**
   - **`GPerturb` (Track 2, `4/4` folds re-run, lifted, and scored):** Appending the 4-way cell-line `context` indicator to `net_base` (`base_dim = 6`) resolved cross-cell-line basal mismatch, lifting `GPerturb` from `12th / 14` to **`4th / 14` (median rank `4.0`, mean `4.94`, top-3 on `32 / 124` protocols)**.
   - **`LatentAdditive` (Tracks 2 & 3, `7/7` folds re-run and scored):** Filtering targets strictly to perturbed cells (`SingleCellPerturbationWithControls`) under PerturBench's NeurIPS 2025 `max_epochs = 500, min_epochs = 5, patience = 50` schedule lifted `LatentAdditive` out of last place on both tracks, achieving **median rank `11.0` (mean `9.34`, top-3 on `17 / 104` protocols) and `2 / 104` outright wins** on Track 3 and **median rank `12.0` (tied with `no-change`, ahead of `scdisinfact` `13.0`; mean `11.02` vs `11.71`)** on Track 2.
   - **`Squidiff` (Track 3, `siyuh/Squidiff@abdfc27d8494`) — EXCLUDED AT FULL-PANEL STABILITY AUDIT:** Even after restoring `0.9999` EMA weights and restricting minibatches strictly to perturbed cells paired with same-context controls (`6,800` cells), `8,694`-gene DDIM reverse diffusion diverged (`pred_max = 834.4`, `pred_mean = 59.51` in `log1p` space; training MSE plateaued at `0.928`) under `Squidiff`'s fixed 2,048-unit MLP denoiser.

Four additional OpenAlex-screened candidates were audited and cleanly stopped prior to piloting (receipts were recorded in the round-6 working copy's `analyses/ranking_sensitivity/round6-audits/prepilot-candidate-audits.json`; that directory was not retained in the repository or on SDS — see the 2026-12-11 independent audit):

- **CellFM (`biomed-AI/CellFM@e303d99f87b6`, `161` citations) — STOPPED AT PRE-PILOT RUNTIME & LICENSE AUDIT:** Official checkpoints (`CellFM_80M_weight.ckpt`, `base_weight.ckpt`) require Huawei MindSpore `2.2.10` (`get_gene_emb.py`) incompatible with the CUDA `12.8` workstation stack and carry a `CC-BY-NC-ND-4.0` No-Derivatives license.
- **CellPLM (`OmicsML/CellPLM@b59ee7688b1b`, `155` citations) — STOPPED AT PRE-PILOT CODE AUDIT:** The public repository (`47` files) ships only `cell_embedding`, `cell_type_annotation`, and spatial imputation pipelines; the perturbation-prediction head and training pipeline were never released.
- **Stack (`ArcInstitute/stack`, `arcinstitute/Stack-Large-Aligned`, `55` citations) — STOPPED AT PRE-PILOT VOCABULARY AUDIT:** `Stack-Large-Aligned` ties fixed positional input/output linear projections to `basecount_1000per_15000max.pkl` (`15,012` genes), matching only `4,606 / 6,640` frozen Track 2 readout genes (`69.37%`) and dropping `2,034` required output genes (`30.63%`).
- **cycleCDR on Track 1 (`hliulab/cycleCDR`, genetic unseen-target mode) — EXCLUDED AT PRE-PILOT PRIOR AUDIT:** Upstream `Rep1K562Dataset` encodes unseen target genes as an arbitrary dictionary integer index divided by `10,000` into `MLP([1, 128])` with zero biological prior (retained exclusively on Track 3 where it uses RDKit SMILES molecular graphs).

## Verified Model–Track Summary (`23 / 14 / 17` Primary Panels)

Ranks are from the current 222-bundle analysis (`analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/`, repinned to Atlas `d2b3bcb` with identical rankings), which includes the 16 bundles rescored after the 2026-12-11 independent audit (`docs/independent-audit-20261211.md`). Those reruns moved CPA, VCI and cellflow, which shifts the ranks of neighbouring models slightly; no headline (mean-aggregated) protocol winner changed.

| Candidate | Track | Status | Folds | Median rank | Mean rank | Best–worst | Top-3 protocols | Outright wins |
|---|---|---|---:|---:|---:|---:|---:|---:|
| scGenePT (`scgenept`) | Track 1 · Perturbation generalization (`23` models) | Accepted & scored | 5/5 | 11.5 | 10.97 | 1–22 | 26/124 | 10/124 |
| GPerturb (`gperturb`, 6-cov basal fix) | Track 2 · Genetic context transfer (`14` models) | Re-run, lifted & scored | 4/4 | 4.0 | 4.94 | 2–13 | 32/124 | 0/124 |
| TxPert cross-line GAT (`txpert-xcell-gat`) | Track 2 · Genetic context transfer (`14` models) | Accepted & scored | 4/4 | 5.0 | 4.49 | 1–13 | 48/124 | 6/124 |
| VCI (`vci`, audit F-3 rerun) | Track 2 · Genetic context transfer (`14` models) | Re-run & scored | 4/4 | 6.0 | 6.56 | 3–12 | 2/124 | 0/124 |
| LatentAdditive (`latent-additive`, 500-ep fix) | Track 2 · Genetic context transfer (`14` models) | Re-run & scored | 4/4 | 12.0 | 11.02 | 2–14 | 1/124 | 0/124 |
| LatentAdditive (`latent-additive`, 500-ep fix) | Track 3 · Chemical context transfer (`17` models) | Re-run & scored | 3/3 | 11.0 | 9.34 | 1–17 | 17/104 | 2/104 |
| PrePR-CT (`prepr-ct`) | Track 3 · Chemical context transfer (`17` models) | Accepted & scored | 3/3 | 12.0 | 10.78 | 2–17 | 6/104 | 0/104 |
| cycleCDR (`cyclecdr`, unscaled `log1p` fix) | Track 3 · Chemical context transfer (`17` models) | Re-run & scored | 3/3 | 14.0 | 11.30 | 1–17 | 16/104 | 2/104 |
| Squidiff (`squidiff`) | Track 3 · Chemical context transfer | Excluded at full-panel DDIM stability audit (`pred_max = 834.4`, `pred_mean = 59.51`) | 1/3 | — | — | — | — | — |
| CellFM (`cellfm`) | Track 1 | Stopped at pre-pilot runtime & license audit (MindSpore 2.2.10 + `CC-BY-NC-ND-4.0`) | 0/5 | — | — | — | — | — |
| CellPLM (`cellplm`) | Track 1 | Stopped at pre-pilot code audit (perturbation head/pipeline unreleased) | 0/5 | — | — | — | — | — |
| Stack (`stack`) | Track 2 / 3 | Stopped at pre-pilot vocabulary audit (`4,606 / 6,640 = 69.37%` Track 2 readout coverage) | 0/4 | — | — | — | — | — |
| cycleCDR (`cyclecdr_track1`) | Track 1 | Excluded at pre-pilot prior audit (arbitrary integer index `/ 10000` target encoding) | 0/5 | — | — | — | — | — |

Across the **`23 / 14 / 17` primary panels** (`124 / 124 / 104` headline-eligible protocols, `222` verified score bundles, `7,370,788` detail rows, `6,356` paired bootstrap score intervals, within-fold condition mean and equal fold weighting):

- **Distinct sole protocol winners across tracks (`8 / 23`, `7 / 14`, and `10 / 17`):**
  - **Track 1 (`8 / 23` models):** `tabicl` (`66`), `presage` (`22`), `scgpt` (`13`), **`scgenept` (`10`)**, `fmlp-genept` (`6`), `crispr-informed-mean` (`3`), `sclambda-native` (`3`), and `occam` (`1`).
  - **Track 2 (`7 / 14` models):** `linear` (`62`), `fold-mean` (`26`), `pie` (`25`), **`txpert-xcell-gat` (`6`)**, `cpa` (`2`), `occam` (`2`), and `state` (`1`).
  - **Track 3 (`10 / 17` models):** `sams-vae-s` (`63`), `crisp` (`13`), `fold-mean` (`7`), `trvae` (`7`), `linear` (`4`), `prnet` (`3`), `cmonge-rdkit` (`2`), **`cyclecdr` (`2`)**, **`latent-additive` (`2`)**, and `scdisinfact` (`1`).
- **Matched-pair winner disagreement (`>=75%` common truth-defined coverage in every fold):**
  - **Track 1 (Perturbation generalization, 23 models):** `5,103 / 7,626` protocol pairs (**`66.92%`**), mean pairwise rank-reversal fraction **`26.86%`** (median `28.06%`).
  - **Track 2 (Genetic context transfer, 14 models):** `5,087 / 7,626` protocol pairs (**`66.71%`**), mean pairwise rank-reversal fraction **`25.77%`** (median `24.18%`).
  - **Track 3 (Chemical context transfer, 17 models):** `3,275 / 5,356` protocol pairs (**`61.15%`**), mean pairwise rank-reversal fraction **`40.05%`** (median `40.44%`).

## Production Fold Receipts, Runtime, Peak Memory, and Score Checksums

All 19 new production folds were executed with `seed = 42`, verified for exact checkpoint/manifest integrity (`< 1e-6` control-residual lift discrepancy on all point-prediction models: `scgenept` and `txpert-xcell-gat`), archived to SDS (`runs-round6-20261209/`), and scored against the frozen manuscript manifests (`evaluator_sha256: cfde351bfef7152f2526a206c43f6ffb73bd6c4ea7395598c956468d34522af2`).

### 1. Track 1 — `scgenept` (`replogle-weissman-2022-k562-essential`, `5` folds)

| Fold | Host & GPU | Epochs (selected) | Wall time (GPU-h) | Peak reserved VRAM | Lifted cells × genes (`max_abs_diff`) | Lifted Prediction SHA-256 | Score CSV SHA-256 |
|---|---|---:|---:|---:|---|---|---|
| `fold-0` | `beast:cuda:1` (`RTX A6000`) | 15 (12) | 27,371.3 s (`7.603 h`) | 33,320.0 MiB | `36,972 × 8,563` (`2.37e-7`) | `5971656013d89ef2f2a942d2e66ac14fd048490b0e943b99a34ec6a80ffa9045` | `91ef3190c35bd8e8cd130f64daf968dd6c60dbbc583f74f61f803f2413235902` |
| `fold-1` | `beast:cuda:0` (`RTX A6000`) | 15 (13) | 27,173.6 s (`7.548 h`) | 33,322.0 MiB | `37,695 × 8,563` (`2.37e-7`) | `f5a184f95ea58925ac134f05ec0b6094e012faf6b4d5178759b63883bc15b78e` | `25f0a1a9049fcb6c3e77624d4c88adacaee10feb99afd4367a2edafabb8e6174` |
| `fold-2` | `beauty:cuda:1` (`RTX PRO 6000 Blackwell`) | 15 (13) | 15,246.4 s (`4.235 h`) | 33,322.0 MiB | `37,495 × 8,563` (`2.37e-7`) | `bf06ee30a9899e7e41d8d9692f3cfb25f6d008b340305ac7f2d287f3670c6535` | `3465dcbf7f98fd588fb31a53db3ffcf1baddc9b71179a6bb1461c90535fd4b84` |
| `fold-3` | `beauty:cuda:0` (`RTX PRO 6000 Blackwell`) | 15 (7) | 12,804.7 s (`3.557 h`) | 33,320.0 MiB | `38,818 × 8,563` (`2.37e-7`) | `ce5e0f0b54fe4534ba2c5987aac356dbec575af58d59047629ea8dac833c35de` | `888e54a2586fad647b4f81be2d4fdd498d8fef21a7be0f9aa2a83e61334b1765` |
| `fold-4` | `beauty:cuda:0` (`RTX PRO 6000 Blackwell`) | 15 (14) | 12,823.4 s (`3.562 h`) | 33,320.0 MiB | `36,678 × 8,563` (`2.37e-7`) | `a9aca14e836baa0f1d216e24d1b4e284a224e439e438b7230d0b5fa4250c3c8b` | `8875a422acea5639e7f481d56a0052d290c0387656f497f24fe206f77521c379` |

### 2. Track 2 — `txpert-xcell-gat` (`replogle-nadig-four-context-50-cell`, `4` folds)

*(Note: `holdout-hepg2` and `holdout-jurkat` trained 50 epochs in ~`0.95–1.08 h` on `beast` and resumed cleanly from their saved `last.ckpt` checkpoints in `39.1 s` and `108.4 s` after staging input datasets to local NVMe when `beast`'s `sshfs` mount disconnected.)*

| Fold | Host & GPU | Selected epoch | Wall time (final pass) | Peak reserved VRAM | Lifted cells × genes (`max_abs_diff`) | Lifted Prediction SHA-256 | Score CSV SHA-256 |
|---|---|---:|---:|---:|---|---|---|
| `holdout-k562-essential` | `beast:cuda:0` (`RTX A6000`) | 46 / 50 | 3,255.8 s (`0.904 h`) | 7,854.0 MiB | `45,289 × 6,640` (`2.36e-7`) | `f7438695cbdab792f430b9ee679541b7b34bafd9cc38663877f992e66f0bd19e` | `8529a5fac69da8c3e2784baecb65410871a5d51974dddf87e887de9cbe6b8920` |
| `holdout-rpe1` | `beast:cuda:0` (`RTX A6000`) | 50 / 50 | 3,904.0 s (`1.084 h`) | 7,910.0 MiB | `44,188 × 6,640` (`2.35e-7`) | `bf286c5b34a86c25bdfa3b4d4f3240c191adabc085a83f4e509b370e79d2c248` | `3c4e97e301c36f4d26bc28d18cca154a18d193398efddb93c426c5bf22edc83a` |
| `holdout-hepg2` | `beast:cuda:0` (`RTX A6000`) | 50 / 50 | 39.1 s (resumed @ ep. 50) | 8,502.0 MiB | `36,725 × 6,640` (`2.36e-7`) | `6eb3bff005ba526399ef68bdf40d5e6979d0c4f592e6627cab9a7dc4973e2f30` | `d6ae4e737eeb8c87075511c515c4d6d03509714a1984c157091f8376edf56a49` |
| `holdout-jurkat` | `beast:cuda:1` (`RTX A6000`) | 48 / 50 | 108.4 s (resumed @ ep. 49) | 7,850.0 MiB | `45,289 × 6,640` (`2.35e-7`) | `dacf189e994ff1c5cbaa5e1d5ec68a9cd36ea5b514904601b86926ff79758be4` | `46a82715fbbfcf406937f118983fc6824fc9e284fe68ede87b5aab047bbf171d` |

### 3. Track 2 — `vci` (`replogle-nadig-four-context-50-cell`, `4` folds)

| Fold | Host & GPU | Epochs (selected) | Wall time (GPU-h) | Peak reserved VRAM | Predicted cells × genes | Prediction SHA-256 | Score CSV SHA-256 |
|---|---|---:|---:|---:|---|---|---|
| `holdout-k562-essential` | `beast:cuda:0` (`RTX A6000`) | 481 (61) | 19,310.1 s (`5.364 h`) | 4,836.0 MiB | `45,289 × 6,640` | `f3447201051c7a3a4821bdd80b7899da4a861b1004ac7fe84be90aeeca78422d` | `e93b2f3b80c4c5b3f79f722d4adab266750c291ecf6246399710996473be6ae0` |
| `holdout-rpe1` | `beast:cuda:1` (`RTX A6000`) | 961 (541) | 42,961.0 s (`11.934 h`) | 4,920.0 MiB | `44,188 × 6,640` | `8469637aed151242cff3c40dac9747b29f537531322c035d83ed07b27a71d714` | `aaf411ce9a6ea68dd777feec03c48a4c2b76dd288f47b0fd49f64aa89dab5f6a` |
| `holdout-hepg2` | `beast:cuda:0` (`RTX A6000`) | 481 (61) | 24,972.9 s (`6.937 h`) | 5,102.0 MiB | `36,725 × 6,640` | `77aa24481e64b425dea403079e3fa2b20059f909819ff8d7e2b51afbb8b8d381` | `41a9bca7db0663c3da125d7a0926b2e33068a996dce7dacf6a83ff6452fc7a3c` |
| `holdout-jurkat` | `beauty:cuda:1` (`RTX PRO 6000 Blackwell`) | 801 (381) | 17,291.5 s (`4.803 h`) | 4,972.0 MiB | `45,289 × 6,640` | `4ccf998828f3706b88d7aceed2804e8af1b21b2cce3e2338db76fab3e49dba6f` | `e915691a0ab9425e0a7b6f518d8fa26c424c7df2eb12ca4e9a3d104f5ece2176` |

### 4. Track 3 — `cyclecdr` (`sciplex3-nine-drug-context-transfer`, `3` folds)

| Fold | Host & GPU | Epochs (selected) | Wall time (GPU-h) | Peak reserved VRAM | Predicted cells × genes | Prediction SHA-256 | Score CSV SHA-256 |
|---|---|---:|---:|---:|---|---|---|
| `holdout-a549` | `beast:cuda:0` (`RTX A6000`) | 60 (4) | 94.3 s (`0.026 h`) | 1,576.0 MiB | `3,288 × 8,694` | `6d03f1bae1a7067a533f87ce9b846c884bc894157dd3181a2d35a227413c0d62` | `11fa9f94f68dbe54b926dfe0e25a047bde2fd29dc8c0c3fbfe8394c30374126b` |
| `holdout-k562` | `beast:cuda:0` (`RTX A6000`) | 60 (14) | 105.8 s (`0.029 h`) | 1,576.0 MiB | `3,262 × 8,694` | `7c09a3e9c39d3b577a5f7e1332c5e96d00cfbb8f3ab7f19b12ecf2d949233da2` | `096ec0615202d9ebb8b24fada040ccc1cac1711f9aec548d10a2e02bc2da2898` |
| `holdout-mcf7` | `beast:cuda:0` (`RTX A6000`) | 60 (4) | 96.2 s (`0.027 h`) | 1,576.0 MiB | `3,297 × 8,694` | `22326c043226940c522d04423255e94c16ff7efc3ae432ac30a053818b1230ce` | `9ba8be15dc79a97251b11619b2e8b9bba160e711d55e080b9ae26c16b84fcefa` |

### 5. Track 3 — `prepr-ct` (`sciplex3-nine-drug-context-transfer`, `3` folds)

| Fold | Host & GPU | Epochs | Wall time (GPU-h) | Peak reserved VRAM | Predicted cells × genes | Prediction SHA-256 | Score CSV SHA-256 |
|---|---|---:|---:|---:|---|---|---|
| `holdout-a549` | `beast:cuda:0` (`RTX A6000`) | 100 | 169.4 s (`0.047 h`) | 1,698.0 MiB | `3,288 × 8,694` | `5e0a143ddbb74403ad2c53c249ad5c43c3da6c6b88a67ac2113deb4d6f243e6b` | `0ac5aec5ce76d76b5973794867b624f776441af55e2f24804b57fd970a2ee4f6` |
| `holdout-k562` | `beast:cuda:0` (`RTX A6000`) | 100 | 173.7 s (`0.048 h`) | 1,698.0 MiB | `3,262 × 8,694` | `ce12d43627a8777442f81b945b4218c19f895d200d71702437f0b9978083dab5` | `07bafe5c7735872e8b5ad5384f183095a2953b8de4af8221b6acb785276141fd` |
| `holdout-mcf7` | `beast:cuda:0` (`RTX A6000`) | 100 | 173.0 s (`0.048 h`) | 1,698.0 MiB | `3,297 × 8,694` | `de66cdb36f9064034e44c5534ae5ec8f427f0c94b4e9960b3dd6e1f039ced7e5` | `e144fdcc28d29c780a039b929ed50ba8f7c4123fc581f2f3c82eefa91e3a1d8c` |

## Adapter Decisions & Upstream Bug Fixes Affecting Interpretation

1. **scGenePT `<pad>` overwrite fix, `ExprDecoder` + `LayerNorm` fidelity, target-preserving sequence slicing, and vectorized prediction export:**
   - Upstream `czi-ai/scGenePT/models/scGenePT.py:390-416` calls `vocab.lookup_indices([gene])` across all `33,703` keys of `NCBI+UniProt_embeddings-gpt3.5-ada.pkl` without guarding `gene in vocab`, silently mapping every non-vocab symbol to `vocab.default_index == vocab["<pad>"]` and overwriting the `<pad>` embedding row with an arbitrary gene's GPT-3.5 text vector. On Track 1 (`8,563` readout genes, `8,324` in `scGPT` vocab), `build_safe_genept_embedding_matrix` matched `8,188 / 8,324` in-vocab genes and skipped `2` non-vocab genes so `<pad>` remained strictly zero.
   - Upstream `scGenePT` adds `GenePTEncoder(1536 -> 512)` to `encoder(src) + value_encoder(values) + pert_encoder(input_pert_flags)`, applies `nn.LayerNorm(d_model)` (absent in base `scGPT`), and decodes via 1-argument `ExprDecoder(d_model)` (`dropout = 0.2`, `15` epochs with validation checkpoint selection matching our `scGPT` adapter for a controlled prior comparison; upstream tutorial uses `20` epochs). Training sequences use `slice_training_sequences(max_seq_len=1536, pert_pad_id=2)` (preserving all perturbed tokens while uniformly subsampling unperturbed tokens, matching `models/scgpt/train_predict.py` so `scGenePT` vs `scGPT` is an exact controlled comparison).
   - Upstream `cell-gears==0.0.2` `create_cell_graph_dataset_for_prediction` allocates `81,300` individual PyG `Data` objects per fold and uses `np.sign(p)` (which evaluates to `0` if `pert_idx == 0`). Our vectorized `predict` routine preserves identical `np.random.randint(0, n_ctrl, 300)` sampling while fixing `pert_idx == 0` and cutting inference export time in half.
2. **TxPert Cross-Cell-Line STRING v11.5 official Ensembl supplementation and learned perturbation node features:**
   - Rather than dropping targets via `gears_gene_set.csv` or relying on zero-feature isolates, `models/txpert_xcell/extend_string_v11_5.py` supplements shipped `v11.5.parquet` with all 13 Ensembl-verified official STRING v11.5 proteins omitted from the shipped parquet (`479 / 480` targets resolved; `C16orf86` has `0` edges in official STRING v11.5 at `required_score = 0`), and replaces constant one-hot/prior-only node initialization with `nn.Embedding(481, 128)` passed through `GATv2Conv(add_self_loops=True)` with `skip_cat`, enabling all `480` targets (seen in the 3 training cell lines on every Track 2 fold) to propagate context-transfer signals over official STRING v11.5 edges while retaining learned self-loop representations on `C16orf86` and `FAM229A`.
3. **Track 2 VCI `481`-dimensional genetic treatment conditioning and GPU-resident counterfactual batching:**
   - Following `datasets/MarsonPrep.ipynb`, genetic perturbations use `481`-dimensional unit one-hot indicators (`["control", *480 canonical targets]`, `dose = 1.0`, `embed_treatments = False`) with `4`-way cell-context covariates (`k562`, `rpe1`, `hepg2`, `jurkat`).
   - Counterfactual pools (`cf_samples = 20`) draw strictly from `fit` treated cells within each cell's own context (excluding the `48` frozen validation targets and held-out treated cells), while `GPUResidentVCIGeneticBatcher` vectorizes `cf_samples = 20` indexing directly on GPU (`5.4–11.9 GPU-h/fold`, `< 5.1 GiB` peak VRAM).
4. **cycleCDR evaluation-time functional dropout fix and full-readout architecture scaling:**
   - Upstream `GATNet.forward` calls `F.dropout(x, p=0.2)` without passing `training=self.training`, injecting stochastic noise during `model.eval()` inference; `EvalSafeGATNet` passes `training=self.training`.
   - Dose conditioning scales continuous `log10(dose_nM) / 4.0` (`0.25, 0.50, 0.75, 1.00` across `10..10000 nM`) through `MLP([1, 128])` multiplying the RDKit SMILES molecular graph embedding, with `encoderG_A/B`, `decoderG_A/B`, and `discriminator_A/B` widened from `5,000` HVGs to all `8,694` frozen Track 3 genes (`60` epochs, fold-local DE-weighted MSE).
5. **PrePR-CT readout head bug fix, untreated-control coexpression graphs, and exact condition-grouped EMD:**
   - Upstream `PR_Model` hardcodes `Linear(hidden_channels + d_drug, 978)` (LINCS L1000 landmark dimension) instead of `n_genes`; our faithful port sets output dimension to `n_genes = 8,694`.
   - Per-cell-line coexpression graphs (`[mean, std]` node features, top `250,000` `|r|` non-self directed edges) are computed strictly from untreated control cells (held-out cell line uses only its permitted marginal untreated controls, zero treated-cell leakage), trained for `100` epochs with exact condition-grouped Earth Mover's Distance (`ot.lp.emd2`).

## Artifact Locations

- **Adapters, Declarations & Tests:**
  - `configs/models/scgenept.toml`, `models/scgenept/train_predict.py`
  - `configs/models/txpert-xcell-gat.toml`, `models/txpert_xcell/{extend_string_v11_5.py,audit_cohort.py,train_predict.py}`
  - `configs/models/vci.toml`, `models/vci/train_genetic_context.py`
  - `configs/models/cyclecdr.toml`, `models/cyclecdr/train_predict.py`
  - `configs/models/prepr-ct.toml`, `models/prepr_ct/train_predict.py`
  - `configs/models/envs/chem-round6.requirements.lock.txt`
  - `scripts/evaluate_atlas_production_benchmark.py`, `scripts/supervise_round6.py`
  - `tests/test_round6_adapters.py`
- **Local Audit, Receipt & Combined Ranking Tables:**
  - `analyses/ranking_sensitivity/round6-audits/{prepilot-candidate-audits.json,txpert-xcell-vocabulary-audit.json,txpert-xcell-target-mapping.csv}` (round-6 working-copy receipts; not retained in the repository or on SDS)
  - `analyses/ranking_sensitivity/round6/{pilot-projections.json,production-queue.json,verified-folds.json,score-checksums.json,all-225-score-checksums.json,provenance.json,analysis-manifest.json,paired-score-intervals.csv,protocol-rankings.csv,protocol-winners.csv,winner-shares.csv,task-protocol-disagreement.csv,factor-sensitivity.csv,concrete-factor-contrasts.csv,aggregation-comparisons.csv,bump-plot-source.csv,bump-plot-candidates.csv}`
- **Shared SDS Production & Results Roots (`/tmp/sds-hd/sd22b002/projects/scPertEval-reproducibility/`):**
  - Production runs (`19 / 19` folds): `runs-round6-20261209/`
  - Combined `23 / 14 / 18` (`225`-bundle) score details & analysis: `results/ranking-sensitivity-round6-atlas-6ecd92a-scperteval-a957c57/`
