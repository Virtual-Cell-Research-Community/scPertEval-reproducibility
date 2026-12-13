# Ranking-sensitivity model expansion

> **Current manuscript snapshot (13 December 2026 — 23 / 14 / 17 models, 222 model–fold bundles):** See [round6-model-expansion.md](round6-model-expansion.md), [independent-audit-20261211.md](independent-audit-20261211.md), [round5-model-expansion.md](round5-model-expansion.md), [garm-pie-crisp.md](garm-pie-crisp.md), [morph-track1.md](morph-track1.md), [ranking-sensitivity-model-expansion-summary.md](ranking-sensitivity-model-expansion-summary.md), and [analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/](../analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/README.md) (Atlas `d2b3bcb`, scored against the identical 124-family task manifest from `6ecd92a`; scPertEval `a957c57`; SDS `results/ranking-sensitivity-atlas-d2b3bcb-scperteval-a957c57`). The record below documents the initial 5 December 2026 expansion round (`16 / 9 / 11` models).

The 5 December 2026 expansion used seed 42 and has now been scored under the repository's pinned PerturbationEvaluationAtlas `7163d15` and scPertEval `a957c5760754b6290f5baf2683447419274acbdb` release (124 eligible protocol families). The tables below report the `a957c57` / `7163d15` results; the initial expansion snapshot scored on Atlas `11f3618` and scPertEval `abf73f4` (122 families) is preserved alongside it.

The linked source data include the final rankings, fold inventory, stage timings and paired scLAMBDA results ([current `a957c57` source data](../analyses/ranking_sensitivity/model-expansion-a957c57/); [initial `abf73f4` source data](../analyses/ranking_sensitivity/model-expansion-abf73f4/)). Prediction archives are stored under `runs-model-expansion/` on shared storage (`runs/` and `secondary/`).

Each score completion records the hashes of the evaluator, experiment, split, protocol manifest, eligible families and prediction. All 65 Track 1 and 28 Track 2 baseline score bundles matched the corresponding new folds on those evaluation inputs. Native scLAMBDA replaces the earlier scLAMBDA entry when assembling the expanded Track 1 panel. The separate paired comparison uses `secondary-scores`. Each run's `resolved-run.json` identifies its isolated source snapshot, input checksums and command.

All 34 primary model–fold runs and five secondary scLAMBDA populations passed. Across the primary exports there are 1,113,308 predicted population rows, counting each model separately. An independent final read checked file hashes against the scored bytes and verified the exact gene order, per-condition observed counts and finite expression values. The per-fold record is `verification/fold-inventory.csv` in the run archive. The 39 population checks are in `verification/populations`. The stage-level Occam table is `verification/occam-stage-times.csv`.

| Track | Primary model–fold runs | Ranked models | Eligible protocols | Protocol pairs choosing different winners, original → expanded |
|---|---:|---:|---:|---:|
| Unseen genetic target | 20 | 16 | 124 | 61.55% → 64.45% |
| Genetic context transfer | 8 | 9 | 124 | 50.39% → 53.40% |
| Chemical context transfer, 24 hours | 6 | 11 | 104 | 46.53% → 51.77% |

## Hardware and interrupted training

The benchmark used two NVIDIA RTX A6000 GPUs with 48 GB each and two NVIDIA RTX PRO 6000 Blackwell Max-Q GPUs with 96 GB each. Each GPU ran one independent model–fold assignment at a time. During the Track 2 RPE1 fit, Occam released its GPU at response epoch 39 when another workload needed the device. Occam then replayed the response stage at seed 42 from the verified fold-local decoder. The interrupted response added 1,231.58 seconds (0.34 hours) to device occupancy. All four model stages, the population export and the final exact-command restart passed.

## Track 1

The five folds contain 271, 271, 270, 270 and 270 held-out targets, respectively. All 1,352 targets use the same ordered 8,563-gene axis. The population exports contain 36,972, 37,695, 37,495, 38,818 and 36,678 cells. Each condition matches its observed size. Model manifests and completion records bind each archive to its checksums.

- **Wong's CRISPR-informed mean** uses every treated development cell. The full fold 0 point export took 11.26 seconds on CPU and 5,907,440 KiB peak host RSS. Folds 1–4 together took 30.07 seconds. The five point predictions and their five control-residual population lifts are in `runs/replogle-weissman-2022-k562-essential/crispr-informed-mean`.
- **Native scLAMBDA** used the five matching, checksum-verified original checkpoints. The five exports took 197.85, 200.32, 204.36, 201.76 and 200.29 seconds, respectively. Sampled GPU peaks were 466, 510, 502, 514 and 498 MiB. The native populations and their exact generated-cell centroids are in `runs/replogle-weissman-2022-k562-essential/sclambda-native`.
- **Matched scLAMBDA lift** uses those archived native-cell centroids. Readback checks covered 187,658 cells and 11,577,176 target–gene means across all five folds. All centroids were nonnegative, so clipping changed zero coordinates. The largest absolute deviation between a post-lift mean and its native-cell mean was below 4.65 × 10⁻⁷ expression units. The per-condition errors and clipping counts are in `secondary/replogle-weissman-2022-k562-essential/sclambda-native-centroid-lift/fold-*/seed-42/logs/metrics.csv`. The expanded primary ranking includes native scLAMBDA once. Across 124 eligible protocols, the paired comparison gave native and lifted populations 33 outright wins each, with 58 ties under the frozen tolerance. The largest absolute mean-score difference across the 83 centroid protocols was 3.70 × 10⁻⁷. The 15 population protocols favored the lift 12 times and the native output three times. Protocol-level values are in [`secondary-sclambda/protocol-means.csv`](../analyses/ranking_sensitivity/model-expansion-a957c57/secondary-sclambda/protocol-means.csv).
- **Scouter** ran in the locked Linux Pixi environment with the GenePT v2 table whose SHA-256 is `cd64611edab310b517cbb461295605a37821f6cd4f8ddae90ba18a2f861a6618`. Its batched implementation of the upstream loss passed value and gradient comparisons, including unbalanced conditions and unequal gene masks. Fold 0 took 323.52 seconds including export, used 1,770 MiB of GPU memory and 20,180,792 KiB peak host RSS. All five production folds completed in 323.52, 288.96, 297.52, 289.41 and 315.72 seconds, respectively. Their respective sampled GPU peaks were 1,770, 1,770, 1,286, 1,770 and 1,770 MiB. The canonical `runs/replogle-weissman-2022-k562-essential/scouter` resolves to the production archive in `fast-runs`. The uncompleted original-loss timing run is retained under `diagnostics/scouter-reference-loss`.

**Occam** completed all five full-budget scratch fits. The five nonoverlapping test folds cover 1,352 targets and 187,658 cells. The GPU launchers ran for 11.03 hours in total. The table gives synchronized model-stage times, full launcher time and sampled device peak. Exact-command restarts, hardware UUIDs, host RSS, checkpoint provenance and prediction hashes are indexed in `occam-runtime/reports/track1/production-current.json`.

| Fold | GPU | Masked (s) | Unmask (s) | Decoder (s) | Response (s) | Export (s) | Launcher (h) | GPU peak (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | RTX PRO 6000 Blackwell | 464.96 | 581.41 | 1,211.42 | 3,974.77 | 93.93 | 1.91 | 6,422 |
| 1 | RTX A6000 | 1,079.55 | 1,538.89 | 2,907.21 | 6,341.62 | 114.17 | 3.49 | 6,056 |
| 2 | RTX PRO 6000 Blackwell | 408.58 | 665.59 | 1,185.45 | 3,520.38 | 14.95 | 1.72 | 6,420 |
| 3 | RTX A6000 | 726.44 | 1,086.88 | 2,292.49 | 5,153.72 | 14.93 | 2.59 | 6,056 |
| 4 | RTX PRO 6000 Blackwell | 311.26 | 507.88 | 1,086.97 | 2,806.12 | 9.80 | 1.32 | 6,420 |

### Final Track 1 rankings

The final panel contains 16 models, 80 model–fold score bundles and 2,682,368 score rows. All 124 protocols and 7,626 protocol pairs passed the frozen coverage rule. TabICL won 67 protocols, scGPT 23, PRESAGE 22, fMLP-GenePT six, Wong’s mean three and native scLAMBDA three. Scouter’s best rank was second and Occam’s was third. Their median ranks were tenth and fourteenth, respectively. Winners differed in 4,915 of 7,626 protocol pairs (64.45%), up from 4,694 (61.55%) in the 13-model panel. [Track 1 protocol rankings](../analyses/ranking_sensitivity/model-expansion-a957c57/track1/protocol-rankings.csv)

## Track 2

**LatentAdditive** used the pinned PerturBench revision and published training defaults. Validation selected the checkpoint. Each training or validation cell was paired with a control from its own context. Held-out inference sampled controls from that context's marginal pool. Fold 0 produced 45,289 cells across 480 conditions and 6,640 genes. The complete run took 301.11 seconds, peaked at 5,374 MiB of GPU memory and 9,791,944 KiB of host RSS, and passed checksum-verified restart. The archives are in `runs/replogle-nadig-four-context-50-cell/latent-additive`.

All four LatentAdditive exports passed the same checks, yielding 171,491 cells over 1,920 target–context populations. The times below include checkpoint archival, full prediction export and validation.

| Held-out context | Predicted cells | Wall time (s) | Peak GPU (MiB) |
|---|---:|---:|---:|
| K562 | 45,289 | 301.11 | 5,374 |
| RPE1 | 44,188 | 290.82 | 5,376 |
| HepG2 | 36,725 | 354.98 | 5,374 |
| Jurkat | 45,289 | 309.45 | 5,374 |

**Occam** has verified STRING v11.5 evidence for all three targets absent from the upstream vocabulary. The extensions preserve the upstream graph and include both directions of each edge to an original vocabulary member.

| Screen symbol | Screen Ensembl gene | STRING protein | Distinct partners in original graph vocabulary |
|---|---|---|---:|
| ALG1L | ENSG00000189366 | 9606.ENSP00000482705 | 505 |
| C14orf178 | ENSG00000197734 | 9606.ENSP00000348145 | 21 |
| CCDC144NL | ENSG00000205212 | 9606.ENSP00000328054 | 29 |

`occam-track2/graphs/extension.json` records input URLs, response hashes and output hashes. The track adapter checks every screen's stable gene identity and keeps the original measured expression axes.

All four full-budget Track 2 Occam folds passed on 171,491 cells. The table gives synchronized stage times and full launcher time, including checkpoint I/O and, for RPE1, both attempts. The four launchers occupied GPUs for 8.55 hours in total. The accepted stages and exports accounted for 7.94 hours. Per-fold checkpoints, resident memory and process telemetry are indexed in `occam-track2/completed-production.json`.

| Holdout | Masked (s) | Unmask (s) | Decoder (s) | Response (s) | Export (s) | Launcher (h) | GPU peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| K562 | 811.86 | 1,187.22 | 2,330.13 | 6,071.92 | 106.39 | 3.06 | 6,488 |
| RPE1 | 492.31 | 690.29 | 1,118.65 | 3,068.16 | 10.64 | 1.90 | 7,324 |
| HepG2 | 635.37 | 1,145.96 | 1,950.77 | 5,043.53 | 15.05 | 2.49 | 6,528 |
| Jurkat | 215.07 | 352.23 | 842.98 | 2,498.91 | 9.55 | 1.10 | 7,506 |

The final nine-model Track 2 panel qualified all 124 protocols (36 model–fold score bundles and 2,142,720 score rows). The linear baseline won 77, the fold mean 35, Occam six, CPA two, no-change two, bioLORD one and STATE one. All six Occam wins used transposed retrieval with pseudobulk expression and absolute or squared error. Occam’s median rank was fourth and LatentAdditive’s was 6.5 (seventh on the 122-protocol `abf73f4` snapshot, where LatentAdditive alone changed no winner before adding Occam). Winners differed in 4,072 of 7,626 protocol pairs (53.40%), compared with 3,843 (50.39%) in the seven-model panel. [Track 2 protocol rankings](../analyses/ranking_sensitivity/model-expansion-a957c57/track2/protocol-rankings.csv)

### Occam representative timing

The projection uses one whole epoch at the frozen row and gene counts for each of the four upstream stages, followed by a full population export. Production uses 100 masked pretraining epochs, 100 unmasking epochs, 200 decoder epochs and 150 response epochs. Each stage hands its fold-specific checkpoint to the next.

The reference Torch wheel could not execute a kernel on Blackwell. For the compatible runtime, the same scratch decoder and inputs gave relative L2 discrepancies of 3.15 × 10⁻⁷ in output, 6.98 × 10⁻⁸ in loss and 6.71 × 10⁻⁶ in input gradient against the reference CPU implementation. Track 2's Blackwell response epoch took 66.80 seconds including validation, with 6.468 GB of CUDA memory reserved.

The final Track 1 canary used the production, alias-resolved feature table and passed the reference A6000 gate. Its four full-data epochs took 18.47, 22.50, 24.62 and 98.28 seconds. Full export took 22.55 seconds. Scaling each stage to its published budget projected 6.61 GPU-hours per fold, with 6.35 GB peak GPU memory. The ordinary prediction manifest verified all 271 test conditions, 36,972 cells and 8,563 ordered genes. A repeat command preserved the checksum-valid completion record.

The fold-specific scratch response checkpoint produced bit-identical FP32 and BF16 outputs, loss and gradients on the same A6000 with Torch 2.4.1 and Torch 2.9.1. Across A6000 and Blackwell, the fixed BF16 example had output correlation 0.999607, relative output L2 difference 2.26%, and relative gradient difference 27.6%. The same cross-device FP32 check had relative output and gradient differences of 3.84 × 10⁻⁶ and 4.96 × 10⁻⁵. The archive records the device and runtime per fold.

The Track 1 Blackwell canary projected 4.62 GPU-hours, peaking at 6.715 GB. Its four stages took 14.76, 16.55, 29.09 and 51.13 seconds. Full export took 12.53 seconds. The final Track 2 reference canary projected 7.13 GPU-hours. Its four stages took 23.93, 17.12, 25.11 and 109.56 seconds, and full export took 121.45 seconds. The sampled device peaks were 2,022, 2,294, 2,376, 6,488 and 2,608 MiB, respectively. All 45,289 predictions in the 480-condition, 6,640-gene Track 2 export passed verification. Both the four-stage checkpoint reuse and the completed-archive restart passed.

### Occam knowledge assets and licensing

The Occam source is MIT licensed. Its archived feature sidecar traces the precomputed ESM2 vectors to a GenBio dataset whose section 1.2.2 restricts some uses of its outputs to train similar models. The scratch runs use independently computed ESM2 features from the MIT-licensed 650M model and UniProt human reference sequences. The fold-specific representation, expression decoder and perturbation-response model start from random initialization or the preceding scratch stage. [Occam source license](https://github.com/IhabBendidi/Occam/blob/9ddb890e65ca1ec2f81882c78311002a75b52f67/LICENSE), [released asset provenance](https://github.com/IhabBendidi/Occam/blob/9ddb890e65ca1ec2f81882c78311002a75b52f67/data/assets/esm2_t33_650M_UR50D_occam_rhj_fewshot.pkl.json), [GenBio dataset license](https://huggingface.co/datasets/genbio-ai/foundation-models-perturbation/raw/d67ba21019814bb55dbdb448b3b84d18bbc693b8/LICENSE), [ESM2 model card](https://huggingface.co/facebook/esm2_t33_650M_UR50D), [UniProt terms](https://rest.uniprot.org/help/license).

The text vectors come from Chen and Zou's GenePT v2 release. GenePT v2, STRING interactions, UniProt reference sequences and Gene Ontology data carry CC BY 4.0 terms. The STRING extension records the changes to the authors' graph. [GenePT v2](https://zenodo.org/records/10833191), [STRING licensing](https://string-db.org/cgi/access?footer_active_subpage=licensing), [UniProt terms](https://rest.uniprot.org/help/license), [GO citation policy and terms](https://geneontology.org/docs/go-citation-policy/).

## Track 3

The frozen experiment requests 24-hour exposures and a panel selected by the declared HVG/DE procedure. The current prepared view has 25,861 cells, all at 24 hours, and 8,694 genes. Its SHA-256 is `f18d5db7df17a55d1b8bac8664ee68b2cb87dff76fea1812ed1a5ee780380143`. The historical 8,811-gene view has 27,940 cells, including 825 treated cells and 2,082 controls at 72 hours. Its SHA-256 is `6d32e169a72a111476057b7dffeb3c80933e8fbf44b7d03b7af1823ad0545749`. Both have 33 evaluation conditions. Filtering the historical archive to 24 hours would leave 25,033 cells, 828 fewer than the current 24-hour view, because cell selection occurred before gene-panel construction. Production used the frozen 24-hour cohort and its 8,694-gene panel. The reruns and comparisons use the existing all-24-hour view. Its 33 conditions require 3,288 cells for A549, 3,262 for K562 and 3,297 for MCF7. All 27 archived baseline score bundles were matched to their 8,694-gene prediction files by artifact SHA-256.

All three LatentAdditive production folds passed on the approved view. Each produced exactly 33 condition populations and 8,694 ordered genes, for 9,847 cells in total. Wall times were 113.34 seconds (A549), 116.02 seconds (K562) and 110.57 seconds (MCF7). Device peaks were 5,648, 5,630 and 5,712 MiB. The production archive is `runs/sciplex3-nine-drug-context-transfer/latent-additive` and the audit is `latent-additive/logs/chemical-24h/track3-summary.txt`.

CMonge-RDKit also passed all three 24-hour folds. Each used one full-gene autoencoder, a frozen latent cache, and one transport model for all drug–dose conditions. The 10,000 synchronized OT steps include the scheduled in-sample diagnostics for this fixed-budget fit. Every fold produced the exact observed sizes on all 33 conditions and 8,694 genes, and passed checkpoint, cache and restart checks. GPU memory peaked at 2,704 MiB on each fold. The production archive is `runs/sciplex3-nine-drug-context-transfer/cmonge-rdkit`.

| Held-out context | Full-gene AE (s) | Latent cache (s) | OT and diagnostics (s) | Full export (s) | Process wall (s) |
|---|---:|---:|---:|---:|---:|
| A549 | 8.09 | 0.34 | 37.32 | 25.86 | 75.12 |
| K562 | 9.35 | 0.35 | 38.97 | 30.60 | 82.45 |
| MCF7 | 9.49 | 0.35 | 33.83 | 25.43 | 72.32 |

Across the eleven-model chemical panel, 104 of 108 scored protocols met the frozen headline eligibility rule. SAMS-VAE-S won 70, trVAE 17, the fold mean seven and the linear baseline four. CMonge-RDKit and LatentAdditive each won two protocols, with median ranks of fifth and ninth, respectively. biolord and scDisInFact each won one. The number of protocol pairs choosing different winners increased from 2,492 of 5,356 (46.53%) in the original panel to 2,773 (51.77%). [Track 3 protocol rankings](../analyses/ranking_sensitivity/model-expansion-a957c57/track3/protocol-rankings.csv)

CMonge's historical timing artifacts are in `historical-timing/runs/sciplex3-nine-drug-context-transfer/cmonge-rdkit`. Its A549 fold took 13.06 seconds for the full-gene autoencoder, 0.60 seconds for the latent cache, 59.13 seconds for 10,000 synchronized OT steps including periodic diagnostics, and 40.25 seconds for export. The process took 118.43 seconds and peaked at 2,380 MiB of GPU memory. The K562 and MCF7 folds took 131.39 and 104.24 seconds and peaked at 2,382 and 2,380 MiB, respectively. Their stage logs are alongside the A549 archive. Historical LatentAdditive timing artifacts are in `latent-additive/timing-only/sciplex3-mixed-24-72h`. These runs were started before the exposure audit revealed the conflict. They have been excluded from the expansion rankings.
