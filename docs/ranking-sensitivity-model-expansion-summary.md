# How the model expansion changed the scPertEval benchmark

*7 December 2026*

We expanded the model panel to test how often changing the evaluation protocol changes which perturbation-response model ranks first. In the final manuscript analysis, **65% of protocol pairs selected different winners for unseen genetic targets, 54% for genetic context transfer, and 59% for chemical context transfer**. Adding the last nine model–task combinations left the two genetic winner-disagreement rates unchanged and raised the chemical rate from 53.0% to 59.2%. [Final analysis and provenance](../analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/README.md)

## What we benchmarked

| Task | Held-out prediction | Output genes | Folds | Final models | Eligible protocols | Protocol pairs with different winners |
|---|---|---:|---:|---:|---:|---:|
| Unseen genetic targets | 1,352 K562 CRISPRi targets, each held out once | 8,563 | 5 | 20 | 124 | 4,937 / 7,626 (64.74%) |
| Genetic context transfer | 480 shared targets in each of K562, RPE1, HepG2, and Jurkat | 6,640 | 4 | 11 | 124 | 4,100 / 7,626 (53.76%) |
| Chemical context transfer | 33 drug–dose conditions in each of A549, K562, and MCF7 at 24 hours | 8,694 | 3 | 14 | 104 | 3,173 / 5,356 (59.24%) |

Each task used frozen folds, seed 42, and the full cohort. Models with checkpoint selection used the designated validation set. Fixed-budget models used the full development pool. Context-transfer models had access to controls from the held-out cell line. Observed treated-cell counts determined the size of population predictions. All models were scored on the same ordered gene panel and normalized log-expression scale within a task. The chemical cohort was checked against exposure-time metadata after we found that an earlier 8,811-gene view included 72-hour cells. [Study design](study-design.md) · [Cohort and run verification](model-expansion-results.md)

## How the panels grew

| Stage | Unseen genetic targets | Genetic context transfer | Chemical context transfer |
|---|---|---|---|
| First expansion | Scouter, native scLAMBDA, Wong’s CRISPR-informed mean, and OCCAM | LatentAdditive and OCCAM | LatentAdditive and CMonge-RDKit |
| Second expansion | biolord (GO-conditioned) | GPerturb and CellFlow | PRnet, Squidiff, and CellFlow |
| Final expansion | PerturbNet, AttentionPert, and scELMo–GEARS | — | — |

We used dated OpenAlex citation counts and examples of independent benchmark use to inform the shortlist. Admission depended on task fit, verified features, full output coverage, and a representative fold projected to fit within 24 GPU-hours and 48 GB on one GPU. CellGemma was postponed and BiPert was excluded. The initial CPU smoke tests established that the adapters could export predictions. Production runs used isolated environments and outputs, with one independent model–fold assignment per available GPU. Checks covered checkpoint provenance, restart behavior, gene and condition identities, finite values, and population sizes. [Candidate evidence and timing gates](model-expansion-shortlist.md) · [Production records](model-expansion-results.md)

Every model in the final expansion completed all five production folds. Measured per-fold runtimes ranged from 0.74 to 2.16 hours for scELMo–GEARS, 0.91 to 2.23 hours for PerturbNet, and 4.56 to 7.37 hours for AttentionPert. Their respective peak GPU memory use was 2.43, 5.03, and 10.81 GiB. [Per-fold measurements](../analyses/ranking_sensitivity/track1-third-expansion/third-round-summary.json)

### Implementation decisions

- **OCCAM and Scouter.** OCCAM trained from scratch within every fold because its released checkpoints had benchmark exposure. Verified STRING interactions supplied graph features for the three missing genetic-context targets, ALG1L, C14orf178, and CCDC144NL. Scouter used the pinned GenePT v2 table. [First expansion report](model-expansion-results.md)
- **Native populations and predicted means.** Native scLAMBDA used the five matching original checkpoints and counted once in Track 1. We also took the means of its exact generated cells and reconstructed populations from those means using control-cell residuals. Across 187,658 cells, clipping changed zero centroid coordinates and the largest post-reconstruction mean error was below 4.65 × 10⁻⁷ expression units. This isolates what cell-level protocols detect when predicted means agree. [Native-versus-lifted checks](model-expansion-results.md)
- **Unseen-target conditioning.** biolord (GO-conditioned) represented an unseen target through its weighted Gene Ontology neighbors. PerturbNet generated native populations with a fold-trained expression model and conditional flow. AttentionPert and scELMo–GEARS predicted centroids and used the common population reconstruction for cell-level protocols. [Adapters and feature coverage](model-expansion-shortlist.md)
- **Context transfer.** The historical Track 1 CellFlow run stayed in the panel. New CellFlow fits targeted the two context-transfer tasks. For genetic transfer we verified ESM2 vectors for all 480 targets, including the archived 187-residue ALG1L sequence supported by both UniProt and Ensembl. LatentAdditive paired training and validation cells with controls from their own context. CMonge-RDKit fitted one full-gene autoencoder per fold, cached the latent representations, and trained one transport model jointly across drugs and doses. [Feature provenance](model-expansion-shortlist.md) · [Training and export details](model-expansion-results.md)

## What changed the winner

- **Unseen genetic targets.** Seven models won at least once. TabICLv2 won 67 of 124 protocols. Switching an otherwise matched pseudobulk R² protocol from all genes to the top 50 differentially expressed genes (DEGs) moved first place from TabICLv2 to scGPT. Among the final additions, PerturbNet had a median rank of 11th and a best rank of 2nd, AttentionPert ranked 14th and 3rd, and scELMo–GEARS ranked 17th and 9th. biolord (GO-conditioned) ranked 10th by median and reached 5th. These ranks are all out of 20.
- **Genetic context transfer.** Seven models won at least once. The linear baseline won 77 of 124 protocols and the training-mean baseline won 34. CellFlow reached 2nd and GPerturb reached 3rd. Both additions affected the model order below first place.
- **Chemical context transfer.** Ten models won at least once. SAMS-VAE won 64 of 104 protocols. PRnet won six protocols focused on DEGs. Squidiff ranked 14th by median but won the DEG-recall protocol. Across matched chemical comparisons, switching between pseudobulk and single-cell evaluation, with a compatible metric for each, changed the winner in 54 of 71 cases (76%).

Feature selection illustrates why the specific protocol choice matters. Across the three tasks, switching from all genes to 2,000 highly variable genes changed the winner in **1 of 60** matched comparisons. Switching from all genes to the top 50 DEGs changed it in **21 of 29**. Each comparison kept the remaining evaluation choices fixed. [Protocol rankings](../analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/protocol-rankings.csv) · [Winner shares](../analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/winner-shares.csv) · [Matched comparisons](../analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/concrete-factor-contrasts.csv)

## Which results went into the paper

The overnight runs used an earlier evaluator covering 122 genetic protocols. For the manuscript, we reused the verified predictions and rescored all 37 additional model–fold combinations under **scPertEval `a957c57` and Atlas `6ecd92a`**. We verified the 149 existing score files against their recorded checksums and combined them with the 37 new files. The resulting primary analysis contains **186 model–fold score files and 6,121,528 score rows**. The chemical task had 108 applicable protocols, of which 104 passed the coverage requirement.

Scores were averaged across conditions within each fold and then equally across folds. Each protocol had equal weight, with tied winners sharing a vote. Each protocol pair was compared on its common ground-truth-defined conditions and needed at least 75% coverage in every fold. We checked 5,300 model-by-protocol mean scores when computing 95% intervals from 1,000 paired resamples of perturbation identities. These intervals describe variation across perturbations at the frozen training seed. [Score intervals](../analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/paired-score-intervals.csv) · [Provenance and checksums](../analyses/ranking_sensitivity/model-expansion-6ecd92a-a957c57/provenance.json)

The first expansion was merged into the benchmark repository’s public main branch. The final primary results are in this worktree. The local manuscript incorporates them in the abstract, results, model descriptions, Figure 3, supplementary figures, and exact-count table. The rebuilt PDF was checked against those outputs. The latest benchmark and manuscript changes are uncommitted as of 7 December. [Manuscript source](../../MetricsPaper/main.tex) · [Compiled manuscript](../../MetricsPaper/main.pdf)
