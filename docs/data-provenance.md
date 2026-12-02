# Data provenance

## Contract

The repository does not redistribute raw or processed expression matrices.
Each declaration under `configs/datasets/` pins:

- the authoritative public URL, release, byte size, and checksum;
- the public preparation adapter and dataset-specific options;
- the required observation fields and raw-count `X` contract; and
- the dimensions, byte size, and SHA-256 of a validated reference output.

`workflows/data.py` downloads to an immutable dataset-specific raw directory,
verifies every artifact before use, writes one canonical processed H5AD, and
checks public regeneration against the reference artifact. The checksums are
validation targets, not redistributed data.

The root `.python-version` pins CPython 3.11, the interpreter series used for
the validated canonical preparations (CPython 3.11.18 on Helix). This matters for exact regeneration because
the lock contains distinct scientific-Python builds for Python 3.11 and 3.12;
their raw counts and filtering agree, but a few derived floating-point QC
annotations can differ at machine precision.

## CRISPRi screens

The Replogle and Nadig adapters start from scPerturb v1.4 raw-count H5ADs. They
standardize perturbation fields, apply technical cell and gene QC, reproduce
the historical CRISPRi residual-expression rule, score cell cycle using the
pinned Regev gene list, and calculate the historical VST annotations (including
the historically misnamed `var["mean_log1p_norm_count"]` column, which records
pre-`log1p` median-total-normalized mean counts and is kept unchanged solely to
preserve the exact reference-output byte sizes and SHA-256 checksums, while
remaining unused by downstream workflows). Nadig
duplicate gene-symbol columns are merged; RPE1 deliberately records but does
not filter on single-cell `< 0.5` residual target expression so that its weaker
KOX1 KRAB construct in p53-wildtype cells retains core essential ribosomal and
chaperone targets. `X` is restored to integral raw counts before writing.

## sci-Plex3

The sci-Plex3 adapter combines the corrected scPerturb v1.4 count matrix with
compound metadata from the original publication repository at immutable commit
`6bab132d9f7efe677d4b02cdc1c56890ec946812`. It retains assigned observations
and vehicle controls and derives canonical parent SMILES and InChIKeys without
discarding the published strings. Context-transfer preparation restricts
observations to the 24-hour exposure timepoint (`time == 24`). The upstream
records do not specify a data license, so users must evaluate their intended
reuse independently.

## Frozen context-transfer cohorts

The genetic cohort is the strict intersection of perturbations with at least
50 treated cells in each of K562, RPE1, HepG2, and Jurkat. It contains 480
targets and 1,920 held-out context–target evaluation populations.

The chemical cohort follows the scPerturBench sci-Plex3 task definition: nine
drugs, four doses, and three cell lines. All 36 drug–dose conditions are valid
for point evaluations. Three conditions have fewer than 50 observations in at
least one cell line and are excluded from the population-evaluation stratum,
leaving 33 fixed drug–dose conditions. This keeps the competitor and condition
sets fixed within each evaluation stratum.
