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
standardize perturbation fields, apply technical cell and gene QC, apply the
`< 0.5` CRISPRi residual-expression knockdown filter across all four cell lines
(guarding targets with zero control expression as `NaN`), score cell cycle
using the pinned Regev gene list, and calculate the historical VST annotations.
Nadig Ensembl-disambiguated gene-symbol columns are merged into canonical
symbols. `X` is restored to integral raw counts before writing.

## sci-Plex3

The sci-Plex3 adapter combines the corrected scPerturb v1.4 count matrix with
compound metadata from the original publication repository at immutable commit
`6bab132d9f7efe677d4b02cdc1c56890ec946812`. It retains assigned observations
and vehicle controls and derives canonical parent SMILES and InChIKeys without
discarding the published strings. Context-transfer preparation explicitly
restricts observations to the 24-hour exposure timepoint (`time == 24`) and
selects an unsupervised, outcome-free global panel of the top 8,811 highly
variable genes (`flavor="seurat"`) fitted strictly on unperturbed vehicle
control cells across the three cell lines. The upstream records do not specify
a data license, so users must evaluate their intended reuse independently.

## Frozen context-transfer cohorts

The genetic cohort is the strict intersection of perturbations with at least
50 treated cells in each of K562, RPE1, HepG2, and Jurkat after uniform
`< 0.5` CRISPRi residual-expression filtering across all four cell lines. It
contains 458 targets and 1,832 held-out context–target evaluation populations.

The chemical cohort follows the scPerturBench sci-Plex3 task definition: nine
drugs, four doses, and three cell lines. All 36 drug–dose conditions are valid
for point evaluations. Three conditions have fewer than 50 observations in at
least one cell line and are excluded from the population-evaluation stratum,
leaving 33 fixed drug–dose conditions. This keeps the competitor and condition
sets fixed within each evaluation stratum.
