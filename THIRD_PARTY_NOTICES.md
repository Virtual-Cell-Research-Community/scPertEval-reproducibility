# Third-party software and artifacts

This repository contains orchestration and adapters for independently
developed models. It does not place those models, their pretrained weights, or
their associated data under a repository-wide license. The terms published by
each upstream project or artifact provider control their use.

In particular:

- **Non-commercial / custom source terms:**
  - [PRESAGE](https://github.com/Genentech/PRESAGE) is fetched from a pinned
    upstream revision when its environment is built (`LicenseRef-Genentech-NonCommercial-1.0`).
  - [TxPert](https://github.com/valence-labs/TxPert) (`txpert-public`) is fetched
    from a pinned upstream revision when its environment is built (`LicenseRef-Recursion-NonCommercial-EULA`).
  - [CellFlow](https://github.com/theislab/cellflow) (via the pinned
    [CellSimBench / Perturbation-Models-Outperform-Baselines](https://github.com/shiftbioscience/Perturbation-Models-Outperform-Baselines)
    configuration) is governed by the `PolyForm-Noncommercial-1.0.0` license.
- **Copyleft terms:**
  - [scLAMBDA](https://github.com/gefeiwang/scLAMBDA) is fetched from a pinned
    upstream revision when its environment is built (`GPL-3.0-only`).
- **Open-source model packages and adapters:**
  - The expansion uses pinned source revisions of Scouter, Occam, CMonge
    and the PerturBench LatentAdditive model. The Occam adapter records
    the separate terms for its graph and embedding inputs. [Scouter](https://github.com/PancakeZoy/scouter),
    [Occam](https://github.com/IhabBendidi/Occam), [CMonge](https://github.com/AI4SCR/conditional-monge-gap),
    [PerturBench](https://github.com/altoslabs/perturbench), [Occam feature provenance](models/occam/README.md).
  - [GEARS](https://github.com/snap-stanford/GEARS),
    [scGPT](https://github.com/bowang-lab/scGPT),
    [STATE](https://github.com/ArcInstitute/state) (`arc-state`),
    [TabICLv2](https://github.com/PriorLabs/TabICL) / [tfm-perturbation](https://github.com/royerlab/tfm-perturbation),
    [GenePert](https://github.com/zou-group/GenePert),
    [fMLP](https://github.com/shiftbioscience/Perturbation-Models-Outperform-Baselines),
    [CPA](https://github.com/theislab/cpa) (`cpa-tools`),
    [bioLORD](https://github.com/nitzanlab/biolord),
    [scDisInFact](https://github.com/ZhangLabGT/scDisInFact),
    [trVAE](https://github.com/theislab/trvaep) / [scArchon](https://github.com/hdsu-bioquant/scArchon),
    and [SAMS-VAE(S)](https://github.com/altoslabs/perturbench) (`BSD-3-Clause`, wrapping [sams-vae](https://github.com/insitro/sams-vae))
    and their transitive dependencies are installed from their upstream
    distributions or pinned source revisions. Their upstream licenses continue to apply.
- **External checkpoints, gene embeddings, and datasets:**
  - Pretrained checkpoints, frozen representation tables (`ESM2` `facebook/esm2_t48_15B_UR50D`,
    `GenePT`, `STRING`, `BioGPT`, `DepMap`, `CellProfiler`), model caches, and datasets
    are downloaded separately. Their source-specific terms continue to apply and
    they are not redistributed by this repository.

The model-environment recipes (`configs/models/*.toml`, `models/*/vendor/*/recipe.yaml`)
and lock files (`models/pixi.lock`) record the exact sources and revisions used by the
workflows. This notice is an inventory aid, not a replacement for the upstream license
texts and not legal advice.
