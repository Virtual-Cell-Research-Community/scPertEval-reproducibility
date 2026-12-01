# SAMS-VAE(S) Configuration & Manuscript Disclosure (Section 8.2, p. 33)

This note documents the exact architecture and hyperparameter provenance of `sams-vae-s` (`models/sams_vae_s/train_predict.py`, `configs/models/sams-vae-s.toml`) and provides drop-in manuscript text for Section 8.2 (*Ranking-Sensitivity Analysis*, `\paragraph{Benchmark tasks and models.}`, p. 33).

## Code-Verified Facts

1. **Architecture variant (`SAMS-VAE(S)`, not sparse `SAMS-VAE`):**
   - `PUBLISHED_CONFIGURATION` sets `disable_sparsity = True` and `disable_e_dist = True` in `perturbench.modelcore.models.sams_vae.SparseAdditiveVAE` (`altoslabs/perturbench@c84038bc1ea409aa54f3832cfa6f34f5059adf0c`).
   - Unlike canonical sparse `SAMS-VAE` (Bereket & Karaletsos, NeurIPS 2023), this PerturBench ablation (`SAMS-VAE(S)`) disables both the Bernoulli sparse mechanism-shift mask and the variational global perturbation-effect distribution, learning a dense deterministic embedding per drug–dose condition (`mask_prior_probability = 0.05618183575503891` is retained from the upstream config record when `disable_sparsity = True` leaves masking inactive).
   - This choice was prespecified in `docs/study-design.md` because PerturBench reported mode collapse for vanilla sparse `SAMS-VAE` on chemical covariate transfer, and all figures already label the model `SAMS-VAE(S)` (`analyses/ranking_sensitivity/atlas_figures.py`).

2. **Hyperparameter provenance (PerturBench Optuna Bayesian HPO on `sci-Plex3`):**
   - `learning_rate = 0.000341765289234546`, `weight_decay = 6.943657713062555e-08`, `hidden_dim_x = 2560`, `hidden_dim_cond = 329`, `latent_dim = 32`, `dropout = 0.4`, `n_layers_encoder_x = 4`, `n_layers_encoder_e = 2`, `n_layers_decoder = 3`, `softplus_output = True`, `generative_counterfactual = True`, `inject_covariates_encoder = True`, and `inject_covariates_decoder = True` come from PerturBench's published Optuna Bayesian HPO `best_params` configuration on `Srivatsan20` (`sci-Plex3`) cell-line transfer.
   - No additional HPO was run on the 9-drug `scPertEval` cohort, consistent with the study's general policy (*"Use published or established benchmark configurations; perform no dataset-specific hyperparameter optimization"*, `docs/study-design.md`). However, unlike `STATE`, `CPA`, `bioLORD`, `scDisInFact`, and `trVAE`, `SAMS-VAE(S)` inherits hyperparameters tuned upstream on the same underlying `sci-Plex3` screen—so describing all models in Section 8.2 as using *"default configurations"* and naming the model *"SAMS-VAE [7]"* is inaccurate.

## Review Decision Options

- **Option A (implemented here — metadata & Methods disclosure, no retraining needed for A6.3 alone):** Keep the prespecified PerturBench `SAMS-VAE(S)` configuration, synchronize every `PUBLISHED_CONFIGURATION` field and upstream HPO provenance in `configs/models/sams-vae-s.toml`, and update Section 8.2 (p. 33) to name `SAMS-VAE(S)` (citing both Bereket & Karaletsos and PerturBench) and disclose its upstream `sci-Plex3` Bayesian HPO configuration. *(Note: `fix/issue-1-context-val-split` independently updates the context-transfer validation split for `SAMS-VAE(S)`.)*
- **Option B (alternative if strict untuned parity is preferred):** Replace `PUBLISHED_CONFIGURATION` in `models/sams_vae_s/train_predict.py` with untuned `SparseAdditiveVAE` base defaults (and optionally `disable_sparsity = False, disable_e_dist = False` if evaluating canonical sparse `SAMS-VAE` rather than `SAMS-VAE(S)`) and retrain the three chemical folds.

## Drop-In Replacement for Section 8.2 (`\paragraph{Benchmark tasks and models.}`, p. 33)

Replace:
> Chemical context transfer predicts responses to nine compounds in a held-out cell line of the sci-Plex 3 screen [109] (A549, K562, and MCF7). Its 9 models were bioLORD, CPA, SAMS-VAE [7], scDisInFact, STATE, trVAE [68], and the three baselines. Models were run with their default configurations, without tuning hyperparameters on the benchmark data; changes needed only to run them, such as smaller batch sizes, were recorded.

With:
```latex
Chemical context transfer predicts responses to nine compounds in a held-out cell line of the sci-Plex 3 screen [109] (A549, K562, and MCF7). Its 9 models were bioLORD, CPA, PerturBench's simplified non-sparse SAMS-VAE(S) variant (\texttt{disable\_sparsity = True}, \texttt{disable\_e\_dist = True}) [7, PerturBench], scDisInFact, STATE, trVAE [68], and the three baselines. Models were run with their published reference or benchmark configurations without performing new hyperparameter tuning on our benchmark splits (for SAMS-VAE(S), this pinned configuration originates from PerturBench's upstream Bayesian hyperparameter search on sci-Plex 3 cell-line transfer); changes needed only to run them, such as smaller batch sizes, were recorded.
```
