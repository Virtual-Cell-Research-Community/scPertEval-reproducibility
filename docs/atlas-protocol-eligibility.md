# Atlas protocol eligibility audit

This audit freezes the ranking-sensitivity protocol universe against PerturbationEvaluationAtlas
commit `7163d15dec30fa66b8cdfafa2b14e86e74a0077f` and `data/protocols.csv` SHA-256 `570d807a41afc9bdf1d4126fda5f179b2342f56883768c09a9310d40cdb24e53`.

Eligibility means that an operationally distinct family occurs in at least
2 independent works. Reporting aggregation and DE caller are
audited separately from atomic protocol identity. `ordinary`, `unspecified`, and `not_applicable`
target policies all execute as `no_target_operation`; their raw Atlas values remain in the CSV.

## Result

- Literature-eligible operational families before scope exclusions: 193
- Families in the approved ranking-sensitivity scope: 124
- Families excluded by the approved scope: 69

### Included by representation

- `DE`: 26
- `PBULK`: 83
- `SC`: 15

### Included by target operation

- `exclude_own_target`: 11
- `force_include_target`: 5
- `no_target_operation`: 108

### Implementation status

- `de_recovery_module`: 18
- `direct_after_public_api`: 28
- `multiple_extensions`: 27
- `new_scalar_metric`: 18
- `retrieval_module`: 7
- `selector_or_composition`: 26

### Scope exclusions

- `across_conditions_per_feature_out_of_scope`: 2
- `centering_out_of_scope`: 2
- `comparison_axis_out_of_scope`: 4
- `cross_perturbation_effect_size_out_of_scope`: 2
- `de_method_postponed`: 1
- `feature_set_out_of_scope`: 15
- `metric_out_of_scope`: 24
- `paired_cell_comparison_out_of_scope`: 1
- `pooled_response_out_of_scope`: 7
- `population_out_of_scope`: 3
- `reference_population_out_of_scope`: 6
- `space_out_of_scope`: 2

## Cross-perturbation scope

Admitted the recurring identity-matching (retrieval-rank) cross-perturbation families; effect-size and pooled-response cross-perturbation families stay excluded with distinct reasons. Decided after model ranks over the prespecified 101-family universe had been inspected. That prespecified universe is frozen in commit `aadbe94`.

Included cross-perturbation groups: `perturbation_discrimination`, `identity_matching`. Additional feature sets admitted only for
these groups: `identity_matching`: `Other`; `perturbation_discrimination`: `Other`. Other recurring cross-perturbation groups remain excluded with
a group-specific reason:

- `axis:across_conditions_per_feature` → `across_conditions_per_feature_out_of_scope`
- `axis:across_features_per_cell` → `paired_cell_comparison_out_of_scope`
- `axis:other` → `comparison_axis_out_of_scope`
- `axis:unresolved` → `comparison_axis_out_of_scope`
- `effect_size` → `cross_perturbation_effect_size_out_of_scope`
- `pooled_response` → `pooled_response_out_of_scope`

## DE caller audit

The DE caller does not define atomic-family eligibility. Existing scPertEval callers remain the
canonical implementations unless the literature audit below reveals a missing, sufficiently common
pipeline worth discussing before implementation.

Limma-dependent families remain visible in the scope audit but are postponed from the executable primary
universe under the frozen DE-method policy.

- `deseq2`: 4 works globally, 2 supporting included families; scPertEval `not_implemented`
- `edger`: 2 works globally, 0 supporting included families; scPertEval `unknown`
- `effect_size_only`: 56 works globally, 40 supporting included families; scPertEval `unknown`
- `limma`: 6 works globally, 1 supporting included families; scPertEval `not_implemented`
- `other`: 9 works globally, 4 supporting included families; scPertEval `not_actionable`
- `t_test`: 55 works globally, 48 supporting included families; scPertEval `existing`
- `t_test_overestim_var`: 4 works globally, 3 supporting included families; scPertEval `unknown`
- `unspecified`: 68 works globally, 51 supporting included families; scPertEval `use_family_canonical_backend`
- `wilcoxon_mann_whitney`: 77 works globally, 58 supporting included families; scPertEval `unknown`

DE-based metrics are applicable to all three benchmark tasks because each has observed and predicted
cell populations (including the already-defined control-lifted population view for point models).
Explicit target operations apply only to genetic tasks and require an unambiguous measured target gene.

## Files

- `atlas-protocol-eligibility.csv`: included families only.
- `atlas-task-protocol-manifest.csv`: one row per applicable task and included family.
- `atlas-protocol-scope-audit.csv`: every literature-eligible family and its inclusion/exclusion reason.
- `atlas-de-method-audit.csv`: DE caller usage and current scPertEval support.
