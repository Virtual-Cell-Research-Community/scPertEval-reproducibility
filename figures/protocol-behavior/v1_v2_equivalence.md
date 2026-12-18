# scPertEval evaluator equivalence report

- Shared analysis units: 7
- Shared compute stages compared: 56
- Comparison rows: 238
- Non-equivalent comparison rows: 33
- Structured undefined reasons in v2: none

Numerical comparisons use `rtol=1e-7`, `atol=1e-10`, and equal NaN positions. The new Essential K562 unit has no frozen-v1 counterpart and is intentionally excluded. Timing and aggregate figures are not equivalence targets because production-v2 replaces the GWPS unit.
