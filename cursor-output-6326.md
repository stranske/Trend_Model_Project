## Verification (keepalive)

- `python -m pytest -q tests/test_pipeline_run_analysis_helpers.py::test_assemble_analysis_output_exports_dated_opening_turnover tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py -m "not slow"` → **82 passed**
- Deliberate-break guards (rebilling/rebroadcast) remain in `test_single_period_opening_turnover_named_regression_fails_when_rebilled` and `test_scalar_opening_turnover_named_regression_fails_when_rebroadcasts`; both pass under restored one-debit behavior.

## This round

- Export an OOS-aligned sparse `turnover` series from `_assemble_analysis_output` so Monte Carlo cost resolution can consume `details["turnover"]` (mirroring multi-period) while `risk_diagnostics.turnover` keeps the dated opening observation.