## Verification (issue 6324, round keepalive)

### Named tests (restored one-debit behavior)
```text
python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py -m "not slow"
80 passed
```

### Deliberate break — portfolio broadcasts opening turnover on every OOS date
Temporarily changed `src/trend_analysis/stages/portfolio.py` to set `dated_turnover` on full `window.out_df.index` instead of the first return date only.

```text
3 failed, 76 passed
FAILED tests/monte_carlo/test_costs.py::test_single_period_opening_turnover_debits_independent_dates_only
FAILED tests/monte_carlo/test_costs.py::test_opening_turnover_controls_preserve_gross_zero_cost_and_multiperiod_paths
FAILED tests/monte_carlo/test_runner_turnover_diagnostics.py::test_single_period_scenario_costs_preserve_gross_and_debit_opening_once
```
Example failure: `(turnover.iloc[1:] == 0.0).all()` was false (all OOS dates showed turnover `1.0`).

Restored first-date-only `dated_turnover`; named suite green again.

### Deliberate break — scalar `_sparse_opening_turnover` rebroadcast
Temporarily returned `pd.Series(float(value), index=out_index)` from `_sparse_opening_turnover`.

```text
2 failed, 77 passed
FAILED test_runner_uses_risk_diagnostics_turnover_value
FAILED test_runner_places_scalar_opening_turnover_on_first_date
```

Guard tests (no source break required for CI):
- `test_single_period_opening_turnover_named_regression_fails_when_rebilled`
- `test_scalar_opening_turnover_named_regression_fails_when_rebroadcasts`

### Black
`black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)'` on changed Python files: pass.