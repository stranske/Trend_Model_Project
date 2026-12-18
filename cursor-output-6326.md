# Keepalive verification — issue #6324 / PR #6326

## Named test run (restored one-debit behavior)

```text
python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py
76 passed
```

Single-period opening turnover: `turnover.iloc[0] > 0`, `turnover.iloc[1:]` all zero, debits only on first OOS date (`test_single_period_opening_turnover_debits_independent_dates_only`, `test_single_period_scenario_costs_preserve_gross_and_debit_opening_once`).

Controls: gross preservation (`test_net_nav_preserves_actual_weighted_returns_between_rebalances`), zero-cost (`test_runner_net_nav_falls_with_costs`, `test_single_period_opening_turnover_zero_cost_preserves_gross`), multi-period rebalances (`test_net_nav_preserves_actual_weighted_returns_between_rebalances[multi_period=True]`).

## Deliberate regression (broadcast opening turnover on every OOS date)

Temporary change in `src/trend_analysis/stages/portfolio.py`: assign scalar `turnover_value` to full `window.out_df.index` instead of first date only.

```text
python -m pytest -q tests/monte_carlo/test_costs.py::test_single_period_opening_turnover_debits_independent_dates_only tests/monte_carlo/test_runner_turnover_diagnostics.py::test_single_period_scenario_costs_preserve_gross_and_debit_opening_once
2 failed
```

Failure excerpt:

```text
assert (turnover.iloc[1:] == 0.0).all()
E   assert np.False_
```

Restored first-date-only dated turnover series; named tests pass again.