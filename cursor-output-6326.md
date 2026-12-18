# Keepalive verification — issue #6324 / PR #6326

## Named test run

```text
python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py -m "not slow"
77 passed
```

## Deliberate regression (documented in 9cee509af)

Broadcast opening turnover to every OOS date fails `test_single_period_opening_turnover_debits_independent_dates_only` and `test_single_period_scenario_costs_preserve_gross_and_debit_opening_once` on `assert (turnover.iloc[1:] == 0.0).all()`.