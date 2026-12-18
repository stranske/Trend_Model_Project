## Verification (keepalive)

- `python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py` → **78 passed**
- Deliberate-break: `test_single_period_opening_turnover_named_regression_fails_when_rebilled` monkeypatches turnover resolution to rebill opening turnover on every OOS date; expects `AssertionError` against the one-debit contract.
- `black --check --line-length 100` on changed test files → pass.