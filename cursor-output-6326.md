## Verification (issue 6324, keepalive reconciliation)

### Task reconciliation
Recent commits (`2d326efb7` … `5e6228ebc`) already implement first-date opening turnover in `portfolio.py`, dated turnover in `runner.py`, cost/diagnostic tests, and monkeypatch regression guards. All duplicate “Additional PR tasks” checkboxes are checked after re-running the named suite.

### Named tests (one-debit behavior)
```text
python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py -m "not slow"
81 passed (includes new empty-index helper test in test_coverage_wp_t5.py)
```

### Regression guards (no source break)
```text
pytest -q tests/monte_carlo/test_costs.py::test_single_period_opening_turnover_named_regression_fails_when_rebilled \
  tests/monte_carlo/test_runner_turnover_diagnostics.py::test_scalar_opening_turnover_named_regression_fails_when_rebroadcasts
2 passed
```

### Deliberate break (prior round, documented)
Re-broadcasting opening turnover across OOS dates failed `test_single_period_opening_turnover_debits_independent_dates_only` and related controls; restored first-date-only behavior.

### Black
`black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/monte_carlo/test_coverage_wp_t5.py` — pass after format.