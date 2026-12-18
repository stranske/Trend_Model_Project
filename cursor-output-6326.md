## Verification (issue 6324, closer continuation)

### Prior stall blocker
Muse attempt 1 stalled with uncommitted work: turnover-guard interaction with `test_real_runner_maps_risk_off_to_stress_costs` and unresolved CodeRabbit threads.

### Named acceptance (unfiltered)
```text
$ python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py
80 passed, 82 warnings in 5.08s

$ python3 -m pytest -p no:cov tests/monte_carlo/test_costs.py
(passed as part of combined run below)

$ python3 -m pytest -p no:cov tests/monte_carlo/test_runner_turnover_diagnostics.py
(passed as part of combined run below)

$ python3 -m pytest -p no:cov tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py
80 passed, 82 warnings in 4.66s
```

### Added unit tests
```text
$ python -m pytest -q tests/monte_carlo/test_coverage_wp_t5.py tests/monte_carlo/test_results.py
173 passed, 3 skipped, 1 warning in 1.09s
```

### Black
```text
$ black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' \
  src/trend_analysis/monte_carlo/runner.py tests/monte_carlo/test_costs.py \
  tests/monte_carlo/test_coverage_wp_t5.py tests/monte_carlo/test_results.py
All done!
```

### Deliberate break (revert `portfolio.py` opening-date turnover only)
```text
$ pytest -p no:cov -q \
  tests/monte_carlo/test_costs.py::test_runner_net_nav_falls_with_costs \
  tests/monte_carlo/test_costs.py::test_single_period_opening_turnover_zero_cost_preserves_gross \
  tests/monte_carlo/test_costs.py::test_single_period_opening_turnover_named_regression_fails_when_rebilled
2 failed, 1 passed, 8 warnings in 0.82s
FAILED test_runner_net_nav_falls_with_costs (opening_debit / net return assertion)
FAILED test_single_period_opening_turnover_zero_cost_preserves_gross (sparse turnover on first OOS date)
```