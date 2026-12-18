## Verification (keepalive)

**Named tests**

```bash
python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py -m "not slow"
```

Result: 80 passed (prior round); 81 passed after adding `test_assemble_analysis_output_exports_dated_opening_turnover`.

**Deliberate-break guards**

```bash
python -m pytest -q \
  tests/monte_carlo/test_costs.py::test_single_period_opening_turnover_named_regression_fails_when_rebilled \
  tests/monte_carlo/test_runner_turnover_diagnostics.py::test_scalar_opening_turnover_named_regression_fails_when_rebroadcasts \
  -m "not slow"
```

Result: 2 passed (regression harness fails as expected when opening turnover is re-billed / re-broadcast).

**Task reconciliation**

All seven items under “Additional PR tasks” match completed work (portfolio dated turnover, runner resolution, `test_costs` / `test_runner_turnover_diagnostics`, named pytest run, control coverage, deliberate-break tests). Mark those PR-body checkboxes `[x]` when the keepalive job has `GH_TOKEN`; this agent run had no API token for `gh pr edit`.