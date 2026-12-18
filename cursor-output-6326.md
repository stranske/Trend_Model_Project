## Verification (keepalive)

**Command:** `python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py`

**Result:** 78 passed (2025-12-18)

**Notes:**
- Single-period opening turnover debits once on the first OOS return date; zero-cost and multiperiod controls preserved in named tests.
- Deliberate-break guard: `test_single_period_opening_turnover_named_regression_fails_when_rebilled` monkeypatches legacy rebilling and asserts failure.
- Task checkboxes reconciled after commits `2d326efb7`–`375ea2f07` (portfolio dated turnover, runner carry-through, cost/diagnostic tests).