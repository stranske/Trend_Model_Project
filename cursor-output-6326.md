## Verification (keepalive)

- `python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py -m "not slow"`: **79 passed** (after `test_opening_turnover_controls_preserve_gross_zero_cost_and_multiperiod_paths`).
- `black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/monte_carlo/test_costs.py`: pass.
- Rebilling guard: `test_single_period_opening_turnover_named_regression_fails_when_rebilled` expects `AssertionError` when legacy rebilling is simulated via monkeypatch; clean tree passes named suite.

All PR tasks and acceptance criteria reconciled to complete in `cursor-prompt-6326.md` (GitHub PR body update requires `GH_TOKEN` in this runner).