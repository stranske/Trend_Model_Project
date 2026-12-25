## Verification (keepalive #6384 / issue #6372)

### Tests

```bash
pytest tests/monte_carlo/test_scenario_packaging.py::test_packaged_scenarios_match_config_tree \
  tests/test_cli_mc.py::test_mc_run_without_any_result_exits_nonzero \
  tests/test_cli_mc.py::test_packaged_example_scenario_mc_run_produces_usable_results \
  -m "not slow" -q
```

→ **3 passed**

```bash
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_cli_mc.py
ruff check tests/test_cli_mc.py
```

→ **clean**

### Deliberate-break (packaging parity)

Removed `data:` / `risk_free_column: RF` from `src/trend_analysis/preset_data/example_scenario.yml`, ran `test_packaged_scenarios_match_config_tree` → **failed** (missing `data` top-level key on `example_scenario.yml`); reverted file.

### Issue repro

Packaged scenario with path rewrites + `demo/demo_returns.csv` → **exit 0**, `failed_evaluations == 0` in manifest.

## This round

- Added `test_packaged_example_scenario_mc_run_produces_usable_results` to lock the #6372 reproduction (packaged preset runs with usable evaluations).