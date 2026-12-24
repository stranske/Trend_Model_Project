## Verification (keepalive)

- `pytest tests/test_rank_select_risk_free_series.py -m "not slow" -q` → **6 passed**
- `pytest tests/test_rank_select_risk_free_series.py::test_rank_select_honors_rf_series -m "not slow" -q` → **1 passed**
- `black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_rank_select_risk_free_series.py` → **ok**
- Deliberate-break (prior round): removed `risk_free_override=path_rf_override` from `WindowMetricBundle.ensure_metric` → `test_rank_select_honors_rf_series` **failed** (`['FundA']` vs `['FundB']` on inverted RF window 1); source **reverted**.

## Task reconciliation

All six task line items (three primary + three duplicated “Additional PR tasks”) and both acceptance criteria verified on `cursor/issue-6363`. GitHub PR body could not be updated here (API `401`); mirror these checkboxes on the PR when credentials are available.

## This round

- Added `test_blended_rank_honors_rf_series_on_primed_bundle` so blended ranking forwards RF overrides through cached bundles.
- Synced `cursor-prompt-6376.md` progress to **8/8**.