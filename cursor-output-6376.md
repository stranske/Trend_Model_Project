## Verification (keepalive)

- `pytest tests/test_rank_select_risk_free_series.py -m "not slow" -q` → **5 passed**
- `pytest tests/test_rank_select_risk_free_series.py::test_rank_select_honors_rf_series -m "not slow" -q` → **1 passed**
- `black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_rank_select_risk_free_series.py` → **ok**
- Deliberate-break: removed `risk_free_override=path_rf_override` from `WindowMetricBundle.ensure_metric` → `test_rank_select_honors_rf_series` **failed** (`['FundA']` vs `['FundB']` on inverted RF window 1); source **reverted**.

## Task reconciliation

All three implementation tasks (including duplicated “Additional PR tasks” entries) and both acceptance criteria are satisfied on branch `cursor/issue-6363`.

## This round

- Added `test_risk_free_cache_fingerprint_distinguishes_series_from_cfg_scalar` so a zero RF series cannot alias `stats_cfg.risk_free=0` in bundle metric keys.
- Updated `cursor-prompt-6376.md` checkboxes to match verified progress (8/8).