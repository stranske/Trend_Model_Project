## Verification (keepalive)

- `pytest tests/test_rank_select_risk_free_series.py -m "not slow" -q` → **7 passed**
- `pytest tests/test_rank_select_risk_free_series.py::test_rank_select_honors_rf_series -m "not slow" -q` → **1 passed**
- Deliberate-break: removed `risk_free_override=risk_free_for_metric` from `rank_select_funds` → `test_rank_select_honors_rf_series` **failed** (inverted RF window 1 picked `FundA` instead of `FundB`); source **reverted**.

## Task reconciliation

All eight task line items (three primary + three duplicated “Additional PR tasks”) and both acceptance criteria verified on `cursor/issue-6363`.

## This round

- Added `test_rank_select_honors_rf_series_from_window_cache_only` so RF-adjusted ranking is verified when the primed bundle is resolved only through `window_key` (selection-stage path).