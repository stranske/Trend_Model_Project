## Task reconciliation (keepalive)

Marked **Additional PR tasks** complete — they duplicate the three main tasks already implemented in `rank_selection.py` (`_metric_rf_keys` / `risk_free_override` on `ensure_metric`, `store_bundle=False` on RF mismatch) and `selection.py` (`risk_free=risk_free_override` at rank select).

## Verification

```bash
pytest tests/test_rank_select_risk_free_series.py -m "not slow" -v
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_rank_select_risk_free_series.py
```

All 7 tests passed after extending `test_pipeline_picks_match_score_table_sharpe` with window-2 RF and inverted-RF cases.

## Deliberate-break (reverted)

Removed the RF cache-key guard in `WindowMetricBundle.ensure_metric` (always reuse existing column). Then:

- `test_bundle_ensure_metric_rejects_stale_rf_sharpe_column` **FAILED**
- `test_rank_select_honors_rf_series` **FAILED**

Restored `rank_selection.py`; named tests pass again.