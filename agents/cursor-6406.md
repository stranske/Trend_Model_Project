<!-- bootstrap for cursor on issue #6406 run:51969522093-1 -->

## Tasks
- [x] In `src/trend_analysis/export/__init__.py`, add `_is_metrics_key` and scope `_dataframe_with_row_labels` to metrics keys in CSV/JSON/TXT/Excel exporters.
- [x] Collision-safe `_dataframe_with_row_labels` (reuse column, `fund_index` / `row_label`, MultiIndex `|` flatten).
- [x] `metrics_frame_for_export` portfolio rows without object-dtype upcast.
- [x] Regression tests in `tests/test_exports.py` (collisions, non-metrics, float dtypes).
- [x] Deliberate-break / revert on `test_metrics_export_includes_row_identifier` (recorded in PR #6407 body).

## Acceptance Criteria
- [x] `pytest tests/test_exports.py -q` passes (verified locally).
- [x] Deliberate-break criterion documented in PR #6407 body.
- [x] `export_to_json` collision smoke (`index name == column name` on non-metrics) exits 0.