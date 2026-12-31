# Issue #6460 — adversarial finding at `export/__init__.py` (~1949)

## Fault list (PR tracking)

Each item below matches one defect named in the codex review of merged PR #6450.

- [x] **Aggregate summary out-of-sample start uses the final period only:** `export_phase1_workbook` and `export_multi_period_metrics` passed `last[2]` into `make_summary_formatter` as the summary sheet’s OOS start. The spanning window (earliest evaluated OOS start through latest OOS end), as used elsewhere via `effective_window_from_period_results`, must be shown instead. Reproduced symptom: summary `Out:` row displayed `2024-01-31 → 2024-12-31` while the combined engine evaluated OOS from `2021-01-31`.

## PR tasks

- [x] Every fault on the list has a repair and passing tests (`python -m pytest`).

## Verification

- `python -m pytest tests/test_export_phase1_summary_window.py -m "not slow"`
- `python -m pytest tests/test_export_additional_coverage.py::test_export_phase1_workbook_collects_manager_changes -m "not slow"`

**Deliberate-break check:** reverting `_summary_formatter_window_bounds` to use `last[2]` for OOS start makes `test_aggregate_summary_formatter_uses_spanning_out_of_sample_start` fail (expects `2021-01`, receives `2024-01`).

deliberate-break: test-id=tests/test_export_phase1_summary_window.py::test_summary_formatter_window_bounds_matches_effective_window break-file=src/trend_analysis/export/__init__.py