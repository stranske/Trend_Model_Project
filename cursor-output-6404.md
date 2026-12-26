## Verification (keepalive)

### Tests
- `python -m pytest tests/test_data_contracts.py tests/test_trend_cli_entrypoints.py -q -k 'gap or cadence or frequency' -m "not slow"` → 13 passed
- `python -m pytest tests/test_data_contracts.py::test_mixed_frequency_error_names_gap_month -q` → 1 passed

### Deliberate break (`_first_cadence_gap` monthly branch reverted to `date_range` / offset steps)
- `pytest tests/test_data_contracts.py::test_first_cadence_gap_monthly_uses_calendar_month_distance[dates2-...]` → **FAILED** (`2024-03` vs expected `2024-04`)
- Reverted fix → same test **passed**