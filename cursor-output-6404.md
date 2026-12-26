## Verification (keepalive)

### Tests

```text
python -m pytest tests/test_data_contracts.py tests/test_trend_cli_entrypoints.py -q -k 'gap or cadence or frequency' -m "not slow"
# 12 passed

python -m pytest tests/test_data_contracts.py::test_mixed_frequency_error_names_gap_month -q -m "not slow"
# 1 passed
```

### Deliberate break (`_first_cadence_gap` monthly branch reverted to `date_range`)

- `test_first_cadence_gap_monthly_uses_calendar_month_distance[...business month-end...]` failed: expected gap month `2024-04`, got `2024-03`.
- `test_mixed_frequency_error_names_off_anchor_monthly_gaps` (now folded into parametrized test) would fail similarly.
- After revert, full gap/cadence suite passes.