## Keepalive round verification (issue #6363)

### Tests run

```bash
pytest tests/test_rank_select_risk_free_series.py -m "not slow" -v
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_rank_select_risk_free_series.py
```

All tests in `tests/test_rank_select_risk_free_series.py` passed (including new `test_rank_select_forwards_risk_free_override_to_ensure_metric`).

### Deliberate-break check

Temporarily removed `risk_free_override=risk_free_for_metric` from `rank_select_funds` → `bundle.ensure_metric(...)`; `test_rank_select_honors_rf_series` failed as expected; change reverted before commit.

### Tasks

Additional PR task checkboxes marked complete in `cursor-prompt-6376.md` after verification. **Note:** live PR body checkboxes should be updated the same way when `GH_TOKEN` is available.