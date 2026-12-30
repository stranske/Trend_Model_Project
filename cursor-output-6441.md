# Keepalive round — PR #6441 / issue #6440

## Tasks verified

- `test_warmup_fallback_keeps_volatility_target` passes (binding `target_vol`, warmup messaging, exposure regression via monkeypatch).
- Marked additional PR tasks and acceptance criteria complete (7/7).

## Tests run

```text
pytest tests/test_multi_period_warmup_risk_controls.py::test_warmup_fallback_keeps_volatility_target -m "not slow" -v
# 1 passed

black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' .
# pass

ruff check tests/test_multi_period_warmup_risk_controls.py
# pass
```

## Deliberate break (engine fallback without `* exposure`)

- **Broken:** removed multiplication on `effective_w = final_w.copy() * exposure` in `multi_period/engine.py`; `test_warmup_fallback_keeps_volatility_target` failed with `AssertionError: (1.0, 1.0)` on invested-total comparison.
- **Restored:** fix in tree; same test passes (including monkeypatch restore block).