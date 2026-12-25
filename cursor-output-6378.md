## Verification (keepalive #6378 / issue #6365)

### Tests

```bash
pytest tests/test_portfolio_constraint_groups.py -m "not slow" -q
```

→ **7 passed**

```bash
pytest tests/test_portfolio_constraint_groups.py::test_groups_accepted_and_cap_enforced -m "not slow" -q
```

→ **1 passed** (named acceptance test)

```bash
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_portfolio_constraint_groups.py
ruff check tests/test_portfolio_constraint_groups.py
```

→ **clean**

### Deliberate-break (`groups` removed from checked-in schema)

Removed `portfolio.constraints.groups` from `config.schema.json`, ran `test_groups_accepted_and_cap_enforced` → **failed** at schema assertion (`groups` not in constraints properties); restored `config.schema.json`.

In-test gate (monkeypatch `load_schema` without `groups`) is exercised in the same named test (section 5).

### Task reconciliation (PR body)

All implementation tasks verified; duplicate “Additional PR tasks” mirror the same three items.

- [x] Add `groups` to the generated schema (`schema_generator.py`, `config.schema.json`) as `mapping(str,str)` under `portfolio.constraints`.
- [x] Fail closed in `portfolio.py` when group caps cannot be applied (non-zero exit / `GROUP_CAPS_FAILED`), not silent fallback.
- [x] `validation.py` – validate at config load that every capped group appears in `groups` and every mapped asset exists in the universe.

### Acceptance criteria

- [x] Named test `test_groups_accepted_and_cap_enforced`: UserGuide example loads, caps enforced, missing mappings rejected pre-run.
- [x] Deliberate-break: removing `groups` from schema fails the named test; reverted.

## This round

- Assert generated schema also declares `groups` as `str→str` in the named acceptance test (keeps generator and checked-in schema aligned for deliberate-break).