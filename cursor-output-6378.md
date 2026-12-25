## Verification (keepalive #6378 / issue #6365)

### Tests

```bash
pytest tests/test_portfolio_constraint_groups.py -m "not slow" -q
```

```bash
pytest tests/test_portfolio_constraint_groups.py::test_groups_accepted_and_cap_enforced -m "not slow" -q
```

```bash
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_portfolio_constraint_groups.py
ruff check tests/test_portfolio_constraint_groups.py
```

### Deliberate-break (`groups` removed from `config.schema.json`)

Removed `portfolio.constraints.groups` from the checked-in schema, ran the named acceptance test → **failed** at `assert "groups" in constraints_schema`; restored `config.schema.json`.

In-test monkeypatch gate (section 5 of `test_groups_accepted_and_cap_enforced`) also fails documented example validation when `load_schema()` omits `groups`.

### Task reconciliation (update PR body when token available)

Implementation tasks (primary + duplicate “Additional PR tasks” list the same three items):

- [x] Add `groups` to the generated schema (`schema_generator.py`, `config.schema.json`) as `mapping(str,str)` under `portfolio.constraints`.
- [x] Fail closed in `portfolio.py` when group caps cannot be applied (non-zero exit / `GROUP_CAPS_FAILED`), not silent fallback.
- [x] `validation.py` – validate at config load that every capped group appears in `groups` and every mapped asset exists in the universe.

### Acceptance criteria

- [x] Named test `tests/test_portfolio_constraint_groups.py::test_groups_accepted_and_cap_enforced`: UserGuide example loads, caps enforced, missing mappings rejected pre-run.
- [x] Deliberate-break: removing `groups` from schema fails the named test; reverted.

## This round

- Reject empty `portfolio.constraints.groups` when `group_caps` is set (named acceptance test assertion).