## Verification (keepalive #6378 / issue #6365)

### Tests

```bash
pytest tests/test_portfolio_constraint_groups.py -m "not slow" -q
pytest tests/test_portfolio_constraint_groups.py::test_groups_accepted_and_cap_enforced -m "not slow" -q
pytest tests/test_config_schema_generation.py::test_groups_payload_rejected_when_schema_omits_groups_property -m "not slow" -q
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_config_schema_generation.py tests/test_portfolio_constraint_groups.py
ruff check tests/test_config_schema_generation.py tests/test_portfolio_constraint_groups.py
```

All passed on 2026-12-25.

### Deliberate-break (`groups` removed from `config.schema.json`)

Removed `portfolio.constraints.groups` from the checked-in schema, ran the named acceptance test → failed at `assert "groups" in constraints_schema`; restored via `git checkout -- config.schema.json`.

Automated contract: `test_groups_payload_rejected_when_schema_omits_groups_property` and section 5 of `test_groups_accepted_and_cap_enforced` (monkeypatched `load_schema`).

### Tasks / acceptance (implementation verified)

- [x] `groups` in generated schema (`schema_generator.py`, `config.schema.json`) as `mapping(str,str)` under `portfolio.constraints`.
- [x] Fail closed in `portfolio.py` when group caps cannot be applied (`GROUP_CAPS_FAILED` / non-zero CLI), not silent fallback.
- [x] `validation.py` – load-time checks: capped groups ⊆ mapped groups; mapped assets ⊆ universe.
- [x] Named test `test_groups_accepted_and_cap_enforced`.
- [x] Deliberate-break and revert.

## This round

- Added `test_groups_payload_rejected_when_schema_omits_groups_property` for the schema deliberate-break contract.