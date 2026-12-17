# Issue #6320 closer acceptance (T1)

Review date: 2026-12-17. Fix PR: #6321, head `05c90c464ec05fc4ed3f71725504806f6879a47b`.

## Root cause and source

Sync PR #6319 bumps `pytest-xdist` 3.8.0 → 3.9.0. xdist 3.9.0 no longer rewrites
`item._nodeid` with an `@group` suffix; it assigns groups after collection. Three
tests in `tests/test_xdist_loadgroup_compat.py` asserted xdist 3.8 behaviour and
failed under 3.9.0 (see issue #6320 evidence run).

The failing module is **consumer-local** (added in #6192). It is not present in
`stranske/Workflows`; the fix belongs in this repository.

## T1 — `Python CI / python 3.13`

- [x] Fix at source: version-aware assertions in `tests/test_xdist_loadgroup_compat.py`
  and shim note in `tests/_xdist_loadgroup_compat.py` (PR #6321).

Named gate on fix PR head:

```bash
gh run view 49991090317 --repo stranske/Trend_Model_Project
```

- Run URL: https://github.com/stranske/Trend_Model_Project/actions/runs/49991090317
- Job `Python CI / python 3.13`: **success** on `05c90c464ec05fc4ed3f71725504806f6879a47b`

Focused local replay (pytest 9.2.0, pytest-xdist 3.9.0; the three reported failures):

```bash
python -m pytest tests/test_xdist_loadgroup_compat.py -q
```

Result: the three formerly failing tests pass; legacy-only regressions skip on xdist 3.9.

## Not verified in this file (acceptance A1 / live sync-core)

- `Python CI / python 3.13` on regenerated sync PR #6319 (still on pre-fix main + dep bump).
- Next sync-core round classifying #6319 without this finding.

Those require merging #6321 to `main` and letting maint-68 regenerate #6319.