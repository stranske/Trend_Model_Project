## Verification (issue #6307)

### Commands run
- `pytest tests/interop/test_join_inv_man_intake_returns.py -q -m "not slow"` → 3 passed
- `python3 -c "import json; j=json.load(open('interop/joins.json')); assert [x['id'] for x in j['joins']] == ['R1']"` → OK
- `black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/interop/test_join_inv_man_intake_returns.py` → OK
- `ruff check tests/interop/test_join_inv_man_intake_returns.py` → OK

### Deliberate-break gate
- Temporarily incremented one `perf.period_return` `value` in `tests/fixtures/upstream/inv-man-intake-returns-reference/facts.json`
- `pytest tests/interop/test_join_inv_man_intake_returns.py::test_pinned_upstream_files_match_pins -q` → failed (`AssertionError: facts.json` SHA mismatch)
- Reverted `facts.json`; full interop module → 3 passed

### Acceptance criteria status
- [x] `test_reference_run_returns_give_same_annual_return_and_volatility`
- [x] `test_pinned_upstream_files_match_pins`
- [x] `interop/joins.json` declares `R1` (also covered by `test_interop_joins_declares_r1_returns_path`)
- [x] Deliberate-break gate on pinned hashes