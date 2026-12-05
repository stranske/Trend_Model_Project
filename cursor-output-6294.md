## Round summary

Verified the final acceptance item: `Scenario name is required` remains in `_load_scenario` (`src/trend/mc/commands.py:379`) while bare `trend mc validate` enumerates the registry via `_validate_registered_scenarios` instead.

### Commands run

- `rg 'Scenario name is required' src/trend/mc/commands.py` → single hit in `_load_scenario`
- `python -m pytest tests/test_cli_mc.py -k validate -q` → 23 passed
- `black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_cli_mc.py`

### Test change

Extended `test_mc_validate_load_scenario_still_requires_name` so one test asserts the empty-name guard on `_load_scenario` and that bare registry-wide validate does not surface that message on stderr.

### Progress

All 26 PR tasks and acceptance criteria satisfied.