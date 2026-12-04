## Keepalive round — validate acceptance verification

### Completed
- Marked remaining Additional PR tasks complete after verification.
- Added `test_mc_validate_cost_tag_filters_temp_registry` for `--tags cost` on a temporary registry.

### Commands run
```bash
python -m pytest tests/test_cli_mc.py -k validate -q -m "not slow"   # 18 passed
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_cli_mc.py
rg 'Scenario name is required' src/trend/mc/commands.py
```

### Notes
- Bare `mc validate` enumerates the registry; `_load_scenario` empty-name guard remains for explicit name/path loads only.