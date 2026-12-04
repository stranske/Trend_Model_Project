## Keepalive round — task reconciliation and empty-registry validate

### Completed
- Reconciled **Additional PR tasks** (26/26) after verifying implementation on `cursor/issue-6290`.
- Added `test_mc_validate_empty_registry_exits_zero_without_load_scenario` for bare validate on an empty registry.

### Commands run
```bash
python -m pytest tests/test_cli_mc.py -k validate -q -m "not slow"
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_cli_mc.py
rg 'Scenario name is required' src/trend/mc/commands.py
PYTHONPATH=src python -c "from trend.cli import main; import sys; sys.exit(main(['mc','validate','--tags','cost']))"
```

### Notes
- `GH_TOKEN` was unavailable in this runner; update the PR status block on GitHub when the keepalive poster runs.
- Bare `mc validate` uses `_validate_registered_scenarios`; `_load_scenario` still raises on an empty name for explicit loads only.