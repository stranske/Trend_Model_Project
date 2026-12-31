# PR #6456 Autofix Diagnostics

## CI run analyzed

- Gate run: https://github.com/stranske/Trend_Model_Project/actions/runs/52974376527
- Head SHA: `9d32dea43be801bdb503686a0798e29ee712a174`
- Reported failures: Python CI 3.13/3.14/3.15 (`Finalize check results`); `gate-summary`

## Root cause

Commit `9d32dea43` ("Scope PR #6456 to issue #6453 deliverables only") reverted **Black/isort** import layout across 37 Python files while keeping functional edits. Gate `format_check: true` runs `black --check` (see `pr-00-gate.yml`). That made the **Format (black)** step fail; `Finalize check results` then failed on all Python matrix jobs.

Reproduced locally:

- `python -m black --check .` failed on the same files before the fix.
- `python -m isort --check-only` on files touched by `9d32dea43` also failed (import order drift).

Full-suite pytest also surfaced `test_audit_documented_cost_fragment_reaches_cli_preflight` (expected one top-level `regime_stochastic` costs block; the doc now has the canonical snippet plus the path-export example). The test now uses `_path_export_example_payload` like the other MC doc contract tests.

## Fix applied

- Ran **isort** then **black** on all `.py` files changed in `9d32dea43` (style only; Monte Carlo docs assertion logic unchanged).

## Verification

- `python -m black --check .` → pass
- `python -m ruff check .` → pass
- `PYTHONPATH=./src pytest tests/monte_carlo/test_monte_carlo_docs_schema.py -q` → pass