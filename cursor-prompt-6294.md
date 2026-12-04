## Keepalive Next Task

Your objective is to satisfy the **Acceptance Criteria** by completing each **Task** within the defined **Scope**.

**This round you MUST:**
1. Implement actual code or test changes that advance at least one incomplete task toward acceptance.
2. Commit meaningful source code (.py, .yml, .js, etc.)—not just status/docs updates.
3. Mark a task checkbox complete ONLY after verifying the implementation works.
4. Focus on the FIRST unchecked task unless blocked, then move to the next.

**Guidelines:**
- Do not create branches or pull requests; commit only to the checked-out PR branch.
- Keep edits scoped to the current task rather than reshaping the entire PR.
- Use repository instructions, conventions, and tests to validate work.
- Prefer small, reviewable commits; leave clear notes when follow-up is required.
- Do NOT work on unrelated improvements until all PR tasks are complete.

## Pre-Commit Formatting Gate (Black)

Before you commit or push any Python (`.py`) changes, you MUST:
1. Run Black to format the relevant files (line length 100).
2. Verify formatting passes CI by running:
   `black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' .`
3. If the check fails, do NOT commit/push; format again until it passes.

## Before Every Push: Run This Repo's Own Checks

1. Run the lint, format and type checks this repository's CI runs (read `.github/workflows/` or the
   Makefile for the exact commands, for example ruff, black or mypy) on the files you changed, and run
   the Acceptance Criteria's named test(s).
2. Fix what fails before you push. Do not push a commit you know is red. If a failure is outside your
   change, say so in the PR body instead of working around it.

## Keep The Delivery To Code And Tests

- Do NOT add verification, evidence or acceptance documents (`docs/evidence/`, `docs/verification/`,
  `docs/acceptance/`) or tests that assert on a source file's bytes, unless a Task names that file.
- Record the test commands you ran and the deliberate-break result in the PR body or a PR comment.

**COVERAGE TASKS - SPECIAL RULES:**
If a task mentions "coverage" or a percentage target (e.g., "≥95%", "to 95%"), you MUST:
1. After adding tests, run TARGETED coverage verification to avoid timeouts:
   - For a specific script like `scripts/foo.py`, run:
     `pytest tests/scripts/test_foo.py --cov=scripts/foo --cov-report=term-missing -m "not slow"`
   - If no matching test file exists, run:
     `pytest tests/ --cov=scripts/foo --cov-report=term-missing -m "not slow" -x`
2. Find the specific script in the coverage output table
3. Verify the `Cover` column shows the target percentage or higher
4. Only mark the task complete if the actual coverage meets the target
5. If coverage is below target, add more tests until it meets the target

IMPORTANT: Always use `-m "not slow"` to skip slow integration tests that may timeout.
IMPORTANT: Use targeted `--cov=scripts/specific_module` instead of `--cov=scripts` for faster feedback.

A coverage task is NOT complete just because you added tests. It is complete ONLY when the coverage command output confirms the target is met.

**The Tasks and Acceptance Criteria are provided in the appendix below.** Work through them in order.

## Run context
---
## PR Tasks and Acceptance Criteria

**Progress:** Per-entry registry validation (metadata filter, missing paths, name mismatch, YAML errors) in progress; review-thread dispositions pending on updated head evidence.

### Scope
`docs/CLI.md:152-168` documents **Validate Scenarios** (`trend mc validate`) as checking all registered scenarios, with `--tags` selecting a subset and `--registry` overriding the catalog location. The argparse surface already exposes an optional positional `scenario` and `--tags` on the validate subparser (`src/trend/mc/commands.py:48-53`), and `list_scenarios` with tag filtering works in the `list` branch (`src/trend/mc/commands.py:107-111`). The shared dispatch at `src/trend/mc/commands.py:136-140` still calls `_load_scenario(getattr(args, "scenario", "") or "", registry)`, and `_load_scenario` raises `Scenario name is required` when `raw` is empty (`src/trend/mc/commands.py:327-329`). Bare `trend mc validate` and `trend mc validate --tags cost` therefore exit `1` even though the docs promise registry-wide validation. Named-scenario validation remains the only exercised path in `tests/test_cli_mc.py:71`.

### Tasks
Complete these in order. Mark checkbox done ONLY after implementation is verified:

- [x] Split `handle_mc_command` in `src/trend/mc/commands.py:133-160` so `command == "validate"` with a missing positional argument enumerates via `list_scenarios` at `src/trend/mc/commands.py:109` against `config/scenarios/monte_carlo/index.yml` (or `--registry` override) instead of calling `_load_scenario` with an empty string.
- [x] Reuse `_parse_tags` from the list parser path (`src/trend/mc/commands.py:47`) when building the validate enumeration set.
- [x] Loop selected registry entries through `validate_mc_scenario` at `src/trend/mc/commands.py:365`, aggregating per-scenario errors and choosing a nonzero exit if any entry fails.
- [x] Keep explicit `trend mc validate <name>` and `trend mc validate <path.yml>` on the existing `_load_scenario` path at `src/trend/mc/commands.py:327`.
- [x] Add `tests/test_cli_mc.py` coverage for bare `trend mc validate` against a temporary registry fixture (extend patterns near `tests/test_cli_mc.py:680`).
- [x] Add mixed-validity registry test proving aggregate exit code `1` when one scenario fails costs or `base_config` validation.
- [x] Add `--tags` filter coverage in `tests/test_cli_mc.py` near the registry fixture at `tests/test_cli_mc.py:680`, plus a no-matching-tags case asserting exit status and stderr text.
- [x] Update `docs/CLI.md:152` only if behavior for empty tag matches needs a one-line clarification (no broader doc rewrite).
- [x] Add `tests/test_cli_mc.py:104` regression ensuring explicit `trend mc validate <path.yml>` still validates a single file without enumeration.

### Additional PR tasks

- [x] Split `handle_mc_command` in `src/trend/mc/commands.py:133-160` so `command == "validate"` with a missing positional argument enumerates via `list_scenarios` at `src/trend/mc/commands.py:109` against `config/scenarios/monte_carlo/index.yml` (or `--registry` override) instead of calling `_load_scenario` with an empty string.
- [x] Reuse `_parse_tags` from the list parser path (`src/trend/mc/commands.py:47`) when building the validate enumeration set.
- [x] Loop selected registry entries through `validate_mc_scenario` at `src/trend/mc/commands.py:365`, aggregating per-scenario errors and choosing a nonzero exit if any entry fails.
- [x] Keep explicit `trend mc validate <name>` and `trend mc validate <path.yml>` on the existing `_load_scenario` path at `src/trend/mc/commands.py:327`.
- [x] Add `tests/test_cli_mc.py` coverage for bare `trend mc validate` against a temporary registry fixture (extend patterns near `tests/test_cli_mc.py:680`).
- [x] Add mixed-validity registry test proving aggregate exit code `1` when one scenario fails costs or `base_config` validation.
- [x] Add `--tags` filter coverage in `tests/test_cli_mc.py` near the registry fixture at `tests/test_cli_mc.py:680`, plus a no-matching-tags case asserting exit status and stderr text.
- [x] Update `docs/CLI.md:152` only if behavior for empty tag matches needs a one-line clarification (no broader doc rewrite).
- [x] Add `tests/test_cli_mc.py:104` regression ensuring explicit `trend mc validate <path.yml>` still validates a single file without enumeration.
- [x] `python -m pytest tests/test_cli_mc.py -k validate -q` passes, including new all-scenario and tag-filter cases.
- [x] Invoking `trend mc validate` (no positional) against the test registry validates every entry and exits `0` when all pass.
- [x] `trend mc validate --tags cost` validates only tagged entries; `trend mc validate cost_regime_example` still returns `0` and prints `OK` for a healthy scenario.
- [x] `rg 'Scenario name is required' src/trend/mc/commands.py` still exists in `_load_scenario` but is no longer the failure mode for bare `mc validate`.

### Acceptance Criteria
The PR is complete when ALL of these are satisfied:

- [x] `python -m pytest tests/test_cli_mc.py -k validate -q` passes, including new all-scenario and tag-filter cases.
- [x] Invoking `trend mc validate` (no positional) against the test registry validates every entry and exits `0` when all pass.
- [x] `trend mc validate --tags cost` validates only tagged entries; `trend mc validate cost_regime_example` still returns `0` and prints `OK` for a healthy scenario.
- [x] `rg 'Scenario name is required' src/trend/mc/commands.py` still exists in `_load_scenario` but is no longer the failure mode for bare `mc validate`.

### Recently Attempted Tasks
Avoid repeating these unless a task needs explicit follow-up:

- Update `docs/CLI.md:152` only if behavior for empty tag matches needs a one-line clarification (no broader doc rewrite).
- Add `tests/test_cli_mc.py:104` regression ensuring explicit `trend mc validate <path.yml>` still validates a single file without enumeration.
- `python -m pytest tests/test_cli_mc.py -k validate -q` passes, including new all-scenario and tag-filter cases.

### Suggested Next Task
- Finish metadata-first bulk `mc validate`, add CLI regressions, run acceptance tests, then disposition review threads with head evidence.

### Source Context
_For additional background, check these linked issues/PRs:_

Base: main
Head: cursor/issue-6290

Source: https://github.com/stranske/Trend_Model_Project/issues/6290

<!-- auto-status-summary:start -->

---
