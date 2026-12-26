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

**Progress:** 14/14 tasks complete, 0 remaining

### Scope
The merged fix passes its named test, but `_first_cadence_gap` counts offset steps from the prior observation. For monthly data that is not on calendar month-end dates, it either returns the generic message or names a month that has data, for example '2024-03' when April is missing. The CLI fallback also defaults to a daily cadence when the loader message has no keyword. Both defects remove the value of the original issue on realistic fund data. The fix is small and independent of the original change, and the earlier repair PR #6400 did not land.
Source issue #6367; merged PR #6381 delivered: PR #6381 made the mixed-frequency ValueError in src/data/contracts.py name the first missing period (YYYY-MM for monthly cadence, ISO date otherwise) with the prior and next observations. It routed the CLI's market-data validation errors through the same message. It added the named regression test for a single missing row and a two-month jump, plus daily and CLI tests. This works for calendar month-end data. For business-month-end or other off-anchor monthly dates, it can omit the gap or name a month that has data.

<!-- Updated WORKFLOW_OUTPUTS.md context:start -->
## Context for Agent

### Related Issues/PRs
- [stranske/Trend_Model_Project#6367](https://github.com/stranske/Trend_Model_Project/issues/6367)
- [#6400](https://github.com/stranske/Trend_Model_Project/issues/6400)
- [#6367](https://github.com/stranske/Trend_Model_Project/issues/6367)
- [#6381](https://github.com/stranske/Trend_Model_Project/issues/6381)
<!-- Updated WORKFLOW_OUTPUTS.md context:end -->

### Tasks
Complete these in order. Mark checkbox done ONLY after implementation is verified:

- [x] In src/data/contracts.py `_first_cadence_gap`, when `offset.rule_code` is in `_EQUIVALENT_FREQUENCIES['monthly']`, compute the gap by calendar-month distance: month_dist = (nxt.year - prior.year)*12 + (nxt.month - prior.month). If month_dist > 1, return the first day of the month after prior's month as first_missing, together with prior and nxt. Otherwise continue to the next pair. Do not use date_range for monthly rules. Leave the daily and other branches unchanged.
- [x] In src/trend/cli.py `_infer_cadence_freq_hint`, stop defaulting to 'D'. When neither config nor the error text gives a cadence, classify the cadence from the CSV dates with `trend_analysis.io.market_data.classify_frequency` on the frame from `_cadence_preview_frame`. Map code 'M' to 'ME', 'W' to 'W' and 'D' to 'D'. Return None for anything else (quarterly, annual, unknown). In `_market_data_validation_cli_error`, skip the contracts re-validation when the hint is None and keep the loader's original message and issue list.
- [x] In tests/test_data_contracts.py add tests that call `validate_prices(..., freq='ME')` and expect 'First gap at period 2024-03' for ['2024-01-31','2024-02-29','2024-04-29','2024-05-31'], 'First gap at period 2024-03' for ['2024-01-15','2024-02-15','2024-05-15'], and 'First gap at period 2024-04' for business-month-end ['2024-01-31','2024-02-29','2024-03-29','2024-05-31'].
- [x] In tests/test_trend_cli_entrypoints.py add a test where `trend_cli.load_csv` is monkeypatched to raise `MarketDataValidationError('Unable to infer a stable cadence from price data', issues=[...])` with no frequency keyword, on a monthly CSV with a missing month. Assert the TrendCLIError names the missing month and does not contain a daily-style date such as '2024-02-01'. Add a second test for a quarterly CSV that keeps the loader's original message.

### Additional PR tasks

- [x] In src/data/contracts.py `_first_cadence_gap`, when `offset.rule_code` is in `_EQUIVALENT_FREQUENCIES['monthly']`, compute the gap by calendar-month distance: month_dist = (nxt.year - prior.year)*12 + (nxt.month - prior.month). If month_dist > 1, return the first day of the month after prior's month as first_missing, together with prior and nxt. Otherwise continue to the next pair. Do not use date_range for monthly rules. Leave the daily and other branches unchanged.
- [x] In src/trend/cli.py `_infer_cadence_freq_hint`, stop defaulting to 'D'. When neither config nor the error text gives a cadence, classify the cadence from the CSV dates with `trend_analysis.io.market_data.classify_frequency` on the frame from `_cadence_preview_frame`. Map code 'M' to 'ME', 'W' to 'W' and 'D' to 'D'. Return None for anything else (quarterly, annual, unknown). In `_market_data_validation_cli_error`, skip the contracts re-validation when the hint is None and keep the loader's original message and issue list.
- [x] In tests/test_data_contracts.py add tests that call `validate_prices(..., freq='ME')` and expect 'First gap at period 2024-03' for ['2024-01-31','2024-02-29','2024-04-29','2024-05-31'], 'First gap at period 2024-03' for ['2024-01-15','2024-02-15','2024-05-15'], and 'First gap at period 2024-04' for business-month-end ['2024-01-31','2024-02-29','2024-03-29','2024-05-31'].
- [x] In tests/test_trend_cli_entrypoints.py add a test where `trend_cli.load_csv` is monkeypatched to raise `MarketDataValidationError('Unable to infer a stable cadence from price data', issues=[...])` with no frequency keyword, on a monthly CSV with a missing month. Assert the TrendCLIError names the missing month and does not contain a daily-style date such as '2024-02-01'. Add a second test for a quarterly CSV that keeps the loader's original message.
- [x] `python -m pytest tests/test_data_contracts.py tests/test_trend_cli_entrypoints.py -q -k 'gap or cadence or frequency'` passes, including the new off-anchor, business-month-end and unlabelled-CLI tests.
- [x] `python -m pytest tests/test_data_contracts.py::test_mixed_frequency_error_names_gap_month -q` still passes unchanged.
- [x] Deliberate break: temporarily make `_first_cadence_gap` return the old date_range-based result for monthly rules. Confirm the business-month-end test (expected 'First gap at period 2024-04') fails, then revert and confirm it passes.

### Acceptance Criteria
The PR is complete when ALL of these are satisfied:

- [x] `python -m pytest tests/test_data_contracts.py tests/test_trend_cli_entrypoints.py -q -k 'gap or cadence or frequency'` passes, including the new off-anchor, business-month-end and unlabelled-CLI tests.
- [x] `python -m pytest tests/test_data_contracts.py::test_mixed_frequency_error_names_gap_month -q` still passes unchanged.
- [x] Deliberate break: temporarily make `_first_cadence_gap` return the old date_range-based result for monthly rules. Confirm the business-month-end test (expected 'First gap at period 2024-04') fails, then revert and confirm it passes.

### Recently Attempted Tasks
Avoid repeating these unless a task needs explicit follow-up:

- In src/data/contracts.py `_first_cadence_gap`, when `offset.rule_code` is in `_EQUIVALENT_FREQUENCIES['monthly']`, compute the gap by calendar-month distance: month_dist = (nxt.year - prior.year)*12 + (nxt.month - prior.month). If month_dist > 1, return the first day of the month after prior's month as first_missing, together with prior and nxt. Otherwise continue to the next pair. Do not use date_range for monthly rules. Leave the daily and other branches unchanged.
- In src/trend/cli.py `_infer_cadence_freq_hint`, stop defaulting to 'D'. When neither config nor the error text gives a cadence, classify the cadence from the CSV dates with `trend_analysis.io.market_data.classify_frequency` on the frame from `_cadence_preview_frame`. Map code 'M' to 'ME', 'W' to 'W' and 'D' to 'D'. Return None for anything else (quarterly, annual, unknown). In `_market_data_validation_cli_error`, skip the contracts re-validation when the hint is None and keep the loader's original message and issue list.
- In tests/test_data_contracts.py add tests that call `validate_prices(..., freq='ME')` and expect 'First gap at period 2024-03' for ['2024-01-31','2024-02-29','2024-04-29','2024-05-31'], 'First gap at period 2024-03' for ['2024-01-15','2024-02-15','2024-05-15'], and 'First gap at period 2024-04' for business-month-end ['2024-01-31','2024-02-29','2024-03-29','2024-05-31'].

### Suggested Next Task
- In tests/test_trend_cli_entrypoints.py add a test where `trend_cli.load_csv` is monkeypatched to raise `MarketDataValidationError('Unable to infer a stable cadence from price data', issues=[...])` with no frequency keyword, on a monthly CSV with a missing month. Assert the TrendCLIError names the missing month and does not contain a daily-style date such as '2024-02-01'. Add a second test for a quarterly CSV that keeps the loader's original message.

### Source Context
_For additional background, check these linked issues/PRs:_

Base: main
Head: cursor/issue-6403

Source: https://github.com/stranske/Trend_Model_Project/issues/6403

<!-- auto-status-summary:start -->

---
