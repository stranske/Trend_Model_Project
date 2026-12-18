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
A single-period opening allocation can appear as turnover on each out-of-sample date. The scenario-cost contract charges a completed rebalance once, so repeated debits can materially understate the evaluated net series. Current evidence is at `src/trend_analysis/stages/portfolio.py:540`.

### Tasks
Complete these in order. Mark checkbox done ONLY after implementation is verified:

- [x] Attach the opening rebalance to the first affected return date in the single-period path in `src/trend_analysis/stages/portfolio.py`.
- [x] Carry the dated turnover series into the cost evaluation in `src/trend_analysis/monte_carlo/runner.py`.
- [x] Add a multiple-date opening-trade case to `tests/monte_carlo/test_costs.py` with independent expected debits.
- [x] Add turnover and gross/net output assertions to `tests/monte_carlo/test_runner_turnover_diagnostics.py`.

### Additional PR tasks

- [x] Attach the opening rebalance to the first affected return date in the single-period path in `src/trend_analysis/stages/portfolio.py`.
- [x] Carry the dated turnover series into the cost evaluation in `src/trend_analysis/monte_carlo/runner.py`.
- [x] Add a multiple-date opening-trade case to `tests/monte_carlo/test_costs.py` with independent expected debits.
- [x] Add turnover and gross/net output assertions to `tests/monte_carlo/test_runner_turnover_diagnostics.py`.
- [x] Run `python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py`. The single-period case has one dated opening debit and zero subsequent debits without another trade.
- [x] The named tests also preserve gross returns, a zero-cost control, and a multiperiod control with two actual rebalances.
- [x] Temporarily re-bill the opening turnover on subsequent observations and capture the named regression failure. Restore the one-debit behavior and rerun.

### Acceptance Criteria
The PR is complete when ALL of these are satisfied:

- [x] Run `python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py`. The single-period case has one dated opening debit and zero subsequent debits without another trade.
- [x] The named tests also preserve gross returns, a zero-cost control, and a multiperiod control with two actual rebalances.
- [x] Temporarily re-bill the opening turnover on subsequent observations and capture the named regression failure. Restore the one-debit behavior and rerun.

### Recently Attempted Tasks
Avoid repeating these unless a task needs explicit follow-up:

- Add turnover and gross/net output assertions to `tests/monte_carlo/test_runner_turnover_diagnostics.py`.
- Run `python -m pytest -q tests/monte_carlo/test_costs.py tests/monte_carlo/test_runner_turnover_diagnostics.py`. The single-period case has one dated opening debit and zero subsequent debits without another trade.
- The named tests also preserve gross returns, a zero-cost control, and a multiperiod control with two actual rebalances.

### Suggested Next Task
- Temporarily re-bill the opening turnover on subsequent observations and capture the named regression failure. Restore the one-debit behavior and rerun.

### Source Context
_For additional background, check these linked issues/PRs:_

Base: main
Head: cursor/issue-6324

Source: https://github.com/stranske/Trend_Model_Project/issues/6324

<!-- auto-status-summary:start -->

---
