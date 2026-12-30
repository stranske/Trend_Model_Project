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

**Progress:** 7/7 tasks complete, 0 remaining

### Keepalive round facts

- Keepalive iteration completed: 1
- Rounds without ticking a task: 3

### Scope
When the signal window exceeds the in-sample history, published weights ignore the volatility target even though the `signal_warmup` diagnostic (`all_cash`) says the portfolio is held in cash. `src/trend_analysis/stages/portfolio.py:825-831` drops every holding, and `src/trend_analysis/multi_period/engine.py:4373-4376` replaces the all-zero mapping with `final_w`, which is not scaled by volatility exposure.

<!-- Updated WORKFLOW_OUTPUTS.md context:start -->
## Context for Agent

### Related Issues/PRs
- [#6439](https://github.com/stranske/Trend_Model_Project/issues/6439)
<!-- Updated WORKFLOW_OUTPUTS.md context:end -->

### Tasks
Complete these in order. Mark checkbox done ONLY after implementation is verified:

- [x] Update the fallback at `src/trend_analysis/multi_period/engine.py:4373-4383` to multiply fallback weights by `RiskDiagnostics.exposure`, carrying it in the pipeline payload if needed.
- [x] Update the period result for this fallback to say signals were not applied and intended weights were used, replacing the cash wording built at `src/trend_analysis/stages/portfolio.py:815-831`.
- [x] Add `tests/test_multi_period_warmup_risk_controls.py::test_warmup_fallback_keeps_volatility_target` to verify that, when the signal window exceeds the in-sample history in a multi-period run, lowering `target_vol` to a binding level reduces total invested weight and the warmup message does not report an all-cash portfolio when published weights are nonzero.

### Additional PR tasks

- [x] `tests/test_multi_period_warmup_risk_controls.py::test_warmup_fallback_keeps_volatility_target` passes and verifies that, in a multi-period run whose signal window exceeds the in-sample length, a binding lower `target_vol` reduces the invested total and the warmup message does not say the portfolio is in cash when weights are nonzero.
- [x] `tests/test_multi_period_warmup_risk_controls.py::test_warmup_fallback_keeps_volatility_target` fails when the fallback exposure multiplication is removed and passes after it is restored.

### Acceptance Criteria
The PR is complete when ALL of these are satisfied:

- [x] `tests/test_multi_period_warmup_risk_controls.py::test_warmup_fallback_keeps_volatility_target` passes and verifies that, in a multi-period run whose signal window exceeds the in-sample length, a binding lower `target_vol` reduces the invested total and the warmup message does not say the portfolio is in cash when weights are nonzero.
- [x] `tests/test_multi_period_warmup_risk_controls.py::test_warmup_fallback_keeps_volatility_target` fails when the fallback exposure multiplication is removed and passes after it is restored.

### Recently Attempted Tasks
Avoid repeating these unless a task needs explicit follow-up:

- Update the fallback at `src/trend_analysis/multi_period/engine.py:4373-4383` to multiply fallback weights by `RiskDiagnostics.exposure`, carrying it in the pipeline payload if needed.

### Suggested Next Task
- `tests/test_multi_period_warmup_risk_controls.py::test_warmup_fallback_keeps_volatility_target` passes and verifies that, in a multi-period run whose signal window exceeds the in-sample length, a binding lower `target_vol` reduces the invested total and the warmup message does not say the portfolio is in cash when weights are nonzero.

### Source Context
_For additional background, check these linked issues/PRs:_

Base: main
Head: cursor/issue-6440

Source: https://github.com/stranske/Trend_Model_Project/issues/6440

<!-- auto-status-summary:start -->

---
