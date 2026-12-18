## Keepalive Next Task

Your objective is to satisfy the **Acceptance Criteria** by completing each **Task** within the defined **Scope**.

**This round you MUST:**
1. Implement actual code or test changes that advance at least one incomplete task toward acceptance.
2. Commit meaningful source code (.py, .yml, .js, etc.)—not just status/docs updates.
3. Mark a task checkbox complete ONLY after verifying the implementation works.
4. Focus on the FIRST unchecked task unless blocked, then move to the next.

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

<!-- auto-status-summary:start -->

---