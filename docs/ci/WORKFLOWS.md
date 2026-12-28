# CI Workflow Layout

This page captures the target layout for the automation that protects pull requests, heals small issues, and keeps the repository health checks aligned. Each section links directly to the workflow definitions so future changes can trace how the pieces fit together.

> ℹ️ **Scope.** This catalog lists active workflows only. Historical entries and
> verification notes live in [ARCHIVE_WORKFLOWS.md](../archive/ARCHIVE_WORKFLOWS.md).

## Target layout

```mermaid
flowchart LR
    intake["Agents Issue Intake\n.github/workflows/agents-issue-intake.yml"] --> bridge["Shared issue bridge"]
    verifier["Verifier follow-up issue"] --> opener["Shared opener"]
    opener --> readyPr["Ready-for-review PR"] --> gate["Gate\n.github/workflows/pr-00-gate.yml"] --> gateFollowups["Agents 81 follow-up"]
    healthGuard["Health checks"]
    autofixCaller["Autofix caller\n.github/workflows/autofix.yml"] --> autofix["Autofix\nstranske/Workflows"]
```

- **PR checks:** [Gate](../../.github/workflows/pr-00-gate.yml) fans out to the reusable Python CI matrix and Docker smoke tests before its inline `summary` job publishes the commit status and PR comment. The **Gate summary job** keeps that follow-up comment updated with the latest artifacts.
- **Autofix path:** When invoked directly, autofix workflows can stage hygiene fixes or generate patch artifacts; they are no longer triggered automatically after Gate completes.
- **Agent delivery.** [Agents Issue Intake](../../.github/workflows/agents-issue-intake.yml) handles assignment labels and manual bootstrap. The shared opener claims eligible issues and starts a worker. The shared closer checks the PR head, required checks and review before merge. [Verifier follow-ups](../../.github/workflows/agents-verify-to-new-pr.yml) return via ordinary issues.
- **Health checks:** Scheduled workflows in [`agents-keepalive-sweep.yml`](../../.github/workflows/agents-keepalive-sweep.yml), [`agents-pr-health.yml`](../../.github/workflows/agents-pr-health.yml), [`baseline-report.yml`](../../.github/workflows/baseline-report.yml), [`backplane-conformance.yml`](../../.github/workflows/backplane-conformance.yml), [`interop-producer-check.yml`](../../.github/workflows/interop-producer-check.yml), [`interop-self-check.yml`](../../.github/workflows/interop-self-check.yml), [`maint-coverage-guard.yml`](../../.github/workflows/maint-coverage-guard.yml), [`maint-87-docs-drift-fix-agent.yml`](../../.github/workflows/maint-87-docs-drift-fix-agent.yml), and [`settings-effectiveness.yml`](../../.github/workflows/settings-effectiveness.yml) keep the automation ecosystem aligned and provide drift detection, enforcement snapshots, and security scanning.
- **Autofix workflows:** [`autofix.yml`](../../.github/workflows/autofix.yml) detects formatting failures in agent PRs and applies automated fixes.

Start with the [Workflow System Overview](WORKFLOW_SYSTEM.md) for the
bucket-level summary, the [keep vs retire roster](WORKFLOW_SYSTEM.md#final-topology-keep-vs-retire), and policy checklist. Return
here for the detailed trigger, permission, and operational notes per workflow.

## CI & agents quick catalog

The tables below capture the **active** workflows, their triggers, required
scopes, and whether they block merges. Retired entries move to the
[archived roster](#archived-workflows) once deleted so contributors can locate
history without confusing it with the live inventory.

### Required merge gate

| Workflow | File | Trigger(s) | Permissions | Required? | Purpose |
| --- | --- | --- | --- | --- | --- |
| **Gate** | `.github/workflows/pr-00-gate.yml` | `pull_request`, `workflow_dispatch` | Explicit `contents: read`, `pull-requests: write`, `statuses: write` (doc-only comment + commit status). | **Yes** – aggregate `gate` status must pass. | Fan-out orchestrator chaining the reusable Python CI and Docker smoke jobs. Docs-only or empty diffs skip the heavy legs while Gate posts the friendly notice and reports success. |
| **Minimal invariant CI** | `.github/workflows/pr-11-ci-smoke.yml` | `push`/`pull_request` targeting `main`, `workflow_dispatch` | `contents: read` | **No** – supplemental smoke test. | Single-runtime Python 3.14 import + invariants sweep (`pytest tests/test_invariants.py -q`) that catches regressions quickly while Gate runs the heavier matrix. |
| **Fund selector Playwright smoke** | `.github/workflows/pr-12-playwright.yml` | `push`/`pull_request` targeting `main`, `workflow_dispatch` | `contents: read` | **No** – supplemental E2E check. | Runs a small Playwright smoke against the Streamlit fund selector so UI regressions are caught early. |

#### Gate job map

Use this map when triaging Gate failures. It illustrates the jobs that run on
every pull request, which artifacts each produces, and how the final `gate`
enforcement step evaluates their results.

| Job ID | Display name | Purpose | Artifacts / outputs | Notes |
| --- | --- | --- | --- | --- |
| `python-ci` | python ci | Invokes primary CI once with a 3.11 + 3.12 matrix. Runs Ruff, Mypy (on the pinned runtime), pytest with coverage, and emits structured summaries. | `gate-coverage`, `gate-coverage-summary`, `gate-coverage-trend` (primary runtime). | Single source of lint/type/test/coverage truth. Coverage payloads share the `gate-coverage` artifact under `coverage/runtimes/<python>` for downstream consumers. |
| `docker-smoke` | docker smoke | Builds the project image and executes the smoke command. | None (logs only). | Ensures packaging basics work before merge. |
| `summary` | summary | Aggregates lint/type/test/coverage results, computes deltas, uploads `gate-summary.md`, and maintains the consolidated PR comment. | Job summary, `gate-summary.md`, `gate-coverage.json`, `gate-coverage-delta.json`, `gate-coverage-summary.md`. | Posts the required `Gate / gate` status and enforces failure when upstream legs are unhealthy. |

```mermaid
flowchart TD
    pr00["pr-00-gate.yml"] --> pythonCi["python ci\n3.11 + 3.12 matrix\n gate-coverage artifact"]
    pr00 --> dockerSmoke["docker smoke\nimage build logs"]
    pythonCi --> summaryJob["summary job\naggregates artifacts"]
    dockerSmoke --> summaryJob
    summaryJob --> status["Required Gate status\nblocks/permits merge"]
```
pull_request ──▶ Gate ──▶ Summary comment & status
                    └─▶ Reusable test suites (Python matrix & Docker smoke)

## Pull Request Gate

* [`Gate`](../../.github/workflows/pr-00-gate.yml) orchestrates the fast-path vs full CI decision, evaluates coverage artifacts, and reports commit status back to the PR.
* [`Minimal invariant CI`](../../.github/workflows/pr-11-ci-smoke.yml) supplies the lightweight Issue #3651 sweep: install once on Python 3.14 with pip caching, sanity-check imports, and run `pytest tests/test_invariants.py -q` on both pushes and PRs targeting `main`.
* [`Fund selector Playwright smoke`](../../.github/workflows/pr-12-playwright.yml) runs a Playwright E2E smoke for the fund selection flow on pushes and PRs targeting `main`.
* Gate invokes the shared Python CI matrix (from stranske/Workflows). [`ci.yml`](../../.github/workflows/ci.yml) runs the same matrix on pushes to `main`.

The gate uses the shared `.github/scripts/detect-changes.js` helper to decide when documentation-only changes can skip heavy jobs and when Docker smoke tests must run.

## Coverage Guardrails & Follow-ups

* Gate's `summary` job now emits the consolidated PR comment, uploads `gate-summary.md`, and publishes `gate-coverage.json` / `gate-coverage-delta.json` for downstream consumers.
* [`maint-coverage-guard.yml`](../../.github/workflows/maint-coverage-guard.yml) periodically verifies that the latest Gate run meets baseline coverage expectations.

## Autofix & Maintenance

* [`autofix.yml`](../../.github/workflows/autofix.yml) detects formatting failures in agent PRs, applies automated fixes via ruff, and pushes autofix branches when the autofix label is present.
* [`dependabot-auto-lock.yml`](../../.github/workflows/dependabot-auto-lock.yml) automatically locks Dependabot dependencies.
* [`maint-76-claude-code-review.yml`](../../.github/workflows/maint-76-claude-code-review.yml) performs Claude code reviews.
* [`maint-87-docs-drift-fix-agent.yml`](../../.github/workflows/maint-87-docs-drift-fix-agent.yml) creates bounded repair issues for documentation drift.
* [`maint-coverage-guard.yml`](../../.github/workflows/maint-coverage-guard.yml) periodically verifies that the latest Gate run meets baseline coverage expectations.

## Agents Control Plane

The local agent surface combines entry points, routers, and callable-only components:

* [`agents-issue-intake.yml`](../../.github/workflows/agents-issue-intake.yml) is the canonical consumer front door for assignment-shaped agent labels and manual `agent_bridge` dispatch; it filters metadata-only labels before forwarding the suffix.
* [Verifier follow-ups](../../.github/workflows/agents-verify-to-new-pr.yml) publish ordinary issues for the shared opener. See the [shared lane guide](https://github.com/stranske/Workflows/blob/main/docs/ops/LOCAL_LANES.md).
* [`agents-80-pr-event-hub.yml`](../../.github/workflows/agents-80-pr-event-hub.yml) routes PR events, and [`agents-81-gate-followups.yml`](../../.github/workflows/agents-81-gate-followups.yml) owns Gate follow-up and guarded delivery.
* [`agents-keepalive-sweep.yml`](../../.github/workflows/agents-keepalive-sweep.yml) periodically re-evaluates stalled non-draft agent PRs.
* [`agents-guard.yml`](../../.github/workflows/agents-guard.yml) applies repository-level guardrails before agent workflows run.
* [`agents-auto-label.yml`](../../.github/workflows/agents-auto-label.yml) manages automatic label assignment for issues only.
* [`agents-dedup.yml`](../../.github/workflows/agents-dedup.yml) checks new issues and posts a warning about possible duplicates.
* [`agents-guard-fork-status.yml`](../../.github/workflows/agents-guard-fork-status.yml) monitors and guards fork status for agent operations.
* [`agents-issue-format-guard.yml`](../../.github/workflows/agents-issue-format-guard.yml) enforces issue format requirements for agent processing.
* [`agents-issue-optimizer.yml`](../../.github/workflows/agents-issue-optimizer.yml) optimizes issue assignment and processing.
* [`agents-keepalive-loop-reporter.yml`](../../.github/workflows/agents-keepalive-loop-reporter.yml) reports keepalive loop status.
* [`agents-user-review.yml`](../../.github/workflows/agents-user-review.yml) manages user review workflows.
* [`agents-verifier.yml`](../../.github/workflows/agents-verifier.yml) verifies agent operations and results.

## Repository Health Checks

Scheduled health jobs keep the automation ecosystem aligned:

* [`agents-keepalive-sweep.yml`](../../.github/workflows/agents-keepalive-sweep.yml) periodically re-evaluates stalled non-draft agent PRs.
* [`agents-pr-health.yml`](../../.github/workflows/agents-pr-health.yml) monitors PR health for agent operations on a schedule.
* [`agents-weekly-metrics.yml`](../../.github/workflows/agents-weekly-metrics.yml) generates weekly metrics reports for agent operations.
* [`backplane-conformance.yml`](../../.github/workflows/backplane-conformance.yml) validates backplane conformance.
* [`baseline-report.yml`](../../.github/workflows/baseline-report.yml) generates baseline reports for CI metrics.
* [`interop-producer-check.yml`](../../.github/workflows/interop-producer-check.yml) checks interop producer conformance.
* [`interop-self-check.yml`](../../.github/workflows/interop-self-check.yml) performs interop self-checks.
* [`maint-87-docs-drift-fix-agent.yml`](../../.github/workflows/maint-87-docs-drift-fix-agent.yml) creates bounded repair issues for documentation drift.
* [`maint-coverage-guard.yml`](../../.github/workflows/maint-coverage-guard.yml) periodically verifies that the latest Gate run meets baseline coverage expectations.
* [`settings-effectiveness.yml`](../../.github/workflows/settings-effectiveness.yml) checks settings effectiveness.

## PR Integration Tests

* [`ci.yml`](../../.github/workflows/ci.yml) runs the shared Python CI matrix on pushes to `main`.
* [`cross-repo-smoke.yml`](../../.github/workflows/cross-repo-smoke.yml) runs cross-repository smoke tests.
* [`pr-00-gate-fork-status.yml`](../../.github/workflows/pr-00-gate-fork-status.yml) monitors fork status for Gate operations.
* [`pr-13-mc-viz-integration.yml`](../../.github/workflows/pr-13-mc-viz-integration.yml) runs MC viz integration tests.
* [`pr-46-dependency-repair-contract.yml`](../../.github/workflows/pr-46-dependency-repair-contract.yml) validates dependency repair contracts.
* [`pr-docker-smoke.yml`](../../.github/workflows/pr-docker-smoke.yml) runs Docker smoke tests for PRs.

## Demo & Pages

* [`claude.yml`](../../.github/workflows/claude.yml) manages Claude-related workflows.
* [`list-llm-models.yml`](../../.github/workflows/list-llm-models.yml) lists LLM models.
* [`pages-wasm-demo.yml`](../../.github/workflows/pages-wasm-demo.yml) manages WASM demo pages.
* [`streamlit-param-sweep.yml`](../../.github/workflows/streamlit-param-sweep.yml) performs parameter sweeps for Streamlit.

## Reusable Workflows

* [`reusable-pr-context.yml`](../../.github/workflows/reusable-pr-context.yml) provides reusable PR context.

Together these workflows define the CI surface area referenced by Gate and the Gate summary job, keeping the automation stack observable, testable, and easier to evolve.
