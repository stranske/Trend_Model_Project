from __future__ import annotations

import json
import re

import pytest

from tools import post_ci_summary
from tools.post_ci_summary import build_summary_comment

# tools/post_ci_summary.py is synced from stranske/Workflows, which owns the supported runtimes;
# read the second core-tests runtime from the tool so a template promotion that moves it does not
# break these repo-owned tests.
_SECOND_CORE = next(
    rule["label"].removeprefix("core tests (").removesuffix(")")
    for rule in post_ci_summary.REQUIRED_JOB_RULES
    if rule["label"].startswith("core tests (") and rule["label"] != "core tests (3.13)"
)
_SECOND_PY = _SECOND_CORE.replace(".", "")


@pytest.fixture()
def sample_runs() -> list[dict[str, object]]:
    return [
        {
            "key": "gate",
            "displayName": "Gate",
            "present": True,
            "id": 101,
            "run_attempt": 1,
            "conclusion": "failure",
            "status": "completed",
            "html_url": "https://example.test/gate/101",
            "jobs": [
                {
                    "name": "core tests (3.13)",
                    "conclusion": "success",
                    "html_url": "https://example.test/gate/101/py313",
                },
                {
                    "name": f"core tests ({_SECOND_CORE})",
                    "conclusion": "success",
                    "html_url": "https://example.test/gate/101/py312",
                },
                {
                    "name": "docker smoke",
                    "conclusion": "failure",
                    "html_url": "https://example.test/gate/101/docker",
                },
                {
                    "name": "gate",
                    "conclusion": "failure",
                    "html_url": "https://example.test/gate/101/gate",
                },
            ],
        }
    ]


def test_build_summary_comment_renders_expected_sections(
    sample_runs: list[dict[str, object]],
) -> None:
    coverage_stats = {
        "avg_latest": 91.23,
        "avg_delta": -0.77,
        "worst_latest": 83.11,
        "worst_delta": 1.02,
        "history_len": 12,
        "coverage_table_markdown": (
            "| Runtime | Coverage | Δ vs 3.13 |\n"
            "| --- | --- | --- |\n"
            "| 3.13 | 91.23% | — |\n"
            "| 3.14 | 91.00% | -0.23 pp |"
        ),
    }
    coverage_section = "Extra metrics here"
    coverage_delta = {
        "current": 91.23,
        "baseline": 92.0,
        "delta": -0.77,
        "drop": 0.77,
        "threshold": 1.0,
        "status": "alert",
    }

    body = build_summary_comment(
        runs=sample_runs,
        head_sha="abc123",
        coverage_stats=coverage_stats,
        coverage_section=coverage_section,
        coverage_delta=coverage_delta,
        required_groups_env=json.dumps(
            [
                {"label": "core tests (3.13)", "patterns": [r"^core tests \(3\.13\)$"]},
                {
                    "label": f"core tests ({_SECOND_CORE})",
                    "patterns": [rf"^core tests \({re.escape(_SECOND_CORE)}\)$"],
                },
                {"label": "docker smoke", "patterns": [r"^docker smoke$"]},
                {"label": "gate", "patterns": [r"^gate$"]},
            ]
        ),
    )

    # A failing run may open with the reason it is not merged; the summary always follows it.
    reason, heading, summary = body.partition("## Automated Status Summary")
    assert heading == "## Automated Status Summary"
    assert reason == "" or reason.startswith("## Why this pull request is not merged\n")
    body = summary  # everything below must follow the heading
    assert "**Head SHA:** abc123" in body
    assert "**Latest Runs:** ❌ failure — [Gate (#101)](https://example.test/gate/101)" in body
    assert "**Required contexts:** Gate / gate, guard, Health 45 Agents Guard / guard" in body
    assert "core tests (3.13): ✅ success" in body
    assert f"core tests ({_SECOND_CORE}): ✅ success" in body
    assert "docker smoke: ❌ failure" in body
    assert "gate: ❌ failure" in body
    assert "| Gate / core tests (3.13) | ✅ success |" in body
    assert f"| Gate / core tests ({_SECOND_CORE}) | ✅ success |" in body
    assert "| **Gate / docker smoke** | ❌ failure |" in body
    assert "| **Gate / gate** | ❌ failure |" in body
    # Coverage lines should render with percentages and deltas
    assert "Coverage (jobs): 91.23%" in body
    assert "Coverage (worst job): 83.11%" in body
    assert "Δ -0.77 pp" in body
    assert "Δ +1.02 pp" in body
    assert "Coverage delta: head 91.23%" in body
    assert "base 92.00%" in body
    assert "threshold 1.00 pp" in body
    assert "status alert" in body
    assert "| Runtime | Coverage | Δ vs 3.13 |" in body
    assert "| 3.14 | 91.00% | -0.23 pp |" in body
    assert coverage_section in body


def test_build_summary_comment_skips_blocker_prefix_when_jobs_pass(
    sample_runs: list[dict[str, object]],
) -> None:
    success_runs = json.loads(json.dumps(sample_runs))
    gate_run = success_runs[0]
    gate_run["conclusion"] = "success"
    for job in gate_run["jobs"]:
        job["conclusion"] = "success"

    body = build_summary_comment(
        runs=success_runs,
        head_sha="abc123",
        coverage_stats=None,
        coverage_section=None,
        coverage_delta=None,
        required_groups_env=json.dumps(
            [
                {"label": "core tests (3.13)", "patterns": [r"^core tests \(3\.13\)$"]},
                {
                    "label": f"core tests ({_SECOND_CORE})",
                    "patterns": [rf"^core tests \({re.escape(_SECOND_CORE)}\)$"],
                },
                {"label": "docker smoke", "patterns": [r"^docker smoke$"]},
                {"label": "gate", "patterns": [r"^gate$"]},
            ]
        ),
    )

    reason, heading, _summary = body.partition("## Automated Status Summary")
    assert heading == "## Automated Status Summary"
    assert reason == ""


def test_build_summary_comment_handles_missing_runs_and_defaults() -> None:
    body = build_summary_comment(
        runs=[{"key": "gate", "displayName": "Gate", "present": False}],
        head_sha=None,
        coverage_stats=None,
        coverage_section=None,
        coverage_delta=None,
        required_groups_env=None,
    )

    assert "core tests (3.13): ⏳ pending" in body
    assert f"core tests ({_SECOND_CORE}): ⏳ pending" in body
    assert "docker smoke: ⏳ pending" in body
    assert "gate: ⏳ pending" in body
    assert "**Latest Runs:** ⏳ pending — Gate" in body
    assert "**Required contexts:** Gate / gate, guard, Health 45 Agents Guard / guard" in body
    # When no jobs exist the fallback table entry is rendered
    assert "_(no jobs reported)_" in body
    # The managed summary publisher and this receiver-owned test ship separately.
    assert body.splitlines()[-1] in {
        "_Updated automatically; will refresh on subsequent CI/Docker completions._",
        "_Snapshot at publication. See the linked run and required checks for final results._",
    }


def test_docs_only_fast_pass_includes_context() -> None:
    runs = [
        {
            "key": "gate",
            "displayName": "Gate",
            "present": True,
            "id": 303,
            "run_attempt": 1,
            "conclusion": "success",
            "status": "completed",
            "html_url": "https://example.test/gate/303",
            "jobs": [
                {"name": "detect changed files", "conclusion": "success"},
                {"name": "core tests (3.13)", "conclusion": "skipped"},
                {"name": f"core tests ({_SECOND_CORE})", "conclusion": "skipped"},
                {"name": "docker smoke", "conclusion": "skipped"},
                {"name": "gate", "conclusion": "success"},
            ],
        }
    ]

    body = build_summary_comment(
        runs=runs,
        head_sha="deadbeef",
        coverage_stats=None,
        coverage_section=None,
        coverage_delta=None,
        required_groups_env=None,
    )

    assert "Docs-only change detected; heavy checks skipped." in body
    assert "Docs-only fast-pass: coverage artifacts were not refreshed for this run." in body
    assert "| Gate / core tests (3.13) | ⏭️ skipped |" in body
    assert f"| Gate / core tests ({_SECOND_CORE}) | ⏭️ skipped |" in body
    assert "| Gate / docker smoke | ⏭️ skipped |" in body
    assert "### Coverage Overview" in body


def test_docs_only_note_requires_all_heavy_jobs_skipped() -> None:
    runs = [
        {
            "key": "gate",
            "displayName": "Gate",
            "present": True,
            "id": 404,
            "run_attempt": 1,
            "conclusion": "success",
            "status": "completed",
            "html_url": "https://example.test/gate/404",
            "jobs": [
                {"name": "core tests (3.13)", "conclusion": "skipped"},
                {"name": f"core tests ({_SECOND_CORE})", "conclusion": "success"},
                {"name": "docker smoke", "conclusion": "skipped"},
                {"name": "gate", "conclusion": "success"},
            ],
        }
    ]

    body = build_summary_comment(
        runs=runs,
        head_sha="c0ffee",
        coverage_stats=None,
        coverage_section=None,
        coverage_delta=None,
        required_groups_env=None,
    )

    assert "Docs-only change detected; heavy checks skipped." not in body
    assert "Docs-only fast-pass: coverage artifacts were not refreshed for this run." not in body


def test_docs_only_fast_pass_note_follows_coverage_lines() -> None:
    runs = [
        {
            "key": "gate",
            "displayName": "Gate",
            "present": True,
            "id": 505,
            "run_attempt": 1,
            "conclusion": "success",
            "status": "completed",
            "html_url": "https://example.test/gate/505",
            "jobs": [
                {"name": "core tests (3.13)", "conclusion": "skipped"},
                {"name": f"core tests ({_SECOND_CORE})", "conclusion": "skipped"},
                {"name": "docker smoke", "conclusion": "skipped"},
                {"name": "gate", "conclusion": "success"},
            ],
        }
    ]

    coverage_stats = {
        "avg_latest": 88.0,
        "avg_delta": -1.0,
        "worst_latest": 80.5,
        "worst_delta": 0.5,
        "history_len": 7,
    }
    coverage_section = "Supplementary coverage details."
    coverage_delta = {
        "current": 88.0,
        "baseline": 89.0,
        "delta": -1.0,
        "drop": 1.0,
        "threshold": 1.0,
        "status": "alert",
    }

    body = build_summary_comment(
        runs=runs,
        head_sha="baddad",
        coverage_stats=coverage_stats,
        coverage_section=coverage_section,
        coverage_delta=coverage_delta,
        required_groups_env=None,
    )

    lines = body.splitlines()
    note = "Docs-only fast-pass: coverage artifacts were not refreshed for this run."
    assert lines.count(note) == 1
    assert "Docs-only change detected; heavy checks skipped." in body

    coverage_header_index = lines.index("### Coverage Overview")
    coverage_delta_index = next(
        i for i, line in enumerate(lines) if line.startswith("- Coverage delta:")
    )
    coverage_jobs_index = next(
        i for i, line in enumerate(lines) if line.startswith("- Coverage (jobs):")
    )
    coverage_section_index = lines.index(coverage_section)
    note_index = lines.index(note)

    assert (
        coverage_header_index
        < coverage_delta_index
        < coverage_jobs_index
        < coverage_section_index
        < note_index
    )


def test_job_table_prioritises_failing_and_pending_jobs(sample_runs):
    flaky_job = {
        "name": "main / flaky-suite",
        "conclusion": "failure",
        "html_url": "https://example.test/ci/101/flaky",
    }
    pending_job = {
        "name": "main / docs",
        "status": "in_progress",
        "html_url": "https://example.test/ci/101/docs",
    }
    skipped_job = {
        "name": "main / optional",
        "conclusion": "skipped",
        "html_url": "https://example.test/ci/101/optional",
    }

    # Inject additional jobs to exercise ordering logic.
    sample_runs[0]["jobs"].extend([flaky_job, pending_job, skipped_job])

    body = build_summary_comment(
        runs=sample_runs,
        head_sha="abc123",
        coverage_stats=None,
        coverage_section=None,
        coverage_delta=None,
        required_groups_env=None,
    )

    table_lines = [
        line
        for line in body.splitlines()
        if line.startswith("| ") and "Workflow / Job" not in line and "------" not in line
    ]

    docker_index = next((i for i, line in enumerate(table_lines) if "docker smoke" in line), None)
    flaky_index = next((i for i, line in enumerate(table_lines) if "flaky-suite" in line), None)
    docs_index = next((i for i, line in enumerate(table_lines) if "main / docs" in line), None)
    optional_index = next(
        (i for i, line in enumerate(table_lines) if "main / optional" in line), None
    )

    assert docker_index is not None, "'docker smoke' job not found in table_lines"
    assert flaky_index is not None, "'flaky-suite' job not found in table_lines"
    assert docs_index is not None, "'main / docs' job not found in table_lines"
    assert optional_index is not None, "'main / optional' job not found in table_lines"
    assert "❌ failure" in table_lines[docker_index]
    assert "❌ failure" in table_lines[flaky_index]
    assert "⏳ in progress" in table_lines[docs_index]
    assert "⏭️ skipped" in table_lines[optional_index]

    assert max(flaky_index, docker_index) < optional_index
    assert docs_index < optional_index


def test_coverage_section_handles_snippet_without_stats() -> None:
    snippet = "\nCoverage snippet from artifact.\n"

    body = build_summary_comment(
        runs=[],
        head_sha=None,
        coverage_stats=None,
        coverage_section=snippet,
        coverage_delta=None,
        required_groups_env=None,
    )

    assert "### Coverage Overview" in body
    assert "Coverage snippet from artifact." in body
    assert body.count("### Coverage Overview") == 1


def test_build_summary_comment_handles_irregular_run_data() -> None:
    body = build_summary_comment(
        runs=[
            {
                "key": "gate",
                "displayName": "Gate",
                "present": True,
                "jobs": [
                    None,
                    {"name": "", "conclusion": None, "html_url": None},
                    {"name": "core tests (3.13)", "status": "queued"},
                ],
            },
            "not-a-mapping",
        ],  # type: ignore[arg-type]
        head_sha="def456",
        coverage_stats={},
        coverage_section=None,
        coverage_delta=None,
        required_groups_env=json.dumps(
            [
                {
                    "label": "core tests (3.13)",
                    "patterns": [r"core\s*(tests?)?.*(3\.13|py\.?313)"],
                },
            ]
        ),
    )

    assert "**Head SHA:** def456" in body
    assert "**Latest Runs:** ⏳ pending — Gate" in body
    assert "core tests (3.13): ⏳ queued" in body
    assert "| Gate / core tests (3.13) | ⏳ queued | — |" in body
    assert "### Coverage Overview" not in body


def test_build_summary_comment_defaults_on_invalid_required_groups(
    sample_runs: list[dict[str, object]],
) -> None:
    body = build_summary_comment(
        runs=sample_runs,
        head_sha="deadbeef",
        coverage_stats=None,
        coverage_section=None,
        coverage_delta=None,
        required_groups_env="{not-json}",
    )

    assert "core tests (3.13): ✅ success" in body
    assert f"core tests ({_SECOND_CORE}): ✅ success" in body
    assert "docker smoke: ❌ failure" in body
    assert "gate: ❌ failure" in body


def test_required_groups_follow_renamed_jobs() -> None:
    runs = [
        {
            "key": "gate",
            "displayName": "Gate",
            "present": True,
            "id": 202,
            "run_attempt": 2,
            "conclusion": "success",
            "status": "completed",
            "html_url": "https://example.test/gate/202",
            "jobs": [
                {
                    "name": "Gate Suite :: Py313 core",
                    "conclusion": "success",
                    "html_url": "https://example.test/gate/202/py313",
                },
                {
                    "name": f"Gate Suite :: Py{_SECOND_PY} core",
                    "conclusion": "success",
                    "html_url": "https://example.test/gate/202/py312",
                },
                {
                    "name": "Dockerized smoke run",
                    "conclusion": "success",
                    "html_url": "https://example.test/gate/202/docker",
                },
                {
                    "name": "Maint meta gate aggregator",
                    "conclusion": "success",
                    "html_url": "https://example.test/gate/202/gate",
                },
            ],
        }
    ]

    body = build_summary_comment(
        runs=runs,
        head_sha="ff00aa",
        coverage_stats=None,
        coverage_section=None,
        coverage_delta=None,
        required_groups_env=None,
    )

    assert "Gate Suite :: Py313 core: ✅ success" in body
    assert f"Gate Suite :: Py{_SECOND_PY} core: ✅ success" in body
    assert "Dockerized smoke run: ✅ success" in body
    assert "Maint meta gate aggregator: ✅ success" in body
    assert "core tests (3.13):" not in body
    assert f"core tests ({_SECOND_CORE}):" not in body
    assert "docker smoke:" not in body
    assert "gate:" not in body

    assert "| Gate / Gate Suite :: Py313 core | ✅ success |" in body
    assert f"| Gate / Gate Suite :: Py{_SECOND_PY} core | ✅ success |" in body
    assert "| Gate / Dockerized smoke run | ✅ success |" in body
    assert "| Gate / Maint meta gate aggregator | ✅ success |" in body
