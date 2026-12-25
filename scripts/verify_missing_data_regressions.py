#!/usr/bin/env python3
"""Verify #6385 acceptance: regressions fail on pre-fix code and pass at HEAD."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = REPO_ROOT / "tests" / "test_missing_data_reporting.py"
PRE_FIX_REV = "c873706f4^"
REGRESSION_NODE_IDS = [
    "tests/test_missing_data_reporting.py::test_validate_market_data_records_all_nan_blank_column",
    "tests/test_missing_data_reporting.py::test_run_simulation_reports_drops_without_ingestion_policy_summary",
    "tests/test_missing_data_reporting.py::test_multi_period_run_surfaces_dropped_assets_on_details",
    "tests/test_missing_data_reporting.py::test_export_to_excel_preserves_data_quality_sheet",
]
DELIBERATE_BREAK_NODE_IDS = [
    "tests/test_missing_data_reporting.py::test_deliberate_break_gate_all_nan_blank_column_rejected_at_ingest",
    "tests/test_missing_data_reporting.py::test_deliberate_break_gate_policy_warning_required_ingestion_summary",
    "tests/test_missing_data_reporting.py::test_deliberate_break_gate_multi_period_omits_aggregated_drop_reporting",
    "tests/test_missing_data_reporting.py::test_deliberate_break_gate_excel_summary_formatter_overwrites_data_quality",
]


def _run_pytest(node_ids: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *node_ids,
        "-m",
        "not slow",
        "-q",
        "--tb=no",
    ]
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def _git(args: list[str], *, cwd: Path | None = None, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd or REPO_ROOT,
        text=True,
        capture_output=True,
        check=check,
    )
    return proc.stdout.strip()


def _revision_exists(rev: str) -> bool:
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", rev],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def verify_pre_fix_regressions(head_test_file: Path) -> None:
    """Copy HEAD tests onto the pre-fix tree and expect the four regressions to fail."""
    with tempfile.TemporaryDirectory(prefix="missing-data-prefix-") as tmp:
        worktree = Path(tmp) / "pre-fix"
        _git(["worktree", "add", "--detach", str(worktree), PRE_FIX_REV])
        try:
            dest = worktree / TEST_FILE.relative_to(REPO_ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(head_test_file, dest)
            # deliberate-break gates rely on symbols that do not exist on the pre-fix tree.
            pre_fix_result = _run_pytest(REGRESSION_NODE_IDS, cwd=worktree)
            if pre_fix_result.returncode == 0:
                print(pre_fix_result.stdout)
                print(pre_fix_result.stderr, file=sys.stderr)
                raise SystemExit(
                    "expected regression node ids to fail on pre-fix code "
                    f"({PRE_FIX_REV}), but pytest exited 0"
                )
        finally:
            _git(["worktree", "remove", "--force", str(worktree)])


def verify_head_passes() -> None:
    head_result = _run_pytest(REGRESSION_NODE_IDS + DELIBERATE_BREAK_NODE_IDS, cwd=REPO_ROOT)
    if head_result.returncode != 0:
        print(head_result.stdout)
        print(head_result.stderr, file=sys.stderr)
        raise SystemExit("expected all regression and deliberate-break tests to pass at HEAD")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-pre-fix",
        action="store_true",
        help="Only verify HEAD passes (for shallow clones without pre-fix revision).",
    )
    args = parser.parse_args(argv)
    if not TEST_FILE.is_file():
        raise SystemExit(f"missing test module: {TEST_FILE}")
    if not args.skip_pre_fix:
        if not _revision_exists(PRE_FIX_REV):
            raise SystemExit(f"revision not available: {PRE_FIX_REV}")
        verify_pre_fix_regressions(TEST_FILE)
        print(f"pre-fix ({PRE_FIX_REV}): {len(REGRESSION_NODE_IDS)} regressions failed as expected")
    verify_head_passes()
    print(
        f"HEAD: {len(REGRESSION_NODE_IDS)} regressions and "
        f"{len(DELIBERATE_BREAK_NODE_IDS)} deliberate-break gates passed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
