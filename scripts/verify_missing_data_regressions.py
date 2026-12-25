#!/usr/bin/env python3
"""Verify #6385 acceptance: regressions fail on pre-fix code and pass at HEAD."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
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


def _node_id_parts(node_id: str) -> tuple[str, str]:
    file_part, name_part = node_id.split("::", 1)
    return file_part, name_part


def _testcase_matches_node(tc: ET.Element, file_part: str, name_part: str) -> bool:
    if tc.get("name") != name_part:
        return False
    tc_file = tc.get("file")
    if tc_file:
        normalized = Path(tc_file).as_posix()
        return normalized.endswith(file_part) or normalized == file_part
    expected_class = file_part.replace("/", ".").removesuffix(".py")
    classname = tc.get("classname", "")
    return classname == expected_class


def assert_pre_fix_regression_junit(xml_path: Path, node_ids: list[str]) -> None:
    """Require every regression node id to execute and record a failure (not skip/error/pass)."""
    if not xml_path.is_file():
        raise SystemExit(f"missing junit xml: {xml_path}")

    root = ET.parse(xml_path).getroot()
    suites = root.findall("testsuite") if root.tag == "testsuites" else [root]
    collection_errors = sum(int(suite.get("errors", 0) or 0) for suite in suites)
    if collection_errors:
        raise SystemExit(
            f"pre-fix pytest reported {collection_errors} error(s); "
            "refusing to treat that as four recorded regression failures"
        )

    testcases = root.findall(".//testcase")
    for node_id in node_ids:
        file_part, name_part = _node_id_parts(node_id)
        matched = [tc for tc in testcases if _testcase_matches_node(tc, file_part, name_part)]
        if len(matched) != 1:
            raise SystemExit(
                f"expected exactly one junit testcase for {node_id}, found {len(matched)}"
            )
        tc = matched[0]
        if tc.find("skipped") is not None:
            raise SystemExit(f"pre-fix regression was skipped: {node_id}")
        if tc.find("error") is not None:
            raise SystemExit(f"pre-fix regression errored (not failed): {node_id}")
        if tc.find("failure") is None:
            raise SystemExit(f"pre-fix regression did not fail: {node_id}")


def _run_pytest(
    node_ids: list[str],
    *,
    cwd: Path,
    junit_xml: Path | None = None,
) -> subprocess.CompletedProcess[str]:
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
    if junit_xml is not None:
        cmd.extend(["--junitxml", str(junit_xml)])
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
            junit_path = Path(tmp) / "pre-fix-junit.xml"
            pre_fix_result = _run_pytest(REGRESSION_NODE_IDS, cwd=worktree, junit_xml=junit_path)
            try:
                assert_pre_fix_regression_junit(junit_path, REGRESSION_NODE_IDS)
            except SystemExit:
                print(pre_fix_result.stdout)
                print(pre_fix_result.stderr, file=sys.stderr)
                raise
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
