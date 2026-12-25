"""Automated acceptance gate for issue #6385 (pre-fix fail / HEAD pass)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.verify_missing_data_regressions import (
    DELIBERATE_BREAK_NODE_IDS,
    PRE_FIX_REV,
    REGRESSION_NODE_IDS,
    assert_pre_fix_regression_junit,
    _revision_exists,
    main,
)


def _sample_junit_xml(*testcase_fragments: str) -> str:
    body = "\n".join(testcase_fragments)
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<testsuites><testsuite errors="0" failures="4" tests="4">{body}</testsuite></testsuites>'
    )


def _failure_case(node_id: str) -> str:
    file_part, name_part = node_id.split("::", 1)
    classname = file_part.replace("/", ".").removesuffix(".py")
    return (
        f'<testcase classname="{classname}" file="{file_part}" name="{name_part}">'
        '<failure message="assert False"/>'
        "</testcase>"
    )


def test_assert_pre_fix_regression_junit_rejects_missing_testcase(tmp_path: Path) -> None:
    xml_path = tmp_path / "junit.xml"
    xml_path.write_text(_sample_junit_xml(_failure_case(REGRESSION_NODE_IDS[0])), encoding="utf-8")

    with pytest.raises(SystemExit, match="found 0"):
        assert_pre_fix_regression_junit(xml_path, REGRESSION_NODE_IDS)


def test_assert_pre_fix_regression_junit_rejects_passing_test(tmp_path: Path) -> None:
    passing = []
    for node_id in REGRESSION_NODE_IDS:
        file_part, name_part = node_id.split("::", 1)
        classname = file_part.replace("/", ".").removesuffix(".py")
        passing.append(f'<testcase classname="{classname}" file="{file_part}" name="{name_part}"/>')
    xml_path = tmp_path / "junit.xml"
    xml_path.write_text(_sample_junit_xml(*passing), encoding="utf-8")

    with pytest.raises(SystemExit, match="did not fail"):
        assert_pre_fix_regression_junit(xml_path, REGRESSION_NODE_IDS)


def test_assert_pre_fix_regression_junit_rejects_collection_errors(tmp_path: Path) -> None:
    xml_path = tmp_path / "junit.xml"
    xml_path.write_text(
        (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<testsuites><testsuite errors="1" failures="0" tests="0">'
            '<testcase name="collection"><error message="import error"/></testcase>'
            "</testsuite></testsuites>"
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="reported 1 error"):
        assert_pre_fix_regression_junit(xml_path, REGRESSION_NODE_IDS)


def test_issue_6385_regression_suite_fails_on_pre_fix_and_passes_at_head() -> None:
    if not _revision_exists(PRE_FIX_REV):
        pytest.skip(f"pre-fix revision unavailable: {PRE_FIX_REV}")
    assert main([]) == 0


def test_issue_6385_regression_inventory_covers_four_defects() -> None:
    assert len(REGRESSION_NODE_IDS) == 4
    assert len(DELIBERATE_BREAK_NODE_IDS) == 4
    joined = "\n".join(REGRESSION_NODE_IDS + DELIBERATE_BREAK_NODE_IDS)
    assert "test_missing_data_reporting.py" in joined
