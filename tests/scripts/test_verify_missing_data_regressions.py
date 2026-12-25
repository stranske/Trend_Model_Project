"""Automated acceptance gate for issue #6385 (pre-fix fail / HEAD pass)."""

from __future__ import annotations

import pytest

from scripts.verify_missing_data_regressions import (
    DELIBERATE_BREAK_NODE_IDS,
    PRE_FIX_REV,
    REGRESSION_NODE_IDS,
    _revision_exists,
    main,
)


def test_issue_6385_regression_suite_fails_on_pre_fix_and_passes_at_head() -> None:
    if not _revision_exists(PRE_FIX_REV):
        pytest.skip(f"pre-fix revision unavailable: {PRE_FIX_REV}")
    assert main([]) == 0


def test_issue_6385_regression_inventory_covers_four_defects() -> None:
    assert len(REGRESSION_NODE_IDS) == 4
    assert len(DELIBERATE_BREAK_NODE_IDS) == 4
    joined = "\n".join(REGRESSION_NODE_IDS + DELIBERATE_BREAK_NODE_IDS)
    assert "test_missing_data_reporting.py" in joined
