"""Regression tests for aggregate Phase-1 summary sheet date windows."""

from __future__ import annotations

import pandas as pd
import pytest

from trend_analysis import export
from trend_analysis.reporting.effective_window import (
    effective_window_from_period_results,
)


def _stub_phase1_export(monkeypatch: pytest.MonkeyPatch, captured: dict[str, object]) -> None:
    def fake_phase1_workbook_data(results, include_metrics=False):  # noqa: ARG001
        return {"summary": pd.DataFrame(), "2021-12-31": pd.DataFrame()}

    monkeypatch.setattr(export, "phase1_workbook_data", fake_phase1_workbook_data)
    monkeypatch.setattr(export, "reset_formatters_excel", lambda: None)
    monkeypatch.setattr(export, "make_period_formatter", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        export, "combined_summary_result", lambda results: {"rows": len(list(results))}
    )
    monkeypatch.setattr(export, "manager_contrib_table", lambda results: pd.DataFrame())
    monkeypatch.setattr(export, "export_to_excel", lambda data, path: None)

    def record_summary(res, in_s, in_e, out_s, out_e):  # noqa: ARG001
        captured["window"] = (in_s, in_e, out_s, out_e)

    monkeypatch.setattr(export, "make_summary_formatter", record_summary)


@pytest.mark.parametrize(
    "exporter",
    [export.export_phase1_workbook, export.export_multi_period_metrics],
)
def test_aggregate_summary_formatter_uses_spanning_out_of_sample_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path, exporter
) -> None:
    """Summary sheet Out: row must match the engine's spanning OOS window, not the last period only."""

    captured: dict[str, object] = {}
    if exporter is export.export_multi_period_metrics:
        monkeypatch.setattr(
            export,
            "workbook_frames_from_results",
            lambda results: {"summary": pd.DataFrame()},
        )
    _stub_phase1_export(monkeypatch, captured)

    results = [
        {
            "period": ("2015-01-31", "2019-12-31", "2021-01-31", "2021-12-31"),
            "periods_per_year": 12,
        },
        {
            "period": ("2020-01-31", "2021-12-31", "2024-01-31", "2024-12-31"),
            "periods_per_year": 12,
        },
    ]
    expected = effective_window_from_period_results(results)
    assert expected is not None
    assert expected.out_start != str(
        results[-1]["period"][2]
    ), "fixture must use a later final-period OOS start than the spanning OOS start"

    if exporter is export.export_multi_period_metrics:
        exporter(results, str(tmp_path / "out"), formats=["xlsx"])
    else:
        exporter(results, str(tmp_path / "out.xlsx"))

    assert captured["window"] == (
        expected.in_start,
        expected.in_end,
        expected.out_start,
        expected.out_end,
    )
    assert captured["window"][2] == "2021-01"
    assert captured["window"][3] == "2024-12"
