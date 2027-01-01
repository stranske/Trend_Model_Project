"""Regression tests for naming funds dropped by missing-data handling."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import pathlib
import tempfile
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from trend import cli
from trend.commands import report_export as report_export_cmd
from trend_analysis import api, export
from trend_analysis.config import load_config
from trend_analysis.io.market_data import validate_market_data
from trend_analysis.reporting.dropped_assets import collect_dropped_asset_entries


def _minimal_stats(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        cagr=0.1,
        vol=0.2,
        sharpe=1.0,
        sortino=0.9,
        information_ratio=0.3,
        max_drawdown=-0.15,
    )


def _summary_details(*, drops: list[dict[str, str]]) -> dict[str, object]:
    fund_a = _minimal_stats("A")
    return {
        "in_ew_stats": fund_a,
        "out_ew_stats": fund_a,
        "in_user_stats": fund_a,
        "out_user_stats": fund_a,
        "in_sample_stats": {"FundA": fund_a},
        "out_sample_stats": {"FundA": fund_a},
        "fund_weights": {"FundA": 1.0},
        "benchmark_ir": {},
        "in_sample_scaled": pd.DataFrame({"FundA": [0.01, 0.02]}),
        "out_sample_scaled": pd.DataFrame({"FundA": [0.01, 0.02]}),
        "data_quality": {"dropped": drops, "dropped_count": len(drops)},
    }


def test_dropped_fund_named_in_summary() -> None:
    blank_details = _summary_details(
        drops=[{"name": "BlankFund", "reason": "blank_column"}],
    )
    summary_blank = export.format_summary_text(
        blank_details, "2020-01", "2020-06", "2020-07", "2020-12"
    )
    assert "BlankFund" in summary_blank
    assert "blank column" in summary_blank
    assert "Excluded funds:" in summary_blank

    mp_cfg = load_config("config/demo.yml")
    mp_returns = pd.read_csv("demo/demo_returns.csv")
    ghost = mp_returns["Mgr_01"].copy()
    ghost[:] = 0.0
    mp_returns["GhostFund"] = ghost
    mp_result = api.run_simulation(mp_cfg, mp_returns)
    mp_details = mp_result.details if isinstance(mp_result.details, dict) else {}
    mp_quality = mp_details.get("data_quality") or {}
    mp_dropped = mp_quality.get("dropped") if isinstance(mp_quality, dict) else []
    assert {"name": "GhostFund", "reason": "inception_mask"} in [
        {"name": row.get("name"), "reason": row.get("reason")} for row in mp_dropped
    ]
    sample_split = mp_cfg.sample_split if isinstance(mp_cfg.sample_split, dict) else {}
    mp_summary = export.format_summary_text(
        mp_details,
        str(sample_split.get("in_start", "2015-01")),
        str(sample_split.get("in_end", "2022-12")),
        str(sample_split.get("out_start", "2023-01")),
        str(sample_split.get("out_end", "2024-12")),
    )
    assert "GhostFund" in mp_summary
    assert "inception mask" in mp_summary
    assert "Excluded funds:" in mp_summary

    mp_export_dir = pathlib.Path(tempfile.mkdtemp())
    mp_payload: dict[str, pd.DataFrame] = {"metrics": mp_result.metrics}
    export.append_data_quality_section(mp_payload, mp_details)
    export.export_data(mp_payload, str(mp_export_dir / "analysis"), formats=["json"])
    mp_quality_json = mp_export_dir / "analysis_data_quality.json"
    assert mp_quality_json.exists()
    mp_quality_rows = json.loads(mp_quality_json.read_text(encoding="utf-8"))
    assert any(row.get("Fund") == "GhostFund" for row in mp_quality_rows)

    sp_cfg = load_config("config/single_period.yml")
    sp_returns = pd.read_csv("demo/demo_returns.csv")
    sp_returns.loc[60:90, "Mgr_07"] = None
    sp_returns.attrs["market_data"] = {
        "metadata": {"missing_policy_dropped": ["Mgr_07"]},
    }
    sp_result = api.run_simulation(sp_cfg, sp_returns)
    sp_policy_warnings = [
        w for w in (sp_result.warnings or []) if w.get("code") == "missing_data_policy"
    ]
    assert sp_policy_warnings
    assert "Mgr_07" in (sp_policy_warnings[0].get("dropped_assets") or [])

    tmp = pathlib.Path(tempfile.mkdtemp())
    base = yaml.safe_load(open("config/single_period.yml"))
    data = pd.read_csv("demo/demo_returns.csv")
    data.loc[60:90, "Mgr_07"] = None
    returns_path = tmp / "returns.csv"
    data.to_csv(returns_path, index=False)

    def run() -> tuple[int, str]:
        cfg = copy.deepcopy(base)
        cfg["data"]["csv_path"] = str(returns_path.resolve())
        cfg["export"]["directory"] = str(tmp / "out")
        cfg_path = tmp / "config.yml"
        cfg_path.write_text(yaml.safe_dump(cfg))
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
            rc = cli.main(["run", "-c", str(cfg_path), "--returns", str(returns_path)])
        return rc, stdout.getvalue()

    rc, output = run()
    assert rc == 0
    assert "Mgr_07" in output
    assert "missing data policy" in output

    export_dir = tmp / "out"
    summary_files = list(export_dir.glob("analysis_summary.*")) + list(
        export_dir.glob("summary_*.txt")
    )
    combined = b"".join(path.read_bytes() for path in export_dir.rglob("*") if path.is_file())
    assert b"Mgr_07" in combined
    assert summary_files or b"Excluded funds" in combined
    quality_json = next(export_dir.glob("**/analysis_data_quality.json"), None)
    assert quality_json is not None
    quality_rows = json.loads(quality_json.read_text(encoding="utf-8"))
    assert any(row.get("Fund") == "Mgr_07" for row in quality_rows)


def test_collect_dropped_asset_entries_blank_and_inception_mask() -> None:
    dates = pd.date_range("2024-01-31", periods=3, freq="ME")
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Good": [0.01, 0.02, 0.03],
        }
    )
    frame.attrs["market_data"] = {"metadata": {"blank_column_dropped": ["Blank"]}}
    entries = collect_dropped_asset_entries({}, returns=frame)
    blank = [e for e in entries if e["name"] == "Blank"]
    assert blank and blank[0]["reason"] == "blank_column"

    masked = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Alive": [0.01, 0.02, 0.03],
            "Ghost": [0.0, 0.0, 0.0],
        }
    )
    masked.attrs["inception_mask_dropped"] = ["Ghost"]
    ghost_entries = collect_dropped_asset_entries({}, returns=masked)
    assert {"name": "Ghost", "reason": "inception_mask"} in ghost_entries


def test_report_export_summary_includes_dropped_banner() -> None:
    details = _summary_details(drops=[{"name": "Mgr_07", "reason": "missing_data_policy"}])
    cfg = SimpleNamespace(sample_split={})
    text = report_export_cmd._summary_text(cfg, details)
    assert "Mgr_07" in text
    assert "Excluded funds" in text


def test_append_data_quality_section_emits_csv_and_json(tmp_path: pathlib.Path) -> None:
    details = _summary_details(drops=[{"name": "DroppedFund", "reason": "blank_column"}])
    payload: dict[str, pd.DataFrame] = {"metrics": pd.DataFrame({"x": [1]})}
    export.append_data_quality_section(payload, details)
    assert "data_quality" in payload
    prefix = tmp_path / "analysis"
    export.export_data(payload, str(prefix), formats=["csv", "json"])
    csv_path = tmp_path / "analysis_data_quality.csv"
    json_path = tmp_path / "analysis_data_quality.json"
    assert csv_path.exists() and json_path.exists()
    assert "DroppedFund" in csv_path.read_text(encoding="utf-8")
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert rows[0]["Fund"] == "DroppedFund"
    assert rows[0]["Reason"] == "blank_column"


def test_validate_market_data_records_all_nan_blank_column() -> None:
    dates = pd.date_range("2024-01-31", periods=3, freq="ME")
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Good": [0.01, 0.02, 0.03],
            "Blank": [None, None, None],
        }
    )
    validated = validate_market_data(frame)
    assert "Blank" in validated.metadata.blank_column_dropped
    assert "Good" in validated.frame.columns


def test_run_simulation_reports_drops_without_ingestion_policy_summary() -> None:
    cfg = load_config("config/single_period.yml")
    returns = pd.read_csv("demo/demo_returns.csv")
    returns.loc[60:90, "Mgr_07"] = None
    returns.attrs["market_data"] = {
        "metadata": {"missing_policy_dropped": ["Mgr_07"]},
    }
    result = api.run_simulation(cfg, returns)
    details = result.details if isinstance(result.details, dict) else {}
    quality = details.get("data_quality") or {}
    dropped = quality.get("dropped") if isinstance(quality, dict) else []
    assert any(row.get("name") == "Mgr_07" for row in dropped)
    policy_warnings = [w for w in (result.warnings or []) if w.get("code") == "missing_data_policy"]
    assert policy_warnings
    assert "Mgr_07" in (policy_warnings[0].get("dropped_assets") or [])


def test_multi_period_run_surfaces_dropped_assets_on_details() -> None:
    cfg = load_config("config/demo.yml")
    returns = pd.read_csv("demo/demo_returns.csv")
    ghost = returns["Mgr_01"].copy()
    ghost[:] = 0.0
    returns["GhostMgr"] = ghost
    result = api.run_simulation(cfg, returns)
    details = result.details if isinstance(result.details, dict) else {}
    quality = details.get("data_quality") or {}
    dropped = quality.get("dropped") if isinstance(quality, dict) else []
    assert dropped, "expected inception-mask or policy drops in multi-period data_quality"
    assert {"name": "GhostMgr", "reason": "inception_mask"} in [
        {"name": row.get("name"), "reason": row.get("reason")} for row in dropped
    ]
    policy_warnings = [w for w in (result.warnings or []) if w.get("code") == "missing_data_policy"]
    assert policy_warnings
    assert "GhostMgr" in (policy_warnings[0].get("dropped_assets") or [])


def test_multi_period_demo_reports_manager_dropped_by_configured_policy() -> None:
    cfg = load_config("config/demo.yml")
    returns = pd.read_csv("demo/demo_returns.csv", parse_dates=["Date"])
    returns.loc[returns["Date"].dt.year == 2019, "Mgr_07"] = float("nan")

    result = api.run_simulation(cfg, returns)

    assert result.period_count == 4
    assert result.period_results is not None
    assert all("Mgr_07" not in period["score_frame"].index for period in result.period_results)
    assert result.details.get("data_quality") == {
        "dropped": [
            {
                "name": "Mgr_07",
                "reason": "missing_data_policy",
                "reason_label": "missing data policy",
            }
        ],
        "dropped_count": 1,
    }
    policy_warnings = [w for w in (result.warnings or []) if w["code"] == "missing_data_policy"]
    assert [w["dropped_assets"] for w in policy_warnings] == [["Mgr_07"]]


def test_export_to_excel_preserves_data_quality_sheet(tmp_path: pathlib.Path) -> None:
    details = _summary_details(drops=[{"name": "DroppedFund", "reason": "blank_column"}])
    payload: dict[str, pd.DataFrame] = {
        "metrics": pd.DataFrame({"x": [1]}),
        "summary": export.summary_frame_from_result(details),
    }
    export.append_data_quality_section(payload, details)
    assert "data_quality" in payload
    workbook = tmp_path / "analysis.xlsx"
    export.export_to_excel(
        payload,
        str(workbook),
        default_sheet_formatter=export.make_summary_formatter(
            details, "2020-01", "2020-06", "2020-07", "2020-12"
        ),
    )
    sheets = pd.read_excel(workbook, sheet_name=None)
    assert "data_quality" in sheets
    quality_sheet = sheets["data_quality"]
    # Summary formatter must not replace the tabular data_quality export.
    assert "Fund" in quality_sheet.columns
    assert "Reason" in quality_sheet.columns
    assert quality_sheet.iloc[0]["Fund"] == "DroppedFund"
    assert quality_sheet.iloc[0]["Reason"] == "blank_column"
    assert "DroppedFund" in sheets["summary"].to_string()


def test_run_simulation_structured_warning_lists_dropped_funds() -> None:
    cfg = load_config("config/single_period.yml")
    returns = pd.read_csv("demo/demo_returns.csv")
    returns.loc[60:90, "Mgr_07"] = None
    # Mirrors market-data ingestion metadata used when the CSV loader drops a column.
    returns.attrs["market_data_missing_policy_summary"] = "default=drop(unbounded); dropped=Mgr_07"
    returns.attrs["market_data_missing_policy_dropped"] = ["Mgr_07"]
    result = api.run_simulation(cfg, returns)
    assert result.warnings
    policy_warnings = [w for w in result.warnings if w.get("code") == "missing_data_policy"]
    assert policy_warnings
    dropped = policy_warnings[0].get("dropped_assets") or []
    assert "Mgr_07" in dropped
    detailed = policy_warnings[0].get("dropped") or []
    assert {"name": "Mgr_07", "reason": "missing_data_policy"} in detailed


def test_deliberate_break_gate_all_nan_blank_column_rejected_at_ingest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-fix ``market_data`` treated all-NaN columns as validation failures."""

    from trend_analysis.io import market_data as market_data_mod

    real_coerce = market_data_mod._coerce_numeric

    def pre_fix_coerce(df: pd.DataFrame):
        numeric, issues, blank_dropped = real_coerce(df)
        for column in blank_dropped:
            issues.append(f"Column '{column}' contains no numeric data after coercion.")
        return numeric, issues, blank_dropped

    monkeypatch.setattr(market_data_mod, "_coerce_numeric", pre_fix_coerce)
    dates = pd.date_range("2024-01-31", periods=3, freq="ME")
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Good": [0.01, 0.02, 0.03],
            "Blank": [None, None, None],
        }
    )
    with pytest.raises(market_data_mod.MarketDataValidationError):
        validate_market_data(frame)


def test_deliberate_break_gate_policy_warning_required_ingestion_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-fix ``run_simulation`` skipped structured drops unless ingestion wrote a summary."""

    def pre_fix_finalize(
        res_dict: dict[str, object],
        *,
        returns: pd.DataFrame | None,
    ) -> list[dict[str, object]]:
        from trend_analysis.reporting.dropped_assets import (
            attach_data_quality_reporting,
            collect_dropped_asset_entries,
        )

        attach_data_quality_reporting(res_dict, returns=returns)
        try:
            policy_summary = (
                returns.attrs.get("market_data_missing_policy_summary")
                if returns is not None
                else None
            )
        except AttributeError:
            policy_summary = None
        if not policy_summary:
            return []
        warning: dict[str, object] = {
            "code": "missing_data_policy",
            "summary": policy_summary,
        }
        dropped_entries = collect_dropped_asset_entries(res_dict, returns=returns)
        if dropped_entries:
            warning["dropped_assets"] = [entry["name"] for entry in dropped_entries]
            warning["dropped"] = dropped_entries
        return [warning]

    monkeypatch.setattr(api, "_finalize_drop_reporting", pre_fix_finalize)
    cfg = load_config("config/single_period.yml")
    returns = pd.read_csv("demo/demo_returns.csv")
    returns.loc[60:90, "Mgr_07"] = None
    returns.attrs["market_data"] = {
        "metadata": {"missing_policy_dropped": ["Mgr_07"]},
    }
    result = api.run_simulation(cfg, returns)
    policy_warnings = [w for w in (result.warnings or []) if w.get("code") == "missing_data_policy"]
    with pytest.raises(AssertionError):
        assert policy_warnings


def test_deliberate_break_gate_multi_period_omits_aggregated_drop_reporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-fix multi-period runs did not merge per-period excluded funds onto details."""

    monkeypatch.setattr(api, "_merge_multi_period_drop_reporting", lambda _details, _periods: None)
    monkeypatch.setattr(api, "_finalize_drop_reporting", lambda *_args, **_kwargs: [])

    cfg = load_config("config/demo.yml")
    returns = pd.read_csv("demo/demo_returns.csv")
    ghost = returns["Mgr_01"].copy()
    ghost[:] = 0.0
    returns["GhostMgr"] = ghost
    result = api.run_simulation(cfg, returns)
    details = result.details if isinstance(result.details, dict) else {}
    quality = details.get("data_quality") or {}
    dropped = quality.get("dropped") if isinstance(quality, dict) else []
    with pytest.raises(AssertionError):
        assert dropped


def test_deliberate_break_gate_excel_summary_formatter_overwrites_data_quality(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-fix Excel export applied the summary formatter to every sheet."""

    def legacy_sheet_formatter(
        sheet: str,
        default_sheet_formatter: object,
    ) -> object:
        return export.FORMATTERS_EXCEL.get(sheet, default_sheet_formatter)

    monkeypatch.setattr(export, "_excel_sheet_formatter", legacy_sheet_formatter)

    details = _summary_details(drops=[{"name": "DroppedFund", "reason": "blank_column"}])
    payload: dict[str, pd.DataFrame] = {
        "metrics": pd.DataFrame({"x": [1]}),
        "summary": export.summary_frame_from_result(details),
    }
    export.append_data_quality_section(payload, details)
    workbook = tmp_path / "analysis.xlsx"
    export.export_to_excel(
        payload,
        str(workbook),
        default_sheet_formatter=export.make_summary_formatter(
            details, "2020-01", "2020-06", "2020-07", "2020-12"
        ),
    )
    quality_sheet = pd.read_excel(workbook, sheet_name="data_quality")
    with pytest.raises(AssertionError):
        assert "Fund" in quality_sheet.columns
