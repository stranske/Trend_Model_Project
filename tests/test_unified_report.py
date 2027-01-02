import math
import re
from collections import UserDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pandas as pd
import pytest

from trend.reporting import generate_unified_report
from trend.spec import BacktestSpec, SampleWindow, TrendRunSpec
from trend_analysis.api import RunResult
from trend_analysis.backtesting import CostModel
from trend_analysis.reporting.narrative import STANDARD_NARRATIVE_DISCLAIMER
from trend_analysis.signals import TrendSpec


def _make_result() -> RunResult:
    metrics = pd.DataFrame({"Sharpe": [0.75], "CAGR": [0.12]}, index=["FundA"])
    turnover = pd.Series(
        [0.2, 0.18, 0.22],
        index=pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31"]),
    )
    final_weights = pd.Series({"FundA": 0.6, "FundB": 0.4})
    portfolio = pd.Series(
        [0.01, -0.005, 0.012],
        index=pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31"]),
    )
    stats = SimpleNamespace(
        cagr=0.12,
        vol=0.09,
        sharpe=1.1,
        sortino=0.9,
        max_drawdown=-0.2,
        information_ratio=0.4,
    )
    regime_table = pd.DataFrame(
        {
            ("User", "Risk-On"): [0.12, 1.1, -0.2, 0.62, 36],
            ("User", "Risk-Off"): [0.04, 0.4, -0.1, 0.45, 18],
        },
        index=["CAGR", "Sharpe", "Max Drawdown", "Hit Rate", "Observations"],
    )
    details = {
        "out_user_stats": stats,
        "out_ew_stats": stats,
        "selected_funds": ["FundA", "FundB"],
        "risk_diagnostics": {
            "turnover": turnover,
            "final_weights": final_weights,
        },
        "performance_by_regime": regime_table,
        "regime_summary": "Risk-On windows delivered 12.0% CAGR versus 4.0% in risk-off.",
        "regime_notes": ["Synthetic regime sample"],
    }
    result = RunResult(metrics=metrics, details=details, seed=7, environment={})
    setattr(result, "portfolio", portfolio)
    return result


def _make_config() -> SimpleNamespace:
    return SimpleNamespace(
        sample_split={
            "in_start": "2020-01",
            "in_end": "2020-12",
            "out_start": "2021-01",
            "out_end": "2021-12",
        },
        vol_adjust={"target_vol": 0.15},
        portfolio={"selection_mode": "all", "weighting": {"name": "equal"}},
        run={},
        benchmarks={},
    )


def test_generate_unified_report_produces_expected_sections() -> None:
    result = _make_result()
    config = _make_config()

    artifacts = generate_unified_report(result, config, run_id="test123", include_pdf=False)

    assert "Vol-Adj Trend Analysis Report" in artifacts.html
    assert "Executive summary" in artifacts.html
    assert "Turnover" in artifacts.html
    assert "Performance by Regime" in artifacts.html
    assert "Parameter summary" in artifacts.html
    assert "Past performance does not guarantee future results" in artifacts.html
    assert artifacts.pdf_bytes is None


def test_generate_unified_report_can_emit_pdf() -> None:
    pytest.importorskip("fpdf")
    result = _make_result()
    config = _make_config()

    artifacts = generate_unified_report(result, config, run_id="abc", include_pdf=True)

    assert artifacts.pdf_bytes is not None
    assert artifacts.pdf_bytes.startswith(b"%PDF")


def test_generate_unified_report_includes_spec_summary() -> None:
    result = _make_result()
    config = _make_config()
    trend_spec = TrendSpec(window=45, lag=2, vol_adjust=True, vol_target=0.2, zscore=True)
    backtest_spec = BacktestSpec(
        window=SampleWindow("2020-01", "2020-12", "2021-01", "2021-12"),
        selection_mode="rank",
        random_n=5,
        rebalance_calendar="NYSE",
        transaction_cost_bps=10.0,
        cost_model=CostModel(bps_per_trade=10.0, slippage_bps=0.25),
        max_turnover=None,
        rank={"inclusion_approach": "top_n", "n": 5, "score_by": "Sharpe"},
        selector={},
        weighting={},
        weight_policy=None,
        weighting_scheme="equal",
        custom_weights=None,
        manual_list=(),
        indices_list=(),
        benchmarks={},
        missing={},
        target_vol=0.15,
        floor_vol=None,
        warmup_periods=0,
        monthly_cost=0.0,
        previous_weights=None,
        regime={"enabled": True, "method": "rolling_return", "proxy": "SPX"},
        metrics=("Sharpe", "CAGR"),
        seed=42,
        jobs=None,
        checkpoint_dir=None,
        export_directory=None,
        export_filename=None,
        export_formats=("csv",),
        multi_period={"frequency": "ME"},
    )
    spec_bundle = TrendRunSpec(trend=trend_spec, backtest=backtest_spec, config=config)
    config._trend_run_spec = spec_bundle

    artifacts = generate_unified_report(result, config, run_id="spec", include_pdf=False)
    params = dict(artifacts.context["parameters"])

    assert "Trend window" in params
    assert "Rank inclusion" in params


def test_generate_unified_report_uses_runtime_signal_spec() -> None:
    result = _make_result()
    result.details["signal_spec"] = TrendSpec(zscore=2.5)
    config = _make_config()

    artifacts = generate_unified_report(result, config, run_id="runtime-spec", include_pdf=False)
    params = dict(artifacts.context["parameters"])

    assert params["Signal z-score"] == "Scale 2.5"


def test_generate_unified_report_includes_narrative_disclaimer_by_default() -> None:
    result = _make_result()
    config = _make_config()

    artifacts = generate_unified_report(result, config, run_id="narrative", include_pdf=False)

    assert '<section id="narrative">' in artifacts.html
    assert STANDARD_NARRATIVE_DISCLAIMER in artifacts.html


def test_generate_unified_report_skips_narrative_when_disabled() -> None:
    result = _make_result()
    config = _make_config()
    config.export = {"disable_narrative_generation": True}

    artifacts = generate_unified_report(result, config, run_id="nonarrative", include_pdf=False)

    assert '<section id="narrative">' not in artifacts.html


@pytest.mark.parametrize(
    ("config_name", "explicit_risk_free", "expected_months"),
    [
        pytest.param("demo.yml", False, 48, id="demo"),
        pytest.param("demo.yml", True, 48, id="walk-forward-configured-cash"),
        pytest.param("single_period.yml", True, 24, id="single-period-configured-cash"),
    ],
)
def test_report_uses_engine_sharpe_and_volatility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_name: str,
    explicit_risk_free: bool,
    expected_months: int,
) -> None:
    from trend.cli import main
    from trend.reporting.unified import _build_backtest
    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv

    root = Path(__file__).resolve().parents[1]
    config_path = root / "config" / config_name
    returns_path = root / "demo" / "demo_returns.csv"
    if explicit_risk_free:
        import yaml

        config_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        returns = pd.read_csv(returns_path, parse_dates=["Date"]).rename(
            columns={"RF": "CashProxy"}
        )
        returns["CashProxy"] = (returns["Date"].dt.month + 4) / 1_000
        returns_path = tmp_path / "returns.csv"
        returns.to_csv(returns_path, index=False)
        config_data["data"].update(
            csv_path=str(returns_path), risk_free_column="CashProxy", allow_risk_free_fallback=False
        )
        config_path = tmp_path / "cash.yml"
        config_path.write_text(yaml.safe_dump(config_data), encoding="utf-8")

    cfg = load_config(config_path)
    input_returns = load_csv(str(returns_path))
    result = run_simulation(cfg, input_returns)
    periods = result.details.get("period_results") or [result.details]
    risk_free = pd.concat([period["risk_free_out_sample"] for period in periods])
    assert len(risk_free) == expected_months
    if explicit_risk_free:
        input_cash = input_returns.set_index("Date")["CashProxy"].tz_localize(None)
        assert risk_free.to_numpy() == pytest.approx(input_cash.loc[risk_free.index].to_numpy())
        assert risk_free.gt(0).all() and risk_free.nunique() == 12
    else:
        assert risk_free.abs().gt(0).any()
    stats = result.details["out_user_stats"]
    backtest = _build_backtest(result).value
    assert backtest is not None
    assert backtest.metrics["sharpe_ratio"] == stats.sharpe
    assert backtest.metrics["volatility"] == stats.vol
    sharpe = f"{stats.sharpe:.2f}"
    # Keep the fixture sensitive to the old report calculation after rounding.
    monthly_returns = backtest.returns.fillna(0.0)
    unadjusted_volatility = monthly_returns.std(ddof=0) * math.sqrt(12)
    unadjusted_sharpe = monthly_returns.mean() * 12 / (unadjusted_volatility + 1e-12)
    assert f"{unadjusted_sharpe:.2f}" != sharpe
    volatility = f"{stats.vol:.1%}"
    baseline_sharpe = f"{result.details['out_ew_stats'].sharpe:.2f}"

    monkeypatch.chdir(tmp_path)
    report_path = tmp_path / "demo-report.html"
    exports = tmp_path / "exports"
    assert (
        main(
            [
                "report",
                "-c",
                str(config_path),
                "--output",
                str(report_path),
                "--out",
                str(exports),
                "--formats",
                "csv",
            ]
        )
        == 0
    )
    report_html = report_path.read_text(encoding="utf-8")
    summary_html = report_html.partition('<section id="executive-summary">')[2].partition(
        "</section>"
    )[0]
    baseline, summary = [], []
    for bullet in re.findall(r"<li>(.*?)</li>", summary_html):
        if bullet.startswith("Equal-weight baseline"):
            baseline.append(bullet)
        else:
            summary.append(bullet)
    narrative = report_html.partition('<section id="narrative">')[2].partition("</section>")[0]
    export_narrative = "\n".join(pd.read_csv(exports / "analysis_narrative.csv")["Narrative"])

    assert re.findall(r"\bSharpe (-?\d+\.\d+)", " ".join(summary)) == [sharpe, sharpe]
    assert any(f"realised volatility {volatility}" in bullet for bullet in summary)
    assert re.findall(r"\bSharpe (-?\d+\.\d+)", " ".join(baseline)) == [baseline_sharpe]
    assert re.findall(r"\bSharpe ratio of (-?\d+\.\d+)", narrative) == [sharpe]
    assert f"Annualised volatility was {volatility}" in narrative
    assert re.findall(r"(-?\d+\.\d+) Sharpe\b", export_narrative) == [sharpe]


@pytest.mark.parametrize(
    "stats_format", ["engine", "mapping", "partial_attributes", "slots", "named_tuple", "sequence"]
)
def test_single_period_report_narrative_and_quick_summary_use_evaluated_series(
    stats_format: str,
) -> None:
    from trend.reporting.quick_summary import _extract_returns
    from trend.reporting.unified import _build_backtest
    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv
    from trend_analysis.reporting.narrative import extract_narrative_metrics

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "single_period.yml")
    df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, df)

    expected = result.details["portfolio_user_weight"]
    expected_total = float((1.0 + expected).prod() - 1.0)
    expected_positive = int((expected > 0).sum())
    assert result.details["risk_free_out_sample"].abs().gt(0).any()
    stats = result.details["out_user_stats"]
    expected_sharpe = f"{stats.sharpe:.2f}"
    if stats_format == "mapping":
        result.details["out_user_stats"] = UserDict(vars(stats))
    elif stats_format == "partial_attributes":
        result.details["out_user_stats"] = SimpleNamespace(
            cagr=stats.cagr, vol=stats.vol, sharpe=stats.sharpe
        )
    elif stats_format == "slots":

        @dataclass(slots=True)
        class PortfolioStats:
            cagr: float
            vol: float
            sharpe: float

        result.details["out_user_stats"] = PortfolioStats(stats.cagr, stats.vol, stats.sharpe)
    elif stats_format == "named_tuple":

        class ReorderedPortfolioStats(NamedTuple):
            sharpe: float
            cagr: float
            vol: float
            sortino: float
            max_drawdown: float
            information_ratio: float

        result.details["out_user_stats"] = ReorderedPortfolioStats(
            stats.sharpe,
            stats.cagr,
            stats.vol,
            stats.sortino,
            stats.max_drawdown,
            stats.information_ratio,
        )
    elif stats_format == "sequence":
        result.details["out_user_stats"] = [stats.cagr, stats.vol, stats.sharpe]

    assert len(expected) == 24
    assert expected.index[0] == pd.Timestamp("2023-01-31")
    assert expected.index[-1] == pd.Timestamp("2024-12-31")
    assert expected_total == pytest.approx(0.12773066, abs=1e-4)

    backtest_diag = _build_backtest(result)
    assert backtest_diag.value is not None
    backtest = backtest_diag.value
    assert len(backtest.returns) == 24
    assert backtest.returns.index[0] == pd.Timestamp("2023-01-31")
    assert backtest.returns.index[-1] == pd.Timestamp("2024-12-31")
    assert backtest.metrics["total_return"] == pytest.approx(expected_total, rel=1e-6)
    assert backtest.metrics["sharpe_ratio"] == pytest.approx(stats.sharpe)
    assert backtest.metrics["volatility"] == pytest.approx(stats.vol)

    artifacts = generate_unified_report(result, cfg, run_id="single-period", include_pdf=False)
    assert f"{expected_total:.1%}" in artifacts.html
    assert "285.4%" not in artifacts.html
    portfolio_bullets = [
        bullet
        for bullet in artifacts.context["exec_summary"]
        if bullet.startswith(("User-weight portfolio", "Portfolio compounded"))
    ]
    assert re.findall(r"\bSharpe (-?\d+\.\d+)", " ".join(portfolio_bullets)) == [
        expected_sharpe,
        expected_sharpe,
    ]
    assert f"Sharpe ratio of {expected_sharpe}." in artifacts.context["narrative"]

    narrative = extract_narrative_metrics(result.details)
    assert narrative["observations"] == "24"
    assert narrative["positive_months"] == str(expected_positive)
    assert narrative["out_total_return"] == f"{expected_total * 100:.2f}"
    assert narrative["out_sharpe"] == expected_sharpe
    assert narrative["out_volatility"] == f"{stats.vol * 100:.2f}"

    quick_returns = _extract_returns(result.details)
    assert len(quick_returns) == 24
    pd.testing.assert_series_equal(quick_returns, expected.sort_index(), check_names=False)


def test_demo_walk_forward_report_evaluates_48_months_and_equal_weight_only_renders() -> None:
    from pathlib import Path

    from trend.reporting.quick_summary import _extract_returns
    from trend.reporting.unified import _build_backtest
    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv
    from trend_analysis.reporting.narrative import extract_narrative_metrics

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "demo.yml")
    df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, df)

    backtest_diag = _build_backtest(result)
    assert backtest_diag.value is not None
    assert len(backtest_diag.value.returns) == 48

    narrative = extract_narrative_metrics(result.details)
    assert narrative["observations"] == "48"
    assert len(_extract_returns(result.details)) == 48

    artifacts = generate_unified_report(result, cfg, run_id="demo-wf", include_pdf=False)
    assert "Vol-Adj Trend Analysis Report" in artifacts.html

    # A payload with only equal-weight series still renders cleanly.
    ew_only_details = {
        k: v
        for k, v in result.details.items()
        if k not in {"portfolio_user_weight", "portfolio_user_weight_combined"}
    }
    ew_stats = ew_only_details["out_ew_stats"]
    # The demo's weights produce similar stats, so give the stale user stats distinct values.
    ew_only_details["out_user_stats"] = {"vol": 0.99, "sharpe": 9.99}
    ew_only_result = RunResult(
        metrics=result.metrics,
        details=ew_only_details,
        seed=result.seed,
        environment=result.environment,
    )
    ew_backtest = _build_backtest(ew_only_result)
    assert ew_backtest.value is not None
    assert len(ew_backtest.value.returns) == 48
    assert ew_backtest.value.metrics["volatility"] == ew_stats.vol
    assert ew_backtest.value.metrics["sharpe_ratio"] == ew_stats.sharpe
    ew_artifacts = generate_unified_report(ew_only_result, cfg, run_id="ew-only", include_pdf=False)
    assert "Vol-Adj Trend Analysis Report" in ew_artifacts.html
    assert any(
        f"realised volatility {ew_stats.vol:.1%} and Sharpe {ew_stats.sharpe:.2f}." in bullet
        for bullet in ew_artifacts.context["exec_summary"]
    )
    assert f"with a Sharpe ratio of {ew_stats.sharpe:.2f}." in ew_artifacts.context["narrative"]
    assert extract_narrative_metrics(ew_only_details)["out_sharpe"] == f"{ew_stats.sharpe:.2f}"

    # Walk-forward period_count on result (absent from details) still picks stitched 48 months.
    attr_only_details = {
        k: v for k, v in ew_only_details.items() if k not in {"period_count", "period_results"}
    }
    attr_only_details["portfolio_equal_weight"] = ew_backtest.value.returns.iloc[-12:]
    attr_only_result = SimpleNamespace(
        metrics=result.metrics,
        details=attr_only_details,
        period_count=4,
        seed=result.seed,
    )
    attr_backtest = _build_backtest(attr_only_result)
    assert attr_backtest.value is not None
    assert len(attr_backtest.value.returns) == 48


def test_demo_multi_period_report_includes_turnover_weights_and_narrative() -> None:
    from pathlib import Path

    from trend.reporting.unified import _build_backtest
    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv
    from trend_analysis.reporting.narrative import build_narrative_sections

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "demo.yml")
    result = run_simulation(cfg, load_csv(str(root / "demo" / "demo_returns.csv")))

    artifacts = generate_unified_report(result, cfg, run_id="demo-turnover", include_pdf=False)
    assert "mean turnover per rebalance was 55.0%" in artifacts.html
    assert 'alt="Turnover chart"' in artifacts.html
    assert 'alt="Exposure chart"' in artifacts.html

    backtest = _build_backtest(result).value
    assert backtest is not None
    assert backtest.turnover.tolist() == pytest.approx([1.0, 0.8, 0.0, 0.4])
    latest_weights = result.details["period_results"][-1]["fund_weights"]
    assert backtest.weights.iloc[-1].to_dict() == pytest.approx(latest_weights)

    narrative = build_narrative_sections(result.details)
    assert "Turnover averaged 55.00%" in narrative["risk_highlights"]
    assert "Monthly returns between 2021-01 and 2024-12" in narrative["methodology_note"]


def test_demo_multi_period_windows_match_period_results_across_html_text_and_workbook(
    tmp_path,
) -> None:
    from pathlib import Path

    import openpyxl

    from trend_analysis import export
    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "demo.yml")
    df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, df)

    period_results = result.details["period_results"]
    assert len(period_results) == 4
    expected_in_start = min(pd.Timestamp(p["period"][0]) for p in period_results).strftime("%Y-%m")
    expected_in_end = max(pd.Timestamp(p["period"][1]) for p in period_results).strftime("%Y-%m")
    expected_out_start = min(pd.Timestamp(p["period"][2]) for p in period_results).strftime("%Y-%m")
    expected_out_end = max(pd.Timestamp(p["period"][3]) for p in period_results).strftime("%Y-%m")

    assert (expected_in_start, expected_in_end) == ("2018-01", "2023-12")
    assert (expected_out_start, expected_out_end) == ("2021-01", "2024-12")

    artifacts = generate_unified_report(result, cfg, run_id="demo-windows", include_pdf=False)
    params = dict(artifacts.context["parameters"])
    assert params["In-sample window"] == f"{expected_in_start} → {expected_in_end}"
    assert params["Out-of-sample window"] == f"{expected_out_start} → {expected_out_end}"
    assert (
        f"In-sample window</th><td>{expected_in_start} → {expected_in_end}</td>" in artifacts.html
    )
    assert (
        f"Out-of-sample window</th><td>{expected_out_start} → {expected_out_end}</td>"
        in artifacts.html
    )
    assert "2023-01 → 2024-12" not in artifacts.html
    assert "2015-01 → 2022-12" not in artifacts.html
    assert "From Jan 2021 through Dec 2024" in artifacts.context["narrative"]

    summary_text = export.format_summary_text(result.details, "", "", "", "")
    assert f"In:  {expected_in_start} → {expected_in_end}" in summary_text
    assert f"Out: {expected_out_start} → {expected_out_end}" in summary_text
    assert "Out: 2023-01" not in summary_text
    assert "In:  2015-01" not in summary_text

    # Passing stale sample_split values directly to export helpers still resolves period_results.
    summary_text_with_split = export.format_summary_text(
        result.details,
        str(cfg.sample_split["in_start"]),
        str(cfg.sample_split["in_end"]),
        str(cfg.sample_split["out_start"]),
        str(cfg.sample_split["out_end"]),
    )
    assert f"Out: {expected_out_start} → {expected_out_end}" in summary_text_with_split
    assert "Out: 2023-01" not in summary_text_with_split

    xlsx_path = tmp_path / "demo_summary.xlsx"
    formatter = export.make_summary_formatter(result.details, "", "", "", "")
    export.export_to_excel(
        {"summary": export.summary_frame_from_result(result.details)},
        str(xlsx_path),
        default_sheet_formatter=formatter,
    )
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb["summary"]
    assert ws["A2"].value == f"In:  {expected_in_start} → {expected_in_end}"
    assert ws["A3"].value == f"Out: {expected_out_start} → {expected_out_end}"
    assert "2023-01" not in str(ws["A3"].value)

    # Passing stale sample_split values directly to workbook formatter still resolves period_results.
    xlsx_split_path = tmp_path / "demo_summary_with_split.xlsx"
    formatter_with_split = export.make_summary_formatter(
        result.details,
        str(cfg.sample_split["in_start"]),
        str(cfg.sample_split["in_end"]),
        str(cfg.sample_split["out_start"]),
        str(cfg.sample_split["out_end"]),
    )
    export.export_to_excel(
        {"summary": export.summary_frame_from_result(result.details)},
        str(xlsx_split_path),
        default_sheet_formatter=formatter_with_split,
    )
    wb_split = openpyxl.load_workbook(xlsx_split_path, data_only=True)
    ws_split = wb_split["summary"]
    assert ws_split["A2"].value == f"In:  {expected_in_start} → {expected_in_end}"
    assert ws_split["A3"].value == f"Out: {expected_out_start} → {expected_out_end}"
    assert "2023-01" not in str(ws_split["A3"].value)
    assert "2015-01" not in str(ws_split["A2"].value)


def test_single_period_windows_preserve_sample_split_across_html_text_and_workbook(
    tmp_path,
) -> None:
    from pathlib import Path

    import openpyxl

    from trend_analysis import export
    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "single_period.yml")
    df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, df)

    artifacts = generate_unified_report(result, cfg, run_id="single-windows", include_pdf=False)
    params = dict(artifacts.context["parameters"])
    assert params["In-sample window"] == "2015-01 → 2022-12"
    assert params["Out-of-sample window"] == "2023-01 → 2024-12"
    assert "In-sample window</th><td>2015-01 → 2022-12</td>" in artifacts.html
    assert "Out-of-sample window</th><td>2023-01 → 2024-12</td>" in artifacts.html

    summary_text = export.format_summary_text(
        result.details,
        str(cfg.sample_split["in_start"]),
        str(cfg.sample_split["in_end"]),
        str(cfg.sample_split["out_start"]),
        str(cfg.sample_split["out_end"]),
    )
    assert "In:  2015-01 → 2022-12" in summary_text
    assert "Out: 2023-01 → 2024-12" in summary_text

    xlsx_path = tmp_path / "single_summary.xlsx"
    formatter = export.make_summary_formatter(
        result.details,
        str(cfg.sample_split["in_start"]),
        str(cfg.sample_split["in_end"]),
        str(cfg.sample_split["out_start"]),
        str(cfg.sample_split["out_end"]),
    )
    export.export_to_excel(
        {"summary": export.summary_frame_from_result(result.details)},
        str(xlsx_path),
        default_sheet_formatter=formatter,
    )
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb["summary"]
    assert ws["A2"].value == "In:  2015-01 → 2022-12"
    assert ws["A3"].value == "Out: 2023-01 → 2024-12"


def test_effective_window_helper_edge_cases() -> None:
    from trend_analysis.reporting.effective_window import (
        EffectiveWindow,
        effective_window_from_period_results,
        resolve_effective_window,
    )

    assert effective_window_from_period_results(None) is None
    assert effective_window_from_period_results([]) is None
    assert effective_window_from_period_results(["bad-entry", {"period": None}]) is None
    assert effective_window_from_period_results([{"period": ("", "", "", "")}]) is None

    tz_periods = [
        {
            "period": {
                "in_start": pd.Timestamp("2019-01-31", tz="UTC"),
                "in_end": pd.Timestamp("2020-12-31", tz="UTC"),
                "out_start": pd.Timestamp("2021-01-31", tz="UTC"),
                "out_end": pd.Timestamp("2021-12-31", tz="UTC"),
            }
        },
        {
            "period": (
                "2018-01-31",
                "2021-12-31",
                "2022-01-31",
                "2022-12-31",
            )
        },
    ]
    resolved = resolve_effective_window(
        None,
        result=SimpleNamespace(period_results=tz_periods),
    )
    assert resolved == EffectiveWindow(
        in_start="2018-01",
        in_end="2021-12",
        out_start="2021-01",
        out_end="2022-12",
        period_count=2,
        is_multi_period=True,
    )

    # Non-date labels fall back to lexicographical ordering without raising.
    non_date = effective_window_from_period_results(
        [{"period": ("P1", "P2", "P3", "P4")}, {"period": ("P0", "P5", "P2", "P6")}]
    )
    assert non_date is not None
    assert (non_date.in_start, non_date.in_end, non_date.out_start, non_date.out_end) == (
        "P0",
        "P5",
        "P2",
        "P6",
    )

    # pandas.Period bounds and attribute-based period objects resolve cleanly.
    period_obj = SimpleNamespace(
        in_start=pd.Period("2018-01", freq="M"),
        in_end=pd.Period("2020-12", freq="M"),
        out_start=pd.Period("2021-01", freq="M"),
        out_end=pd.Period("2021-12", freq="M"),
    )
    resolved_period_obj = effective_window_from_period_results([{"period": period_obj}])
    assert resolved_period_obj == EffectiveWindow(
        in_start="2018-01",
        in_end="2020-12",
        out_start="2021-01",
        out_end="2021-12",
        period_count=1,
        is_multi_period=True,
    )

    # Numeric scalars are kept as labels instead of being coerced to epoch nanoseconds (1970-01).
    numeric_window = effective_window_from_period_results([{"period": (1, 2, 3, 4)}])
    assert numeric_window == EffectiveWindow(
        in_start="1",
        in_end="2",
        out_start="3",
        out_end="4",
        period_count=1,
        is_multi_period=True,
    )

    # Attribute-based entries and direct-bound mappings also resolve cleanly.
    attr_entry = SimpleNamespace(period=("2018-01-31", "2020-12-31", "2021-01-31", "2021-12-31"))
    direct_entry = {
        "in_start": "2019-01-31",
        "in_end": "2021-12-31",
        "out_start": "2022-01-31",
        "out_end": "2022-12-31",
    }
    assert effective_window_from_period_results([attr_entry, direct_entry]) == EffectiveWindow(
        in_start="2018-01",
        in_end="2021-12",
        out_start="2021-01",
        out_end="2022-12",
        period_count=2,
        is_multi_period=True,
    )

    # Multi-period config without period_results does not leak sample_split.
    mp_cfg = SimpleNamespace(
        multi_period={"frequency": "ME", "start": "2018-01", "end": "2024-12"},
        sample_split={
            "in_start": "2015-01",
            "in_end": "2022-12",
            "out_start": "2023-01",
            "out_end": "2024-12",
        },
    )
    assert resolve_effective_window({}, config=mp_cfg) == EffectiveWindow(is_multi_period=True)
    assert resolve_effective_window(None) == EffectiveWindow()
