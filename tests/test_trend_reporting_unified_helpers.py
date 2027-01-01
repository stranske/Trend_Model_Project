from __future__ import annotations

import base64
import logging
from types import SimpleNamespace
from typing import Any, Mapping

import pandas as pd
import pytest

from trend.reporting import unified


def test_series_and_stats_helpers():
    series_input = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
    mapping_input = {"x": 1, "y": 2}
    sequence_input = [0.5, 0.25]

    result_series = unified._coerce_series(series_input)
    assert result_series.equals(series_input)
    assert unified._coerce_series(mapping_input).sum() == pytest.approx(3.0)
    assert unified._coerce_series(sequence_input).tolist() == [0.5, 0.25]

    with pytest.raises(TypeError):
        unified._coerce_series(object())

    assert unified._maybe_series("not-convertible") is None
    assert unified._safe_float(None) is None
    assert unified._safe_float("3.14") == pytest.approx(3.14)
    assert unified._safe_float("abc") is None

    tuple_stats = unified._stats_to_dict((0.1, 0.2, 0.3, 0.4, -0.5, 0.6))
    assert tuple_stats["cagr"] == pytest.approx(0.1)

    class StatsDict:
        def __init__(self):
            self.cagr = 0.12
            self.vol = 0.09
            self.sharpe = 1.1
            self.sortino = 0.9
            self.max_drawdown = -0.2
            self.information_ratio = 0.4

    class StatsAsDict:
        def _asdict(self):
            return {"cagr": "0.5", "vol": 0.1, "sharpe": 0.8}

    dict_stats = unified._stats_to_dict(StatsDict())
    assert dict_stats["sharpe"] == pytest.approx(1.1)
    asdict_stats = unified._stats_to_dict(StatsAsDict())
    assert asdict_stats["cagr"] == pytest.approx(0.5)

    range_index = pd.RangeIndex(1)
    assert unified._periods_per_year(range_index) == 12.0
    dt_index = pd.date_range("2024-01-01", periods=4, freq="QE")
    assert unified._periods_per_year(dt_index) == 4.0
    irregular_index = pd.DatetimeIndex(["2024-01-01", "2024-02-01", "2024-08-01", "2025-08-01"])
    assert unified._periods_per_year(irregular_index) == 1.0
    period_index = pd.period_range("2020-01", periods=3, freq="M")
    assert unified._periods_per_year(period_index) == 12.0

    returns = pd.Series([0.0, 0.02, -0.01])
    dd_curve = unified._drawdown_curve(returns)
    assert dd_curve.min() <= 0

    assert unified._coerce_window_mode("Expanding") == "expanding"
    assert unified._coerce_window_mode("ROLL") == "rolling"
    assert unified._coerce_window_mode(123) == "rolling"

    assert unified._format_percent(0.123) == "12.3%"
    assert unified._format_percent(None) == "—"
    assert unified._format_ratio(1.2345) == "1.23"
    assert unified._format_number(1234.5) == "1,234.50"
    assert unified._format_number(None) == "—"


def _build_result_with_details() -> tuple[SimpleNamespace, SimpleNamespace]:
    index = pd.period_range("2021-01", periods=6, freq="M")
    portfolio = pd.Series([0.01, -0.005, 0.012, 0.008, -0.004, 0.015], index=index)
    turnover = pd.Series([0.2, 0.18, 0.22], index=pd.date_range("2021-01-31", periods=3, freq="ME"))
    final_weights = pd.Series({"FundA": 0.6, "FundB": 0.4})
    regime_table = pd.DataFrame(
        {"Risk-On": [0.12, 0.03, -0.2, 0.6, 24]},
        index=["CAGR", "Volatility", "Max Drawdown", "Sharpe", "Observations"],
    )
    details = {
        "portfolio_user_weight": portfolio,
        "risk_diagnostics": {"turnover": turnover, "final_weights": final_weights},
        "window_mode": "expanding",
        "window_size": 12,
        "out_user_stats": SimpleNamespace(cagr=0.1, vol=0.12, sharpe=0.8, max_drawdown=-0.2),
        "out_ew_stats": SimpleNamespace(cagr=0.05, sharpe=0.6),
        "selected_funds": ["FundA", "FundB", "FundC"],
        "performance_by_regime": regime_table,
        "regime_summary": "Risk-on periods dominated.",
        "regime_notes": ["Synthetic insight"],
    }
    metrics = pd.DataFrame({"Sharpe": [0.7], "CAGR": [0.11]}, index=["FundA"])
    result = SimpleNamespace(details=details, portfolio=None, metrics=metrics, seed=42)
    config = SimpleNamespace(
        sample_split={
            "in_start": "2020-01",
            "in_end": "2020-12",
            "out_start": "2021-01",
            "out_end": "2021-12",
        },
        vol_adjust={"target_vol": 0.15, "floor_vol": 0.05, "warmup_periods": 3},
        portfolio={
            "selection_mode": "rank",
            "weighting": {"name": "equal"},
            "max_turnover": 0.2,
            "rebalance_calendar": "M",
        },
        run={"monthly_cost": 5},
        benchmarks={"SPX": "S&P 500"},
        trend_spec=None,
        backtest_spec=None,
    )
    trend_spec = SimpleNamespace(
        window=63,
        lag=1,
        min_periods=20,
        vol_adjust=True,
        vol_target=0.2,
        zscore=True,
    )
    backtest_spec = SimpleNamespace(
        rank={"inclusion_approach": "top_pct", "pct": 0.2, "score_by": "Sharpe"},
        metrics=("Sharpe", "Sortino"),
        regime={"enabled": True, "method": "rolling", "proxy": "SPX"},
        multi_period={"frequency": "ME"},
    )
    spec_bundle = SimpleNamespace(trend=trend_spec, backtest=backtest_spec)
    config._trend_run_spec = spec_bundle
    return result, config


def test_build_backtest_and_context_generation():
    result, config = _build_result_with_details()
    backtest_result = unified._build_backtest(result)
    backtest = backtest_result.value
    assert backtest is not None
    assert backtest_result.diagnostic is None
    assert backtest.window_mode == "expanding"
    assert "total_return" in backtest.metrics
    assert backtest.metrics["sharpe_ratio"] == pytest.approx(0.8)
    assert backtest.metrics["volatility"] == pytest.approx(0.12)

    exec_summary = unified._build_exec_summary(result, backtest)
    assert any("out-of-sample" in item for item in exec_summary)
    assert any(
        "Equal-weight baseline recorded 5.0% CAGR with Sharpe 0.60" in item for item in exec_summary
    )
    assert any("realised volatility 12.0% and Sharpe 0.80" in item for item in exec_summary)

    params = unified._build_param_summary(config)
    keys = dict(params)
    assert "Selection mode" in keys
    assert "Trend window" in keys

    caveats = unified._build_caveats(result, backtest)
    assert caveats == []

    metrics_html, metrics_text = unified._metrics_table_html(result.metrics)
    assert "report-table" in metrics_html
    assert any("Sharpe" in row for row in metrics_text)

    regime_html, regime_text = unified._format_regime_table(result.details["performance_by_regime"])
    assert "Risk-On" in regime_html
    assert regime_text[0].startswith("Metric")

    narrative = unified._narrative(backtest, "Summary")
    assert "Summary" in narrative

    turnover_chart = unified._turnover_chart(backtest).value
    exposure_chart = unified._exposure_chart(backtest)
    assert turnover_chart and exposure_chart

    context = {
        "title": "Test Report",
        "run_id": "run-123",
        "exec_summary": exec_summary,
        "narrative": narrative,
        "metrics_html": metrics_html,
        "metrics_text": metrics_text,
        "regime_html": regime_html,
        "regime_text": regime_text,
        "regime_summary": "Summary text",
        "regime_notes": ["Note"],
        "parameters": params,
        "caveats": ["None"],
        "turnover_chart": turnover_chart,
        "exposure_chart": exposure_chart,
        "footer": "Footer text",
    }
    html = unified._render_html(context)
    assert "Test Report" in html
    artifacts = unified.generate_unified_report(result, config, run_id="run-123")
    assert "Executive summary" in artifacts.html
    assert artifacts.pdf_bytes is None


def test_stats_to_dict_handles_problematic_inputs():
    class BadAsDict:
        def __init__(self) -> None:
            self.cagr = "0.25"
            self.vol = 0.1

        def _asdict(self) -> Mapping[str, float]:  # pragma: no cover - runtime hit
            raise RuntimeError("boom")

    mapping_stats = unified._stats_to_dict({"cagr": "0.15"})
    assert mapping_stats["cagr"] == pytest.approx(0.15)

    fallback_stats = unified._stats_to_dict(BadAsDict())
    assert fallback_stats["cagr"] == pytest.approx(0.25)

    seq_stats = unified._stats_to_dict([0.1, 0.2, 0.3, 0.4, -0.5, 0.6])
    assert seq_stats["max_drawdown"] == pytest.approx(-0.5)


def test_stats_to_dict_handles_raising_asdict():
    class RaisingAsDict:
        def __init__(self) -> None:
            self.cagr = 0.2
            self.vol = 0.1
            self.sharpe = 0.5

        def _asdict(self) -> Mapping[str, Any]:
            raise RuntimeError("boom")

    stats = unified._stats_to_dict(RaisingAsDict())
    assert stats["cagr"] == pytest.approx(0.2)


def test_periods_per_year_additional_frequencies():
    weekly = pd.date_range("2024-01-07", periods=4, freq="W-SUN")
    assert unified._periods_per_year(weekly) == 52.0

    daily = pd.date_range("2024-01-01", periods=5, freq="D")
    assert unified._periods_per_year(daily) == 252.0

    uneven_fast = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-04"])
    assert unified._periods_per_year(uneven_fast) == 252.0

    uneven_weekly = pd.DatetimeIndex(["2024-01-01", "2024-01-05", "2024-01-13"])
    assert unified._periods_per_year(uneven_weekly) == 52.0

    uneven_monthly = pd.DatetimeIndex(["2024-01-01", "2024-01-20", "2024-02-18"])
    assert unified._periods_per_year(uneven_monthly) == 12.0

    uneven_quarterly = pd.DatetimeIndex(["2024-01-01", "2024-03-15", "2024-06-15"])
    assert unified._periods_per_year(uneven_quarterly) == 4.0

    period_daily = pd.period_range("2024-01-01", periods=3, freq="D")
    assert unified._periods_per_year(period_daily) == 252.0


def test_periods_per_year_yearly_and_business(monkeypatch: pytest.MonkeyPatch):
    yearly = pd.date_range("2020-01-01", periods=3, freq="YE")
    assert unified._periods_per_year(yearly) == 1.0

    business = pd.date_range("2024-01-01", periods=4, freq="B")
    assert unified._periods_per_year(business) == 252.0

    irregular = pd.date_range("2024-01-01", periods=4, freq="MS")

    def fake_infer_freq(index: pd.Index) -> str:
        return "mystery"

    def fake_to_offset(_: str) -> None:
        raise ValueError("unknown freq")

    monkeypatch.setattr(pd, "infer_freq", fake_infer_freq)
    monkeypatch.setattr(pd.tseries.frequencies, "to_offset", fake_to_offset)

    assert unified._periods_per_year(irregular) == 12.0


def test_build_backtest_handles_fallback_portfolio():
    from trend_analysis.reporting.narrative import (
        build_narrative_sections,
        extract_narrative_metrics,
    )

    fallback_series = pd.Series([0.01, -0.02, 0.015], index=[0, 1, 2])
    details = {
        "portfolio": fallback_series,
        "risk_diagnostics": {"turnover": [0.05, 0.02]},
        "out_user_stats": {"vol": 0.12, "sharpe": 0.8},
        "out_ew_stats": {"vol": 0.25, "sharpe": 0.2},
    }
    result = SimpleNamespace(details=details, portfolio=None)

    backtest_result = unified._build_backtest(result)
    backtest = backtest_result.value
    assert backtest is not None
    assert backtest_result.diagnostic is None
    assert backtest.calendar.empty
    assert backtest.turnover.empty is False
    assert "sharpe_ratio" not in backtest.metrics
    assert "volatility" not in backtest.metrics
    metrics = extract_narrative_metrics(details)
    assert metrics["out_sharpe"] == "N/A"
    assert metrics["out_volatility"] == "N/A"
    assert metrics["observations"] == "3"
    assert float(metrics["out_total_return"]) == pytest.approx(
        ((1 + fallback_series).prod() - 1) * 100, abs=0.005
    )
    assert "N/A Sharpe" in build_narrative_sections(details)["executive_summary"]


@pytest.mark.parametrize(
    ("series_key", "period_count"),
    [("portfolio_user_weight_combined", 0), ("portfolio_user_weight", 2)],
)
def test_backtest_and_narrative_omit_stats_for_a_different_sample(series_key, period_count):
    from trend_analysis.reporting.narrative import extract_narrative_metrics

    details = {
        series_key: pd.Series([0.01, -0.02, 0.015]),
        "period_count": period_count,
        "out_user_stats": {"vol": 0.12, "sharpe": 0.8},
    }
    backtest = unified._build_backtest(SimpleNamespace(details=details)).value

    assert backtest is not None
    assert "sharpe_ratio" not in backtest.metrics
    assert "volatility" not in backtest.metrics
    assert extract_narrative_metrics(details)["out_sharpe"] == "N/A"


def test_backtest_accepts_stitched_stats_for_a_one_period_walk_forward():
    returns = pd.Series([0.01, -0.02, 0.015])
    details = {
        "portfolio_user_weight_combined": returns,
        "period_results": [{"portfolio_user_weight": returns}],
        "out_user_stats": {"vol": 0.12, "sharpe": 0.8},
    }
    backtest = unified._build_backtest(SimpleNamespace(details=details)).value

    assert backtest is not None
    assert backtest.metrics["sharpe_ratio"] == 0.8
    assert backtest.metrics["volatility"] == 0.12


def test_reconstructed_equal_weight_portfolio_matches_baseline_stats():
    from trend_analysis.reporting.narrative import extract_narrative_metrics

    returns = pd.DataFrame({"A": [0.10, 0.01, 0.04], "B": [0.02, -0.03, 0.02]})
    details = {
        "out_sample_scaled": returns,
        "ew_weights": {"A": 0.5, "B": 0.5},
        "cash_weight": 0.5,
        "risk_free_out_sample": pd.Series([0.01, 0.02, 0.01]),
        "out_user_stats": {"vol": 0.12, "sharpe": 0.8},
        "out_ew_stats": {"vol": 0.09, "sharpe": 0.3},
    }
    backtest = unified._build_backtest(SimpleNamespace(details=details)).value

    assert backtest is not None
    expected = returns.mean(axis=1)
    pd.testing.assert_series_equal(backtest.returns, expected)
    assert backtest.metrics["sharpe_ratio"] == 0.3
    narrative = extract_narrative_metrics(details)
    assert narrative["out_sharpe"] == "0.30"
    assert float(narrative["out_total_return"]) == pytest.approx(
        ((1 + expected).prod() - 1) * 100, abs=0.005
    )


def test_reconstructed_portfolio_omits_stats_when_weights_fall_back_to_equal():
    from trend_analysis.reporting.narrative import extract_narrative_metrics

    returns = pd.DataFrame({"A": [0.10, 0.01, 0.04], "B": [0.02, -0.03, 0.02]})
    risk_free = pd.Series([0.01, 0.02, 0.01])
    details = {
        "out_sample_scaled": returns,
        "fund_weights": {"A": 0.0, "B": 0.0},
        "cash_weight": 0.5,
        "risk_free_out_sample": risk_free,
        "out_user_stats": {"vol": 0.12, "sharpe": 0.8},
        "out_ew_stats": {"vol": 0.09, "sharpe": 0.3},
    }
    result = SimpleNamespace(details=details)
    backtest = unified._build_backtest(result).value

    assert backtest is not None
    pd.testing.assert_series_equal(backtest.returns, returns.mean(axis=1) + 0.5 * risk_free)
    assert "volatility" not in backtest.metrics
    assert "sharpe_ratio" not in backtest.metrics
    assert (
        "with realised volatility — and Sharpe —"
        in unified._build_exec_summary(result, backtest)[-1]
    )
    assert "with a Sharpe ratio of —" in unified._narrative(backtest)
    narrative = extract_narrative_metrics(details)
    assert narrative["out_volatility"] == "N/A"
    assert narrative["out_sharpe"] == "N/A"


def test_build_backtest_returns_diagnostic_for_empty_series():
    details = {"portfolio": []}
    result = SimpleNamespace(details=details, portfolio=None)
    backtest_result = unified._build_backtest(result)
    assert backtest_result.value is None
    assert backtest_result.diagnostic is not None
    assert backtest_result.diagnostic.reason_code == "NO_PORTFOLIO_SERIES"


def test_build_backtest_handles_non_mapping_risk_diag():
    details = {"portfolio": [0.01, 0.02], "risk_diagnostics": "unavailable"}
    result = SimpleNamespace(details=details, portfolio=None)

    backtest_result = unified._build_backtest(result)
    backtest = backtest_result.value
    assert backtest is not None
    assert backtest_result.diagnostic is None
    assert backtest.turnover.empty
    assert backtest.weights.empty


def test_build_backtest_small_series_skips_rolling():
    details = {"portfolio": [0.02]}
    result = SimpleNamespace(details=details, portfolio=None)

    backtest_result = unified._build_backtest(result)
    backtest = backtest_result.value
    assert backtest is not None
    assert backtest_result.diagnostic is None
    assert backtest.rolling_sharpe.empty


def test_rank_summary_handles_invalid_inputs():
    bad_top_n = unified._rank_summary({"inclusion_approach": "top_n", "n": object()})
    assert bad_top_n == "top_n"

    bad_pct = unified._rank_summary({"inclusion_approach": "top_pct", "pct": "oops"})
    assert bad_pct == "top_pct"

    bad_threshold = unified._rank_summary({"inclusion_approach": "threshold", "threshold": "boom"})
    assert bad_threshold == "threshold"


def test_backtest_spec_summary_handles_disabled_regime():
    spec = SimpleNamespace(
        rank={},
        metrics=("Sharpe",),
        regime={"enabled": False},
        multi_period={"frequency": "Quarterly"},
    )
    summary = dict(unified._backtest_spec_summary(spec))
    assert summary["Regime analysis"] == "Disabled"
    assert summary["Multi-period frequency"] == "Quarterly"


def test_backtest_spec_summary_with_method_and_proxy():
    spec = SimpleNamespace(
        rank={"inclusion_approach": "top_n", "n": 5, "score_by": "Sharpe"},
        metrics=("Sharpe", "Sortino"),
        regime={"enabled": True, "method": "rolling", "proxy": "SPX"},
        multi_period={"frequency": "Monthly"},
    )

    summary = dict(unified._backtest_spec_summary(spec))
    assert summary["Rank inclusion"].startswith("top_n")
    assert "proxy=SPX" in summary["Regime analysis"]


def test_backtest_spec_summary_omits_zero_cost_model() -> None:
    spec = SimpleNamespace(
        rank={},
        metrics=(),
        regime={},
        multi_period={},
        cost_model=SimpleNamespace(bps_per_trade=0.0, slippage_bps=0.0),
    )

    summary = dict(unified._backtest_spec_summary(spec))

    assert "Cost model" not in summary


def test_build_param_summary_exposes_optional_fields():
    config = SimpleNamespace(
        sample_split={"in_start": "2020-01", "out_end": "2021-12"},
        vol_adjust={"floor_vol": 0.02, "warmup_periods": 5},
        portfolio={"max_turnover": 0.1, "rebalance_calendar": "NYSE"},
        run={},
        benchmarks={"SPX": "S&P 500", "NDX": "Nasdaq"},
        trend_spec=SimpleNamespace(window=63, lag=1, vol_adjust=False, zscore=False),
        backtest_spec=SimpleNamespace(regime={"enabled": True, "method": "rolling"}, metrics=()),
    )
    params = dict(unified._build_param_summary(config))
    assert params["Out-of-sample window"].endswith("→ 2021-12")
    assert params["Floor volatility"] == "2.0%"
    assert params["Warm-up periods"] == "5"
    assert params["Turnover cap"] == "10.0%"
    assert params["Benchmarks"] == "2"


def test_build_param_summary_reports_effective_flat_monthly_cost() -> None:
    config = SimpleNamespace(
        sample_split={},
        vol_adjust={},
        portfolio={
            "cost_model": {"per_trade_bps": 0, "half_spread_bps": 0},
        },
        run={"monthly_cost": 0.0025},
        benchmarks={},
    )

    params = dict(unified._build_param_summary(config))

    assert params["Transaction cost"] == "0.2500% per period"


def test_build_param_summary_handles_missing_sections():
    config = SimpleNamespace(
        sample_split=None, vol_adjust=None, portfolio=None, run=None, benchmarks=None
    )
    params = dict(unified._build_param_summary(config))
    assert params == {}


def test_build_caveats_handles_empty_selection_and_no_backtest():
    result = SimpleNamespace(
        details={"selected_funds": []},
        metrics=pd.DataFrame(),
        fallback_info={"engine": "bayes", "error": "depleted"},
    )
    caveats = unified._build_caveats(result, None)
    assert any("fallback" in item for item in caveats)
    assert any("No funds selected" in item for item in caveats)
    assert any("Backtest result unavailable" in item for item in caveats)


class _StubPDFBase:
    w = 210
    l_margin = 10
    r_margin = 10

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def set_auto_page_break(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("set_auto_page_break", args, kwargs))

    def add_page(self) -> None:
        self.calls.append(("add_page", (), {}))

    def set_font(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("set_font", args, kwargs))

    def cell(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("cell", args, kwargs))

    def ln(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("ln", args, kwargs))

    def multi_cell(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("multi_cell", args, kwargs))

    def image(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("image", args, kwargs))


def _pdf_context(turnover: str = "", exposure: str = "") -> Mapping[str, Any]:
    return {
        "title": "PDF Report",
        "run_id": "run-1",
        "exec_summary": ["Point A", "Point B"],
        "narrative": "Narrative text",
        "metrics_text": ["Name | Sharpe"],
        "regime_summary": "Summary",
        "regime_text": ["Row"],
        "regime_notes": ["Note"],
        "parameters": [("Alpha", "1")],
        "caveats": ["None"],
        "turnover_chart": turnover,
        "exposure_chart": exposure,
        "footer": "Footer text",
    }


def test_render_pdf_with_stub(monkeypatch: pytest.MonkeyPatch):
    class StubPDF(_StubPDFBase):
        def output(self, dest: str = "S") -> bytes:
            assert dest == "S"
            return b"%PDF-stub"

    fake_image = base64.b64encode(b"fake-image").decode("ascii")

    monkeypatch.setattr(unified, "_load_fpdf", lambda: StubPDF)
    pdf_bytes = unified._render_pdf(_pdf_context(fake_image, fake_image))
    assert pdf_bytes.startswith(b"%PDF")


def test_render_pdf_without_regime_summary(monkeypatch: pytest.MonkeyPatch):
    class StubPDF(_StubPDFBase):
        def output(self, dest: str = "S") -> bytes:
            return b"%PDF-no-summary"

    fake_image = base64.b64encode(b"img").decode("ascii")
    monkeypatch.setattr(unified, "_load_fpdf", lambda: StubPDF)

    pdf_bytes = unified._render_pdf(_pdf_context(fake_image, fake_image) | {"regime_summary": ""})
    assert pdf_bytes == b"%PDF-no-summary"


def test_render_pdf_handles_bytearray_and_missing_turnover(
    monkeypatch: pytest.MonkeyPatch,
):
    class StubPDF(_StubPDFBase):
        def output(self, dest: str = "S") -> bytearray:
            return bytearray(b"%PDF-bytearray")

    fake_image = base64.b64encode(b"alt-image").decode("ascii")
    monkeypatch.setattr(unified, "_load_fpdf", lambda: StubPDF)
    pdf_bytes = unified._render_pdf(_pdf_context("", fake_image))
    assert pdf_bytes == b"%PDF-bytearray"


def test_render_pdf_logs_when_output_is_str(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    class StubPDF(_StubPDFBase):
        def output(self, dest: str = "S") -> str:
            return "%PDF-str"

    monkeypatch.setattr(unified, "_load_fpdf", lambda: StubPDF)
    caplog.set_level(logging.WARNING)
    pdf_bytes = unified._render_pdf(_pdf_context())
    assert pdf_bytes == b"%PDF-str"
    assert any("PDF output fallback" in record.message for record in caplog.records)


def test_generate_unified_report_with_pdf(monkeypatch: pytest.MonkeyPatch):
    class StubPDF(_StubPDFBase):
        def output(self, dest: str = "S") -> bytes:
            return b"%PDF-report"

    result, config = _build_result_with_details()
    monkeypatch.setattr(unified, "_load_fpdf", lambda: StubPDF)

    artifacts = unified.generate_unified_report(result, config, run_id="pdf-run", include_pdf=True)
    assert artifacts.pdf_bytes == b"%PDF-report"


def test_rank_summary_and_pdf_helpers():
    assert unified._rank_summary({}) == ""
    assert "n=5" in unified._rank_summary({"inclusion_approach": "top_n", "n": "5"})
    assert "pct=20%" in unified._rank_summary({"inclusion_approach": "top_pct", "pct": 0.2})
    assert "≥ 1.50" in unified._rank_summary(
        {"inclusion_approach": "threshold", "threshold": "1.5"}
    )

    params = [("Alpha", "1")]
    unified._extend_params(params, [("Alpha", "2"), ("Beta", "3")])
    assert dict(params)["Beta"] == "3"

    assert unified._wrap_pdf_text("", initial_indent="- ") == "-"
    wrapped = unified._wrap_pdf_text("A long sentence that should wrap", width=10)
    assert "\n" in wrapped
    assert unified._pdf_safe("text\x00with\rnoise") == "textwith noise"


def test_load_fpdf_returns_class(monkeypatch: pytest.MonkeyPatch):
    class DummyFPDF:
        pass

    monkeypatch.setattr(
        unified.importlib, "import_module", lambda name: SimpleNamespace(FPDF=DummyFPDF)
    )

    assert unified._load_fpdf() is DummyFPDF


def test_exec_summary_and_caveats_edge_cases():
    result = SimpleNamespace(
        details={},
        metrics=pd.DataFrame(),
        fallback_info={"engine": "hrp", "error": "boom"},
    )
    caveats = unified._build_caveats(result, None)
    assert any("fallback" in item for item in caveats)
    summary = unified._build_exec_summary(result, None)
    assert summary
    assert any(
        "Metrics table is empty" in item
        for item in unified._build_caveats(
            SimpleNamespace(details={}, metrics=pd.DataFrame()), None
        )
    )

    narrative = unified._narrative(None, "Regime note")
    assert "Regime note" in narrative


def test_chart_helpers_handle_empty_inputs():
    turnover_result = unified._turnover_chart(None)
    assert turnover_result.value is None
    assert turnover_result.diagnostic is not None
    dummy_backtest = SimpleNamespace(turnover=pd.Series(dtype=float), weights=pd.DataFrame())
    empty_turnover = unified._turnover_chart(dummy_backtest)
    assert empty_turnover.value is None
    assert empty_turnover.diagnostic is not None
    assert unified._exposure_chart(dummy_backtest) is None


@pytest.mark.parametrize(
    ("turnover", "formatted"),
    [
        pytest.param(None, "—", id="absent"),
        pytest.param(pd.Series(dtype=float), "—", id="empty"),
        pytest.param(pd.Series([pd.NA], dtype="Float64"), "—", id="all-missing"),
        pytest.param(pd.Series([0.0]), "0.0%", id="measured-zero"),
    ],
)
def test_report_distinguishes_missing_turnover_from_zero(
    turnover: pd.Series | None, formatted: str
) -> None:
    result, config = _build_result_with_details()
    del result.details["risk_diagnostics"]
    if turnover is not None:
        result.details["turnover"] = turnover

    backtest = unified._build_backtest(result).value
    assert backtest is not None
    assert unified._format_percent(backtest.metrics["turnover_mean"]) == formatted

    artifacts = unified.generate_unified_report(
        result, config, run_id="turnover", include_pdf=False
    )
    assert f"mean turnover per rebalance was {formatted}." in artifacts.html
    assert ("No turnover history available." in artifacts.html) == (formatted == "—")


def test_metrics_and_regime_tables_empty_paths():
    html_empty, text_empty = unified._metrics_table_html(pd.DataFrame())
    assert "No metrics" in html_empty
    assert text_empty == []

    html_regime, text_regime = unified._format_regime_table(pd.DataFrame())
    assert "Regime analysis unavailable" in html_regime
    assert text_regime == []

    multi = pd.DataFrame({("Sharpe", "Q1"): [0.5], ("Sharpe", "Q2"): [0.6]}, index=["Sharpe"])
    html_multi, text_multi = unified._format_regime_table(multi)
    assert "Sharpe" in html_multi
    assert any("Sharpe" in row for row in text_multi)


def test_narrative_handles_empty_weights():
    backtest = SimpleNamespace(
        returns=pd.Series([0.0, 0.01], index=pd.Index(["2020-01", "2020-02"])),
        metrics={
            "total_return": 0.1,
            "annual_return": 0.05,
            "volatility": 0.02,
            "sharpe_ratio": 1.5,
            "max_drawdown": -0.1,
            "turnover_mean": 0.0,
        },
        weights=pd.DataFrame(),
    )
    text = unified._narrative(backtest)
    assert "Key allocations" not in text


def test_render_pdf_requires_dependency(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(unified, "_load_fpdf", lambda: None)
    with pytest.raises(RuntimeError):
        unified._render_pdf(
            {
                "title": "PDF",
                "run_id": "1",
                "exec_summary": [],
                "metrics_text": [],
                "narrative": "",
                "regime_text": [],
                "regime_notes": [],
                "parameters": [],
                "caveats": [],
                "turnover_chart": "",
                "exposure_chart": "",
                "footer": "",
            }
        )
