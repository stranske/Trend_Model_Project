import importlib
import sys
import warnings
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from tests.support.dummy_streamlit import DummyStreamlit
from trend_analysis.diagnostics import PipelineReasonCode, pipeline_failure


@pytest.fixture()
def results_page(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, DummyStreamlit]:
    monkeypatch.setenv("TREND_DEMO_PROFILE", "public_llm_demo")
    stub = DummyStreamlit()

    module = ModuleType("streamlit")

    def bind(name: str):
        def wrapper(*args, **kwargs):
            return getattr(stub, name)(*args, **kwargs)

        return wrapper

    for attr in [
        "title",
        "header",
        "markdown",
        "button",
        "spinner",
        "columns",
        "subheader",
        "success",
        "divider",
        "altair_chart",
        "dataframe",
        "error",
        "warning",
        "info",
        "caption",
        "cache_data",
        "tabs",
        "metric",
        "expander",
        "checkbox",
    ]:
        setattr(module, attr, bind(attr))

    def __getattr__(name: str):  # pragma: no cover - fallback
        def _noop(*_args, **_kwargs):
            return None

        return _noop

    module.__getattr__ = __getattr__

    module.session_state = stub.session_state

    altair_stub = ModuleType("altair")

    def _altair_noop(*_args, **_kwargs):
        return altair_stub

    altair_stub.Chart = _altair_noop
    altair_stub.X = _altair_noop
    altair_stub.Y = _altair_noop
    altair_stub.Axis = _altair_noop
    altair_stub.Tooltip = _altair_noop
    altair_stub.Color = _altair_noop
    altair_stub.Scale = _altair_noop

    monkeypatch.setitem(sys.modules, "streamlit", module)
    monkeypatch.setitem(sys.modules, "altair", altair_stub)

    from streamlit_app import state as app_state

    monkeypatch.setattr(app_state, "st", module)
    monkeypatch.setattr(app_state, "initialize_session_state", lambda: None)

    page = importlib.reload(importlib.import_module("streamlit_app.pages.3_Results"))

    return page, stub


def _sample_returns() -> pd.DataFrame:
    data = {
        "FundA": [0.01, -0.005, 0.012],
        "FundB": [0.008, 0.007, -0.002],
    }
    index = pd.date_range("2023-01-31", periods=3, freq="ME")
    return pd.DataFrame(data, index=index)


def test_results_page_recomputes_when_benchmark_changes(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    returns = _sample_returns()

    stub.session_state.update(
        {
            "model_state": {
                "trend_spec": {"window": 63, "lag": 1},
                "metric_weights": {"sharpe": 1.0},
            },
            "selected_benchmark": "BenchA",
            "data_fingerprint": "abc123",
            "returns_df": returns,
            "schema_meta": {},
            "upload_status": "success",
        }
    )

    run_calls: list[str | None] = []

    def fake_run(
        df: pd.DataFrame,
        model_state: dict,
        benchmark: str | None,
        **_kwargs,
    ):
        run_calls.append(benchmark)
        return SimpleNamespace(
            metrics=pd.DataFrame({"Sharpe": [1.23]}),
            details={
                "portfolio_equal_weight_combined": df["FundA"],
                "risk_diagnostics": {
                    "turnover": pd.Series([0.1, 0.2], index=returns.index[:2]),
                    "final_weights": pd.Series({"FundA": 0.6, "FundB": 0.4}),
                },
            },
            fallback_info=None,
        )

    for chart in [
        "equity_chart",
        "drawdown_chart",
        "rolling_sharpe_chart",
        "turnover_chart",
        "exposure_chart",
    ]:
        monkeypatch.setattr(
            getattr(page, "charts"), chart, lambda *_args, chart_name=chart: chart_name
        )

    monkeypatch.setattr(page.analysis_runner, "run_analysis", fake_run)

    stub.button_responses = [True]
    stub.error_messages.clear()
    stub.caption_messages.clear()

    page.render_results_page()
    assert run_calls == ["BenchA"]
    assert stub.session_state.get("analysis_result_key")
    assert "Generate Summary" in stub.checkbox_labels

    # Changing benchmark should invalidate cached result and trigger a new run.
    stub.session_state["selected_benchmark"] = "BenchB"
    page.render_results_page()

    assert run_calls == ["BenchA", "BenchB"]


def test_weight_pivot_formatter_avoids_applymap_futurewarning(results_page) -> None:
    page, _stub = results_page
    pivot = pd.DataFrame({"FundA": [0.1234], "FundB": [0.0]}, index=["2024-01-31"])

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        formatted = page._format_weights_pivot(pivot)

    assert formatted.loc["2024-01-31", "FundA"] == "12.3%"
    assert formatted.loc["2024-01-31", "FundB"] == "0.0%"


def test_results_page_includes_regime_proxy_in_analysis_input(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    returns = pd.DataFrame(
        {
            "FundA": [0.01, 0.02, 0.0],
            "FundB": [0.03, -0.01, 0.01],
            "SPX": [-0.02, -0.01, 0.015],
            "RF": [0.001, 0.001, 0.001],
        },
        index=pd.date_range("2023-01-31", periods=3, freq="ME"),
    )

    stub.session_state.update(
        {
            "model_state": {
                "trend_spec": {"window": 63, "lag": 1},
                "metric_weights": {"sharpe": 1.0},
                "regime_enabled": True,
                "regime_proxy": "SPX",
            },
            "selected_benchmark": None,
            "selected_risk_free": "RF",
            "data_fingerprint": "abc123",
            "returns_df": returns,
            "schema_meta": {},
            "upload_status": "success",
            "analysis_fund_columns": ["FundA", "FundB"],
            "fund_columns": list(returns.columns),
        }
    )

    seen_columns: list[str] = []

    def fake_run(
        df: pd.DataFrame,
        model_state: dict,
        benchmark: str | None,
        **_kwargs,
    ):
        seen_columns.extend(list(df.columns))
        return SimpleNamespace(
            metrics=pd.DataFrame({"Sharpe": [1.23]}),
            details={
                "portfolio_equal_weight_combined": df["FundA"],
                "risk_diagnostics": {
                    "turnover": pd.Series([0.1, 0.2], index=returns.index[:2]),
                    "final_weights": pd.Series({"FundA": 0.6, "FundB": 0.4}),
                },
            },
            fallback_info=None,
        )

    for chart in [
        "equity_chart",
        "drawdown_chart",
        "rolling_sharpe_chart",
        "turnover_chart",
        "exposure_chart",
    ]:
        monkeypatch.setattr(
            getattr(page, "charts"), chart, lambda *_args, chart_name=chart: chart_name
        )

    monkeypatch.setattr(page.analysis_runner, "run_analysis", fake_run)

    page.render_results_page()

    assert "SPX" in seen_columns
    assert "RF" in seen_columns


def test_results_page_reports_plain_language_error(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    returns = _sample_returns()

    stub.session_state.update(
        {
            "model_state": {"trend_spec": {"window": 63, "lag": 1}},
            "selected_benchmark": None,
            "data_fingerprint": "xyz789",
            "returns_df": returns,
            "schema_meta": {},
            "upload_status": "success",
        }
    )

    def raise_error(*_args, **_kwargs):
        raise ValueError("No returns available after filtering")

    monkeypatch.setattr(page.analysis_runner, "run_analysis", raise_error)

    stub.button_responses = [True]
    stub.error_messages.clear()
    stub.caption_messages.clear()

    page.render_results_page()

    assert stub.error_messages == [
        "We couldn't run the analysis with the current data or settings. Please review the configuration and try again."
    ]
    assert "No returns available after filtering" in stub.caption_messages
    assert stub.session_state.get("analysis_result") is None
    assert stub.session_state.get("analysis_error") == {
        "message": "We couldn't run the analysis with the current data or settings. Please review the configuration and try again.",
        "detail": "No returns available after filtering",
    }


def test_results_error_summary_hides_reason_code(results_page) -> None:
    page, _stub = results_page
    result = pipeline_failure(PipelineReasonCode.NO_FUNDS_SELECTED)

    summary, detail = page._diagnostic_message(result)

    assert summary == "Analysis did not produce results."
    assert "PIPELINE_NO_FUNDS_SELECTED" not in summary
    assert detail is not None
    assert "No investable funds satisfy the selection filters." in detail
    assert "Try another preset, or adjust Customize Demo Settings." in detail


def test_results_failed_result_is_not_marked_complete(results_page) -> None:
    page, stub = results_page
    returns = _sample_returns()
    result = pipeline_failure(PipelineReasonCode.NO_FUNDS_SELECTED)

    stub.session_state.update(
        {
            "model_state": {
                "trend_spec": {"window": 63, "lag": 1},
                "metric_weights": {"sharpe": 1.0},
            },
            "analysis_fund_columns": ["FundA", "FundB"],
            "fund_columns": ["FundA", "FundB"],
            "selected_benchmark": None,
            "data_fingerprint": "abc123",
            "returns_df": returns,
            "schema_meta": {},
            "upload_status": "success",
            "demo_preset": "Balanced",
        }
    )
    stub.session_state["analysis_result"] = result
    stub.session_state["analysis_result_key"] = page._current_run_key(
        stub.session_state["model_state"], stub.session_state["selected_benchmark"]
    )

    page.render_results_page()

    assert not stub.success_messages
    assert stub.error_messages == ["Analysis did not produce results."]
    assert any(
        "No investable funds satisfy the selection filters." in msg for msg in stub.caption_messages
    )
    assert "Run analysis" in stub.button_labels
    assert "Re-run with custom settings" not in stub.button_labels


def test_results_empty_diagnostic_summary_is_not_marked_complete(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    returns = _sample_returns()
    result = pipeline_failure(PipelineReasonCode.NO_FUNDS_SELECTED)

    stub.session_state.update(
        {
            "model_state": {
                "trend_spec": {"window": 63, "lag": 1},
                "metric_weights": {"sharpe": 1.0},
            },
            "analysis_fund_columns": ["FundA", "FundB"],
            "fund_columns": ["FundA", "FundB"],
            "selected_benchmark": None,
            "data_fingerprint": "abc123",
            "returns_df": returns,
            "schema_meta": {},
            "upload_status": "success",
            "demo_preset": "Balanced",
        }
    )
    stub.session_state["analysis_result"] = result
    stub.session_state["analysis_result_key"] = page._current_run_key(
        stub.session_state["model_state"], stub.session_state["selected_benchmark"]
    )
    monkeypatch.setattr(page, "_diagnostic_message", lambda _result: ("", "empty detail"))

    page.render_results_page()

    assert not stub.success_messages
    assert stub.error_messages == [""]
    assert "empty detail" in stub.caption_messages
    assert "Run analysis" in stub.button_labels
    assert "Re-run with custom settings" not in stub.button_labels


def test_results_page_renders_explain_results(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    returns = _sample_returns()

    stub.session_state.update(
        {
            "model_state": {
                "trend_spec": {"window": 63, "lag": 1},
                "metric_weights": {"sharpe": 1.0},
            },
            "selected_benchmark": "BenchA",
            "selected_risk_free": None,
            "data_fingerprint": "abc123",
            "returns_df": returns,
            "schema_meta": {},
            "upload_status": "success",
            "analysis_fund_columns": ["FundA", "FundB"],
            "fund_columns": ["FundA", "FundB"],
        }
    )

    called: dict[str, object] = {}

    def fake_render(result, *, run_key: str, provider: str | None = None) -> None:
        called["result"] = result
        called["run_key"] = run_key
        called["provider"] = provider

    monkeypatch.setattr(page.explain_results, "render_explain_results", fake_render)

    def fake_run(
        df: pd.DataFrame,
        model_state: dict,
        benchmark: str | None,
        **_kwargs,
    ):
        return SimpleNamespace(
            metrics=pd.DataFrame({"Sharpe": [1.23]}),
            details={
                "portfolio_equal_weight_combined": df["FundA"],
                "risk_diagnostics": {
                    "turnover": pd.Series([0.1, 0.2], index=returns.index[:2]),
                    "final_weights": pd.Series({"FundA": 0.6, "FundB": 0.4}),
                },
            },
            fallback_info=None,
        )

    for chart in [
        "equity_chart",
        "drawdown_chart",
        "rolling_sharpe_chart",
        "turnover_chart",
        "exposure_chart",
    ]:
        monkeypatch.setattr(
            getattr(page, "charts"), chart, lambda *_args, chart_name=chart: chart_name
        )

    monkeypatch.setattr(page.analysis_runner, "run_analysis", fake_run)

    stub.button_responses = [True]

    expected_run_key = page._current_run_key(
        stub.session_state["model_state"], stub.session_state["selected_benchmark"]
    )

    page.render_results_page()

    assert called["result"] is not None
    assert called["run_key"] == expected_run_key


def test_current_run_key_changes_with_risk_free(results_page) -> None:
    page, stub = results_page
    stub.session_state.update(
        {
            "data_fingerprint": "abc123",
            "analysis_fund_columns": ["FundA"],
            "fund_columns": ["FundA"],
            "selected_risk_free": "RF1",
        }
    )
    model_state = {"trend_spec": {"window": 63, "lag": 1}}

    key_one = page._current_run_key(model_state, None)
    stub.session_state["selected_risk_free"] = "RF2"
    key_two = page._current_run_key(model_state, None)

    assert key_one != key_two


def test_results_hides_empty_state_when_result_present(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    returns = _sample_returns()
    result = SimpleNamespace(
        metrics=pd.DataFrame({"Sharpe": [1.23]}),
        details={
            "out_user_stats": {"sharpe": 2.34},
            "portfolio_equal_weight_combined": returns["FundA"],
            "risk_diagnostics": {
                "turnover": pd.Series([0.1, 0.2], index=returns.index[:2]),
                "final_weights": pd.Series({"FundA": 0.6, "FundB": 0.4}),
            },
        },
        fallback_info=None,
        portfolio=returns["FundA"],
        weights=pd.Series({"FundA": 0.6, "FundB": 0.4}),
    )

    stub.session_state.update(
        {
            "model_state": {
                "trend_spec": {"window": 63, "lag": 1},
                "metric_weights": {"sharpe": 1.0},
            },
            "analysis_fund_columns": ["FundA", "FundB"],
            "fund_columns": ["FundA", "FundB"],
            "selected_benchmark": None,
            "data_fingerprint": "abc123",
            "returns_df": returns,
            "schema_meta": {},
            "upload_status": "success",
            "demo_preset": "Balanced",
        }
    )
    stub.session_state["analysis_result"] = result
    stub.session_state["analysis_result_key"] = page._current_run_key(
        stub.session_state["model_state"], stub.session_state["selected_benchmark"]
    )

    for chart in [
        "equity_chart",
        "drawdown_chart",
        "rolling_sharpe_chart",
        "turnover_chart",
        "exposure_chart",
    ]:
        monkeypatch.setattr(
            getattr(page, "charts"), chart, lambda *_args, chart_name=chart: chart_name
        )
    monkeypatch.setattr(
        page.explain_results, "render_explain_results", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        page.analysis_runner,
        "run_analysis",
        lambda *_args, **_kwargs: pytest.fail("cached result should render directly"),
    )

    page.render_results_page()

    assert not any(
        "Run the analysis to generate performance and risk diagnostics." in msg
        for msg in stub.markdown_messages
    )
    assert "Run analysis" not in stub.button_labels
    assert "Re-run with custom settings" in stub.button_labels
    assert any(
        "Demo results loaded — 2 funds — Sharpe 2.34." in msg for msg in stub.success_messages
    )


def test_results_completed_state_skips_non_finite_fallback_sharpe(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    returns = _sample_returns()
    result = SimpleNamespace(
        metrics=pd.DataFrame({"Sharpe": [float("inf"), 1.23]}),
        details={"portfolio_equal_weight_combined": returns["FundA"]},
        fallback_info=None,
        portfolio=returns["FundA"],
        weights=pd.Series({"FundA": 0.6, "FundB": 0.4}),
    )
    stub.session_state.update(
        {
            "model_state": {
                "trend_spec": {"window": 63, "lag": 1},
                "metric_weights": {"sharpe": 1.0},
            },
            "analysis_fund_columns": ["FundA", "FundB"],
            "fund_columns": ["FundA", "FundB"],
            "selected_benchmark": None,
            "data_fingerprint": "abc123",
            "returns_df": returns,
            "schema_meta": {},
            "upload_status": "success",
            "demo_preset": "Balanced",
        }
    )
    stub.session_state["analysis_result"] = result
    stub.session_state["analysis_result_key"] = page._current_run_key(
        stub.session_state["model_state"], stub.session_state["selected_benchmark"]
    )

    for chart in [
        "equity_chart",
        "drawdown_chart",
        "rolling_sharpe_chart",
        "turnover_chart",
        "exposure_chart",
    ]:
        monkeypatch.setattr(
            getattr(page, "charts"), chart, lambda *_args, chart_name=chart: chart_name
        )
    monkeypatch.setattr(
        page.explain_results, "render_explain_results", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        page.analysis_runner,
        "run_analysis",
        lambda *_args, **_kwargs: pytest.fail("cached result should render directly"),
    )

    page.render_results_page()

    assert any("Demo results loaded — 2 funds." in msg for msg in stub.success_messages)
    assert not any("Sharpe" in msg for msg in stub.success_messages)


def test_demo_run_renders_results_end_to_end(monkeypatch: pytest.MonkeyPatch, results_page) -> None:
    page, stub = results_page
    returns = _sample_returns()
    returns["RF"] = [0.001, 0.001, 0.001]
    result = SimpleNamespace(
        metrics=pd.DataFrame({"Sharpe": [1.23]}),
        details={
            "portfolio_equal_weight_combined": returns["FundA"],
            "risk_diagnostics": {
                "turnover": pd.Series([0.1, 0.2], index=returns.index[:2]),
                "final_weights": pd.Series({"FundA": 0.6, "FundB": 0.4}),
            },
        },
        fallback_info=None,
        portfolio=returns["FundA"],
        weights=pd.Series({"FundA": 0.6, "FundB": 0.4}),
    )

    from streamlit_app.components import demo_runner

    setup = demo_runner.DemoSetup(
        config_state={"preset_name": "Balanced"},
        sim_config={"preset_name": "Balanced"},
        pipeline_config=SimpleNamespace(),
        benchmark=None,
    )
    demo_runner._update_session_state(stub, setup, returns, {})
    demo_runner._store_demo_result_state(stub, setup, returns, result)

    for chart in [
        "equity_chart",
        "drawdown_chart",
        "rolling_sharpe_chart",
        "turnover_chart",
        "exposure_chart",
    ]:
        monkeypatch.setattr(
            getattr(page, "charts"), chart, lambda *_args, chart_name=chart: chart_name
        )
    monkeypatch.setattr(
        page.explain_results, "render_explain_results", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(stub, "button", lambda *_args, **_kwargs: False)

    recompute_calls: list[tuple[object, ...]] = []

    def fail_recompute(*args, **_kwargs):
        recompute_calls.append(args)
        raise AssertionError("demo result should be reused without recomputing")

    monkeypatch.setattr(page.analysis_runner, "run_analysis", fail_recompute)

    original_current_run_key = page._current_run_key
    render_run_keys: list[str] = []

    def recording_run_key(model_state, benchmark):
        key = original_current_run_key(model_state, benchmark)
        render_run_keys.append(key)
        return key

    monkeypatch.setattr(page, "_current_run_key", recording_run_key)

    expected_run_key = page._current_run_key(
        stub.session_state["model_state"], stub.session_state["selected_benchmark"]
    )
    assert stub.session_state["analysis_result_key"] == expected_run_key

    page.render_results_page()

    assert render_run_keys[-1] == stub.session_state["analysis_result_key"]
    assert not recompute_calls
    assert stub.session_state["analysis_fund_columns"] == ["FundA", "FundB"]
    assert stub.session_state["selected_risk_free"] == "RF"
    assert stub.session_state["analysis_result"] is result
    assert stub.session_state["analysis_result_key"] == expected_run_key
    assert any("Using 2 selected funds" in msg for msg in stub.caption_messages)
    assert not stub.error_messages

    rerun_columns: list[str] = []
    rerun_model_states: list[dict] = []

    def record_rerun(df, model_state, _benchmark, **_kwargs):
        rerun_columns.extend(list(df.columns))
        rerun_model_states.append(dict(model_state))
        return result

    monkeypatch.setattr(page.analysis_runner, "run_analysis", record_rerun)
    monkeypatch.setattr(stub, "button", lambda *_args, **_kwargs: True)

    page.render_results_page()

    assert rerun_columns == ["FundA", "FundB", "RF"]
    assert rerun_model_states[-1]["risk_free_column"] == "RF"


def test_demo_run_marks_or_hides_inapplicable_tabs(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    returns = _sample_returns()
    result = SimpleNamespace(
        metrics=pd.DataFrame({"Sharpe": [1.23]}),
        details={
            "period_count": 1,
            "period_results": [
                {
                    "period": ("2024-01-01", "2024-01-31", "2024-02-01", "2024-02-29"),
                    "in_sample_scaled": returns.iloc[:2],
                    "out_sample_scaled": returns.iloc[2:],
                    "ew_weights": {"FundA": 0.5, "FundB": 0.5},
                    "fund_weights": {"FundA": 0.6, "FundB": 0.4},
                }
            ],
            "portfolio_equal_weight_combined": returns["FundA"],
            "risk_diagnostics": {
                "turnover": pd.Series([0.1, 0.2], index=returns.index[:2]),
                "final_weights": pd.Series({"FundA": 0.6, "FundB": 0.4}),
            },
        },
        period_count=1,
        fallback_info=None,
        portfolio=returns["FundA"],
        weights=pd.Series({"FundA": 0.6, "FundB": 0.4}),
    )

    from streamlit_app.components import demo_runner

    setup = demo_runner.DemoSetup(
        config_state={"preset_name": "Balanced"},
        sim_config={"preset_name": "Balanced"},
        pipeline_config=SimpleNamespace(),
        benchmark=None,
    )
    demo_runner._update_session_state(stub, setup, returns, {})
    demo_runner._store_demo_result_state(stub, setup, returns, result)

    for chart in [
        "equity_chart",
        "drawdown_chart",
        "rolling_sharpe_chart",
        "turnover_chart",
        "exposure_chart",
    ]:
        monkeypatch.setattr(
            getattr(page, "charts"), chart, lambda *_args, chart_name=chart: chart_name
        )
    monkeypatch.setattr(
        page.explain_results, "render_explain_results", lambda *_args, **_kwargs: None
    )
    download_calls: list[tuple[object, dict[str, object]]] = []

    def render_download_spy(*args, **kwargs):
        download_calls.append((args, kwargs))

    monkeypatch.setattr(page, "_render_download_section", render_download_spy)
    monkeypatch.setattr(stub, "button", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        page.analysis_runner,
        "run_analysis",
        lambda *_args, **_kwargs: pytest.fail("demo result should be reused"),
    )

    page.render_results_page()

    labels = stub.tab_groups[-1]
    assert any("Summary" in label for label in labels)
    assert any("Visualizations" in label for label in labels)
    assert any("Period Analysis" in label and "multi-period only" in label for label in labels)
    assert any("Fund Details" in label and "multi-period/custom only" in label for label in labels)
    assert any("Export" in label and "multi-period only" in label for label in labels)
    assert any("Compare" in label and "needs saved configs" in label for label in labels)
    assert any("Run a multi-period analysis to enable" in msg for msg in stub.info_messages)
    assert any("Export requires a multi-period analysis" in msg for msg in stub.info_messages)
    assert not download_calls


def test_period_count_uses_period_results_when_explicit_count_missing(
    results_page,
) -> None:
    page, _stub = results_page

    result = SimpleNamespace(
        details={
            "period_count": 0,
            "period_results": [
                {"period": ("2024-01-01", "2024-01-31", "2024-02-01", "2024-02-29")},
                {"period": ("2024-02-01", "2024-02-29", "2024-03-01", "2024-03-31")},
            ],
        },
        period_count=0,
    )

    assert page._result_period_count(result, result.details) == 2


def _capture_results_page_outputs(
    monkeypatch: pytest.MonkeyPatch,
    page: ModuleType,
    stub: DummyStreamlit,
    returns_df: pd.DataFrame,
    result: object,
) -> dict[str, list[pd.Series]]:
    captured: dict[str, list[pd.Series]] = {
        "equity": [],
        "drawdown": [],
        "rolling_sharpe": [],
        "trailing": [],
    }
    orig_trailing = page._render_trailing_stats

    def _spy_trailing(series: pd.Series) -> None:
        captured["trailing"].append(series)
        orig_trailing(series)

    monkeypatch.setattr(page, "_render_trailing_stats", _spy_trailing)
    monkeypatch.setattr(
        page.charts,
        "equity_chart",
        lambda series, *_args, **_kwargs: captured["equity"].append(series) or "equity_chart",
    )
    monkeypatch.setattr(
        page.charts,
        "drawdown_chart",
        lambda series, *_args, **_kwargs: captured["drawdown"].append(series) or "drawdown_chart",
    )
    monkeypatch.setattr(
        page.charts,
        "rolling_sharpe_chart",
        lambda series, *_args, **_kwargs: captured["rolling_sharpe"].append(series)
        or "rolling_sharpe_chart",
    )
    monkeypatch.setattr(page.charts, "turnover_chart", lambda *_args, **_kwargs: "turnover_chart")
    monkeypatch.setattr(page.charts, "exposure_chart", lambda *_args, **_kwargs: "exposure_chart")
    monkeypatch.setattr(
        page.explain_results, "render_explain_results", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(page, "_render_download_section", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(page.analysis_runner, "run_analysis", lambda *_args, **_kwargs: result)

    stub.session_state.clear()
    stub.metrics.clear()
    stub.error_messages.clear()
    stub.info_messages.clear()
    indexed_df = returns_df.set_index("Date") if "Date" in returns_df.columns else returns_df
    stub.session_state.update(
        {
            "model_state": {
                "trend_spec": {"window": 63, "lag": 1},
                "metric_weights": {"sharpe": 1.0},
            },
            "selected_benchmark": None,
            "data_fingerprint": "demo-regression",
            "returns_df": indexed_df,
            "schema_meta": {},
            "upload_status": "success",
        }
    )
    stub.button_responses = [True]

    page.render_results_page()
    return captured


def test_results_page_single_period_config_uses_evaluated_oos_series(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    from pathlib import Path

    from trend.reporting import generate_unified_report
    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv
    from trend_analysis.reporting.narrative import (
        build_narrative_sections,
        extract_narrative_metrics,
    )

    page, stub = results_page
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "config" / "single_period.yml")
    returns_df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, returns_df)

    expected = result.details["portfolio_user_weight"]
    expected_total = float((1.0 + expected).prod() - 1.0)
    expected_positive = int((expected > 0).sum())
    expected_years = len(expected) / 12.0
    expected_cagr = (1.0 + expected_total) ** (1.0 / expected_years) - 1.0
    expected_vol = float(expected.std() * (12.0**0.5))
    expected_sharpe = expected_cagr / expected_vol

    assert len(expected) == 24
    assert expected.index[0] == pd.Timestamp("2023-01-31")
    assert expected.index[-1] == pd.Timestamp("2024-12-31")
    assert expected_total == pytest.approx(0.12773066, abs=1e-4)
    assert result.analysis is not None
    pd.testing.assert_series_equal(result.analysis.returns, expected)

    captured = _capture_results_page_outputs(monkeypatch, page, stub, returns_df, result)

    # Summary trailing stats and headline metrics reflect the 24-month OOS series.
    assert len(captured["trailing"]) == 1
    pd.testing.assert_series_equal(captured["trailing"][0], expected)
    trailing_table = page._compute_trailing_stats(captured["trailing"][0])
    assert list(trailing_table.index) == ["1Y", "LOF"]
    metrics_map = dict(stub.metrics)
    assert metrics_map["Total Return"] == page._fmt_pct(expected_total, 1)
    assert metrics_map["Total Return"] == "12.8%"
    assert metrics_map["CAGR"] == page._fmt_pct(expected_cagr, 1)
    assert metrics_map["Ann. Volatility"] == page._fmt_pct(expected_vol, 1)
    assert metrics_map["Sharpe Ratio"] == page._fmt_ratio(expected_sharpe)

    # Equity and drawdown charts cover Jan 2023 through Dec 2024 (24 observations).
    assert len(captured["equity"]) == 1
    equity = captured["equity"][0]
    assert len(equity) == 24
    assert equity.index[0] == pd.Timestamp("2023-01-31")
    assert equity.index[-1] == pd.Timestamp("2024-12-31")
    assert float(equity.iloc[-1] - 1.0) == pytest.approx(expected_total, rel=1e-6)
    assert len(captured["drawdown"]) == 1
    pd.testing.assert_series_equal(captured["drawdown"][0], page._prepare_drawdown(equity))

    # Report and narrative match the same 24-month series and positive-month count.
    report = generate_unified_report(result, cfg, run_id="sp-regression", include_pdf=False)
    assert "From Jan 2023 through Dec 2024" in report.html
    assert f"{expected_total:.1%}" in report.html
    assert "285.4%" not in report.html
    narrative = extract_narrative_metrics(result.details)
    assert expected_positive == 13
    assert narrative["observations"] == "24"
    assert narrative["positive_months"] == str(expected_positive)
    assert narrative["out_total_return"] == f"{expected_total * 100:.2f}"
    assert narrative["analysis_start"].startswith("2023-01")
    assert narrative["analysis_end"].startswith("2024-12")
    sections = build_narrative_sections(result.details)
    assert f"{expected_positive} positive months out of 24 observed" in sections["key_findings"]
    assert f"{expected_total * 100:.2f}% total return" in sections["executive_summary"]

    # Analysis-absent fallback on Results page routes charts and summary through the same helper.
    fallback_result = SimpleNamespace(
        analysis=None,
        portfolio=None,
        metrics=result.metrics,
        details=result.details,
        fallback_info=None,
    )
    fallback_captured = _capture_results_page_outputs(
        monkeypatch, page, stub, returns_df, fallback_result
    )
    pd.testing.assert_series_equal(fallback_captured["trailing"][0], expected)
    pd.testing.assert_series_equal(
        fallback_captured["equity"][0], page._prepare_equity_series(expected)
    )


def test_results_page_robust_demo_config_uses_36_user_observations(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    from pathlib import Path

    from trend.reporting import generate_unified_report
    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv
    from trend_analysis.reporting.narrative import extract_narrative_metrics

    page, stub = results_page
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "config" / "robust_demo.yml")
    returns_df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, returns_df)

    expected = result.details["portfolio_user_weight"]
    expected_ew = result.details["portfolio_equal_weight"]
    expected_total = float((1.0 + expected).prod() - 1.0)
    expected_ew_total = float((1.0 + expected_ew).prod() - 1.0)
    expected_years = len(expected) / 12.0
    expected_cagr = (1.0 + expected_total) ** (1.0 / expected_years) - 1.0
    expected_vol = float(expected.std() * (12.0**0.5))
    expected_sharpe = expected_cagr / expected_vol

    assert len(expected) == 36
    assert expected.index[0] == pd.Timestamp("2022-01-31")
    assert expected.index[-1] == pd.Timestamp("2024-12-31")
    assert expected_total == pytest.approx(0.05942499, abs=1e-4)
    assert expected_total != pytest.approx(expected_ew_total, abs=1e-4)
    assert result.analysis is not None
    pd.testing.assert_series_equal(result.analysis.returns, expected)

    captured = _capture_results_page_outputs(monkeypatch, page, stub, returns_df, result)

    # Page statistics, equity, drawdown, and reported return all use the same 36 user observations.
    assert len(captured["trailing"]) == 1
    pd.testing.assert_series_equal(captured["trailing"][0], expected)
    trailing_table = page._compute_trailing_stats(captured["trailing"][0])
    assert list(trailing_table.index) == ["1Y", "3Y", "LOF"]
    metrics_map = dict(stub.metrics)
    assert metrics_map["Total Return"] == page._fmt_pct(expected_total, 1)
    assert metrics_map["Total Return"] == "5.9%"
    assert metrics_map["CAGR"] == page._fmt_pct(expected_cagr, 1)
    assert metrics_map["Ann. Volatility"] == page._fmt_pct(expected_vol, 1)
    assert metrics_map["Sharpe Ratio"] == page._fmt_ratio(expected_sharpe)

    assert len(captured["equity"]) == 1
    equity = captured["equity"][0]
    assert len(equity) == 36
    assert equity.index[0] == pd.Timestamp("2022-01-31")
    assert equity.index[-1] == pd.Timestamp("2024-12-31")
    assert float(equity.iloc[-1] - 1.0) == pytest.approx(expected_total, rel=1e-6)
    assert len(captured["drawdown"]) == 1
    expected_drawdown = page._prepare_drawdown(equity)
    pd.testing.assert_series_equal(captured["drawdown"][0], expected_drawdown)
    expected_max_dd = float(expected_drawdown.min())

    report = generate_unified_report(result, cfg, run_id="robust-regression", include_pdf=False)
    assert "From Jan 2022 through Dec 2024" in report.html
    assert f"{expected_total:.1%}" in report.html
    assert f"{expected_max_dd:.1%}" in report.html
    assert "23.4%" not in report.html
    assert "24.3%" not in report.html
    narrative = extract_narrative_metrics(result.details)
    assert narrative["observations"] == "36"
    assert narrative["positive_months"] == str(int((expected > 0).sum()))
    assert narrative["out_total_return"] == f"{expected_total * 100:.2f}"

    # Analysis-absent fallback also resolves the 36 user-weighted observations.
    fallback_result = SimpleNamespace(
        analysis=None,
        portfolio=None,
        metrics=result.metrics,
        details=result.details,
        fallback_info=None,
    )
    fallback_captured = _capture_results_page_outputs(
        monkeypatch, page, stub, returns_df, fallback_result
    )
    pd.testing.assert_series_equal(fallback_captured["trailing"][0], expected)
    pd.testing.assert_series_equal(fallback_captured["equity"][0], equity)
    pd.testing.assert_series_equal(fallback_captured["drawdown"][0], expected_drawdown)


def test_results_page_demo_walk_forward_evaluates_48_months_and_equal_weight_only_renders(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    from pathlib import Path

    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv

    page, stub = results_page
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "config" / "demo.yml")
    returns_df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, returns_df)

    expected = result.details["portfolio_user_weight_combined"]
    assert len(expected) == 48
    assert result.analysis is not None
    pd.testing.assert_series_equal(result.analysis.returns, expected)

    captured = _capture_results_page_outputs(monkeypatch, page, stub, returns_df, result)
    assert len(captured["trailing"]) == 1
    pd.testing.assert_series_equal(captured["trailing"][0], expected)
    assert len(captured["equity"]) == 1
    assert len(captured["equity"][0]) == 48
    assert len(captured["drawdown"]) == 1
    assert len(captured["drawdown"][0]) == 48

    # Walk-forward equal-weight-only fallback (with period_count on result) still renders 48 months.
    ew_only_details = {
        k: v
        for k, v in result.details.items()
        if k
        not in {
            "portfolio_user_weight",
            "portfolio_user_weight_combined",
            "period_count",
            "period_results",
        }
    }
    ew_only_details["portfolio_equal_weight"] = expected.iloc[-12:]
    ew_wf_result = SimpleNamespace(
        analysis=None,
        portfolio=None,
        period_count=4,
        metrics=result.metrics,
        details=ew_only_details,
        fallback_info=None,
    )
    ew_captured = _capture_results_page_outputs(monkeypatch, page, stub, returns_df, ew_wf_result)
    assert len(ew_captured["trailing"]) == 1
    assert len(ew_captured["trailing"][0]) == 48
    assert len(ew_captured["equity"]) == 1
    assert len(ew_captured["equity"][0]) == 48


def test_results_page_renders_equal_weight_only_payload(
    monkeypatch: pytest.MonkeyPatch, results_page
) -> None:
    page, stub = results_page
    idx = pd.date_range("2023-01-31", periods=12, freq="ME")
    ew_series = pd.Series([0.01] * 12, index=idx)
    returns_df = pd.DataFrame({"Date": idx, "FundA": ew_series.values})
    ew_only_result = SimpleNamespace(
        analysis=None,
        portfolio=None,
        metrics=pd.DataFrame({"Sharpe": [1.0]}),
        details={"portfolio_equal_weight_combined": ew_series},
        fallback_info=None,
    )

    captured = _capture_results_page_outputs(monkeypatch, page, stub, returns_df, ew_only_result)

    assert len(captured["trailing"]) == 1
    pd.testing.assert_series_equal(captured["trailing"][0], ew_series)
    assert len(captured["equity"]) == 1
    assert len(captured["equity"][0]) == 12
