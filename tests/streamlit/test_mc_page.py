from __future__ import annotations

import copy
import importlib
import sys
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import Any, Callable
from unittest.mock import Mock

import pandas as pd
import pytest

from tests.support.dummy_streamlit import (
    DummyStreamlit,
)
from tests.support.dummy_streamlit import (
    Placeholder as _Placeholder,
)
from tests.support.dummy_streamlit import (
    ProgressBar as _ProgressBar,
)
from trend_analysis.monte_carlo.registry import ScenarioRegistryEntry
from trend_analysis.monte_carlo.scenario import MonteCarloScenario, MonteCarloSettings


@dataclass
class DummyResults:
    results_frame: pd.DataFrame
    nav_paths: pd.DataFrame | None = None
    metadata: dict[str, Any] | None = None


def _altair_stub() -> ModuleType:
    class _Chart:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def mark_line(self, **_kwargs: Any) -> "_Chart":
            return self

        def mark_bar(self, **_kwargs: Any) -> "_Chart":
            return self

        def mark_boxplot(self, **_kwargs: Any) -> "_Chart":
            return self

        def encode(self, **_kwargs: Any) -> "_Chart":
            return self

        def properties(self, **_kwargs: Any) -> "_Chart":
            return self

    module = ModuleType("altair")
    module.Chart = _Chart
    module.X = lambda *args, **_kwargs: args
    module.Y = lambda *args, **_kwargs: args
    module.Axis = lambda *args, **_kwargs: args
    module.Tooltip = lambda *args, **_kwargs: args
    module.Color = lambda *args, **_kwargs: args
    module.Scale = lambda *args, **_kwargs: args
    module.Bin = lambda *args, **_kwargs: args
    return module


def _plotly_express_stub() -> ModuleType:
    import plotly.graph_objects as go

    module = ModuleType("plotly.express")
    module.histogram = lambda *args, **_kwargs: go.Figure()
    module.box = lambda *args, **_kwargs: go.Figure()
    module.line = lambda *args, **_kwargs: go.Figure()
    module.scatter = lambda *args, **_kwargs: go.Figure()
    module.imshow = lambda *args, **_kwargs: go.Figure()
    return module


def _install_streamlit_stub(monkeypatch: pytest.MonkeyPatch) -> DummyStreamlit:
    stub = DummyStreamlit()
    module = ModuleType("streamlit")
    for name in dir(stub):
        if name.startswith("__"):
            continue
        setattr(module, name, getattr(stub, name))
    module.session_state = stub.session_state

    monkeypatch.setitem(sys.modules, "streamlit", module)
    monkeypatch.setitem(sys.modules, "altair", _altair_stub())
    monkeypatch.setitem(sys.modules, "plotly.express", _plotly_express_stub())
    return stub


def _load_page(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, DummyStreamlit]:
    stub = _install_streamlit_stub(monkeypatch)
    importlib.reload(importlib.import_module("streamlit_app.components.mc_tables"))
    importlib.reload(importlib.import_module("streamlit_app.components.mc_plots"))
    page = importlib.reload(importlib.import_module("streamlit_app.monte_carlo_page"))
    return page, stub


def _make_scenario(name: str) -> MonteCarloScenario:
    settings = MonteCarloSettings(
        mode="mixture",
        n_paths=500,
        horizon_years=10,
        frequency="M",
        seed=42,
        jobs=4,
    )
    return MonteCarloScenario(
        name=name,
        description="Scenario description",
        version="1.0",
        base_config=Path("config/defaults.yml"),
        monte_carlo=settings,
    )


def _sample_results() -> DummyResults:
    results_frame = pd.DataFrame(
        {
            "strategy": ["A", "A", "B", "B"],
            "path_id": [1, 2, 1, 2],
            "sharpe": [1.2, 1.1, 0.9, 0.8],
            "max_drawdown": [-0.2, -0.25, -0.3, -0.28],
            "terminal_wealth": [120.0, 118.0, 110.0, 112.0],
        }
    )
    nav_paths = pd.DataFrame(
        {"path_1": [100.0, 102.0, 105.0], "path_2": [100.0, 99.0, 101.0]},
        index=pd.date_range("2023-01-01", periods=3, freq="D"),
    )
    return DummyResults(results_frame=results_frame, nav_paths=nav_paths)


def test_scenario_picker_and_tag_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    scenarios = [
        ScenarioRegistryEntry(
            name="macro",
            path=Path("config/scenarios/monte_carlo/example.yml"),
            description="Macro scenario",
            tags=("macro",),
        ),
        ScenarioRegistryEntry(
            name="credit",
            path=Path("config/scenarios/monte_carlo/example.yml"),
            description="Credit scenario",
            tags=("credit",),
        ),
    ]

    calls: list[dict[str, Any]] = []

    def fake_list_scenarios(*, tags: list[str] | None = None) -> list[ScenarioRegistryEntry]:
        calls.append({"tags": tags})
        if tags:
            return [entry for entry in scenarios if set(tags) & set(entry.tags)]
        return scenarios

    monkeypatch.setattr(page, "list_scenarios", fake_list_scenarios)
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    stub.multiselect_returns = [["macro"]]

    page.render()

    assert stub.multiselect_calls
    assert stub.multiselect_calls[0][1] == ["credit", "macro"]
    assert calls[0]["tags"] is None
    assert calls[1]["tags"] == ["macro"]
    assert stub.selectbox_calls[0][1] == ["macro"]


def test_mc_page_declares_scenario_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)
    scenario_entry = ScenarioRegistryEntry(
        name="macro",
        path=Path("config/scenarios/monte_carlo/example.yml"),
        description="Macro scenario",
        tags=("production",),
    )
    monkeypatch.setattr(page, "list_scenarios", lambda **_kwargs: [scenario_entry])
    monkeypatch.setattr(page, "load_scenario", lambda _name: _make_scenario("macro"))
    monkeypatch.setattr(page, "_session_runner_kwargs", lambda **_kwargs: ({}, None))

    page.render()

    assert any("standalone registry scenario" in message for message in stub.info_messages)
    assert stub.page_links == [("pages/1_Data.py", "Open the Data page")]

    stub.session_state["model_state"] = {}
    monkeypatch.setattr(
        page, "_session_runner_kwargs", lambda **_kwargs: ({"base_config": object()}, None)
    )
    page.render()

    assert any(
        "loaded Data and Model state is supplied as runtime input" in message
        for message in stub.info_messages
    )


def test_link_to_page_falls_back_to_markdown_when_page_link_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, stub = _load_page(monkeypatch)

    def raise_key_error(_path: str, *, label: str, **_kwargs: Any) -> None:
        raise KeyError("url_pathname")

    monkeypatch.setattr(page.st, "page_link", raise_key_error)

    page._link_to_page("pages/1_Data.py", label="Open the Data page")

    assert stub.markdown_messages == ["[Open the Data page](pages/1_Data.py)"]


def test_runtime_override_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    stub.slider_returns = [50, 3, 20]
    stub.text_input_returns = ["abc"]

    page.render()

    assert any("Number of paths" in message for message in stub.error_messages)
    assert any("Horizon years" in message for message in stub.error_messages)
    assert any("Parallel jobs" in message for message in stub.error_messages)
    assert any("Random seed" in message for message in stub.error_messages)


def test_override_slider_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    page.render()

    slider_map = {label: kwargs for label, kwargs in stub.slider_calls}
    assert slider_map["Number of paths"]["min_value"] == 100
    assert slider_map["Number of paths"]["max_value"] == 5000
    assert slider_map["Horizon (years)"]["min_value"] == 5
    assert slider_map["Horizon (years)"]["max_value"] == 50
    assert slider_map["Parallel jobs"]["min_value"] == 1
    assert slider_map["Parallel jobs"]["max_value"] == 16


def test_run_button_flow_with_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    captured: dict[str, Any] = {}

    class FakeRunner:
        def __init__(self, scenario: MonteCarloScenario) -> None:
            captured["scenario"] = scenario

        def run(
            self,
            *,
            progress_callback: Callable[[dict[str, Any]], None] | None = None,
            jobs: int | None = None,
        ):
            captured["jobs"] = jobs
            if progress_callback:
                progress_callback({"completed": 1, "total": 2, "path_id": 0})
                progress_callback({"completed": 2, "total": 2, "path_id": 1})
            return _sample_results()

    monkeypatch.setattr(page, "MonteCarloRunner", FakeRunner)

    stub.button_responses = [True, False]
    stub.slider_returns = [200, 15, 4]
    stub.text_input_returns = ["123"]

    page.render()

    scenario = captured["scenario"]
    settings = scenario.monte_carlo
    assert settings.n_paths == 200
    assert settings.horizon_years == 15.0
    assert settings.seed == 123
    assert settings.jobs == 4
    assert captured["jobs"] == 4
    assert stub.progress_calls
    assert len(stub.plotly_calls) >= 7
    assert ["Core", "Diagnostics"] in stub.tabs_calls
    assert all(call.get("use_container_width") is True for call in stub.plotly_calls)
    assert stub.dataframes
    assert stub.session_state[page.MC_RESULTS_PROVENANCE_KEY].startswith(
        "Monte Carlo provenance: this is a standalone registry scenario"
    )

    columns = list(stub.dataframes[0].columns)
    assert columns == [
        "Strategy",
        "Sharpe (median)",
        "Sharpe (5th)",
        "Max DD (median)",
        "Max DD (5th)",
        "Terminal Wealth",
    ]


def test_completed_run_exports_keep_their_original_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing Data/Model state later must not relabel cached run exports."""
    page, stub = _load_page(monkeypatch)
    scenario_entry = ScenarioRegistryEntry(
        name="macro",
        path=Path("config/scenarios/monte_carlo/example.yml"),
        description="Macro scenario",
        tags=("macro",),
    )
    monkeypatch.setattr(page, "list_scenarios", lambda **_kwargs: [scenario_entry])
    monkeypatch.setattr(page, "load_scenario", lambda _name: _make_scenario("macro"))
    session_inputs: dict[str, object] = {}
    monkeypatch.setattr(page, "_session_runner_kwargs", lambda **_kwargs: (session_inputs, None))

    class FakeRunner:
        def __init__(self, _scenario: MonteCarloScenario, **_kwargs: object) -> None:
            return None

        def run(self, **_kwargs: object) -> DummyResults:
            return _sample_results()

    monkeypatch.setattr(page, "MonteCarloRunner", FakeRunner)
    stub.button_responses = [True, False]
    page.render()

    session_inputs["base_config"] = object()
    stub.downloads.clear()
    stub.button_responses = [False, False]
    page.render()

    summary_csv = next(download for download in stub.downloads if download["mime"] == "text/csv")[
        "data"
    ]
    assert "Load data and configure a model" in summary_csv
    assert "supplied as runtime input" not in summary_csv


def test_validate_button_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    stub.button_responses = [False, True]

    page.render()

    validation = stub.session_state.get(page.MC_LAST_VALIDATION_KEY)
    assert isinstance(validation, dict)
    assert validation.get("ok") is True
    assert validation.get("errors") == []
    assert stub.success_messages[-1] == "Validation completed successfully."


def test_validate_success_stores_preflight_result(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))
    stub.button_responses = [False, True]

    page.render()

    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is True
    assert "Validation entrypoint is not available" not in stub.info_messages


def _mc_settings_snapshot(scenario: MonteCarloScenario) -> dict[str, int | float | str | None]:
    settings = scenario.monte_carlo
    assert isinstance(settings, MonteCarloSettings)
    return {
        "n_paths": settings.n_paths,
        "horizon_years": settings.horizon_years,
        "seed": settings.seed,
        "jobs": settings.jobs,
    }


def test_validate_uses_same_override_scenario_as_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from trend.mc import commands as mc_commands

    page, stub = _load_page(monkeypatch)
    scenario = _make_scenario("macro")
    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda _name: scenario)

    session_inputs: dict[str, object] = {"base_config": {"session": True}, "price_history": "ph"}
    monkeypatch.setattr(page, "_session_runner_kwargs", lambda **_kwargs: (session_inputs, None))

    validation_capture: dict[str, object] = {}
    run_capture: dict[str, object] = {}

    original = mc_commands.validate_effective_mc_scenario

    def _capture_validate(
        effective: MonteCarloScenario, **kwargs: object
    ) -> mc_commands.MonteCarloPreflightResult:
        validation_capture["scenario"] = _mc_settings_snapshot(effective)
        validation_capture.update(kwargs)
        return original(effective, **kwargs)

    class FakeRunner:
        def __init__(self, effective: MonteCarloScenario, **kwargs: object) -> None:
            run_capture["scenario"] = _mc_settings_snapshot(effective)
            run_capture.update(kwargs)

        def run(self, **_kwargs: object) -> DummyResults:
            return _sample_results()

    monkeypatch.setattr(page, "validate_effective_mc_scenario", _capture_validate)
    monkeypatch.setattr(page, "MonteCarloRunner", FakeRunner)
    stub.slider_returns = [1200, 7, 3]
    stub.button_responses = [True, True]

    page.render()

    assert validation_capture["scenario"] == {
        "n_paths": 1200,
        "horizon_years": 7.0,
        "seed": 42,
        "jobs": 3,
    }
    assert run_capture["scenario"] == validation_capture["scenario"]
    assert validation_capture["base_config"] == session_inputs["base_config"]
    assert run_capture["base_config"] == session_inputs["base_config"]
    assert validation_capture["price_history"] == session_inputs["price_history"]
    assert run_capture["price_history"] == session_inputs["price_history"]


def test_validate_invalid_costs_before_run(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)
    scenario = _make_scenario("macro")
    scenario.costs = {"kind": "regime_stochastic", "regimes": {}}
    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda _name: scenario)
    stub.button_responses = [False, True]

    page.render()

    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is False
    assert any("costs:" in error for error in validation["errors"])
    assert stub.warning_messages[-1] == "Validation completed with issues."


def _demo_session_state(
    *,
    rename_rf_to: str | None = None,
    selected_risk_free: str | None = "RF",
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    returns = pd.read_csv(root / "demo" / "demo_returns.csv", parse_dates=["Date"]).set_index(
        "Date"
    )
    if rename_rf_to:
        returns = returns.rename(columns={"RF": rename_rf_to})
    fund_cols = [c for c in returns.columns if c not in {"SPX", selected_risk_free}]
    return {
        "returns_df": returns,
        "schema_meta": {"frequency": "M"},
        "upload_status": "success",
        "model_state": {
            "metric_weights": {"sharpe": 1.0},
            "selection_count": 10,
            "multi_period_frequency": "M",
            "lookback_periods": 12,
            "evaluation_periods": 3,
            "max_weight": 0.2,
        },
        "analysis_fund_columns": fund_cols,
        "selected_benchmark": "SPX",
        "selected_risk_free": selected_risk_free,
    }


def _cap_paths_to_one(page: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    original_override = page._build_override_scenario

    def _single_path_override(
        scenario: MonteCarloScenario,
        *,
        n_paths: int,
        horizon_years: int,
        seed: int | None,
        jobs: int,
    ) -> MonteCarloScenario:
        _ = n_paths
        return original_override(
            scenario,
            n_paths=1,
            horizon_years=horizon_years,
            seed=seed,
            jobs=jobs,
        )

    monkeypatch.setattr(page, "_build_override_scenario", _single_path_override)


def test_tbill_selected_risk_free_reconciles_with_preset_and_runs_real_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import numpy as np

    from trend_analysis.monte_carlo import runner as runner_module
    from trend_analysis.perf.rolling_cache import get_cache

    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    monkeypatch.chdir(tmp_path)

    observed_rf_configs: list[str | None] = []
    observed_rf_series: list[tuple[pd.Series, pd.Series]] = []
    real_run_simulation = runner_module.run_simulation

    def _spy_run_simulation(config: Any, returns: pd.DataFrame) -> Any:
        observed_rf_configs.append(config.data.get("risk_free_column"))
        result = real_run_simulation(config, returns)
        rf_oos = result.details.get("risk_free_out_sample")
        if isinstance(rf_oos, pd.Series) and not rf_oos.empty:
            expected = returns.set_index("Date")["TBill"].reindex(rf_oos.index)
            observed_rf_series.append((rf_oos, expected))
        return result

    monkeypatch.setattr(runner_module, "run_simulation", _spy_run_simulation)

    stub.session_state.update(_demo_session_state(rename_rf_to="TBill", selected_risk_free="TBill"))
    stub.selectbox_map["Scenario"] = "hf_equity_ls_10y"
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, True]

    page.render()

    resolution = stub.session_state[page.MC_RISK_FREE_RESOLUTION_KEY]
    assert resolution["winner"] == "session"
    assert resolution["effective_column"] == "TBill"
    assert resolution["preset_column"] == "RF"
    assert resolution["overrode_preset"] is True
    assert resolution["missing_from_history"] is False

    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is True
    assert validation["errors"] == []

    results = stub.session_state[page.MC_RESULTS_KEY]
    assert results is not None
    # Guard against validation succeeding followed by a missing-RF path error.
    assert results.errors == []
    frame = results.results_frame
    assert frame["path_id"].nunique() == 100
    assert frame["metric_source"].eq("scenario_cost_net").all()
    assert np.isfinite(frame["cagr"]).all()
    assert stub.success_messages[-1] == "Simulation completed."
    assert stub.error_messages == []
    assert observed_rf_configs and set(observed_rf_configs) == {"TBill"}
    assert observed_rf_series
    for actual_rf, expected_rf in observed_rf_series:
        pd.testing.assert_series_equal(actual_rf, expected_rf, check_names=False)


@pytest.mark.parametrize(("selected_rf", "expected_winner"), [("RF", "session"), (None, "preset")])
def test_tbill_original_rf_control_validates_and_yields_finite_cagr(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    selected_rf: str | None,
    expected_winner: str,
) -> None:
    import numpy as np

    from trend_analysis.perf.rolling_cache import get_cache

    page, stub = _load_page(monkeypatch)
    _cap_paths_to_one(page, monkeypatch)
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    monkeypatch.chdir(tmp_path)

    state = _demo_session_state(selected_risk_free=selected_rf)
    state["analysis_fund_columns"] = [c for c in state["analysis_fund_columns"] if c != "RF"]
    stub.session_state.update(state)
    stub.selectbox_map["Scenario"] = "hf_equity_ls_10y"
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, True]

    page.render()

    resolution = stub.session_state[page.MC_RISK_FREE_RESOLUTION_KEY]
    assert resolution["winner"] == expected_winner
    assert resolution["effective_column"] == "RF"
    assert resolution["overrode_preset"] is False
    assert resolution["missing_from_history"] is False

    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is True
    assert validation["errors"] == []

    results = stub.session_state[page.MC_RESULTS_KEY]
    assert results is not None
    assert results.errors == []
    assert not results.results_frame.empty
    assert np.isfinite(results.results_frame["cagr"]).all()
    assert stub.success_messages[-1] == "Simulation completed."


@pytest.mark.parametrize(
    ("selected_rf", "expected_missing", "expected_winner"),
    [
        (None, "RF", "preset"),
        ("MissingRF", "MissingRF", "session"),
        ("CASH", "CASH", "session"),
    ],
)
def test_tbill_missing_effective_rf_blocks_run_before_simulation(
    monkeypatch: pytest.MonkeyPatch,
    selected_rf: str | None,
    expected_missing: str,
    expected_winner: str,
) -> None:
    page, stub = _load_page(monkeypatch)
    stub.session_state.update(
        _demo_session_state(rename_rf_to="TBill", selected_risk_free=selected_rf)
    )
    stub.selectbox_map["Scenario"] = "hf_equity_ls_10y"
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, True]

    button = Mock(wraps=page.st.button)
    runner_calls: list[Any] = []

    class _RecordingRunner:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            runner_calls.append((_args, _kwargs))

        def run(self, **_kwargs: Any) -> None:
            runner_calls.append("run")

    monkeypatch.setattr(page.st, "button", button)
    monkeypatch.setattr(page, "MonteCarloRunner", _RecordingRunner)

    page.render()

    button.assert_any_call("Run simulation", type="primary", disabled=True)
    assert runner_calls == []

    resolution = stub.session_state[page.MC_RISK_FREE_RESOLUTION_KEY]
    assert resolution["winner"] == expected_winner
    assert resolution["effective_column"] == expected_missing
    assert resolution["missing_from_history"] is True

    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is False
    assert any(expected_missing in err for err in validation["errors"])
    if expected_winner == "preset":
        assert any("hf_equity_ls_10y" in err for err in validation["errors"])

    assert stub.session_state.get(page.MC_RESULTS_KEY) is None
    assert "Simulation completed." not in stub.success_messages
    assert any(expected_missing in msg for msg in stub.error_messages)


def test_tbill_run_checks_curated_risk_free_override_without_validate_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trend_analysis.monte_carlo.strategy import StrategyVariant

    page, stub = _load_page(monkeypatch)
    scenario = page.load_scenario("hf_equity_ls_10y")
    scenario.strategy_set = {
        "curated": [
            StrategyVariant(
                name="RequiresPresetRF",
                overrides={"data": {"risk_free_column": "RF"}},
                curated=True,
            )
        ]
    }
    monkeypatch.setattr(page, "load_scenario", lambda _name: scenario)
    launch_runner = Mock()
    monkeypatch.setattr(page, "MonteCarloRunner", launch_runner)

    stub.session_state.update(_demo_session_state(rename_rf_to="TBill", selected_risk_free="TBill"))
    stub.selectbox_map["Scenario"] = "hf_equity_ls_10y"
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, False]

    page.render()

    launch_runner.assert_not_called()
    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is False
    (issue,) = validation["errors"]
    assert "strategy_set.curated[RequiresPresetRF].data.risk_free_column" in issue
    assert "Configured risk-free column 'RF' was not found in the dataset" in issue
    assert stub.session_state[page.MC_LAST_ERROR_KEY] == issue
    assert f"Simulation blocked by validation: {issue}" in stub.error_messages
    assert stub.session_state.get(page.MC_RESULTS_KEY) is None


def test_tbill_cash_override_allows_runner_generated_cash_column(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import numpy as np

    from trend_analysis.perf.rolling_cache import get_cache

    page, stub = _load_page(monkeypatch)
    _cap_paths_to_one(page, monkeypatch)
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    monkeypatch.chdir(tmp_path)

    state = _demo_session_state(rename_rf_to="TBill", selected_risk_free="CASH")
    state["model_state"]["rf_override_enabled"] = True
    state["model_state"]["rf_rate_annual"] = 0.03
    stub.session_state.update(state)
    stub.selectbox_map["Scenario"] = "hf_equity_ls_10y"
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, True]

    page.render()

    resolution = stub.session_state[page.MC_RISK_FREE_RESOLUTION_KEY]
    assert resolution["winner"] == "session"
    assert resolution["effective_column"] == "CASH"
    assert resolution["missing_from_history"] is False

    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is True
    assert validation["errors"] == []

    results = stub.session_state[page.MC_RESULTS_KEY]
    assert results is not None
    assert results.errors == []
    assert not results.results_frame.empty
    assert np.isfinite(results.results_frame["cagr"]).all()
    assert stub.error_messages == []
    assert stub.success_messages[-1] == "Simulation completed."


def test_tbill_preset_cash_override_reconciles_and_allows_generated_cash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, stub = _load_page(monkeypatch)
    base_scenario = page.load_scenario("hf_equity_ls_10y")
    cash_raw = copy.deepcopy(base_scenario.raw)
    cash_raw["data"] = {"risk_free_column": "CASH", "allow_risk_free_fallback": False}
    cash_raw["metrics"] = {"rf_override_enabled": True, "rf_rate_annual": 0.03}
    cash_scenario = copy.copy(base_scenario)
    cash_scenario.raw = cash_raw

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name=cash_scenario.name,
                path=Path("config/scenarios/monte_carlo/hf_equity_ls_10y.yml"),
                description="Cash override preset",
                tags=("equity",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda _name: cash_scenario)

    stub.session_state.update(_demo_session_state(rename_rf_to="TBill", selected_risk_free=None))
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [False, True]

    page.render()

    resolution = stub.session_state[page.MC_RISK_FREE_RESOLUTION_KEY]
    assert resolution["winner"] == "preset"
    assert resolution["effective_column"] == "CASH"
    assert resolution["missing_from_history"] is False

    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is True
    assert validation["errors"] == []
    assert stub.error_messages == []
    assert "Validation completed successfully." in stub.success_messages


@pytest.mark.parametrize("has_failed_row", [False, True], ids=["empty", "diagnostic-only"])
def test_tbill_zero_usable_rows_with_path_errors_shows_error_not_fold_warning(
    monkeypatch: pytest.MonkeyPatch,
    has_failed_row: bool,
) -> None:
    from trend_analysis.monte_carlo.results import (
        MonteCarloPathError,
        MonteCarloResults,
    )

    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    missing_rf_error = "Configured risk-free column 'RF' was not found in the dataset"
    results_frame = pd.DataFrame()
    if has_failed_row:
        results_frame = pd.DataFrame(
            {
                "strategy": ["Rank_12_Equal_TightTurnover"],
                "path_id": [1],
                "reason_code": ["empty_out_of_sample"],
            }
        )
    unusable_results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[
            MonteCarloPathError(
                fold_id=None,
                path_id=0,
                strategy_name="Rank_12_Equal_TightTurnover",
                error_type="ValueError",
                message=missing_rf_error,
            )
        ],
        results_frame=results_frame,
        summary_frame=pd.DataFrame(),
    )

    class FailingPathRunner:
        def __init__(self, _scenario: MonteCarloScenario, **_kwargs: object) -> None:
            return None

        def run(self, **_kwargs: object) -> MonteCarloResults:
            return unusable_results

    monkeypatch.setattr(page, "MonteCarloRunner", FailingPathRunner)
    stub.button_responses = [True, False]

    page.render()

    assert "Simulation completed." not in stub.success_messages
    assert stub.session_state.get(page.MC_RESULTS_KEY) is None
    assert any(missing_rf_error in msg for msg in stub.error_messages)
    assert not any("selected fold" in msg for msg in stub.warning_messages)

    stub.error_messages.clear()
    stub.warning_messages.clear()
    page._render_results(unusable_results, fold_selection="Fold 0")
    assert any(missing_rf_error in msg for msg in stub.error_messages)
    assert not any("selected fold" in msg for msg in stub.warning_messages)


def _no_funds_cli_setup(
    tmp_path: Path,
    *,
    include_usable: bool = False,
) -> tuple[MonteCarloScenario, pd.DataFrame]:
    from trend_analysis.monte_carlo.registry import load_scenario_from_path

    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    prices = pd.DataFrame(
        {
            "AssetA": [100.0 * (1.01**i) for i in range(len(dates))],
            "AssetB": [100.0 * (1.005**i) for i in range(len(dates))],
        },
        index=dates,
    )
    strategies = ""
    if include_usable:
        strategies += """
    - name: UsableStrategy
      overrides:
        portfolio:
          selection_mode: all"""
    strategies += """
    - name: NoFundsStrategy
      overrides:
        portfolio:
          selection_mode: manual
          manual_list:
            - NONEXISTENT_FUND"""
    scenario_name = "mc_partial_success" if include_usable else "mc_all_fail"
    scenario_path = tmp_path / f"{scenario_name}.yml"
    scenario_path.write_text(
        f"""
scenario:
  name: {scenario_name}
  description: Test scenario

base_config: config/defaults.yml

monte_carlo:
  mode: two_layer
  n_paths: 2
  horizon_years: 1.0
  frequency: M
  seed: 7

data:
  allow_risk_free_fallback: true
strategy_set:
  curated:{strategies}
""".strip() + "\n",
        encoding="utf-8",
    )
    return load_scenario_from_path(scenario_path), prices


def _cap_paths_and_horizon(
    page: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    *,
    n_paths: int = 2,
    horizon_years: int = 1,
    seed: int = 7,
    jobs: int = 1,
) -> None:
    original_override = page._build_override_scenario

    def _override(
        scenario: MonteCarloScenario,
        *,
        n_paths: int = n_paths,
        horizon_years: int = horizon_years,
        seed: int | None = seed,
        jobs: int = jobs,
    ) -> MonteCarloScenario:
        _ = (n_paths, horizon_years, seed, jobs)
        return original_override(
            scenario,
            n_paths=2,
            horizon_years=1,
            seed=7,
            jobs=1,
        )

    monkeypatch.setattr(page, "_build_override_scenario", _override)


def test_diagnostic_only_no_funds_run_button_fails_and_clears_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from trend_analysis.perf.rolling_cache import get_cache

    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    scenario, prices = _no_funds_cli_setup(tmp_path, include_usable=False)
    _cap_paths_and_horizon(page, monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name=scenario.name,
                path=tmp_path / "mc_all_fail.yml",
                description="All evaluations fail with no funds selected",
                tags=("test",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda _name: scenario)
    monkeypatch.setattr(
        page,
        "_session_runner_kwargs",
        lambda **_kwargs: ({"price_history": prices}, None),
    )

    real_runner_cls = page.MonteCarloRunner
    captured: dict[str, Any] = {}

    class SpyRunner:
        def __init__(self, effective: MonteCarloScenario, **kwargs: Any) -> None:
            self._inner = real_runner_cls(effective, **kwargs)

        def run(self, **kwargs: Any) -> Any:
            result = self._inner.run(**kwargs)
            captured["results"] = result
            return result

    monkeypatch.setattr(page, "MonteCarloRunner", SpyRunner)

    # Pre-populate stored results so we confirm a failed run clears them.
    stub.session_state[page.MC_RESULTS_KEY] = _sample_results()
    stub.session_state[page.MC_RESULTS_PROVENANCE_KEY] = "stale provenance"
    stub.session_state["_mc_download_snapshot"] = ("stale",)
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, False]

    page.render()

    raw_results = captured["results"]
    assert list(raw_results.errors) == []
    assert len(raw_results.results_frame) == 2
    assert (raw_results.results_frame["reason_code"] == "PIPELINE_NO_FUNDS_SELECTED").all()

    assert stub.session_state.get(page.MC_RESULTS_KEY) is None
    assert stub.session_state.get(page.MC_RESULTS_PROVENANCE_KEY) is None
    assert "_mc_download_snapshot" not in stub.session_state
    assert "PIPELINE_NO_FUNDS_SELECTED" in str(stub.session_state.get(page.MC_LAST_ERROR_KEY))
    assert stub.session_state.get(page.MC_LAST_ERROR_DETAILS_KEY) == [
        "NoFundsStrategy: PIPELINE_NO_FUNDS_SELECTED"
    ]
    assert "Simulation completed." not in stub.success_messages
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg and "NoFundsStrategy" in msg
        for msg in stub.error_messages
    )
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg and "NoFundsStrategy" in msg for msg in stub.write_calls
    )
    assert not stub.plotly_calls
    assert not stub.dataframes
    assert not stub.downloads

    # Rerender without clicking Run: still reports diagnostic error and details with no outputs.
    stub.error_messages.clear()
    stub.success_messages.clear()
    stub.write_calls.clear()
    stub.plotly_calls.clear()
    stub.dataframes.clear()
    stub.downloads.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [False, False]

    page.render()

    assert stub.session_state.get(page.MC_RESULTS_KEY) is None
    assert stub.session_state.get(page.MC_RESULTS_PROVENANCE_KEY) is None
    assert "Simulation completed." not in stub.success_messages
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg and "NoFundsStrategy" in msg
        for msg in stub.error_messages
    )
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg and "NoFundsStrategy" in msg for msg in stub.write_calls
    )
    assert not stub.plotly_calls
    assert not stub.dataframes
    assert not stub.downloads


def test_diagnostic_only_stored_results_without_path_errors_shows_error_not_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trend_analysis.monte_carlo.results import MonteCarloResults

    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    results_frame = pd.DataFrame(
        {
            "strategy": ["NoFundsStrategy", "NoFundsStrategy", "EmptyWindowStrategy"],
            "path_id": [0, 1, 0],
            "reason_code": [
                "PIPELINE_NO_FUNDS_SELECTED",
                "PIPELINE_NO_FUNDS_SELECTED",
                "EMPTY_OUT_OF_SAMPLE",
            ],
            "sharpe": [float("nan"), float("nan"), float("nan")],
        }
    )
    unusable_results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=results_frame,
        summary_frame=pd.DataFrame(),
    )

    stub.session_state[page.MC_RESULTS_KEY] = unusable_results
    stub.session_state[page.MC_RESULTS_PROVENANCE_KEY] = "stored provenance"
    stub.session_state["_mc_download_snapshot"] = ("stale",)
    stub.button_responses = [False, False]

    page.render()

    assert stub.session_state.get(page.MC_RESULTS_KEY) is None
    assert stub.session_state.get(page.MC_RESULTS_PROVENANCE_KEY) is None
    assert "_mc_download_snapshot" not in stub.session_state
    assert "PIPELINE_NO_FUNDS_SELECTED" in str(stub.session_state.get(page.MC_LAST_ERROR_KEY))
    assert stub.session_state.get(page.MC_LAST_ERROR_DETAILS_KEY) == [
        "EmptyWindowStrategy: EMPTY_OUT_OF_SAMPLE",
        "NoFundsStrategy: PIPELINE_NO_FUNDS_SELECTED",
    ]
    assert "Simulation completed." not in stub.success_messages
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg and "NoFundsStrategy" in msg
        for msg in stub.error_messages
    )
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg
        and "NoFundsStrategy" in msg
        and "EMPTY_OUT_OF_SAMPLE" in msg
        and "EmptyWindowStrategy" in msg
        for msg in stub.error_messages
    )
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg and "NoFundsStrategy" in msg for msg in stub.write_calls
    )
    assert "NoFundsStrategy: PIPELINE_NO_FUNDS_SELECTED" in stub.write_calls
    assert "EmptyWindowStrategy: EMPTY_OUT_OF_SAMPLE" in stub.write_calls
    assert not any("selected fold" in msg for msg in stub.warning_messages)
    assert not stub.plotly_calls
    assert not stub.dataframes
    assert not stub.downloads

    # Rerender after stored failed results were cleared: diagnostic error persists cleanly.
    stub.error_messages.clear()
    stub.warning_messages.clear()
    stub.write_calls.clear()
    stub.plotly_calls.clear()
    stub.dataframes.clear()
    stub.downloads.clear()
    stub.button_responses = [False, False]

    page.render()

    assert stub.session_state.get(page.MC_RESULTS_KEY) is None
    assert stub.session_state.get(page.MC_RESULTS_PROVENANCE_KEY) is None
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg
        and "NoFundsStrategy" in msg
        and "EMPTY_OUT_OF_SAMPLE" in msg
        and "EmptyWindowStrategy" in msg
        for msg in stub.error_messages
    )
    assert "NoFundsStrategy: PIPELINE_NO_FUNDS_SELECTED" in stub.write_calls
    assert "EmptyWindowStrategy: EMPTY_OUT_OF_SAMPLE" in stub.write_calls
    assert not stub.plotly_calls
    assert not stub.dataframes
    assert not stub.downloads

    stub.error_messages.clear()
    stub.warning_messages.clear()
    stub.write_calls.clear()
    stub.plotly_calls.clear()
    stub.dataframes.clear()
    stub.downloads.clear()

    page._render_results(unusable_results, fold_selection="Fold 0")

    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg and "NoFundsStrategy" in msg
        for msg in stub.error_messages
    )
    assert any(
        "PIPELINE_NO_FUNDS_SELECTED" in msg and "NoFundsStrategy" in msg for msg in stub.write_calls
    )
    assert "NoFundsStrategy: PIPELINE_NO_FUNDS_SELECTED" in stub.write_calls
    assert "EmptyWindowStrategy: EMPTY_OUT_OF_SAMPLE" in stub.write_calls
    assert not any("selected fold" in msg for msg in stub.warning_messages)
    assert not stub.plotly_calls
    assert not stub.dataframes
    assert not stub.downloads


def test_empty_stored_results_without_path_errors_fails_and_clears_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trend_analysis.monte_carlo.results import MonteCarloResults

    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    empty_results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=pd.DataFrame(),
        summary_frame=pd.DataFrame(),
    )

    stub.session_state[page.MC_RESULTS_KEY] = empty_results
    stub.session_state[page.MC_RESULTS_PROVENANCE_KEY] = "stored provenance"
    stub.session_state["_mc_download_snapshot"] = ("stale",)
    stub.button_responses = [False, False]

    page.render()

    assert stub.session_state.get(page.MC_RESULTS_KEY) is None
    assert stub.session_state.get(page.MC_RESULTS_PROVENANCE_KEY) is None
    assert "_mc_download_snapshot" not in stub.session_state
    assert "Simulation produced no usable results." in stub.error_messages
    assert not any("No results available" in msg for msg in stub.warning_messages)
    assert not stub.plotly_calls
    assert not stub.dataframes
    assert not stub.downloads


def test_stale_error_not_replayed_when_scenario_or_data_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from trend_analysis.monte_carlo.results import MonteCarloResults

    page, stub = _load_page(monkeypatch)
    scenario_a = _make_scenario("scenario_a")
    scenario_b = _make_scenario("scenario_b")
    scenarios = {"scenario_a": scenario_a, "scenario_b": scenario_b}
    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="scenario_a",
                path=tmp_path / "scenario_a.yml",
                description="Scenario A",
                tags=("test",),
            ),
            ScenarioRegistryEntry(
                name="scenario_b",
                path=tmp_path / "scenario_b.yml",
                description="Scenario B",
                tags=("test",),
            ),
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: scenarios[name])

    dates = pd.date_range("2020-01-31", periods=12, freq="ME")
    prices_a = pd.DataFrame(
        {"AssetA": [100.0 + i for i in range(len(dates))], "RF": [100.0] * len(dates)},
        index=dates,
    )
    prices_b = pd.DataFrame(
        {"AssetA": [200.0 + i for i in range(len(dates))], "RF": [100.0] * len(dates)},
        index=dates,
    )
    active_prices = {"df": prices_a}
    monkeypatch.setattr(
        page,
        "_session_runner_kwargs",
        lambda **_kwargs: ({"price_history": active_prices["df"]}, None),
    )
    monkeypatch.setattr(page, "_risk_free_run_blocking_errors", lambda *_args, **_kwargs: [])

    # 1. Diagnostic-only failure on scenario A does not replay after changing data or scenario.
    diagnostic_results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=pd.DataFrame(
            {
                "strategy": ["NoFundsStrategy"],
                "path_id": [0],
                "reason_code": ["PIPELINE_NO_FUNDS_SELECTED"],
            }
        ),
        summary_frame=pd.DataFrame(),
    )

    class DiagnosticRunner:
        def __init__(self, _scenario: MonteCarloScenario, **_kwargs: Any) -> None:
            return None

        def run(self, **_kwargs: Any) -> MonteCarloResults:
            return diagnostic_results

    monkeypatch.setattr(page, "MonteCarloRunner", DiagnosticRunner)
    stub.selectbox_map["Scenario"] = "scenario_a"
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, False]
    page.render()
    assert any("PIPELINE_NO_FUNDS_SELECTED" in msg for msg in stub.error_messages)

    # Change session data without clicking Run -> stale error must clear and not replay.
    active_prices["df"] = prices_b
    stub.error_messages.clear()
    stub.write_calls.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [False, False]
    page.render()
    assert stub.error_messages == []
    assert stub.session_state.get(page.MC_LAST_ERROR_KEY) is None

    # 2. Raised exception replays with "Simulation failed." on same scenario, clears on scenario B.
    class ExplodingRunner:
        def __init__(self, _scenario: MonteCarloScenario, **_kwargs: Any) -> None:
            return None

        def run(self, **_kwargs: Any) -> MonteCarloResults:
            raise RuntimeError("boom during run")

    monkeypatch.setattr(page, "MonteCarloRunner", ExplodingRunner)
    stub.selectbox_map["Scenario"] = "scenario_a"
    stub.error_messages.clear()
    stub.write_calls.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, False]
    page.render()
    assert "Simulation failed." in stub.error_messages
    assert "boom during run" in stub.write_calls

    stub.error_messages.clear()
    stub.write_calls.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [False, False]
    page.render()
    assert stub.error_messages == ["Simulation failed."]
    assert "boom during run" in stub.write_calls

    stub.selectbox_map["Scenario"] = "scenario_b"
    stub.error_messages.clear()
    stub.write_calls.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [False, False]
    page.render()
    assert stub.error_messages == []
    assert stub.session_state.get(page.MC_LAST_ERROR_KEY) is None

    # 3. Blocked preflight replays with its prefix on same scenario and clears on scenario B.
    monkeypatch.setattr(
        page,
        "_risk_free_run_blocking_errors",
        lambda scenario, *_args, **_kwargs: (
            ["Configured risk-free column 'RF' missing"] if scenario.name == "scenario_a" else []
        ),
    )
    stub.selectbox_map["Scenario"] = "scenario_a"
    stub.error_messages.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, False]
    page.render()
    assert stub.error_messages == [
        "Simulation blocked by validation: Configured risk-free column 'RF' missing"
    ]

    stub.error_messages.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [False, False]
    page.render()
    assert stub.error_messages == [
        "Simulation blocked by validation: Configured risk-free column 'RF' missing"
    ]

    stub.selectbox_map["Scenario"] = "scenario_b"
    stub.error_messages.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [False, False]
    page.render()
    assert stub.error_messages == []
    assert stub.session_state.get(page.MC_LAST_ERROR_KEY) is None


def test_mixed_run_with_failed_and_usable_strategies_shows_usable_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import numpy as np

    from trend_analysis.perf.rolling_cache import get_cache

    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    scenario, prices = _no_funds_cli_setup(tmp_path, include_usable=True)
    _cap_paths_and_horizon(page, monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name=scenario.name,
                path=tmp_path / "mc_partial_success.yml",
                description="Mixed usable and failing strategies",
                tags=("test",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda _name: scenario)
    monkeypatch.setattr(
        page,
        "_session_runner_kwargs",
        lambda **_kwargs: ({"price_history": prices}, None),
    )

    stub.session_state[page.MC_LAST_ERROR_KEY] = "stale diagnostic error"
    stub.session_state[page.MC_LAST_ERROR_DETAILS_KEY] = [
        "NoFundsStrategy: PIPELINE_NO_FUNDS_SELECTED"
    ]
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, False]

    page.render()

    assert "Simulation completed." in stub.success_messages
    assert stub.error_messages == []
    assert stub.session_state.get(page.MC_LAST_ERROR_KEY) is None
    assert stub.session_state.get(page.MC_LAST_ERROR_DETAILS_KEY) is None
    results = stub.session_state.get(page.MC_RESULTS_KEY)
    assert results is not None
    assert isinstance(stub.session_state.get(page.MC_RESULTS_PROVENANCE_KEY), str)
    assert list(results.errors) == []
    results_frame = results.results_frame
    assert page._usable_results_row_count(results_frame) == 2
    usable_frame = results_frame.loc[results_frame["strategy"] == "UsableStrategy"]
    failed_frame = results_frame.loc[results_frame["strategy"] == "NoFundsStrategy"]
    assert len(usable_frame) == 2
    assert usable_frame["reason_code"].isna().all()
    assert len(failed_frame) == 2
    assert (failed_frame["reason_code"] == "PIPELINE_NO_FUNDS_SELECTED").all()
    assert stub.dataframes
    summary_table = stub.dataframes[0]
    usable_rows = summary_table.loc[summary_table["Strategy"] == "UsableStrategy"]
    assert len(usable_rows) == 1
    assert np.isfinite(usable_rows["Terminal Wealth"].iloc[0])
    assert stub.plotly_calls
    assert stub.downloads

    # Rerender without clicking Run: stored mixed results remain visible with no error.
    stub.error_messages.clear()
    stub.success_messages.clear()
    stub.dataframes.clear()
    stub.plotly_calls.clear()
    stub.downloads.clear()
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [False, False]

    page.render()

    assert stub.error_messages == []
    assert stub.session_state.get(page.MC_RESULTS_KEY) is results
    assert isinstance(stub.session_state.get(page.MC_RESULTS_PROVENANCE_KEY), str)
    assert stub.dataframes
    rerender_summary = stub.dataframes[0]
    rerender_usable = rerender_summary.loc[rerender_summary["Strategy"] == "UsableStrategy"]
    assert len(rerender_usable) == 1
    assert np.isfinite(rerender_usable["Terminal Wealth"].iloc[0])
    assert stub.plotly_calls
    assert stub.downloads


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        ("raised", "Simulation failed."),
        ("blocked", "Simulation blocked by validation: RF column missing"),
    ],
)
def test_failed_rerun_replaces_previous_results_with_latest_error(
    monkeypatch: pytest.MonkeyPatch, failure: str, expected_error: str
) -> None:
    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    fail_next = {"raised": False, "blocked": False}

    class FlakyRunner:
        def __init__(self, _scenario: MonteCarloScenario, **_kwargs: Any) -> None:
            return None

        def run(self, **_kwargs: Any) -> DummyResults:
            if fail_next["raised"]:
                raise RuntimeError("boom during rerun")
            return _sample_results()

    monkeypatch.setattr(page, "MonteCarloRunner", FlakyRunner)
    monkeypatch.setattr(
        page,
        "_risk_free_run_blocking_errors",
        lambda *_args, **_kwargs: ["RF column missing"] if fail_next["blocked"] else [],
    )

    stub.button_responses = [True, False]
    page.render()
    assert stub.downloads
    assert "_mc_download_snapshot" in stub.session_state

    # The second run fails, then Streamlit rerenders without another click.
    fail_next[failure] = True
    for run_clicked in (True, False):
        stub.error_messages.clear()
        stub.downloads.clear()
        stub.button_responses = [run_clicked, False]
        page.render()

        assert stub.error_messages == [expected_error]
        assert stub.downloads == []
        assert stub.session_state.get(page.MC_RESULTS_KEY) is None
        assert stub.session_state.get(page.MC_RESULTS_PROVENANCE_KEY) is None
        assert "_mc_download_snapshot" not in stub.session_state


def test_diagnostic_only_fold_in_mixed_run_shows_reason_not_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, stub = _load_page(monkeypatch)
    frame = _unequal_fold_results_frame()
    frame["reason_code"] = [None, None, "PIPELINE_NO_FUNDS_SELECTED", "PIPELINE_NO_FUNDS_SELECTED"]
    metric_columns = ["sharpe", "max_drawdown", "terminal_wealth"]
    frame.loc[frame["fold_id"] == 2, metric_columns] = float("nan")
    results = DummyResults(results_frame=frame, nav_paths=_sample_results().nav_paths)
    stub.session_state[page.MC_RESULTS_KEY] = results

    page._render_results(results, fold_selection="Fold 2")

    assert stub.warning_messages == ["No usable results for the selected fold."]
    assert "A: PIPELINE_NO_FUNDS_SELECTED" in stub.write_calls
    assert not stub.dataframes
    assert not stub.plotly_calls
    assert not stub.downloads
    # The run itself succeeded, so its other fold must stay available.
    assert stub.session_state[page.MC_RESULTS_KEY] is results
    assert stub.session_state.get(page.MC_LAST_ERROR_KEY) is None

    page._render_results(results, fold_selection="Fold 1")

    assert stub.dataframes
    assert stub.plotly_calls
    assert stub.downloads


def test_cancel_button_sets_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    stub.session_state[page.MC_RUNNING_KEY] = True
    stub.session_state[page.MC_CANCEL_KEY] = False
    stub.button_responses = [True]

    page.render()

    assert stub.session_state[page.MC_CANCEL_KEY] is True


def test_cancel_interrupts_run(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    monkeypatch.setattr(
        page,
        "list_scenarios",
        lambda **_kwargs: [
            ScenarioRegistryEntry(
                name="macro",
                path=Path("config/scenarios/monte_carlo/example.yml"),
                description="Macro scenario",
                tags=("macro",),
            )
        ],
    )
    monkeypatch.setattr(page, "load_scenario", lambda name: _make_scenario(name))

    class FakeRunner:
        def __init__(self, scenario: MonteCarloScenario) -> None:
            self.scenario = scenario

        def run(
            self,
            *,
            progress_callback: Callable[[dict[str, Any]], None] | None = None,
            jobs: int | None = None,
        ):
            stub.session_state[page.MC_CANCEL_KEY] = True
            if progress_callback:
                progress_callback({"completed": 1, "total": 2, "path_id": 0})
            return _sample_results()

    monkeypatch.setattr(page, "MonteCarloRunner", FakeRunner)

    stub.button_responses = [True, False]

    page.render()

    assert any("cancel" in message.lower() for message in stub.warning_messages)


def test_progress_updates_throttled(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    bar = _ProgressBar(stub)
    elapsed_slot = _Placeholder(stub)
    eta_slot = _Placeholder(stub)

    times = iter([0.0, 0.5, 1.1, 2.2])

    monkeypatch.setattr(page, "monotonic", lambda: next(times))

    callback = page._progress_callback_factory(
        progress_bar=bar,
        elapsed_slot=elapsed_slot,
        eta_slot=eta_slot,
        start_time=0.0,
    )

    callback({"completed": 1, "total": 4, "path_id": 0})
    callback({"completed": 2, "total": 4, "path_id": 1})
    callback({"completed": 3, "total": 4, "path_id": 2})
    callback({"completed": 4, "total": 4, "path_id": 3})

    assert len(stub.progress_calls) >= 2


def test_download_link_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(
        page,
        "save_chart_bundle",
        lambda *_args, **_kwargs: BytesIO(b"PK\x05\x06" + b"\x00" * 18),
    )

    results = _sample_results()

    page._render_results(results, fold_selection=None)

    assert len(stub.downloads) == 4
    filenames = [entry.get("file_name") for entry in stub.downloads]
    assert any(name and name.endswith(".csv") for name in filenames)
    assert any(name and name.endswith(".parquet") for name in filenames)
    assert len([name for name in filenames if name and name.endswith(".zip")]) == 2
    assert any(name and "mc_charts_bundle_" in name for name in filenames)
    mimes = [entry.get("mime") for entry in stub.downloads]
    assert "text/csv" in mimes
    assert "application/x-parquet" in mimes
    assert "application/zip" in mimes

    csv_entry = next(entry for entry in stub.downloads if entry.get("mime") == "text/csv")
    assert isinstance(csv_entry.get("data"), str)
    assert "Strategy" in csv_entry.get("data")

    parquet_entry = next(
        entry for entry in stub.downloads if entry.get("mime") == "application/x-parquet"
    )
    parquet_data = parquet_entry.get("data")
    assert isinstance(parquet_data, bytes)
    assert parquet_data[:4] == b"PAR1"

    zip_entry = next(
        entry
        for entry in stub.downloads
        if entry.get("mime") == "application/zip"
        and str(entry.get("label")) == "Download ZIP bundle"
    )
    zip_data = zip_entry.get("data")
    assert isinstance(zip_data, bytes)
    with zipfile.ZipFile(BytesIO(zip_data)) as bundle:
        assert set(bundle.namelist()) == {
            "README.txt",
            "summary.csv",
            "representative_paths.parquet",
        }
        assert "standalone registry scenario" in bundle.read("README.txt").decode()
        summary_text = bundle.read("summary.csv").decode("utf-8")
        assert "Strategy" in summary_text

    charts_zip_entry = next(
        entry
        for entry in stub.downloads
        if entry.get("mime") == "application/zip"
        and str(entry.get("label")) == "Download charts bundle"
    )
    charts_zip_data = charts_zip_entry.get("data")
    assert isinstance(charts_zip_data, bytes)
    with zipfile.ZipFile(BytesIO(charts_zip_data)) as charts_bundle:
        assert "README.txt" in charts_bundle.namelist()
        assert "standalone registry scenario" in charts_bundle.read("README.txt").decode()


def test_render_results_surfaces_png_export_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, stub = _load_page(monkeypatch)

    buffer = BytesIO(b"PK\x05\x06" + b"\x00" * 18)
    monkeypatch.setattr(
        page,
        "save_chart_bundle",
        lambda *_args, **_kwargs: buffer,
    )
    monkeypatch.setattr(
        page,
        "_build_chart_bundle_payload",
        lambda _charts, **_kwargs: (
            {
                "label": "Download charts bundle",
                "data": buffer,
                "file_name": "mc_charts_bundle_test.zip",
                "mime": "application/zip",
            },
            ["PNG export skipped: Kaleido is not installed."],
        ),
    )

    page._render_results(_sample_results(), fold_selection=None)

    assert any("PNG export warnings" in message for message in stub.warning_messages)
    assert any(entry.get("label") == "Download charts bundle" for entry in stub.downloads)


def test_download_payload_file_names_use_timestamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, _stub = _load_page(monkeypatch)

    from datetime import datetime as real_datetime

    class _FixedDatetime:
        @classmethod
        def now(cls) -> real_datetime:
            return real_datetime(2024, 1, 2, 3, 4, 5)

    monkeypatch.setattr(page, "datetime", _FixedDatetime)

    summary_table = pd.DataFrame(
        {
            "Strategy": ["A"],
            "Sharpe (median)": [1.1],
            "Sharpe (5th)": [0.5],
            "Max DD (median)": [-0.2],
            "Max DD (5th)": [-0.3],
            "Terminal Wealth": [120.0],
        }
    )
    filtered_results = _sample_results().results_frame

    payloads = page._build_download_payloads(summary_table, filtered_results)

    filenames = {payload["file_name"] for payload in payloads}
    assert filenames == {
        "mc_summary_20240102_030405.csv",
        "mc_representative_paths_20240102_030405.parquet",
        "mc_bundle_20240102_030405.zip",
    }


def test_build_download_payloads_csv_content(monkeypatch: pytest.MonkeyPatch) -> None:
    page, _stub = _load_page(monkeypatch)

    summary_table = pd.DataFrame(
        {
            "Strategy": ["A", "B"],
            "Sharpe (median)": [1.1, 0.9],
        }
    )
    filtered_results = _sample_results().results_frame

    payloads = page._build_download_payloads(summary_table, filtered_results)
    csv_payload = next(payload for payload in payloads if payload["mime"] == "text/csv")

    assert csv_payload["label"] == "Download summary CSV"
    assert isinstance(csv_payload["data"], str)
    assert "Strategy,Sharpe (median)" in csv_payload["data"]
    assert "A,1.1" in csv_payload["data"]


def test_build_download_payloads_parquet_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, _stub = _load_page(monkeypatch)

    summary_table = pd.DataFrame({"Strategy": ["A"], "Sharpe (median)": [1.1]})
    filtered_results = _sample_results().results_frame

    payloads = page._build_download_payloads(summary_table, filtered_results)
    parquet_payload = next(
        payload for payload in payloads if payload["mime"] == "application/x-parquet"
    )
    parquet_buffer = parquet_payload["data"]

    assert parquet_payload["label"] == "Download representative paths (parquet)"
    assert hasattr(parquet_buffer, "getvalue")
    parquet_bytes = parquet_buffer.getvalue()
    assert parquet_bytes[:4] == b"PAR1"
    loaded = pd.read_parquet(BytesIO(parquet_bytes))
    assert not loaded.empty
    assert set(loaded.columns) >= {"strategy", "path", "fold_id", "terminal_wealth"}


def test_build_download_payloads_zip_bundle_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, _stub = _load_page(monkeypatch)

    summary_table = pd.DataFrame({"Strategy": ["A"], "Sharpe (median)": [1.1]})
    filtered_results = _sample_results().results_frame

    payloads = page._build_download_payloads(summary_table, filtered_results)
    zip_payload = next(payload for payload in payloads if payload["mime"] == "application/zip")
    zip_buffer = zip_payload["data"]

    assert zip_payload["label"] == "Download ZIP bundle"
    assert hasattr(zip_buffer, "getvalue")
    with zipfile.ZipFile(BytesIO(zip_buffer.getvalue())) as bundle:
        assert set(bundle.namelist()) == {
            "README.txt",
            "summary.csv",
            "representative_paths.parquet",
        }
        assert "standalone registry scenario" in bundle.read("README.txt").decode()
        summary_text = bundle.read("summary.csv").decode("utf-8")
        assert "Strategy,Sharpe (median)" in summary_text
        assert bundle.read("representative_paths.parquet")[:4] == b"PAR1"


def test_build_download_payloads_binary_buffers_are_rewound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, _stub = _load_page(monkeypatch)

    summary_table = pd.DataFrame({"Strategy": ["A"], "Sharpe (median)": [1.1]})
    filtered_results = _sample_results().results_frame

    payloads = page._build_download_payloads(summary_table, filtered_results)
    parquet_payload = next(
        payload for payload in payloads if payload["mime"] == "application/x-parquet"
    )
    zip_payload = next(payload for payload in payloads if payload["mime"] == "application/zip")

    parquet_buffer = parquet_payload["data"]
    zip_buffer = zip_payload["data"]

    assert hasattr(parquet_buffer, "tell")
    assert hasattr(zip_buffer, "tell")
    assert parquet_buffer.tell() == 0
    assert zip_buffer.tell() == 0


def test_build_download_payloads_tolerates_buffer_closing_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a Parquet engine that CLOSES its buffer must not crash render.

    The offline WASM/Pyodide demo vendors ``fastparquet``, which closes the
    ``BytesIO`` it is handed during ``to_parquet``; the old code then called
    ``getvalue()`` on the now-closed buffer and raised
    ``ValueError: I/O operation on closed file``, aborting the whole results
    render after the charts had drawn. CI uses ``pyarrow``, which never closes
    the buffer, so the bug was invisible locally (a cross-env failure). This
    test simulates a buffer-closing engine and asserts the function tolerates
    it and still produces a valid Parquet payload.
    """
    page, _stub = _load_page(monkeypatch)

    real_to_parquet = pd.DataFrame.to_parquet

    def closing_to_parquet(self: pd.DataFrame, path: Any = None, *args: Any, **kwargs: Any) -> Any:
        result = real_to_parquet(self, path, *args, **kwargs)
        # fastparquet closes any open file object it is handed (a path does not).
        if hasattr(path, "close"):
            path.close()
        return result

    monkeypatch.setattr(pd.DataFrame, "to_parquet", closing_to_parquet)

    summary_table = pd.DataFrame({"Strategy": ["A"], "Sharpe (median)": [1.1]})
    filtered_results = _sample_results().results_frame

    # Must not raise ValueError: I/O operation on closed file.
    payloads = page._build_download_payloads(summary_table, filtered_results)

    parquet_payload = next(
        payload for payload in payloads if payload["mime"] == "application/x-parquet"
    )
    parquet_bytes = parquet_payload["data"].getvalue()
    assert parquet_bytes[:4] == b"PAR1"

    zip_payload = next(payload for payload in payloads if payload["mime"] == "application/zip")
    with zipfile.ZipFile(BytesIO(zip_payload["data"].getvalue())) as bundle:
        assert set(bundle.namelist()) == {
            "README.txt",
            "summary.csv",
            "representative_paths.parquet",
        }


def test_build_download_payloads_degrades_when_parquet_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If Parquet export fails entirely, keep the CSV downloads and don't crash."""
    page, _stub = _load_page(monkeypatch)

    monkeypatch.setattr(page, "_export_parquet_bytes", lambda _frame: None)

    summary_table = pd.DataFrame({"Strategy": ["A"], "Sharpe (median)": [1.1]})
    filtered_results = _sample_results().results_frame

    payloads = page._build_download_payloads(summary_table, filtered_results)

    mimes = [payload["mime"] for payload in payloads]
    assert "text/csv" in mimes
    assert "application/x-parquet" not in mimes  # parquet omitted, not crashing

    zip_payload = next(payload for payload in payloads if payload["mime"] == "application/zip")
    with zipfile.ZipFile(BytesIO(zip_payload["data"].getvalue())) as bundle:
        assert bundle.namelist() == ["summary.csv", "README.txt"]
        assert "standalone registry scenario" in bundle.read("README.txt").decode()


def test_export_parquet_bytes_returns_none_on_engine_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_export_parquet_bytes`` swallows engine errors and returns None."""
    page, _stub = _load_page(monkeypatch)

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise ImportError("no parquet engine available")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)

    assert page._export_parquet_bytes(_sample_results().results_frame) is None


def test_empty_filtered_results_short_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)

    empty_results = DummyResults(
        results_frame=pd.DataFrame({"fold_id": [1], "strategy": ["A"], "sharpe": [1.0]})
    )

    page._render_results(empty_results, fold_selection="Fold 2")

    assert any("No results available" in message for message in stub.warning_messages)
    assert not stub.dataframes
    assert not stub.downloads


def _universe_returns() -> pd.DataFrame:
    idx = pd.date_range("2015-01-31", periods=24, freq="ME")
    cols = {f"Mgr_{i:02d}": [0.01] * len(idx) for i in range(1, 6)}
    cols["SPX"] = [0.008] * len(idx)
    cols["RF"] = [0.001] * len(idx)
    return pd.DataFrame(cols, index=idx)


def test_analysis_frame_defaults_to_full_universe_when_no_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One-click demo sets no fund_columns; MC must still use the fund universe.

    Without the fallback the frame would contain only the benchmark column, so
    Monte Carlo selects zero funds (empty NAV paths, path-index Sharpe axis).
    """
    page, stub = _load_page(monkeypatch)
    returns = _universe_returns()
    stub.session_state.clear()  # emulate a fresh one-click demo session

    frame = page._analysis_frame_from_session(returns, {}, "SPX")

    expected_managers = [c for c in returns.columns if c.startswith("Mgr_")]
    assert set(expected_managers).issubset(frame.columns), "all managers must be kept"
    assert "SPX" in frame.columns, "benchmark must be retained for analysis"
    assert frame.shape[1] > 1, "frame must not collapse to the benchmark alone"


def test_analysis_frame_respects_explicit_fund_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, stub = _load_page(monkeypatch)
    returns = _universe_returns()
    stub.session_state.clear()
    stub.session_state["fund_columns"] = ["Mgr_01", "Mgr_02"]

    frame = page._analysis_frame_from_session(returns, {}, "SPX")

    fund_cols = [c for c in frame.columns if c.startswith("Mgr_")]
    assert fund_cols == ["Mgr_01", "Mgr_02"]


def test_analysis_frame_retains_preset_risk_free_when_excluded_from_fund_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preset RF must stay in the analysis frame as auxiliary, not an investable fund."""
    page, stub = _load_page(monkeypatch)
    returns = _universe_returns()
    investable = [c for c in returns.columns if c not in {"SPX", "RF"}]
    stub.session_state.clear()
    stub.session_state["returns_df"] = returns
    stub.session_state["model_state"] = {"metric_weights": {"sharpe": 1.0}}
    stub.session_state["analysis_fund_columns"] = investable
    stub.session_state["selected_risk_free"] = None
    stub.session_state["selected_benchmark"] = "SPX"

    frame = page._analysis_frame_from_session(
        returns,
        {},
        "SPX",
        preset_risk_free="RF",
    )

    assert "RF" in frame.columns
    assert "RF" not in investable
    assert set(investable).issubset(frame.columns)
    assert "SPX" in frame.columns

    runner_kwargs, err = page._session_runner_kwargs(preset_risk_free="RF")
    assert err is None
    history = runner_kwargs["price_history"]
    assert "RF" in history.columns


def _unequal_fold_results_frame() -> pd.DataFrame:
    """Fixture where averaged fold medians differ from pooled path quantiles."""

    return pd.DataFrame(
        {
            "strategy": ["A", "A", "A", "A"],
            "fold_id": [1, 1, 2, 2],
            "path_id": [1, 2, 1, 2],
            "sharpe": [0.0, 2.0, 0.5, 0.5],
            "max_drawdown": [-0.40, -0.10, -0.20, -0.15],
            "terminal_wealth": [100.0, 130.0, 115.0, 117.0],
        }
    )


def test_weekly_review_show_valid_monte_carlo_quantiles_in_the_dashboard_and_csv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pooled summaries must use path-level quantiles, not means of fold quantiles."""
    page, _stub = _load_page(monkeypatch)
    frame = _unequal_fold_results_frame()
    tables = importlib.import_module("streamlit_app.components.mc_tables")

    pooled_sharpe_median = frame.groupby("strategy", dropna=False)["sharpe"].quantile(0.5)["A"]
    averaged_fold_sharpe_median = (
        frame.groupby(["strategy", "fold_id"], dropna=False)["sharpe"]
        .median()
        .groupby("strategy")
        .mean()["A"]
    )
    assert not pd.isna(pooled_sharpe_median)
    assert pooled_sharpe_median != averaged_fold_sharpe_median

    all_folds_table = tables.build_summary_table(frame)
    row = all_folds_table.loc[all_folds_table["Strategy"] == "A"].iloc[0]
    assert row["Distribution scope"] == "pooled"
    assert pd.isna(row["fold_id"])
    assert row["Sharpe (median)"] == pytest.approx(float(pooled_sharpe_median))
    assert row["Sharpe (median)"] != pytest.approx(float(averaged_fold_sharpe_median))
    assert row["Sharpe (5th)"] == pytest.approx(
        float(frame.groupby("strategy", dropna=False)["sharpe"].quantile(0.05)["A"])
    )

    fold_one = frame[frame["fold_id"] == 1]
    fold_table = tables.build_summary_table(fold_one)
    fold_row = fold_table.loc[fold_table["Strategy"] == "A"].iloc[0]
    assert fold_row["Distribution scope"] == "fold"
    assert fold_row["fold_id"] == 1
    assert fold_row["Sharpe (median)"] == pytest.approx(1.0)

    payloads = page._build_download_payloads(all_folds_table, frame)
    summary_csv = next(item for item in payloads if item["mime"] == "text/csv")["data"]
    exported = pd.read_csv(BytesIO(summary_csv.encode("utf-8")))
    csv_row = exported.loc[exported["Strategy"] == "A"].iloc[0]
    assert csv_row["Distribution scope"] == "pooled"
    assert pd.isna(csv_row["fold_id"]) or csv_row["fold_id"] == ""
    assert csv_row["Sharpe (median)"] == pytest.approx(float(pooled_sharpe_median))


def test_result_download_urls_remain_stable_on_rerun(monkeypatch: pytest.MonkeyPatch) -> None:
    page, stub = _load_page(monkeypatch)
    result = _sample_results()
    original = page._build_download_payloads
    built = []

    def build(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        built.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(page, "_build_download_payloads", build)
    page._render_results(result, fold_selection=None)
    first_downloads = stub.downloads.copy()
    stub.downloads.clear()
    page._render_results(result, fold_selection=None)
    assert stub.downloads == first_downloads
    assert len(built) == 1
    page._render_results(_sample_results(), fold_selection=None)
    assert len(built) == 2
