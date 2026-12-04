from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.streamlit.test_mc_page import _load_page, _make_scenario
from trend_analysis.monte_carlo.registry import ScenarioRegistryEntry
from trend_analysis.monte_carlo.scenario import MonteCarloScenario


def test_mc_page_uses_session_model_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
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

    dates = pd.date_range("2022-01-31", periods=6, freq="ME")
    returns = pd.DataFrame(
        {
            "FundA": [0.01, 0.02, -0.01, 0.03, 0.01, 0.00],
            "FundB": [0.00, 0.01, 0.02, -0.01, 0.01, 0.02],
            "Bench": [0.005, 0.006, 0.004, 0.007, 0.005, 0.006],
        },
        index=dates,
    )
    stub.session_state.update(
        {
            "returns_df": returns,
            "schema_meta": {"frequency": "M"},
            "upload_status": "success",
            "model_state": {
                "metric_weights": {"sharpe": 1.0},
                "selection_count": 2,
                "multi_period_frequency": "M",
                "lookback_periods": 3,
                "evaluation_periods": 1,
                "max_weight": 0.5,
            },
            "analysis_fund_columns": ["FundA", "FundB", "Bench"],
            "selected_benchmark": "Bench",
        }
    )

    from trend.mc import commands as mc_commands

    captured: dict[str, Any] = {}
    original = mc_commands.validate_effective_mc_scenario

    def _capture_validation(
        scenario: MonteCarloScenario,
        *,
        base_config: Any = None,
        price_history: Any = None,
    ) -> mc_commands.MonteCarloPreflightResult:
        captured["scenario"] = scenario
        captured["base_config"] = base_config
        captured["price_history"] = price_history
        return original(scenario, base_config=base_config, price_history=price_history)

    run_captured: dict[str, Any] = {}

    class FakeRunner:
        def __init__(self, _scenario: MonteCarloScenario, **kwargs: object) -> None:
            run_captured.update(kwargs)

        def run(self, **_kwargs: object) -> object:
            from tests.streamlit.test_mc_page import _sample_results

            return _sample_results()

    monkeypatch.setattr(page, "validate_effective_mc_scenario", _capture_validation)
    monkeypatch.setattr(page, "MonteCarloRunner", FakeRunner)
    stub.button_responses = [True, True]

    page.render()

    assert "base_config" in captured
    assert "price_history" in captured

    validation = stub.session_state.get(page.MC_LAST_VALIDATION_KEY)
    assert isinstance(validation, dict)
    assert validation.get("ok") is True
    assert validation.get("errors") == []
    assert "Validation completed successfully." in stub.success_messages

    price_history = captured["price_history"]
    assert list(price_history.columns) == ["FundA", "FundB", "Bench"]
    assert price_history.loc[dates[0], "FundA"] == pytest.approx(101.0)
    assert price_history.loc[dates[1], "FundA"] == pytest.approx(103.02)
    base_config = captured["base_config"]
    assert base_config.portfolio["rank"]["n"] == 2
    assert base_config.benchmarks == {"Bench": "Bench"}
    assert base_config.portfolio["indices_list"] == ["Bench"]
    assert run_captured.get("base_config") == captured["base_config"]
    pd.testing.assert_frame_equal(run_captured.get("price_history"), price_history)
