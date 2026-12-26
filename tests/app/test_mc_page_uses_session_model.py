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


@pytest.mark.parametrize("with_model", [True, False], ids=["data-and-model", "data-only"])
def test_mc_page_real_runner_uses_renamed_tbill_risk_free_column(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    with_model: bool,
) -> None:
    import numpy as np

    from trend_analysis.monte_carlo import runner as runner_module
    from trend_analysis.perf.rolling_cache import get_cache

    page, stub = _load_page(monkeypatch)
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    monkeypatch.chdir(tmp_path)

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

    root = Path(__file__).resolve().parents[2]
    returns = (
        pd.read_csv(root / "demo" / "demo_returns.csv", parse_dates=["Date"])
        .set_index("Date")
        .rename(columns={"RF": "TBill"})
    )
    fund_cols = [c for c in returns.columns if c not in {"SPX", "TBill"}]
    stub.session_state.update(
        {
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
            "selected_risk_free": "TBill",
        }
    )
    if not with_model:
        del stub.session_state["model_state"]

    observed_rf_columns: list[str | None] = []
    real_run_simulation = runner_module.run_simulation

    def _capture_rf(config: Any, sim_returns: pd.DataFrame) -> Any:
        observed_rf_columns.append(config.data.get("risk_free_column"))
        return real_run_simulation(config, sim_returns)

    monkeypatch.setattr(runner_module, "run_simulation", _capture_rf)

    stub.selectbox_map["Scenario"] = "hf_equity_ls_10y"
    stub.slider_returns = [100, 5, 1]
    stub.button_responses = [True, True]

    page.render()

    resolution = stub.session_state[page.MC_RISK_FREE_RESOLUTION_KEY]
    assert resolution["winner"] == "session"
    assert resolution["effective_column"] == "TBill"
    assert resolution["preset_column"] == "RF"
    assert resolution["overrode_preset"] is True

    validation = stub.session_state[page.MC_LAST_VALIDATION_KEY]
    assert validation["ok"] is True
    assert validation["errors"] == []

    results = stub.session_state[page.MC_RESULTS_KEY]
    assert results is not None
    assert results.errors == []
    assert not results.results_frame.empty
    assert np.isfinite(results.results_frame["cagr"]).all()
    assert observed_rf_columns and set(observed_rf_columns) == {"TBill"}
    assert "Simulation completed." in stub.success_messages
    if not with_model:
        assert any("The loaded Data state is supplied" in message for message in stub.info_messages)
