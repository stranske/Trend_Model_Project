from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import trend_analysis.monte_carlo.runner as runner_module
from trend_analysis.api import RunResult
from trend_analysis.monte_carlo.costs import CostProcess
from trend_analysis.monte_carlo.registry import list_scenarios, load_scenario
from trend_analysis.monte_carlo.runner import MonteCarloRunner
from trend_analysis.monte_carlo.scenario import MonteCarloScenario
from trend_analysis.monte_carlo.strategy import StrategyVariant
from trend_analysis.risk import periods_per_year_from_code


def _base_config() -> dict[str, Any]:
    return {
        "version": "0.1.0",
        "data": {
            "date_column": "Date",
            "frequency": "M",
            "allow_risk_free_fallback": True,
        },
        "preprocessing": {},
        "vol_adjust": {"enabled": False, "target_vol": 0.1, "window": {"length": 3}},
        "sample_split": {"method": "ratio", "ratio": 0.6},
        "portfolio": {
            "selection_mode": "all",
            "weighting": {"name": "equal"},
            "cost_model": {"per_trade_bps": 0.0, "half_spread_bps": 0.0},
        },
        "benchmarks": {},
        "metrics": {"registry": ["annual_return", "volatility", "sharpe_ratio"]},
        "regime": {},
        "export": {},
        "run": {"monthly_cost": 0.0},
    }


def _price_history() -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    base = np.linspace(100.0, 120.0, len(dates))
    return pd.DataFrame({"AssetA": base, "AssetB": base * 1.05}, index=dates)


def _cost_fixture_frame() -> pd.DataFrame:
    fixture_path = Path("tests/fixtures/costs/cost_regime_fixture.csv")
    frame = pd.read_csv(fixture_path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.set_index("date")


def test_cost_process_fixed_distribution_applies_slippage() -> None:
    config = {
        "kind": "regime_stochastic",
        "default_regime": "calm",
        "calm": {
            "trade_cost_bps": {"kind": "fixed", "value": 5.0},
            "slippage_multiplier": 1.5,
        },
    }
    process = CostProcess.from_config(config)
    assert process is not None

    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    regimes = pd.Series(["calm", "unknown", "calm"], index=dates, dtype="string")
    turnover = pd.Series([0.1, 0.2, 0.3], index=dates)
    rng = np.random.default_rng(7)

    output = process.sample(regimes=regimes, turnover=turnover, index=None, rng=rng)

    assert output.cost_bps.tolist() == [5.0, 5.0, 5.0]
    expected = turnover * (5.0 / 10000.0) * 1.5
    pd.testing.assert_series_equal(output.transaction_costs, expected)


def test_cost_process_normal_distribution_reasonable_mean() -> None:
    config = {
        "kind": "regime_stochastic",
        "default_regime": "base",
        "base": {"trade_cost_bps": {"kind": "normal", "mean": 8.0, "std": 0.5}},
    }
    process = CostProcess.from_config(config)
    assert process is not None

    rng = np.random.default_rng(123)
    regimes = pd.Series(["base"] * 5000)
    output = process.sample(regimes=regimes, turnover=0.1, index=None, rng=rng)

    mean = float(output.cost_bps.mean())
    assert 7.7 < mean < 8.3


def test_cost_process_lognormal_stress_higher_mean_and_variance() -> None:
    config = {
        "kind": "regime_stochastic",
        "default_regime": "calm",
        "calm": {"trade_cost_bps": {"kind": "lognormal", "mean": 1.0, "sigma": 0.1}},
        "stress": {"trade_cost_bps": {"kind": "lognormal", "mean": 1.3, "sigma": 0.4}},
    }
    process = CostProcess.from_config(config)
    assert process is not None

    rng = np.random.default_rng(42)
    regimes = pd.Series(["calm"] * 5000 + ["stress"] * 5000)
    output = process.sample(regimes=regimes, turnover=0.1, index=None, rng=rng)

    calm = output.cost_bps[regimes == "calm"]
    stress = output.cost_bps[regimes == "stress"]

    assert calm.mean() > 0
    assert stress.mean() > calm.mean()
    assert stress.var() > calm.var()


def test_cost_process_lognormal_mean_is_arithmetic_bps_target() -> None:
    config = {
        "kind": "regime_stochastic",
        "default_regime": "base",
        "base": {"trade_cost_bps": {"kind": "lognormal", "mean": 20.0, "sigma": 0.35}},
    }
    process = CostProcess.from_config(config)
    assert process is not None

    rng = np.random.default_rng(123)
    regimes = pd.Series(["base"] * 20000)
    output = process.sample(regimes=regimes, turnover=0.1, index=None, rng=rng)

    mean = float(output.cost_bps.mean())
    assert 19.5 < mean < 20.5
    assert float(output.cost_bps.quantile(0.99)) < 50.0


def test_cost_process_lognormal_rejects_non_positive_arithmetic_mean() -> None:
    with np.testing.assert_raises_regex(ValueError, "lognormal mean must be > 0"):
        CostProcess.from_config(
            {
                "kind": "regime_stochastic",
                "base": {
                    "trade_cost_bps": {
                        "kind": "lognormal",
                        "mean": 0.0,
                        "sigma": 0.35,
                    }
                },
            }
        )


def test_cost_process_canonical_regime_stochastic_trade_cost_bps_kind() -> None:
    config = {
        "kind": "regime_stochastic",
        "default_regime": "calm",
        "calm": {"trade_cost_bps": {"kind": "fixed", "value": 6.0}},
        "stress": {
            "trade_cost_bps": {"kind": "fixed", "value": 12.0},
            "slippage_multiplier": 1.25,
        },
    }
    process = CostProcess.from_config(config)
    assert process is not None

    idx = pd.date_range("2024-01-31", periods=3, freq="ME")
    regimes = pd.Series(["calm", "stress", "unknown"], index=idx, dtype="string")
    turnover = pd.Series([0.10, 0.20, 0.30], index=idx)
    out = process.sample(
        regimes=regimes, turnover=turnover, index=None, rng=np.random.default_rng(1)
    )

    assert out.cost_bps.tolist() == [6.0, 12.0, 6.0]
    assert out.slippage_multiplier.tolist() == [1.0, 1.25, 1.0]


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"calm": {"trade_cost_bps": {"kind": "fixed", "value": 5}}}, "costs.kind"),
        ({"kind": "regime_stochastic", "regimes": {"calm": 5}}, "directly under costs"),
        ({"kind": "regime_stochastic", "calm": 5}, "regime mapping"),
        (
            {
                "kind": "regime_stochastic",
                "calm": {"distribution": {"kind": "fixed", "value": 5}},
            },
            "unsupported key",
        ),
        (
            {
                "kind": "regime_stochastic",
                "calm": {"trade_cost_bps": {"dist": "fixed", "value": 5}},
            },
            "use kind",
        ),
        (
            {
                "kind": "regime_stochastic",
                "calm": {"trade_cost_bps": 5},
            },
            "mapping with a kind",
        ),
        (
            {
                "kind": "regime_stochastic",
                "calm": {"trade_cost_bps": {"kind": "fixed", "bps": 5}},
            },
            "unsupported key",
        ),
        (
            {
                "kind": "regime_stochastic",
                "calm": {"trade_cost_bps": {"kind": "normal", "sigma": 0.5}},
            },
            "unsupported key",
        ),
        (
            {
                "kind": "regime_stochastic",
                "calm": {
                    "trade_cost_bps": {
                        "kind": "lognormal",
                        "mean": 5,
                        "sigma": 0.2,
                        "mu": 1.0,
                    }
                },
            },
            "unsupported key",
        ),
    ],
)
def test_cost_process_rejects_legacy_cost_shapes(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CostProcess.from_config(config)


def test_runner_integration_records_costs(monkeypatch: Any) -> None:
    scenario = load_scenario("cost_regime_example")
    scenario.monte_carlo.n_paths = 10
    scenario.strategy_set = {"curated": [StrategyVariant(name="StrategyA")]}
    assert scenario.costs is not None

    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    def fake_run_simulation(config: Any, returns: pd.DataFrame) -> RunResult:
        metrics = pd.DataFrame({"annual_return": [0.1]}, index=["user_weight"])
        out_index = pd.date_range("2021-01-31", periods=3, freq="ME")
        details = {
            "out_sample_scaled": pd.DataFrame({"A": [0.01, 0.02, 0.03]}, index=out_index),
            "regime_labels_out": pd.Series(
                ["calm", "stress", "calm"], index=out_index, dtype="string"
            ),
        }
        turnover = pd.Series([0.1, 0.2, 0.3], index=out_index, name="turnover")
        return RunResult(
            metrics=metrics,
            details=details,
            seed=0,
            environment={},
            turnover=turnover,
        )

    monkeypatch.setattr(runner_module, "run_simulation", fake_run_simulation)

    results = runner.run(jobs=1)

    assert "total_cost_drag" in results.results_frame.columns
    assert results.evaluations
    diag = results.evaluations[0].diagnostic
    assert diag is not None and "costs" in diag
    costs = diag["costs"]
    transaction_costs = costs["transaction_costs"]
    assert isinstance(transaction_costs, pd.Series)
    assert len(transaction_costs) == 3
    assert costs["slippage_multiplier"].tolist() == [1.0, 1.8, 1.0]
    cost_bps = pd.Series(costs["cost_bps"], index=transaction_costs.index, dtype=float)
    assert (cost_bps > 0.0).all()
    assert float(cost_bps.iloc[1]) > float(max(cost_bps.iloc[0], cost_bps.iloc[2]))
    expected_costs = (
        pd.Series([0.1, 0.2, 0.3], index=transaction_costs.index, name="turnover")
        * (cost_bps / 10000.0)
        * pd.Series([1.0, 1.8, 1.0], index=transaction_costs.index)
    )
    expected_costs.name = transaction_costs.name
    pd.testing.assert_series_equal(transaction_costs, expected_costs)
    total_cost_drag = pd.to_numeric(results.results_frame["total_cost_drag"], errors="coerce")
    assert total_cost_drag.notna().all()
    assert bool((total_cost_drag.abs() > 0.0).all())


def test_cost_regime_scenario_loads_from_registry() -> None:
    # Repository-supported invocation for this scenario coverage:
    # python -m pytest tests/monte_carlo/test_costs.py -q --no-cov
    scenario = load_scenario("cost_regime_example")
    assert isinstance(scenario, MonteCarloScenario)
    assert scenario.name == "cost_regime_example"
    assert scenario.costs is not None
    assert scenario.costs["kind"] == "regime_stochastic"
    assert scenario.costs["default_regime"] == "calm"
    assert "regimes" not in scenario.costs
    for regime in ("calm", "stress"):
        assert isinstance(scenario.costs[regime], dict)
        assert "trade_cost_bps" in scenario.costs[regime]


def test_cost_regime_scenario_is_filterable_by_example_and_cost_tags() -> None:
    for tag in ("example", "cost"):
        names = {entry.name for entry in list_scenarios(tags=[tag])}
        assert "cost_regime_example" in names


def test_cost_regime_scenario_documents_exact_dry_run_command() -> None:
    scenario_file = Path("config/scenarios/monte_carlo/cost_regime_example.yml")
    scenario_text = scenario_file.read_text(encoding="utf-8")
    assert (
        "# - Run with: trend mc run --scenario cost_regime_example --dry-run --n-paths 10"
        in scenario_text
    )
    assert (
        "# - Validate with: python -m pytest tests/monte_carlo/test_costs.py "
        "tests/monte_carlo/test_registry.py -q --no-cov" in scenario_text
    )


def test_cost_regime_example_fixture_produces_exact_deterministic_outputs() -> None:
    scenario = load_scenario("cost_regime_example")
    assert scenario.costs is not None

    fixture = _cost_fixture_frame()
    regimes = fixture["regime"].astype("string")
    turnover = fixture["turnover"].astype(float)
    process = CostProcess.from_config(scenario.costs)
    assert process is not None
    sampled = process.sample(
        regimes=regimes,
        turnover=turnover,
        index=None,
        rng=np.random.default_rng(2026),
    )

    assert sampled.slippage_multiplier.tolist() == [1.0, 1.8, 1.0]
    np.testing.assert_allclose(
        sampled.cost_bps.to_numpy(dtype=float, copy=False),
        np.array([4.1820996013544685, 9.686837945111462, 5.142565961196969]),
        rtol=0.0,
        atol=1e-12,
    )
    assert float(sampled.cost_bps.max()) < 100.0
    np.testing.assert_allclose(
        sampled.transaction_costs.to_numpy(dtype=float, copy=False),
        np.array([4.182099601354469e-05, 0.0003487261660240126, 0.00015427697883590907]),
        rtol=0.0,
        atol=1e-12,
    )


def test_runner_injects_cash_series_when_override_enabled(monkeypatch: Any) -> None:
    scenario = load_scenario("cost_regime_example")
    scenario.monte_carlo.n_paths = 10
    scenario.strategy_set = {"curated": [StrategyVariant(name="StrategyA")]}
    scenario.costs = None
    captured_returns: list[pd.DataFrame] = []

    base_cfg = _base_config()
    base_cfg["metrics"]["rf_override_enabled"] = True

    runner = MonteCarloRunner(
        scenario,
        base_config=base_cfg,
        price_history=_price_history(),
    )

    def fake_run_simulation(config: Any, returns: pd.DataFrame) -> RunResult:
        captured_returns.append(returns.copy())
        metrics = pd.DataFrame({"annual_return": [0.1]}, index=["user_weight"])
        return RunResult(metrics=metrics, details={}, seed=0, environment={})

    monkeypatch.setattr(runner_module, "run_simulation", fake_run_simulation)

    _ = runner.run(jobs=1)

    assert captured_returns
    frequency = str(runner.base_config["data"].get("frequency", "M"))
    expected_periodic_rf = (1.0 + 0.03) ** (
        1.0 / float(periods_per_year_from_code(frequency))
    ) - 1.0
    for returns in captured_returns:
        assert "CASH" in returns.columns
        cash_series = returns["CASH"]
        assert pd.api.types.is_numeric_dtype(cash_series)
        assert np.isfinite(cash_series.to_numpy(dtype=float, copy=False)).all()
        expected = pd.Series(expected_periodic_rf, index=returns.index, name="CASH", dtype=float)
        pd.testing.assert_series_equal(cash_series, expected)


def test_inject_cash_warns_when_override_disabled(monkeypatch: Any, caplog: Any) -> None:
    """When rf_override_enabled is False the runner should log a skip warning."""
    scenario = load_scenario("cost_regime_example")
    scenario.monte_carlo.n_paths = 10
    scenario.strategy_set = {"curated": [StrategyVariant(name="StrategyA")]}
    scenario.costs = None
    # Remove scenario-level overrides so the base_config value wins.
    if isinstance(scenario.raw, dict):
        scenario.raw.pop("data", None)
        scenario.raw.pop("metrics", None)

    base_cfg = _base_config()
    base_cfg["metrics"]["rf_override_enabled"] = False

    runner = MonteCarloRunner(
        scenario,
        base_config=base_cfg,
        price_history=_price_history(),
    )

    captured_returns: list[pd.DataFrame] = []

    def fake_run_simulation(config: Any, returns: pd.DataFrame) -> RunResult:
        captured_returns.append(returns.copy())
        metrics = pd.DataFrame({"annual_return": [0.1]}, index=["user_weight"])
        return RunResult(metrics=metrics, details={}, seed=0, environment={})

    monkeypatch.setattr(runner_module, "run_simulation", fake_run_simulation)

    with caplog.at_level(logging.WARNING, logger="trend_analysis.monte_carlo"):
        _ = runner.run(jobs=1)

    assert captured_returns
    for returns in captured_returns:
        assert (
            "CASH" not in returns.columns
        ), "CASH should not be injected when metrics.rf_override_enabled is False"

    warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    fallback_warnings = [m for m in warning_messages if "metrics.rf_override_enabled" in m]
    assert (
        fallback_warnings
    ), f"Expected a warning about metrics.rf_override_enabled, got: {warning_messages}"
    # P2 fix: The warning should be emitted only once, not per path.
    assert (
        len(fallback_warnings) == 1
    ), f"Expected exactly 1 fallback warning but got {len(fallback_warnings)}"


def test_scenario_data_and_metrics_overrides_merge_into_base_config() -> None:
    """Scenario-level risk-free overrides should reach the runner config."""
    scenario = load_scenario("cost_regime_example")
    scenario.monte_carlo.n_paths = 10
    scenario.strategy_set = {"curated": [StrategyVariant(name="StrategyA")]}
    scenario.costs = None

    # Do NOT pass base_config — let the runner load it from the scenario's
    # base_config path. The scenario YAML pins both the fallback source and the
    # explicit CASH-injection gate.
    runner = MonteCarloRunner(
        scenario,
        price_history=_price_history(),
    )

    # The merged base config should now have the override applied.
    assert (
        runner.base_config["data"]["allow_risk_free_fallback"] is True
    ), "Scenario-level data.allow_risk_free_fallback should override defaults"
    assert runner.base_config["metrics"]["rf_override_enabled"] is True
    assert abs(runner.base_config["metrics"]["rf_rate_annual"] - 0.03) < 1e-12
    frequency = str(runner.base_config["data"].get("frequency", "M"))
    expected_periodic_rf = (1.0 + 0.03) ** (
        1.0 / float(periods_per_year_from_code(frequency))
    ) - 1.0
    returns = runner._apply_cash_handling(
        pd.DataFrame({"AssetA": [0.01, 0.02]}, index=_price_history().index[:2])
    )
    assert "CASH" in returns.columns
    assert returns["CASH"].tolist() == [expected_periodic_rf, expected_periodic_rf]


def _real_net_cost_run(
    bps: float,
    *,
    jobs: int = 1,
    base_bps: float = 0.0,
    monthly_cost: float = 0.0,
    multi_period: bool = False,
    custom_weights: bool = False,
):
    scenario = MonteCarloScenario(
        name="net_cost_accounting",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 2,
            "horizon_years": 2.0,
            "frequency": "M",
            "seed": 312,
            "jobs": jobs,
        },
        strategy_set={"curated": [StrategyVariant(name="NetCostStrategy")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        costs={
            "kind": "regime_stochastic",
            "default_regime": "calm",
            "calm": {"trade_cost_bps": {"kind": "fixed", "value": bps}, "slippage_multiplier": 2.0},
        },
    )
    config = _base_config()
    config["portfolio"]["cost_model"] = {"per_trade_bps": base_bps, "half_spread_bps": base_bps}
    config["run"]["monthly_cost"] = monthly_cost
    history = _price_history()
    if multi_period:
        config["multi_period"] = {"frequency": "M", "in_sample_len": 3, "out_sample_len": 3}
    if custom_weights:
        config["portfolio"]["custom_weights"] = {"AssetA": 80.0, "AssetB": 20.0}
        config["data"]["risk_free_column"] = "RF"
        history["RF"] = 100.0
        history["AssetB"] = 100.0 * np.cumprod(
            1.0 + np.resize([0.03, -0.01, 0.02, -0.02], len(history))
        )
    result = MonteCarloRunner(scenario, base_config=config, price_history=history).run(jobs=jobs)
    assert not result.errors, result.errors
    assert len(result.evaluations) == 2
    assert len(result.results_frame) == 2
    assert not result.metadata["nav_paths"].empty
    return result


def _real_net_cost_multi_period_two_rebalances(bps: float):
    """Multi-period rank path with two distinct rebalance debits on every simulated path."""
    scenario = MonteCarloScenario(
        name="net_cost_two_rebalance_multi_period",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 2,
            "horizon_years": 2.0,
            "frequency": "M",
            "seed": 42,
            "jobs": 1,
        },
        strategy_set={"curated": [StrategyVariant(name="NetCostStrategy")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        costs={
            "kind": "regime_stochastic",
            "default_regime": "calm",
            "calm": {"trade_cost_bps": {"kind": "fixed", "value": bps}, "slippage_multiplier": 2.0},
        },
    )
    config = _base_config()
    config["multi_period"] = {
        "frequency": "M",
        "in_sample_len": 3,
        "out_sample_len": 3,
        "min_funds": 1,
        "max_funds": 2,
    }
    config["portfolio"].update(
        {
            "policy": "threshold_hold",
            "selection_mode": "rank",
            "rank": {
                "inclusion_approach": "top_n",
                "n": 1,
                "score_by": "annual_return",
                "transform": "zscore",
            },
            "constraints": {
                "long_only": True,
                "max_weight": 1.0,
                "max_active_positions": 1,
                "min_weight_strikes": 0,
            },
            "rebalance_freq": "M",
        }
    )
    config["data"]["risk_free_column"] = "RF"
    history = _price_history()
    history["RF"] = 100.0
    rets_a = np.resize([0.02, 0.02, -0.05, -0.05], len(history))
    rets_b = np.resize([-0.05, -0.05, 0.08, 0.08], len(history))
    history["AssetA"] = 100.0 * np.cumprod(1.0 + rets_a)
    history["AssetB"] = 100.0 * np.cumprod(1.0 + rets_b)
    result = MonteCarloRunner(scenario, base_config=config, price_history=history).run(jobs=1)
    assert not result.errors, result.errors
    assert len(result.evaluations) == 2
    return result


def test_runner_net_nav_falls_with_costs() -> None:
    free = _real_net_cost_run(0.0, custom_weights=True)
    costly = _real_net_cost_run(100.0, custom_weights=True)
    bps = 100.0
    slippage = 2.0
    for gross, net in zip(free.evaluations, costly.evaluations, strict=True):
        assert gross.path_hash == net.path_hash
        assert net.nav_series is not None and gross.nav_series is not None
        costs = net.diagnostic["costs"]
        gross_ret = float(costs["gross_returns"].iloc[0])
        net_ret = float(costs["net_returns"].iloc[0])
        opening_debit = float(costs["applied_debits"].iloc[0])
        expected_debit = float(costs["turnover"].iloc[0]) * (bps / 10000.0) * slippage
        assert opening_debit == pytest.approx(expected_debit)
        assert net_ret == pytest.approx(gross_ret - opening_debit)
        assert opening_debit > 0.0
        assert net.metrics["cagr"] < gross.metrics["cagr"]
        assert net.metrics["sharpe"] != gross.metrics["sharpe"]
        assert net.metrics["total_cost_drag"] > 0.0


def test_opening_cost_lowers_terminal_wealth() -> None:
    """Opening trade costs hit the first net return; terminal wealth scales by that factor only."""
    free = _real_net_cost_run(0.0, custom_weights=True)
    costly = _real_net_cost_run(100.0, custom_weights=True)
    for free_eval, costly_eval in zip(free.evaluations, costly.evaluations, strict=True):
        assert free_eval.path_hash == costly_eval.path_hash
        costs = costly_eval.diagnostic["costs"]
        gross_first = float(costs["gross_returns"].iloc[0])
        net_first = float(costs["net_returns"].iloc[0])
        opening_debit = float(costs["applied_debits"].iloc[0])
        assert opening_debit > 0.0
        assert net_first == pytest.approx(gross_first - opening_debit)
        wealth_free = float(free_eval.metrics["terminal_wealth"])
        wealth_costly = float(costly_eval.metrics["terminal_wealth"])
        assert wealth_costly < wealth_free
        assert wealth_costly == pytest.approx(wealth_free * (1.0 + net_first) / (1.0 + gross_first))


def _regime_proxy_price_history() -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    proxy_levels = np.array(
        [
            100,
            102,
            101,
            99,
            98,
            97,
            96,
            95,
            94,
            93,
            92,
            91,
            90,
            89,
            88,
            87,
            86,
            85,
            84,
            83,
            82,
            81,
            80,
            79,
        ],
        dtype=float,
    )
    asset_levels = 100.0 * np.cumprod(1.0 + np.resize([0.01, -0.005, 0.02, -0.01], len(dates)))
    return pd.DataFrame({"AssetA": asset_levels, "RegimeProxy": proxy_levels}, index=dates)


def _regime_mapped_cost_run(*, jobs: int = 1):
    scenario = MonteCarloScenario(
        name="regime_cost_mapping",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 2,
            "horizon_years": 2.0,
            "frequency": "M",
            "seed": 312,
            "jobs": jobs,
        },
        strategy_set={"curated": [StrategyVariant(name="RegimeCostStrategy")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        costs={
            "kind": "regime_stochastic",
            "default_regime": "calm",
            "calm": {
                "trade_cost_bps": {"kind": "fixed", "value": 5.0},
                "slippage_multiplier": 1.0,
            },
            "stress": {
                "trade_cost_bps": {"kind": "fixed", "value": 100.0},
                "slippage_multiplier": 2.0,
            },
        },
    )
    config = _base_config()
    config["regime"] = {
        "enabled": True,
        "proxy": "RegimeProxy",
        "method": "rolling_return",
        "lookback": 2,
        "smoothing": 1,
        "threshold": 0.0,
        "neutral_band": 0.0,
        "min_observations": 1,
    }
    return MonteCarloRunner(
        scenario,
        base_config=config,
        price_history=_regime_proxy_price_history(),
    ).run(jobs=jobs)


def test_resolve_regime_labels_maps_production_labels_to_cost_regimes() -> None:
    scenario = MonteCarloScenario(
        name="regime_label_map",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 1,
            "horizon_years": 1,
            "frequency": "M",
            "seed": 1,
        },
        strategy_set={"curated": [StrategyVariant(name="RegimeCostStrategy")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        costs={
            "kind": "regime_stochastic",
            "default_regime": "calm",
            "calm": {
                "trade_cost_bps": {"kind": "fixed", "value": 5.0},
                "slippage_multiplier": 1.0,
            },
            "stress": {
                "trade_cost_bps": {"kind": "fixed", "value": 100.0},
                "slippage_multiplier": 2.0,
            },
        },
    )
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=_price_history())
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    labels = pd.Series(["Risk-On", "Risk-Off", "calm"], index=dates, dtype="string")
    run_result = type("RunStub", (), {"details": {"regime_labels_out": labels}})()
    mapped = runner._resolve_regime_labels(run_result, dates)
    assert mapped is not None
    assert mapped.tolist() == ["calm", "stress", "calm"]


def test_real_runner_maps_risk_off_to_stress_costs() -> None:
    for jobs in (1, 2):
        result = _regime_mapped_cost_run(jobs=jobs)
        assert not result.errors, result.errors
        for evaluation in result.evaluations:
            costs = evaluation.diagnostic["costs"]
            regimes = costs["regimes"].astype("string")
            cost_bps = pd.to_numeric(costs["cost_bps"], errors="coerce")
            slippage = pd.to_numeric(costs["slippage_multiplier"], errors="coerce")
            assert set(regimes.unique()) <= {"calm", "stress"}
            assert {5.0, 100.0}.issubset(set(cost_bps.unique()))
            assert {1.0, 2.0}.issubset(set(slippage.unique()))
            calm_mask = regimes == "calm"
            stress_mask = regimes == "stress"
            assert (cost_bps[calm_mask] == 5.0).all()
            assert (slippage[calm_mask] == 1.0).all()
            assert (cost_bps[stress_mask] == 100.0).all()
            assert (slippage[stress_mask] == 2.0).all()
            expected = costs["turnover"] * cost_bps / 10000.0 * slippage
            pd.testing.assert_series_equal(costs["transaction_costs"], expected)

    serial = _regime_mapped_cost_run(jobs=1)
    parallel = _regime_mapped_cost_run(jobs=2)
    pd.testing.assert_frame_equal(
        serial.results_frame.sort_values(["path_id", "strategy"]).reset_index(drop=True),
        parallel.results_frame.sort_values(["path_id", "strategy"]).reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        serial.metadata["nav_paths"].sort_index(axis=1),
        parallel.metadata["nav_paths"].sort_index(axis=1),
    )


def test_cost_debits_reconcile_to_turnover() -> None:
    result = _real_net_cost_run(100.0)
    for evaluation in result.evaluations:
        costs = evaluation.diagnostic["costs"]
        expected = costs["turnover"] * costs["cost_bps"] / 10000.0 * costs["slippage_multiplier"]
        pd.testing.assert_series_equal(costs["transaction_costs"], expected)
        assert float(expected.sum()) == pytest.approx(evaluation.metrics["total_cost_drag"])
        net_returns = costs["gross_returns"] - expected
        pd.testing.assert_series_equal(costs["net_returns"], net_returns)
        nav_index = pd.DatetimeIndex(net_returns.index)
        nav = (1.0 + net_returns).cumprod()
        opening = MonteCarloRunner._nav_opening_timestamp(nav_index)
        nav = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([opening])), nav])
        nav.name = "NAV"
        pd.testing.assert_series_equal(evaluation.nav_series, nav)
        assert evaluation.metrics["cagr"] == pytest.approx(
            float((1.0 + net_returns).prod() ** (12.0 / len(net_returns)) - 1.0)
        )
    for index, evaluation in enumerate(result.evaluations):
        pd.testing.assert_series_equal(
            result.metadata["nav_paths"].iloc[:, index], evaluation.nav_series, check_names=False
        )


def test_net_nav_costs_replace_base_trading_costs_once() -> None:
    plain = _real_net_cost_run(100.0)
    for configured in [
        _real_net_cost_run(100.0, base_bps=37.0),
        _real_net_cost_run(100.0, monthly_cost=0.007),
    ]:
        pd.testing.assert_frame_equal(plain.results_frame, configured.results_frame)
        for left, right in zip(plain.evaluations, configured.evaluations, strict=True):
            pd.testing.assert_series_equal(left.nav_series, right.nav_series)


class _SignalingLock:
    """Wrap a lock to release a blocked initializer once contention occurs."""

    def __init__(self, lock: Any, on_contended: threading.Event) -> None:
        self._lock = lock
        self._on_contended = on_contended

    def __enter__(self) -> bool:
        if self._lock.locked():
            self._on_contended.set()
        return bool(self._lock.acquire())

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._lock.release()


def test_cold_cost_process_initialization_is_atomic_across_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = MonteCarloScenario(
        name="cold_cost_process_atomicity",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 2,
            "horizon_years": 2.0,
            "frequency": "M",
            "seed": 312,
            "jobs": 2,
        },
        strategy_set={"curated": [StrategyVariant(name="NetCostStrategy")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        costs={
            "kind": "regime_stochastic",
            "default_regime": "calm",
            "calm": {
                "trade_cost_bps": {"kind": "fixed", "value": 100.0},
                "slippage_multiplier": 2.0,
            },
        },
    )
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=_price_history())

    real_from_config = CostProcess.from_config
    first_entered = threading.Event()
    release_first = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def controlled_from_config(config: Any) -> CostProcess | None:
        nonlocal calls
        with calls_lock:
            calls += 1
            call_index = calls
        if call_index == 1:
            first_entered.set()
            assert release_first.wait(timeout=5.0)
        else:
            release_first.set()
        return real_from_config(config)

    monkeypatch.setattr(CostProcess, "from_config", staticmethod(controlled_from_config))

    real_lock = getattr(runner, "_cost_process_lock", None)
    if real_lock is not None:
        monkeypatch.setattr(runner, "_cost_process_lock", _SignalingLock(real_lock, release_first))

    results: list[CostProcess | None] = [None, None]
    errors: list[BaseException] = []

    def first_worker() -> None:
        try:
            results[0] = runner._get_cost_process()
        except BaseException as exc:  # pragma: no cover - failure capture
            errors.append(exc)
            release_first.set()

    def second_worker() -> None:
        assert first_entered.wait(timeout=5.0)
        try:
            results[1] = runner._get_cost_process()
        except BaseException as exc:  # pragma: no cover - failure capture
            errors.append(exc)
        finally:
            release_first.set()

    t1 = threading.Thread(target=first_worker)
    t2 = threading.Thread(target=second_worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert not errors, errors
    assert calls == 1
    assert results[0] is not None
    assert results[1] is results[0]


def test_cold_cost_process_parser_failure_surfaces_from_every_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid_scenario = MonteCarloScenario(
        name="invalid_cost_process_not_cached",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 2,
            "horizon_years": 2.0,
            "frequency": "M",
            "seed": 312,
            "jobs": 2,
        },
        strategy_set={"curated": [StrategyVariant(name="NetCostStrategy")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        costs={"kind": "regime_stochastic", "calm": 5},
    )
    invalid_runner = MonteCarloRunner(
        invalid_scenario, base_config=_base_config(), price_history=_price_history()
    )
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    context = runner_module._PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=pd.DataFrame({"AssetA": [0.01, 0.02, 0.03]}, index=dates),
        score_frame=pd.DataFrame(),
        path_hash="invalid-costs",
        seed=1,
    )
    run_stub = type(
        "RunStub",
        (),
        {
            "details": {
                "out_sample_scaled": pd.DataFrame({"AssetA": [0.01, 0.02, 0.03]}, index=dates),
                "regime_labels_out": pd.Series(
                    ["Risk-On", "Risk-Off", "calm"], index=dates, dtype="string"
                ),
            }
        },
    )()
    strategy = StrategyVariant(name="NetCostStrategy")
    with pytest.raises(ValueError, match="regime mapping"):
        invalid_runner._evaluate_strategy(strategy, context)
    assert invalid_runner._cost_process_init is False
    with pytest.raises(ValueError, match="regime mapping"):
        invalid_runner._maybe_sample_costs(run_stub, context, strategy)
    assert invalid_runner._cost_process_init is False
    with pytest.raises(ValueError, match="regime mapping"):
        invalid_runner._resolve_regime_labels(run_stub, dates)
    assert invalid_runner._cost_process_init is False

    # Any non-mapping costs value (including falsy values like []) mutated onto
    # a scenario must surface ValueError rather than being cached as None.
    for invalid_costs in ("invalid_costs_shape", []):
        mutated_runner = MonteCarloRunner(
            invalid_scenario, base_config=_base_config(), price_history=_price_history()
        )
        mutated_runner.scenario.costs = invalid_costs  # type: ignore[assignment]
        try:
            with pytest.raises(ValueError, match="must be a mapping"):
                mutated_runner._get_cost_process()
            assert mutated_runner._cost_process_init is False
        finally:
            mutated_runner.scenario.costs = {"kind": "regime_stochastic", "calm": 5}

    # Valid disabled cost configs remain accepted and cache None.
    for disabled_costs in (None, {}, {"enabled": False}):
        disabled_runner = MonteCarloRunner(
            invalid_scenario, base_config=_base_config(), price_history=_price_history()
        )
        disabled_runner.scenario.costs = disabled_costs  # type: ignore[assignment]
        try:
            assert disabled_runner._get_cost_process() is None
            assert disabled_runner._cost_process_init is True
        finally:
            disabled_runner.scenario.costs = {"kind": "regime_stochastic", "calm": 5}

    # Concurrent cold-start callers must both receive ValueError (never cached None).
    concurrent_runner = MonteCarloRunner(
        invalid_scenario, base_config=_base_config(), price_history=_price_history()
    )
    real_from_config = CostProcess.from_config
    first_entered = threading.Event()
    release_first = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def failing_from_config(config: Any) -> CostProcess | None:
        nonlocal calls
        with calls_lock:
            calls += 1
            call_index = calls
        if call_index == 1:
            first_entered.set()
            assert release_first.wait(timeout=5.0)
        else:
            release_first.set()
        return real_from_config(config)

    monkeypatch.setattr(CostProcess, "from_config", staticmethod(failing_from_config))

    real_lock = getattr(concurrent_runner, "_cost_process_lock", None)
    if real_lock is not None:
        monkeypatch.setattr(
            concurrent_runner, "_cost_process_lock", _SignalingLock(real_lock, release_first)
        )

    caught: list[BaseException | None] = [None, None]
    returned: list[object] = [object(), object()]

    def first_worker() -> None:
        try:
            returned[0] = concurrent_runner._get_cost_process()
        except BaseException as exc:
            caught[0] = exc
        finally:
            release_first.set()

    def second_worker() -> None:
        assert first_entered.wait(timeout=5.0)
        try:
            returned[1] = concurrent_runner._get_cost_process()
        except BaseException as exc:
            caught[1] = exc
        finally:
            release_first.set()

    t1 = threading.Thread(target=first_worker)
    t2 = threading.Thread(target=second_worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert isinstance(caught[0], ValueError)
    assert isinstance(caught[1], ValueError)
    assert "regime mapping" in str(caught[0])
    assert "regime mapping" in str(caught[1])
    assert concurrent_runner._cost_process_init is False

    # Full serial and parallel runs must fail every path consistently instead of
    # letting subsequent paths silently succeed with a cached None cost process.
    monkeypatch.undo()
    for jobs in (1, 2):
        run_runner = MonteCarloRunner(
            invalid_scenario, base_config=_base_config(), price_history=_price_history()
        )
        result = run_runner.run(jobs=jobs)
        assert len(result.evaluations) == 0
        assert len(result.errors) == 2
        assert all(err.error_type == "ValueError" for err in result.errors)
        assert all("regime mapping" in err.message for err in result.errors)


def test_net_nav_costs_are_identical_in_serial_and_parallel() -> None:
    serial = _real_net_cost_run(100.0, jobs=1)
    parallel = _real_net_cost_run(100.0, jobs=2)
    serial_with_base_costs = _real_net_cost_run(100.0, jobs=1, base_bps=37.0, monthly_cost=0.007)
    parallel_with_base_costs = _real_net_cost_run(100.0, jobs=2, base_bps=37.0, monthly_cost=0.007)
    serial_evals = sorted(serial.evaluations, key=lambda item: (item.path_id, item.strategy_name))
    for candidate in (parallel, serial_with_base_costs, parallel_with_base_costs):
        pd.testing.assert_frame_equal(
            serial.results_frame.sort_values(["path_id", "strategy"]).reset_index(drop=True),
            candidate.results_frame.sort_values(["path_id", "strategy"]).reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            serial.metadata["nav_paths"].sort_index(axis=1),
            candidate.metadata["nav_paths"].sort_index(axis=1),
        )
        candidate_evals = sorted(
            candidate.evaluations, key=lambda item: (item.path_id, item.strategy_name)
        )
        for left, right in zip(serial_evals, candidate_evals, strict=True):
            pd.testing.assert_series_equal(left.nav_series, right.nav_series)
            left_costs = left.diagnostic["costs"]
            right_costs = right.diagnostic["costs"]
            pd.testing.assert_series_equal(
                left_costs["gross_returns"], right_costs["gross_returns"]
            )
            pd.testing.assert_series_equal(left_costs["net_returns"], right_costs["net_returns"])
            pd.testing.assert_series_equal(
                left_costs["transaction_costs"], right_costs["transaction_costs"]
            )
            pd.testing.assert_series_equal(
                left_costs["applied_debits"], right_costs["applied_debits"]
            )
            assert bool((left_costs["applied_debits"] > 0.0).any())
            assert left_costs["total_cost_drag"] == pytest.approx(right_costs["total_cost_drag"])


def test_seeded_stochastic_costs_are_deterministic_across_worker_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _build_runner(*, seed: int, jobs: int) -> MonteCarloRunner:
        scenario = MonteCarloScenario(
            name="seeded_stochastic_costs",
            base_config="config/defaults.yml",
            monte_carlo={
                "mode": "mixture",
                "n_paths": 2,
                "horizon_years": 2.0,
                "frequency": "M",
                "seed": seed,
                "jobs": jobs,
            },
            strategy_set={"curated": [StrategyVariant(name="NetCostStrategy")]},
            return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
            costs={
                "kind": "regime_stochastic",
                "default_regime": "calm",
                "calm": {
                    "trade_cost_bps": {"kind": "lognormal", "mean": 100.0, "sigma": 0.35},
                    "slippage_multiplier": 2.0,
                },
            },
        )
        config = _base_config()
        config["portfolio"]["cost_model"] = {"per_trade_bps": 37.0, "half_spread_bps": 37.0}
        config["run"]["monthly_cost"] = 0.007
        return MonteCarloRunner(scenario, base_config=config, price_history=_price_history())

    serial_a = _build_runner(seed=312, jobs=1).run(jobs=1)
    serial_b = _build_runner(seed=312, jobs=1).run(jobs=1)
    other_seed = _build_runner(seed=313, jobs=1).run(jobs=1)
    assert not serial_a.errors and not serial_b.errors and not other_seed.errors

    # Force cold-start contention across worker threads during a real seeded parallel run.
    parallel_runner = _build_runner(seed=312, jobs=2)
    real_from_config = CostProcess.from_config
    release_first = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def contended_from_config(config: Any) -> CostProcess | None:
        nonlocal calls
        with calls_lock:
            calls += 1
            call_index = calls
        if call_index == 1:
            assert release_first.wait(timeout=5.0)
        else:
            release_first.set()
        return real_from_config(config)

    monkeypatch.setattr(CostProcess, "from_config", staticmethod(contended_from_config))
    real_lock = getattr(parallel_runner, "_cost_process_lock", None)
    if real_lock is not None:
        monkeypatch.setattr(
            parallel_runner, "_cost_process_lock", _SignalingLock(real_lock, release_first)
        )
    else:
        release_first.set()

    parallel = parallel_runner.run(jobs=2)
    assert not parallel.errors, parallel.errors
    if real_lock is not None:
        assert release_first.is_set()
    assert calls == 1

    serial_evals = sorted(serial_a.evaluations, key=lambda item: (item.path_id, item.strategy_name))
    for candidate in (serial_b, parallel):
        pd.testing.assert_frame_equal(
            serial_a.results_frame.sort_values(["path_id", "strategy"]).reset_index(drop=True),
            candidate.results_frame.sort_values(["path_id", "strategy"]).reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            serial_a.metadata["nav_paths"].sort_index(axis=1),
            candidate.metadata["nav_paths"].sort_index(axis=1),
        )
        candidate_evals = sorted(
            candidate.evaluations, key=lambda item: (item.path_id, item.strategy_name)
        )
        for left, right in zip(serial_evals, candidate_evals, strict=True):
            pd.testing.assert_series_equal(left.nav_series, right.nav_series)
            left_costs = left.diagnostic["costs"]
            right_costs = right.diagnostic["costs"]
            pd.testing.assert_series_equal(left_costs["cost_bps"], right_costs["cost_bps"])
            pd.testing.assert_series_equal(
                left_costs["gross_returns"], right_costs["gross_returns"]
            )
            pd.testing.assert_series_equal(left_costs["net_returns"], right_costs["net_returns"])
            pd.testing.assert_series_equal(
                left_costs["transaction_costs"], right_costs["transaction_costs"]
            )
            pd.testing.assert_series_equal(
                left_costs["applied_debits"], right_costs["applied_debits"]
            )

    # Confirm stochastic cost sampling actually drew non-constant, seed-dependent bps.
    first_bps = serial_evals[0].diagnostic["costs"]["cost_bps"]
    other_evals = sorted(
        other_seed.evaluations, key=lambda item: (item.path_id, item.strategy_name)
    )
    other_bps = other_evals[0].diagnostic["costs"]["cost_bps"]
    assert first_bps.nunique() > 1
    assert not np.allclose(first_bps.to_numpy(), other_bps.to_numpy())


def test_single_period_opening_turnover_zero_cost_preserves_gross() -> None:
    """Zero scenario bps must leave gross and net identical across single-period OOS."""
    result = _real_net_cost_run(0.0, custom_weights=True)
    for evaluation in result.evaluations:
        costs = evaluation.diagnostic["costs"]
        turnover = costs["turnover"].astype(float)
        debits = costs["transaction_costs"].astype(float)
        assert turnover.iloc[0] > 0.0
        assert (turnover.iloc[1:] == 0.0).all()
        assert (debits == 0.0).all()
        pd.testing.assert_series_equal(costs["gross_returns"], costs["net_returns"])


def test_single_period_opening_turnover_debits_independent_dates_only() -> None:
    """Opening allocation turnover must debit once on the first OOS return date."""
    result = _real_net_cost_run(100.0, custom_weights=True)
    bps = 100.0
    slippage = 2.0
    for evaluation in result.evaluations:
        costs = evaluation.diagnostic["costs"]
        turnover = costs["turnover"].astype(float)
        debits = costs["transaction_costs"].astype(float)
        applied = costs["applied_debits"].astype(float)
        assert len(turnover) >= 3
        assert turnover.iloc[0] > 0.0
        assert (turnover.iloc[1:] == 0.0).all()
        # Each OOS date's debit depends only on that date's turnover (no rebilling).
        for date, t_over, debit in zip(turnover.index, turnover, debits, strict=True):
            expected = float(t_over) * (bps / 10000.0) * slippage
            assert debit == pytest.approx(expected), date
        assert (debits.iloc[1:] == 0.0).all()
        pd.testing.assert_series_equal(applied, debits)
        assert debits.sum() == pytest.approx(evaluation.metrics["total_cost_drag"])


def test_opening_turnover_controls_preserve_gross_zero_cost_and_multiperiod_paths() -> None:
    """Named controls: gross/net identity at zero bps, one debit per single-period path, two MC paths in MP."""
    zero_cost = _real_net_cost_run(0.0, custom_weights=True)
    for evaluation in zero_cost.evaluations:
        costs = evaluation.diagnostic["costs"]
        debits = costs["transaction_costs"].astype(float)
        assert (debits == 0.0).all()
        pd.testing.assert_series_equal(costs["gross_returns"], costs["net_returns"])

    single_period = _real_net_cost_run(100.0, custom_weights=True)
    for evaluation in single_period.evaluations:
        costs = evaluation.diagnostic["costs"]
        gross = costs["gross_returns"].astype(float)
        debits = costs["applied_debits"].astype(float)
        turnover = costs["turnover"].astype(float)
        assert turnover.iloc[0] > 0.0
        assert (turnover.iloc[1:] == 0.0).all()
        assert (debits.iloc[1:] == 0.0).all()
        pd.testing.assert_series_equal(costs["net_returns"], gross - debits)

    multi_period = _real_net_cost_multi_period_two_rebalances(100.0)
    bps = 100.0
    slippage = 2.0
    assert len(multi_period.evaluations) == 2
    for evaluation in multi_period.evaluations:
        costs = evaluation.diagnostic["costs"]
        gross = costs["gross_returns"].astype(float)
        debits = costs["applied_debits"].astype(float)
        turnover = costs["turnover"].astype(float)
        assert debits.index.equals(gross.index)
        assert len(gross) > len(costs["transaction_costs"])
        rebalance_dates = turnover.index[turnover.fillna(0.0) > 0.0]
        assert len(rebalance_dates) == 2
        assert (turnover.fillna(0.0) > 0.0).sum() == 2
        assert (debits != 0.0).sum() == 2
        for date in rebalance_dates:
            expected = float(turnover.loc[date]) * (bps / 10000.0) * slippage
            assert float(debits.loc[date]) == pytest.approx(expected), date
        zero_debit_mask = debits == 0.0
        assert zero_debit_mask.any()
        assert (turnover[zero_debit_mask].fillna(0.0) == 0.0).all()
        pd.testing.assert_series_equal(costs["net_returns"], gross - debits)


def test_single_period_opening_turnover_named_regression_fails_when_rebilled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate-break guard: rebilling opening turnover on every OOS date must fail."""

    original_resolve = MonteCarloRunner._resolve_turnover_series

    def _rebilling_turnover(self, run_result: Any, out_index: pd.Index | None):
        turnover = original_resolve(self, run_result, out_index)
        if out_index is None or len(out_index) <= 1:
            return turnover
        opening = None
        if isinstance(turnover, pd.Series):
            opening = float(turnover.fillna(0.0).max())
        if opening is None or opening <= 0.0:
            details = getattr(run_result, "details", None)
            if isinstance(details, Mapping):
                risk_diag = details.get("risk_diagnostics")
                if isinstance(risk_diag, Mapping):
                    candidate = risk_diag.get("turnover_value")
                    if isinstance(candidate, (int, float)) and float(candidate) > 0.0:
                        opening = float(candidate)
        if opening is not None and opening > 0.0:
            return pd.Series(opening, index=out_index, name="turnover")
        return turnover

    monkeypatch.setattr(MonteCarloRunner, "_resolve_turnover_series", _rebilling_turnover)
    result = _real_net_cost_run(100.0, custom_weights=True)
    with pytest.raises(AssertionError):
        for evaluation in result.evaluations:
            costs = evaluation.diagnostic["costs"]
            turnover = costs["turnover"].astype(float)
            assert (turnover.iloc[1:] == 0.0).all()
            debits = costs["transaction_costs"].astype(float)
            assert (debits.iloc[1:] == 0.0).all()


@pytest.mark.parametrize("multi_period", [False, True])
def test_net_nav_preserves_actual_weighted_returns_between_rebalances(monkeypatch, multi_period):
    actual_runs = []
    real_run = runner_module.run_simulation

    def capture_real_run(*args, **kwargs):
        result = real_run(*args, **kwargs)
        actual_runs.append(result)
        return result

    monkeypatch.setattr(runner_module, "run_simulation", capture_real_run)
    result = _real_net_cost_run(100.0, multi_period=multi_period, custom_weights=True)
    assert len(actual_runs) == 2
    for evaluation, actual in zip(result.evaluations, actual_runs, strict=True):
        expected_gross = (
            actual.portfolio if multi_period else actual.details["portfolio_user_weight"]
        )
        costs = evaluation.diagnostic["costs"]
        pd.testing.assert_series_equal(costs["gross_returns"], expected_gross)
        debits = costs["applied_debits"]
        assert debits.index.equals(expected_gross.index)
        assert debits.sum() == pytest.approx(evaluation.metrics["total_cost_drag"])
        if multi_period:
            assert len(expected_gross) > len(costs["transaction_costs"])
            assert (debits == 0).any()
            pd.testing.assert_series_equal(
                costs["net_returns"][debits == 0], expected_gross[debits == 0]
            )
        else:
            # Issue #6442: Monte Carlo actual.portfolio now matches portfolio_user_weight after the
            # Results selection fix; np.allclose negation targets details["portfolio_equal_weight"]
            # intentionally (user weight must differ from equal-weight fallback).
            pd.testing.assert_series_equal(actual.portfolio, expected_gross)
            assert not np.allclose(
                expected_gross,
                actual.details["portfolio_equal_weight"].reindex(expected_gross.index),
            )
        net = expected_gross - debits
        pd.testing.assert_series_equal(costs["net_returns"], net)
        expected_nav = (1.0 + net).cumprod()
        nav_index = pd.DatetimeIndex(net.index)
        opening = MonteCarloRunner._nav_opening_timestamp(nav_index)
        expected_nav = pd.concat(
            [pd.Series([1.0], index=pd.DatetimeIndex([opening])), expected_nav]
        )
        pd.testing.assert_series_equal(evaluation.nav_series, expected_nav.rename("NAV"))
        assert evaluation.metrics["cagr"] == pytest.approx(
            float((1 + net).prod() ** (12 / len(net)) - 1)
        )
