from __future__ import annotations

import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest

import trend_analysis.monte_carlo.folds as folds_module
import trend_analysis.monte_carlo.runner as runner_module
from trend_analysis.api import RunResult
from trend_analysis.monte_carlo.config import RiskFreeResolution
from trend_analysis.monte_carlo.costs import CostProcessOutput
from trend_analysis.monte_carlo.results import (
    MonteCarloPathError,
    MonteCarloResults,
    StrategyEvaluation,
    build_results_frame,
)
from trend_analysis.monte_carlo.runner import MonteCarloRunner
from trend_analysis.monte_carlo.scenario import MonteCarloScenario
from trend_analysis.monte_carlo.strategy import StrategyVariant


def test_utc_output_timestamp_uses_aware_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    requested_timezones: list[object] = []

    class FixedDatetime:
        @classmethod
        def now(cls, tz: object) -> datetime:
            requested_timezones.append(tz)
            return datetime(2026, 8, 22, 7, 3, 4, tzinfo=timezone.utc)

    monkeypatch.setattr(runner_module, "datetime", FixedDatetime)

    assert runner_module._utc_output_timestamp() == "20260822-070304"
    assert requested_timezones == [timezone.utc]


def _price_history() -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=48, freq="ME")
    base = np.linspace(100.0, 140.0, len(dates))
    prices = pd.DataFrame(
        {
            "AssetA": base,
            "AssetB": base * 1.05,
        },
        index=dates,
    )
    return prices


def _daily_price_history() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", "2020-03-31", freq="D")
    base = np.linspace(100.0, 115.0, len(dates))
    prices = pd.DataFrame(
        {
            "AssetA": base,
            "AssetB": base * 1.02,
        },
        index=dates,
    )
    return prices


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
            "cost_model": {"per_trade_bps": 0, "half_spread_bps": 0},
        },
        "benchmarks": {},
        "metrics": {"registry": ["annual_return", "volatility", "sharpe_ratio"]},
        "regime": {},
        "export": {},
        "run": {"monthly_cost": 0.0},
    }


@pytest.mark.parametrize("override_enabled", [False, True])
def test_daily_generator_preserves_monthly_evaluation_risk_free_rate(
    monkeypatch: pytest.MonkeyPatch, override_enabled: bool
) -> None:
    from trend_analysis import api

    scenario = _scenario("two_layer")
    scenario.monte_carlo.frequency = "D"
    scenario.monte_carlo.n_paths = 1
    base = _base_config()
    base["metrics"].update(rf_rate_annual=0.05, rf_override_enabled=override_enabled)
    runner = MonteCarloRunner(scenario, base_config=base, price_history=_daily_price_history())

    original = api._run_analysis_with_diagnostics
    evaluated_rates = []

    def track_rates(returns, *args, **kwargs):
        # Check real daily generator data and the rates reaching the monthly
        # analysis pipeline, while still running that pipeline unmodified.
        assert pd.to_datetime(returns["Date"]).diff().median() == pd.Timedelta(days=1)
        evaluated_rates.append((kwargs["stats_cfg"].risk_free, kwargs["risk_free_override"]))
        return original(returns, *args, **kwargs)

    monkeypatch.setattr(api, "_run_analysis_with_diagnostics", track_rates)
    result = runner.run(jobs=1)

    assert result.metadata["simulation_frequency"] == "D"
    assert result.metadata["simulation_periods"] == 252
    assert not result.errors
    assert evaluated_rates
    monthly_rate = 1.05 ** (1 / 12) - 1
    for ranking_rate, portfolio_override in evaluated_rates:
        assert ranking_rate == pytest.approx(monthly_rate)
        if override_enabled:
            assert portfolio_override == pytest.approx(monthly_rate)
        else:
            assert portfolio_override is None


def _scenario(mode: str) -> MonteCarloScenario:
    strategies = [
        StrategyVariant(name="StrategyA"),
        StrategyVariant(name="StrategyB"),
    ]
    return MonteCarloScenario(
        name="mc_test",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": mode,
            "n_paths": 5,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 123,
            "jobs": 1,
        },
        strategy_set={"curated": strategies},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
    )


def _scenario_with_folds(
    *,
    mode: str,
    folds: dict[str, Any],
    strategies: list[StrategyVariant] | None = None,
    outputs: dict[str, Any] | None = None,
    enable_fold_runs: bool | None = None,
) -> MonteCarloScenario:
    curated = strategies or [StrategyVariant(name="StrategyA")]
    extra: dict[str, Any] = {}
    if enable_fold_runs is not None:
        extra["enable_fold_runs"] = enable_fold_runs
    return MonteCarloScenario(
        name="mc_test_folds",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": mode,
            "n_paths": 2,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 123,
            "jobs": 1,
        },
        strategy_set={"curated": curated},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        folds=folds,
        outputs=outputs,
        **extra,
    )


def _sorted_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["path_id", "strategy"]).reset_index(drop=True)


_MISSING_SAMPLE_SEED = object()


def _hf_equity_ls_mixture_sampled_scenario(
    *,
    sampled_seed: int | None | object = _MISSING_SAMPLE_SEED,
) -> MonteCarloScenario:
    from trend_analysis.monte_carlo.registry import load_scenario
    from trend_analysis.monte_carlo.scenario import MonteCarloSettings

    scenario = load_scenario("hf_equity_ls_10y")
    settings = scenario.monte_carlo
    sampled: dict[str, Any] = {
        "enabled": True,
        "n_strategies": 2,
        "sampling": {
            "portfolio.max_turnover": {
                "dist": "uniform",
                "low": 0.08,
                "high": 0.25,
            }
        },
    }
    if sampled_seed is not _MISSING_SAMPLE_SEED:
        sampled["seed"] = sampled_seed

    scenario.monte_carlo = MonteCarloSettings(
        mode="mixture",
        n_paths=2,
        horizon_years=2.0,
        frequency=settings.frequency,
        seed=12345,
        jobs=1,
    )
    scenario.strategy_set = {"sampled": sampled}
    if scenario.return_model is None:
        scenario.return_model = {
            "kind": "stationary_bootstrap",
            "params": {"block_size": 3},
        }
    return scenario


def _sampled_turnover_overrides(runner: MonteCarloRunner) -> list[Mapping[str, Any]]:
    strategies = runner.resolve_strategies()
    return [variant.overrides for variant in strategies if variant.name.startswith("sampled_")]


def _mixture_results_frame(
    scenario: MonteCarloScenario, *, jobs: int, price_history: pd.DataFrame
) -> pd.DataFrame:
    runner = MonteCarloRunner(scenario, price_history=price_history)
    results = runner.run(jobs=jobs)
    assert not results.errors
    return _sorted_frame(results.results_frame)


def _mixture_metric_slice(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        col
        for col in (
            "path_id",
            "path_hash",
            "strategy",
            "total_cost_drag",
            "cagr",
            "sharpe_ratio",
            "volatility",
            "annual_return",
        )
        if col in frame.columns
    ]
    return frame[columns].reset_index(drop=True)


class _RecordingMonteCarloModel:
    def __init__(self) -> None:
        self.call_log: list[dict[str, Any]] = []

    def sample_prices(
        self,
        *,
        n_periods: int,
        n_paths: int,
        frequency: str,
        seed: int | None,
    ) -> Any:
        self.call_log.append(
            {
                "n_periods": n_periods,
                "n_paths": n_paths,
                "frequency": frequency,
                "seed": seed,
            }
        )
        index = pd.date_range("2024-01-31", periods=n_periods, freq="ME")
        columns = pd.MultiIndex.from_product(
            [range(n_paths), ["AssetA", "AssetB"]],
            names=["path", "asset"],
        )
        prices = pd.DataFrame(100.0, index=index, columns=columns)
        log_returns = pd.DataFrame(0.0, index=index, columns=columns)
        return type("PathResult", (), {"prices": prices, "log_returns": log_returns})()


def _stub_mixture_path_evaluation(
    monkeypatch: pytest.MonkeyPatch, runner: MonteCarloRunner
) -> None:
    monkeypatch.setattr(
        runner,
        "_compute_score_frame",
        lambda _returns, config_data=None: pd.DataFrame({"score": [1.0]}, index=["AssetA"]),
    )

    def _fake_evaluate_strategy(
        strategy: StrategyVariant, context: runner_module._PathContext
    ) -> StrategyEvaluation:
        return StrategyEvaluation(
            fold_id=None,
            path_id=context.path_id,
            strategy_name=strategy.name,
            metrics={"metric": 1.0},
            metric_source="stub",
            path_hash=context.path_hash,
            seed=context.seed,
        )

    monkeypatch.setattr(runner, "_evaluate_strategy", _fake_evaluate_strategy)


def _returns_with_rf() -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    return pd.DataFrame(
        {
            "Date": dates,
            "A": [0.02, 0.01, 0.03, -0.01, 0.01, 0.02],
            "B": [0.005, 0.004, 0.006, 0.004, 0.005, 0.004],
            "RF": [0.002] * len(dates),
        }
    )


def _returns_without_rf() -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    return pd.DataFrame(
        {
            "Date": dates,
            "A": [0.03, -0.02, 0.04, -0.01, 0.05, -0.02],
            "B": [0.005, 0.005, 0.005, 0.005, 0.005, 0.005],
        }
    )


def test_runner_two_layer_small_scenario() -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    updates: list[dict[str, Any]] = []

    def _callback(payload: dict[str, Any]) -> None:
        updates.append(payload)

    results = runner.run(progress_callback=_callback, jobs=1)

    assert len(results.results_frame) == 10
    assert results.summary_frame.shape[0] == 2
    assert len(updates) == 5
    assert updates[-1]["completed"] == 5
    assert updates[-1]["total"] == 5

    path_hashes = results.results_frame.groupby("path_id")["path_hash"].nunique()
    assert path_hashes.max() == 1


@pytest.mark.parametrize("mode", ["two_layer", "mixture"])
def test_runner_regime_conditioned_paths_switch_regimes(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    scenario = _scenario(mode)
    # Use the runner's existing schema; return-model schema changes are separate work.
    scenario.return_model = {
        "kind": "regime_conditioned",
        "params": {
            "regime_proxy_column": "Proxy",
            "threshold_percentile": 50,
            "lookback": 1,
            "mean_block_len": 3,
        },
    }
    dates = pd.date_range("2020-01-31", periods=48, freq="ME")
    proxy_returns = np.tile([0.001, -0.04], len(dates) // 2)
    prices = _price_history().assign(Proxy=100.0 * np.exp(np.cumsum(proxy_returns)))
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=prices)
    seen_regimes: dict[int, np.ndarray] = {}
    original = runner._evaluate_strategy

    def _record_regimes(
        strategy: StrategyVariant, context: runner_module._PathContext
    ) -> StrategyEvaluation:
        # Inspect real generated prices at the strategy boundary without replacing sampling.
        proxy = context.prices["Proxy"]
        sampled_returns = np.log(proxy / proxy.shift(1)).dropna().to_numpy()
        seen_regimes[context.path_id] = np.abs(sampled_returns) > 0.02
        return original(strategy, context)

    monkeypatch.setattr(runner, "_evaluate_strategy", _record_regimes)

    results = runner.run(jobs=1)

    assert not results.errors
    assert len(seen_regimes) == scenario.monte_carlo.n_paths
    assert all(np.any(stress[1:] != stress[:-1]) for stress in seen_regimes.values())


def test_two_layer_strategies_share_path_prices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    def _fake_run_simulation(*_args: Any, **_kwargs: Any) -> RunResult:
        metrics = pd.DataFrame({"metric": [1.0]}, index=["equal_weight"])
        return RunResult(metrics=metrics, details={}, seed=0, environment={})

    monkeypatch.setattr(runner_module, "run_simulation", _fake_run_simulation)

    seen_prices: dict[int, pd.DataFrame] = {}
    original = runner._evaluate_strategy

    def _wrapped(strategy: StrategyVariant, context: runner_module._PathContext) -> Any:
        existing = seen_prices.get(context.path_id)
        if existing is None:
            seen_prices[context.path_id] = context.prices.copy()
        else:
            pd.testing.assert_frame_equal(existing, context.prices)
        return original(strategy, context)

    monkeypatch.setattr(runner, "_evaluate_strategy", _wrapped)

    results = runner.run(jobs=1)

    path_counts = results.results_frame["path_id"].value_counts()
    assert path_counts.nunique() == 1
    assert path_counts.iloc[0] == results.results_frame["strategy"].nunique()
    assert len(seen_prices) == scenario.monte_carlo.n_paths


def test_runner_exports_aggregation_outputs(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = MonteCarloScenario(
        name="mc_export",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 42,
            "jobs": 1,
        },
        strategy_set={"curated": [StrategyVariant(name="StrategyA")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        outputs={
            "directory": str(tmp_path / "mc_out"),
            "format": "csv",
            "aggregation": {
                "quantiles": [0.1, 0.9],
                "breach": {"metric": [1.5]},
                "expected_shortfall": {"metric": 0.2},
            },
        },
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    results_frame = pd.DataFrame(
        [
            {
                "fold_id": 0,
                "path_id": 0,
                "strategy": "StrategyA",
                "metric": 1.0,
            },
            {
                "fold_id": 0,
                "path_id": 1,
                "strategy": "StrategyA",
                "metric": 2.0,
            },
        ]
    )
    results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=results_frame,
        summary_frame=pd.DataFrame(),
    )

    captured: dict[str, Any] = {}

    def _fake_export_results(
        _results: Any, output_dir: Any, *, formats: Any = None
    ) -> dict[str, Any]:
        captured["results_output_dir"] = output_dir
        captured["results_formats"] = formats
        return {}

    def _fake_export_aggregation(
        aggregation: Any, output_dir: Any, *, formats: Any = None
    ) -> dict[str, Any]:
        captured["aggregation"] = aggregation
        captured["aggregation_output_dir"] = output_dir
        captured["aggregation_formats"] = formats
        return {}

    monkeypatch.setattr(runner_module, "export_results", _fake_export_results)
    monkeypatch.setattr(runner_module, "export_aggregation_results", _fake_export_aggregation)

    runner._maybe_export(results)

    assert captured["results_output_dir"] == captured["aggregation_output_dir"]
    assert captured["results_formats"] == captured["aggregation_formats"]
    aggregation = captured["aggregation"]
    assert {"strategy", "path", "fold_id"}.issubset(set(aggregation.path_frame.columns))
    assert sorted(aggregation.quantiles_frame["quantile"].unique()) == pytest.approx([0.1, 0.9])
    assert not aggregation.breach_frame.empty
    assert not aggregation.expected_shortfall_frame.empty


def test_runner_mixture_samples_strategy_per_path() -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    results = runner.run(jobs=1)

    assert len(results.results_frame) == 5
    assert results.results_frame["strategy"].nunique() > 1
    assert results.results_frame["path_id"].nunique() == 5


def test_run_deterministic_with_fixed_seed() -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    first = _sorted_frame(runner.run(jobs=1).results_frame)
    second = _sorted_frame(runner.run(jobs=1).results_frame)
    pd.testing.assert_frame_equal(first, second)


def test_runner_uses_fold_calibration_window(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={
            "mode": "explicit",
            "fold_starts": ["2022-01-31"],
            "calibration_lookback_years": 1.0,
        },
    )
    history = _price_history()
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=history,
    )
    captured: list[dict[str, Any]] = []

    def _fake_build_price_model(
        self: MonteCarloRunner,
        history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        captured.append(
            {
                "history": history_slice.copy(),
                "calibration_start": calibration_start,
                "calibration_end": calibration_end,
            }
        )
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **_kwargs: Any) -> tuple[list[Any], list[Any]]:
        return [], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    runner.run(jobs=1)

    assert len(captured) == 1
    assert captured[0]["history"].index.min() == history.index.min()
    assert captured[0]["history"].index.max() == history.index.max()
    assert captured[0]["calibration_start"] == pd.Timestamp("2020-12-31")
    assert captured[0]["calibration_end"] == pd.Timestamp("2021-12-31")


def test_runner_uses_rolling_fold_calibration_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={
            "mode": "rolling",
            "start": "2021-03-15",
            "end": "2021-09-30",
            "step_months": 3,
            "calibration_lookback_years": 1.0,
        },
    )
    history = _price_history()
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=history,
    )
    captured: list[tuple[pd.Timestamp | None, pd.Timestamp | None]] = []

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        captured.append((calibration_start, calibration_end))
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **_kwargs: Any) -> tuple[list[Any], list[Any]]:
        return [], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    runner.run(jobs=1)

    assert captured == [
        (pd.Timestamp("2020-02-29"), pd.Timestamp("2021-02-28")),
        (pd.Timestamp("2020-05-31"), pd.Timestamp("2021-05-31")),
        (pd.Timestamp("2020-08-31"), pd.Timestamp("2021-08-31")),
    ]


def test_runner_uses_count_spaced_fold_calibration_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={
            "mode": "count_spaced",
            "start": "2021-01-31",
            "end": "2021-12-31",
            "n_folds": 2,
            "calibration_lookback_years": 1.0,
        },
    )
    history = _price_history()
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=history,
    )
    captured: list[tuple[pd.Timestamp | None, pd.Timestamp | None]] = []

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        captured.append((calibration_start, calibration_end))
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **_kwargs: Any) -> tuple[list[Any], list[Any]]:
        return [], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    runner.run(jobs=1)

    assert captured == [
        (pd.Timestamp("2020-01-31"), pd.Timestamp("2020-12-31")),
        (pd.Timestamp("2020-11-30"), pd.Timestamp("2021-11-30")),
    ]


def test_build_price_model_applies_calibration_window_after_normalization() -> None:
    scenario = _scenario("two_layer")
    history = _daily_price_history()
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=history,
    )

    model = runner._build_price_model(
        history,
        calibration_start=pd.Timestamp("2020-01-15"),
        calibration_end=pd.Timestamp("2020-03-15"),
    )

    log_returns = model.historical_log_returns
    assert log_returns.index.max() == pd.Timestamp("2020-02-29")
    assert log_returns.index.min() == pd.Timestamp("2020-02-29")


def test_build_price_model_rejects_empty_calibration_window() -> None:
    scenario = _scenario("two_layer")
    history = _daily_price_history()
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=history,
    )

    with pytest.raises(ValueError, match="fold calibration window produced no history data"):
        runner._build_price_model(
            history,
            calibration_start=pd.Timestamp("2019-01-01"),
            calibration_end=pd.Timestamp("2019-06-30"),
        )


def test_runner_respects_enable_fold_runs_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={"enabled": True, "mode": "explicit", "fold_starts": ["2022-01-31"]},
        enable_fold_runs=False,
    )
    history = _price_history()
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=history,
    )
    captured: list[pd.DataFrame] = []
    captured_calibration: list[tuple[pd.Timestamp | None, pd.Timestamp | None]] = []
    seen_fold_ids: list[int | None] = []

    def _fake_build_price_model(
        self: MonteCarloRunner,
        history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        captured.append(history_slice.copy())
        captured_calibration.append((calibration_start, calibration_end))
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        seen_fold_ids.append(kwargs.get("fold_id"))
        return [], []

    def _raise_from_config(cls: type[folds_module.FoldGenerator], _config: Any) -> Any:
        raise AssertionError("FoldGenerator.from_config should not be called when disabled")

    monkeypatch.setattr(
        folds_module.FoldGenerator,
        "from_config",
        classmethod(_raise_from_config),
    )
    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    runner.run(jobs=1)

    assert seen_fold_ids == [None]
    assert len(captured) == 1
    assert captured[0].index.min() == history.index.min()
    assert captured[0].index.max() == history.index.max()
    assert captured_calibration == [(None, None)]


def test_runner_errors_include_fold_label(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={"mode": "explicit", "fold_starts": ["2022-01-31"]},
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "_generate_path_context", _boom)

    results = runner.run(jobs=1)

    assert results.errors
    assert {error.fold_id for error in results.errors} == {1}
    assert {error.fold_label for error in results.errors} == {"2022-01"}


def test_runner_logs_fold_context_for_errors(caplog: pytest.LogCaptureFixture) -> None:
    scenario = _scenario(mode="two_layer")
    logger = logging.getLogger("trend_analysis.monte_carlo")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
        logger=logger,
    )

    with caplog.at_level(logging.ERROR, logger="trend_analysis.monte_carlo"):
        runner._log_path_error(
            3,
            "StrategyA",
            RuntimeError("boom"),
            fold_id=2,
            fold_label="2022-01",
        )

    assert any(
        "fold 2 (2022-01) path 3 strategy StrategyA" in record.message for record in caplog.records
    )


def test_runner_builds_pooled_summary_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={"mode": "explicit", "fold_starts": ["2022-01-31"]},
        outputs={"pooled_distributions": True},
    )
    history = _price_history()
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=history,
    )

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        fold_id = kwargs.get("fold_id")
        evaluation = StrategyEvaluation(
            fold_id=fold_id,
            path_id=0,
            strategy_name="StrategyA",
            metrics={"metric": 1.0},
            metric_source="unit_test",
            path_hash="hash",
            seed=0,
        )
        return [evaluation], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    results = runner.run(jobs=1)

    assert results.pooled_summary_frame is not None
    assert results.pooled_summary_frame.loc[0, "scope"] == "pooled"
    assert results.pooled_summary_frame.loc[0, "pooled_scope"] == "summary"
    assert results.pooled_distribution_frame is not None
    assert results.pooled_distribution_frame.loc[0, "scope"] == "pooled"
    assert results.pooled_distribution_frame.loc[0, "pooled_scope"] == "distribution"
    assert results.cross_fold_summary_frame is not None
    assert results.metadata.get("pooled_distributions") is True
    assert results.metadata.get("pooled_scope") == "summary+distribution"
    assert results.metadata.get("pooled_outputs") == ["summary", "distribution"]


def test_runner_builds_cross_fold_summary_without_pooled_distributions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={"mode": "explicit", "fold_starts": ["2022-01-31", "2023-01-31"]},
    )
    history = _price_history()
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=history,
    )
    seen_fold_ids: list[int] = []

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        fold_id = int(kwargs.get("fold_id") or 0)
        seen_fold_ids.append(fold_id)
        evaluation = StrategyEvaluation(
            fold_id=fold_id,
            path_id=0,
            strategy_name="StrategyA",
            metrics={"metric": 1.0 + (fold_id * 2.0)},
            metric_source="unit_test",
            path_hash=f"hash-{fold_id}",
            seed=0,
        )
        return [evaluation], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    results = runner.run(jobs=1)

    assert results.pooled_summary_frame is None
    assert results.metadata.get("pooled_distributions") is False
    assert results.metadata.get("pooled_scope") == "none"
    assert results.metadata.get("pooled_outputs") == []
    cross_fold = results.cross_fold_summary_frame
    assert cross_fold is not None
    assert cross_fold.loc[0, "scope"] == "cross_fold"
    assert pd.isna(cross_fold.loc[0, "fold_id"])
    assert cross_fold.loc[0, "folds"] == 2
    metric_values = [1.0 + (fold_id * 2.0) for fold_id in seen_fold_ids]
    assert cross_fold.loc[0, "metric_mean"] == pytest.approx(float(np.mean(metric_values)))
    assert cross_fold.loc[0, "metric_min"] == pytest.approx(float(np.min(metric_values)))
    assert cross_fold.loc[0, "metric_max"] == pytest.approx(float(np.max(metric_values)))
    assert cross_fold.loc[0, "metric_median"] == pytest.approx(float(np.median(metric_values)))


def test_runner_populates_nav_paths_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    nav_index = pd.date_range("2021-01-31", periods=3, freq="ME")

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **_kwargs: Any) -> tuple[list[Any], list[Any]]:
        evals = [
            StrategyEvaluation(
                fold_id=None,
                path_id=0,
                strategy_name="StrategyA",
                metrics={"metric": 1.0},
                metric_source="unit_test",
                path_hash="hash-0",
                seed=0,
                nav_series=pd.Series([1.0, 1.02, 1.05], index=nav_index, name="NAV"),
            ),
            StrategyEvaluation(
                fold_id=None,
                path_id=1,
                strategy_name="StrategyA",
                metrics={"metric": 2.0},
                metric_source="unit_test",
                path_hash="hash-1",
                seed=1,
                nav_series=pd.Series([1.0, 0.98, 1.01], index=nav_index, name="NAV"),
            ),
        ]
        return evals, []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    results = runner.run(jobs=1)

    nav_paths = results.metadata.get("nav_paths")
    assert isinstance(nav_paths, pd.DataFrame)
    assert not nav_paths.empty
    assert isinstance(nav_paths.index, pd.DatetimeIndex)
    assert nav_paths.index.equals(nav_index)
    assert set(nav_paths.columns) == {0, 1}
    assert nav_paths.columns.name == "path"
    assert nav_paths.loc[nav_index[-1], 0] == pytest.approx(1.05)


def test_runner_coerces_nav_paths_multiindex_asset_level() -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    columns = pd.MultiIndex.from_arrays([[0, 1], ["foo", "bar"]])
    frame = pd.DataFrame([[1.0, 1.0], [1.1, 0.9]], columns=columns)

    coerced = runner._coerce_nav_paths_columns(frame)

    assert isinstance(coerced.columns, pd.MultiIndex)
    assert coerced.columns.names == ["path", "asset"]
    assert set(coerced.columns.get_level_values("path")) == {0, 1}
    assert set(coerced.columns.get_level_values("asset")) == {"NAV"}


def test_runner_populates_nav_paths_by_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={"mode": "explicit", "fold_starts": ["2022-01-31", "2023-01-31"]},
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    nav_index = pd.date_range("2021-01-31", periods=2, freq="ME")

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        fold_id = int(kwargs.get("fold_id") or 0)
        evals = [
            StrategyEvaluation(
                fold_id=fold_id,
                path_id=0,
                strategy_name="StrategyA",
                metrics={"metric": 1.0},
                metric_source="unit_test",
                path_hash=f"hash-{fold_id}-0",
                seed=fold_id,
                nav_series=pd.Series([1.0, 1.0 + (0.01 * fold_id)], index=nav_index, name="NAV"),
            ),
            StrategyEvaluation(
                fold_id=fold_id,
                path_id=1,
                strategy_name="StrategyA",
                metrics={"metric": 1.5},
                metric_source="unit_test",
                path_hash=f"hash-{fold_id}-1",
                seed=fold_id + 1,
                nav_series=pd.Series([1.0, 1.0 + (0.02 * fold_id)], index=nav_index, name="NAV"),
            ),
        ]
        return evals, []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    results = runner.run(jobs=1)

    nav_paths_by_fold = results.metadata.get("nav_paths_by_fold")
    assert isinstance(nav_paths_by_fold, dict)
    assert set(nav_paths_by_fold) == {1, 2}
    fold_one = nav_paths_by_fold[1]
    fold_two = nav_paths_by_fold[2]
    assert isinstance(fold_one, pd.DataFrame)
    assert isinstance(fold_two, pd.DataFrame)
    assert fold_one.index.equals(nav_index)
    assert fold_two.index.equals(nav_index)
    assert fold_one.loc[nav_index[-1], 0] == pytest.approx(1.01)
    assert fold_two.loc[nav_index[-1], 0] == pytest.approx(1.02)


def test_runner_cross_fold_summary_stats_include_pooled_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={"mode": "explicit", "fold_starts": ["2022-01-31", "2023-01-31"]},
        outputs={"pooled_distributions": True},
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    seen_fold_ids: list[int] = []

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        fold_id = int(kwargs.get("fold_id") or 0)
        seen_fold_ids.append(fold_id)
        evaluation = StrategyEvaluation(
            fold_id=fold_id,
            path_id=0,
            strategy_name="StrategyA",
            metrics={"metric": 10.0 + fold_id},
            metric_source="unit_test",
            path_hash=f"hash-{fold_id}",
            seed=0,
        )
        return [evaluation], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    results = runner.run(jobs=1)

    cross_fold = results.cross_fold_summary_frame
    assert cross_fold is not None
    assert cross_fold.loc[0, "scope"] == "cross_fold"
    assert cross_fold.loc[0, "folds"] == 2
    metric_values = [10.0 + fold_id for fold_id in seen_fold_ids]
    assert cross_fold.loc[0, "metric_mean"] == pytest.approx(float(np.mean(metric_values)))
    assert cross_fold.loc[0, "metric_min"] == pytest.approx(float(np.min(metric_values)))
    assert cross_fold.loc[0, "metric_max"] == pytest.approx(float(np.max(metric_values)))
    assert cross_fold.loc[0, "metric_median"] == pytest.approx(float(np.median(metric_values)))

    pooled = results.pooled_summary_frame
    assert pooled is not None
    assert pooled.loc[0, "scope"] == "pooled"
    assert pooled.loc[0, "pooled_scope"] == "summary"
    assert results.metadata.get("pooled_distributions") is True
    assert results.pooled_distribution_frame is not None
    assert results.pooled_distribution_frame.loc[0, "pooled_scope"] == "distribution"


def test_runner_pooled_summary_includes_fold_count_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={"mode": "explicit", "fold_starts": ["2022-01-31", "2023-01-31"]},
        outputs={"pooled_distributions": True},
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        fold_id = int(kwargs.get("fold_id") or 0)
        evaluation = StrategyEvaluation(
            fold_id=fold_id,
            path_id=0,
            strategy_name="StrategyA",
            metrics={"metric": 5.0 + fold_id},
            metric_source="unit_test",
            path_hash=f"hash-{fold_id}",
            seed=0,
        )
        return [evaluation], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    results = runner.run(jobs=1)

    pooled = results.pooled_summary_frame
    assert pooled is not None
    assert pooled.loc[0, "scope"] == "pooled"
    assert pooled.loc[0, "pooled_scope"] == "summary"
    assert pooled.loc[0, "folds"] == 2
    assert results.metadata.get("pooled_distributions") is True
    assert results.pooled_distribution_frame is not None


def test_runner_exports_pooled_summary_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "mc_outputs"
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={"mode": "explicit", "fold_starts": ["2022-01-31"]},
        outputs={
            "directory": str(output_dir),
            "formats": ["csv"],
            "pooled_distributions": True,
        },
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        return object()

    def _fake_run_mode(self: MonteCarloRunner, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        fold_id = kwargs.get("fold_id")
        evaluation = StrategyEvaluation(
            fold_id=fold_id,
            path_id=0,
            strategy_name="StrategyA",
            metrics={"metric": 1.0},
            metric_source="unit_test",
            path_hash="hash",
            seed=0,
        )
        return [evaluation], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    runner.run(jobs=1)

    pooled_path = output_dir / "pooled_summary.csv"
    assert pooled_path.exists()
    pooled_frame = pd.read_csv(pooled_path)
    assert pooled_frame.loc[0, "scope"] == "pooled"
    assert pooled_frame.loc[0, "pooled_scope"] == "summary"

    pooled_dist_path = output_dir / "pooled_distributions.csv"
    assert pooled_dist_path.exists()
    pooled_dist = pd.read_csv(pooled_dist_path)
    assert pooled_dist.loc[0, "scope"] == "pooled"
    assert pooled_dist.loc[0, "pooled_scope"] == "distribution"


def test_runner_includes_fold_ids_in_results_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario_with_folds(
        mode="two_layer",
        folds={
            "mode": "explicit",
            "fold_starts": ["2022-01-31", "2023-01-31"],
            "calibration_lookback_years": 1.0,
        },
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    def _fake_build_price_model(
        self: MonteCarloRunner,
        _history_slice: pd.DataFrame,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> object:
        return object()

    def _fake_run_mode(
        self: MonteCarloRunner,
        *,
        fold_id: int | None,
        fold_label: str | None,
        **_kwargs: Any,
    ) -> tuple[list[StrategyEvaluation], list[Any]]:
        evaluation = StrategyEvaluation(
            fold_id=fold_id,
            fold_label=fold_label,
            path_id=0,
            strategy_name="StrategyA",
            metrics={"metric": 1.0},
            metric_source="unit_test",
            path_hash=f"hash-{fold_id}",
            seed=123,
        )
        return [evaluation], []

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)

    results = runner.run(jobs=1)

    assert results.results_frame["fold_id"].dropna().tolist() == [1, 2]
    assert results.results_frame["fold_label"].dropna().tolist() == [
        "2022-01",
        "2023-01",
    ]


def test_resolve_strategies_includes_sampled_turnover_caps() -> None:
    scenario = MonteCarloScenario(
        name="mc_sampled",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 3,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 99,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 3,
                "sampling": {
                    "portfolio.max_turnover": {
                        "dist": "uniform",
                        "low": 0.05,
                        "high": 0.10,
                    }
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
    )
    base_config = _base_config()
    base_config["portfolio"]["max_turnover"] = 0.2
    runner = MonteCarloRunner(
        scenario,
        base_config=base_config,
    )

    strategies = runner._resolve_strategies()

    assert len(strategies) == 3
    for strategy in strategies:
        assert strategy.name.startswith("sampled_")
        turnover = strategy.overrides["portfolio"]["max_turnover"]
        assert 0.05 <= turnover <= 0.10


def test_runner_investable_universe_count_excludes_date_benchmark_and_risk_free() -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    history = pd.DataFrame(
        {
            "Date": dates,
            "Mgr_01": np.linspace(100.0, 105.0, len(dates)),
            "Mgr_02": np.linspace(100.0, 106.0, len(dates)),
            "Mgr_03": np.linspace(100.0, 104.0, len(dates)),
            "SPX": np.linspace(100.0, 108.0, len(dates)),
            "RF": np.linspace(100.0, 100.5, len(dates)),
        }
    )
    base_config = _base_config()
    base_config["data"]["risk_free_column"] = "RF"
    base_config["data"]["allow_risk_free_fallback"] = False
    base_config["benchmarks"] = {"spx": "SPX", "tsx": "TSX"}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=base_config)

    assert runner._investable_column_count(history) == 3

    history_with_metadata = history.assign(RegimeLabel="risk_on")
    assert runner._investable_column_count(history_with_metadata) == 3

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    demo_runner_explicit = MonteCarloRunner(
        MonteCarloScenario(
            name="mc_demo_explicit_rf",
            base_config="config/defaults.yml",
            monte_carlo={
                "mode": "two_layer",
                "n_paths": 1,
                "horizon_years": 1.0,
                "frequency": "M",
                "seed": 7,
            },
            raw={"data": {"risk_free_column": "RF"}},
        ),
        price_history=demo_history,
    )
    assert demo_runner_explicit._investable_column_count(demo_history) == 20

    demo_runner_fallback = MonteCarloRunner(
        MonteCarloScenario(
            name="mc_demo_fallback_rf",
            base_config="config/defaults.yml",
            monte_carlo={
                "mode": "two_layer",
                "n_paths": 1,
                "horizon_years": 1.0,
                "frequency": "M",
                "seed": 7,
            },
            raw={"data": {"allow_risk_free_fallback": True}},
        ),
        price_history=demo_history,
    )
    assert demo_runner_fallback._investable_column_count(demo_history) == 20


def test_runner_investable_universe_count_logs_warning_on_risk_free_probe_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    history = pd.DataFrame(
        {
            "Date": dates,
            "Mgr_01": np.linspace(100.0, 105.0, len(dates)),
            "Mgr_02": np.linspace(100.0, 106.0, len(dates)),
            "SPX": np.linspace(100.0, 108.0, len(dates)),
        }
    )
    base_config = _base_config()
    base_config["data"].pop("risk_free_column", None)
    base_config["data"]["allow_risk_free_fallback"] = True
    base_config["benchmarks"] = {"spx": "SPX"}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=base_config)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("probe failed on full history")

    monkeypatch.setattr(runner_module, "_resolve_risk_free_column", _boom)

    caplog.set_level(logging.WARNING, logger="trend_analysis.monte_carlo")
    count = runner._investable_column_count(history)

    assert count == 2
    assert "Risk-free fallback probe failed" in caplog.text
    assert "probe failed on full history" in caplog.text


def test_runner_curated_only_resolve_strategies_skips_universe_csv_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    csv_path = tmp_path / "unused.csv"
    csv_path.write_text("Date,Mgr_01\n2020-01-31,0.01\n", encoding="utf-8")
    scenario = MonteCarloScenario(
        name="mc_curated_only_no_csv_load",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 7,
        },
        strategy_set={
            "curated": [{"name": "base_curated", "overrides": {}}],
            "sampled": {"enabled": False},
        },
        raw={"data": {"csv_path": str(csv_path)}},
    )
    runner = MonteCarloRunner(scenario)

    def _forbidden_load(_path: Path) -> pd.DataFrame:
        raise AssertionError("curated-only strategy resolution should not load data.csv_path")

    monkeypatch.setattr(runner, "_load_history_from_path", _forbidden_load)
    variants = runner.resolve_strategies()
    assert [variant.name for variant in variants] == ["base_curated"]


def test_runner_sampled_top_n_exceeding_universe_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    scenario = MonteCarloScenario(
        name="mc_infeasible_top_n",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 7,
            "jobs": 1,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 1,
                "max_rejection_attempts": 3,
                "sampling": {
                    "portfolio.rank.n": {
                        "dist": "categorical",
                        "values": [999],
                    }
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        raw={
            "data": {"risk_free_column": "RF"},
            "portfolio": {"selection_mode": "rank"},
        },
    )
    runner = MonteCarloRunner(scenario, price_history=demo_history)

    simulation_calls = 0

    def _forbidden_simulation(*_args: Any, **_kwargs: Any) -> RunResult:
        nonlocal simulation_calls
        simulation_calls += 1
        raise AssertionError("run_simulation must not execute for infeasible sampled top_n")

    monkeypatch.setattr(runner_module, "run_simulation", _forbidden_simulation)

    with pytest.raises(ValueError) as exc_info:
        runner.run(jobs=1)

    message = str(exc_info.value)
    assert "999" in message
    assert "20" in message
    assert "universe" in message.lower()
    assert simulation_calls == 0


def test_runner_sampled_threshold_inclusion_allows_unused_large_rank_n(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    scenario = MonteCarloScenario(
        name="mc_threshold_unused_n",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 7,
            "jobs": 1,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 1,
                "max_rejection_attempts": 3,
                "sampling": {
                    "portfolio.rank.n": {
                        "dist": "categorical",
                        "values": [999],
                    }
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        raw={
            "data": {"risk_free_column": "RF"},
            "portfolio": {
                "selection_mode": "rank",
                "rank": {"inclusion_approach": "threshold", "threshold": 0.5},
            },
        },
    )
    runner = MonteCarloRunner(scenario, price_history=demo_history)

    def _forbidden_simulation(*_args: Any, **_kwargs: Any) -> RunResult:
        raise AssertionError("run_simulation must not execute when threshold draw is feasible")

    monkeypatch.setattr(runner_module, "run_simulation", _forbidden_simulation)

    variants = runner.resolve_strategies()
    assert len(variants) == 1
    assert variants[0].overrides["portfolio"]["rank"]["n"] == 999


def test_runner_sampled_mode_override_validates_effective_inclusion_approach() -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    base_raw = {
        "data": {"risk_free_column": "RF"},
        "portfolio": {
            "selection_mode": "rank",
            "rank": {"inclusion_approach": "top_n", "n": 8},
        },
    }
    threshold_override_scenario = MonteCarloScenario(
        name="mc_mode_override_threshold",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 3,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 1,
                "max_rejection_attempts": 3,
                "sampling": {
                    "portfolio.rank.inclusion_approach": {
                        "dist": "categorical",
                        "values": ["threshold"],
                    },
                    "portfolio.rank.n": {
                        "dist": "categorical",
                        "values": [999],
                    },
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        raw=base_raw,
    )
    runner_threshold = MonteCarloRunner(threshold_override_scenario, price_history=demo_history)
    threshold_variants = runner_threshold.resolve_strategies()
    assert len(threshold_variants) == 1
    assert threshold_variants[0].overrides["portfolio"]["rank"]["n"] == 999

    top_n_override_scenario = MonteCarloScenario(
        name="mc_mode_override_top_n",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 3,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 1,
                "max_rejection_attempts": 3,
                "sampling": {
                    "portfolio.rank.inclusion_approach": {
                        "dist": "categorical",
                        "values": ["top_n"],
                    },
                    "portfolio.rank.n": {
                        "dist": "categorical",
                        "values": [999],
                    },
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        raw={
            "data": {"risk_free_column": "RF"},
            "portfolio": {
                "selection_mode": "rank",
                "rank": {"inclusion_approach": "threshold", "threshold": 0.5},
            },
        },
    )
    runner_top_n = MonteCarloRunner(top_n_override_scenario, price_history=demo_history)
    with pytest.raises(ValueError) as exc_info:
        runner_top_n.resolve_strategies()
    message = str(exc_info.value)
    assert "999" in message
    assert "20" in message
    assert "universe" in message.lower()


def test_runner_sampled_inclusion_only_override_rejects_inherited_oversized_n() -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    scenario = MonteCarloScenario(
        name="mc_inclusion_only_inherited_n",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 3,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 1,
                "max_rejection_attempts": 3,
                "sampling": {
                    "portfolio.rank.inclusion_approach": {
                        "dist": "categorical",
                        "values": ["top_n"],
                    },
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        raw={
            "data": {"risk_free_column": "RF"},
            "portfolio": {
                "selection_mode": "rank",
                "rank": {"inclusion_approach": "threshold", "n": 999, "threshold": 0.5},
            },
        },
    )
    runner = MonteCarloRunner(scenario, price_history=demo_history)
    with pytest.raises(ValueError) as exc_info:
        runner.resolve_strategies()
    message = str(exc_info.value)
    assert "999" in message
    assert "20" in message
    assert "universe" in message.lower()


def test_runner_investable_count_matches_selection_universe_with_low_coverage_fallback() -> None:
    from trend_analysis.stages.selection import _resolve_risk_free_column

    dates = pd.date_range("2020-01-31", periods=8, freq="ME")
    history = pd.DataFrame(
        {
            "Date": dates,
            "Mgr_01": np.linspace(100.0, 105.0, len(dates)),
            "Mgr_02": np.linspace(100.0, 106.0, len(dates)),
            "Mgr_03": np.linspace(100.0, 104.0, len(dates)),
            "LOW_COVERAGE_RF": [100.0, 100.01, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            "SPX": np.linspace(100.0, 108.0, len(dates)),
        }
    )
    base_config = _base_config()
    base_config["data"].pop("risk_free_column", None)
    base_config["data"]["allow_risk_free_fallback"] = True
    base_config["benchmarks"] = {"spx": "SPX"}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=base_config)

    investable = runner._investable_column_count(history)
    _rf_col, fund_cols, _source = _resolve_risk_free_column(
        history,
        date_col="Date",
        indices_list=["SPX"],
        risk_free_column=None,
        allow_risk_free_fallback=True,
    )
    assert investable == len(fund_cols)
    assert "LOW_COVERAGE_RF" not in fund_cols


def test_runner_sampled_top_n_mixed_distribution_replays_feasible_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    scenario = MonteCarloScenario(
        name="mc_mixed_top_n",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 5,
            "jobs": 1,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 1,
                "max_rejection_attempts": 10,
                "sampling": {
                    "portfolio.rank.n": {
                        "dist": "categorical",
                        "values": [8, 12, 999],
                    }
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        raw={
            "data": {"risk_free_column": "RF"},
            "portfolio": {"selection_mode": "rank"},
        },
    )
    runner = MonteCarloRunner(scenario, price_history=demo_history)

    caplog.set_level(logging.INFO, logger="trend_analysis.monte_carlo.strategy.sampler")
    first = runner.resolve_strategies()
    second = runner.resolve_strategies()

    assert [v.overrides for v in first] == [v.overrides for v in second]
    assert first[0].overrides["portfolio"]["rank"]["n"] == 12
    assert "999" in caplog.text
    assert "20" in caplog.text


def test_runner_sampled_top_n_valid_control_on_demo_returns_finite_cagr() -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    scenario = MonteCarloScenario(
        name="mc_valid_top_n_control",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 2.0,
            "frequency": "M",
            "seed": 7,
            "jobs": 1,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 1,
                "max_rejection_attempts": 3,
                "sampling": {
                    "portfolio.rank.n": {
                        "dist": "categorical",
                        "values": [8],
                    }
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        raw={
            "data": {"risk_free_column": "RF"},
            "portfolio": {"selection_mode": "rank"},
        },
    )
    runner = MonteCarloRunner(scenario, price_history=demo_history)

    results = runner.run(jobs=1)

    assert not results.errors
    assert not results.results_frame.empty
    assert "cagr" in results.results_frame.columns
    assert np.isfinite(results.results_frame["cagr"]).all()
    if "reason_code" in results.results_frame.columns:
        assert results.results_frame["reason_code"].isna().all()


def test_guard_turnover_distribution_applies_per_strategy_seed() -> None:
    scenario = MonteCarloScenario(
        name="mc_guarded_turnover",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 2,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 11,
        },
        strategy_set={
            "curated": ["trend_basic"],
            "guards": {
                "max_turnover": {"dist": "discrete", "values": [0.05, 0.15]},
            },
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
    )
    base_config = _base_config()
    base_config["portfolio"]["max_turnover"] = 0.2
    runner = MonteCarloRunner(
        scenario,
        base_config=base_config,
    )

    strategy = StrategyVariant(name="trend_basic")
    seed_a = runner._strategy_seed(0, strategy.name)
    seed_b = runner._strategy_seed(1, strategy.name)
    config_a = runner._build_strategy_config(strategy, seed_a)
    config_b = runner._build_strategy_config(strategy, seed_b)

    rng_a = random.Random(seed_a)
    rng_b = random.Random(seed_b)
    expected_a = rng_a.choice([0.05, 0.15])
    expected_b = rng_b.choice([0.05, 0.15])

    assert config_a.portfolio["max_turnover"] == expected_a
    assert config_b.portfolio["max_turnover"] == expected_b


def test_guard_turnover_distribution_respects_strategy_override() -> None:
    scenario = MonteCarloScenario(
        name="mc_guarded_turnover_override",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 5,
        },
        strategy_set={
            "curated": ["trend_basic"],
            "guards": {
                "max_turnover": {"dist": "uniform", "low": 0.1, "high": 0.3},
            },
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
    )
    base_config = _base_config()
    base_config["portfolio"]["max_turnover"] = 0.2
    runner = MonteCarloRunner(
        scenario,
        base_config=base_config,
    )

    strategy = StrategyVariant(
        name="trend_basic",
        overrides={"portfolio": {"max_turnover": 0.42}},
    )
    seed = runner._strategy_seed(0, strategy.name)
    config = runner._build_strategy_config(strategy, seed)

    assert config.portfolio["max_turnover"] == 0.42


def test_guard_turnover_distribution_rejects_non_numeric_sample() -> None:
    scenario = MonteCarloScenario(
        name="mc_guarded_turnover_invalid",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 21,
        },
        strategy_set={
            "curated": ["trend_basic"],
            "guards": {
                "max_turnover": {"dist": "discrete", "values": ["invalid"]},
            },
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
    )
    base_config = _base_config()
    base_config["portfolio"]["max_turnover"] = 0.2
    runner = MonteCarloRunner(
        scenario,
        base_config=base_config,
    )

    strategy = StrategyVariant(name="trend_basic")
    seed = runner._strategy_seed(0, strategy.name)

    with pytest.raises(ValueError, match="distribution must sample numeric values"):
        runner._build_strategy_config(strategy, seed)


def test_strategy_config_rejects_unknown_signal_shapes() -> None:
    base_config = _base_config()
    base_config["signals"] = {"trend": {"window": 20}}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=base_config)

    with pytest.raises(ValueError, match="signals"):
        runner._build_strategy_config(StrategyVariant(name="trend_basic"), seed=1)


def test_run_two_layer_deterministic() -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    model = runner._build_price_model()
    n_periods = runner._compute_n_periods()
    strategies = runner._resolve_strategies()
    path_seeds, _ = runner._build_seeds()

    evals1, _ = runner._run_two_layer(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        progress_callback=None,
        jobs=1,
    )
    evals2, _ = runner._run_two_layer(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        progress_callback=None,
        jobs=1,
    )

    frame1 = _sorted_frame(build_results_frame(evals1))
    frame2 = _sorted_frame(build_results_frame(evals2))
    pd.testing.assert_frame_equal(frame1, frame2)


def test_run_two_layer_parallel_jobs_matches_serial() -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    serial = _sorted_frame(runner.run(jobs=1).results_frame)
    parallel = _sorted_frame(runner.run(jobs=2).results_frame)

    pd.testing.assert_frame_equal(serial, parallel)


def test_run_mixture_deterministic() -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    model = runner._build_price_model()
    n_periods = runner._compute_n_periods()
    strategies = runner._resolve_strategies()
    path_seeds, strategy_seeds = runner._build_seeds()

    evals1, _ = runner._run_mixture(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        strategy_seeds=strategy_seeds,
        progress_callback=None,
        jobs=1,
    )
    evals2, _ = runner._run_mixture(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        strategy_seeds=strategy_seeds,
        progress_callback=None,
        jobs=1,
    )

    frame1 = _sorted_frame(build_results_frame(evals1))
    frame2 = _sorted_frame(build_results_frame(evals2))
    pd.testing.assert_frame_equal(frame1, frame2)


def test_coerce_strategy_set_accepts_null_sampled_seed() -> None:
    scenario = MonteCarloScenario(
        name="mc_null_sampled_seed",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 1,
        },
        strategy_set={
            "sampled": {
                "enabled": True,
                "n_strategies": 1,
                "seed": None,
                "sampling": {
                    "portfolio.max_turnover": {
                        "dist": "uniform",
                        "low": 0.1,
                        "high": 0.2,
                    }
                },
            }
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
    )
    assert scenario.strategy_set is not None
    sampled = scenario.strategy_set["sampled"]
    assert isinstance(sampled, Mapping)
    assert sampled["seed"] is None


def test_runner_sampled_seed_null_matches_omitted_and_explicit_master() -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    omitted = MonteCarloRunner(
        _hf_equity_ls_mixture_sampled_scenario(),
        price_history=demo_history,
    )
    null_seed = MonteCarloRunner(
        _hf_equity_ls_mixture_sampled_scenario(sampled_seed=None),
        price_history=demo_history,
    )
    explicit = MonteCarloRunner(
        _hf_equity_ls_mixture_sampled_scenario(sampled_seed=12345),
        price_history=demo_history,
    )

    assert _sampled_turnover_overrides(omitted) == _sampled_turnover_overrides(null_seed)
    assert _sampled_turnover_overrides(omitted) == _sampled_turnover_overrides(explicit)


def test_runner_sampled_seed_zero_distinct_from_master_seed() -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    master = MonteCarloRunner(
        _hf_equity_ls_mixture_sampled_scenario(),
        price_history=demo_history,
    )
    zero = MonteCarloRunner(
        _hf_equity_ls_mixture_sampled_scenario(sampled_seed=0),
        price_history=demo_history,
    )

    master_variants = _sampled_turnover_overrides(master)
    zero_variants = _sampled_turnover_overrides(zero)
    assert master_variants != zero_variants


def test_mixture_null_and_omitted_sampled_seed_reproducible_across_jobs() -> None:
    from trend_analysis.monte_carlo.history import load_price_history

    demo_history = load_price_history(Path("demo/demo_returns.csv"))
    omitted_scenario = _hf_equity_ls_mixture_sampled_scenario()
    null_scenario = _hf_equity_ls_mixture_sampled_scenario(sampled_seed=None)

    omitted_runner = MonteCarloRunner(omitted_scenario, price_history=demo_history)
    null_runner_a = MonteCarloRunner(null_scenario, price_history=demo_history)
    null_runner_b = MonteCarloRunner(null_scenario, price_history=demo_history)
    omitted_overrides = _sampled_turnover_overrides(omitted_runner)
    null_overrides_a = _sampled_turnover_overrides(null_runner_a)
    null_overrides_b = _sampled_turnover_overrides(null_runner_b)
    assert null_overrides_a == null_overrides_b
    assert omitted_overrides == null_overrides_a

    for jobs in (1, 2):
        omitted_run_a = _mixture_metric_slice(
            _mixture_results_frame(omitted_scenario, jobs=jobs, price_history=demo_history)
        )
        omitted_run_b = _mixture_metric_slice(
            _mixture_results_frame(omitted_scenario, jobs=jobs, price_history=demo_history)
        )
        null_run_a = _mixture_metric_slice(
            _mixture_results_frame(null_scenario, jobs=jobs, price_history=demo_history)
        )
        null_run_b = _mixture_metric_slice(
            _mixture_results_frame(null_scenario, jobs=jobs, price_history=demo_history)
        )
        pd.testing.assert_frame_equal(omitted_run_a, omitted_run_b)
        pd.testing.assert_frame_equal(null_run_a, null_run_b)
        pd.testing.assert_frame_equal(omitted_run_a, null_run_a)


def test_run_mixture_uses_shared_bulk_generation_when_path_seeds_match_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    n_periods = runner._compute_n_periods()
    total = scenario.monte_carlo.n_paths
    assert total is not None
    strategies = runner._resolve_strategies()
    path_seeds, strategy_seeds = runner._build_seeds()
    model = _RecordingMonteCarloModel()
    _stub_mixture_path_evaluation(monkeypatch, runner)

    evals, errors = runner._run_mixture(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        strategy_seeds=strategy_seeds,
        progress_callback=None,
        jobs=1,
    )

    assert not errors
    assert len(evals) == total
    call_log = model.call_log
    assert len(call_log) == 1
    assert call_log[0]["n_paths"] == total
    assert call_log[0]["seed"] == scenario.monte_carlo.seed


def test_run_mixture_exposes_path_generation_mode_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    model = _RecordingMonteCarloModel()
    _stub_mixture_path_evaluation(monkeypatch, runner)
    monkeypatch.setattr(runner, "_build_price_model", lambda _history: model)

    results = runner.run(jobs=1)

    assert results.metadata is not None
    assert results.metadata["path_generation_mode"] == "shared"


def test_run_mixture_uses_shared_bulk_generation_when_path_seeds_are_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    n_periods = runner._compute_n_periods()
    total = scenario.monte_carlo.n_paths
    assert total is not None
    strategies = runner._resolve_strategies()
    _, strategy_seeds = runner._build_seeds()
    path_seeds = [None] * total
    model = _RecordingMonteCarloModel()
    _stub_mixture_path_evaluation(monkeypatch, runner)

    evals, errors = runner._run_mixture(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        strategy_seeds=strategy_seeds,
        progress_callback=None,
        jobs=1,
    )

    assert not errors
    assert len(evals) == total
    call_log = model.call_log
    assert len(call_log) == 1
    assert call_log[0]["n_paths"] == total
    assert call_log[0]["seed"] == scenario.monte_carlo.seed


def test_run_mixture_uses_shared_bulk_generation_when_path_seeds_are_unset_with_explicit_strategy_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    n_periods = runner._compute_n_periods()
    total = scenario.monte_carlo.n_paths
    assert total is not None
    strategies = runner._resolve_strategies()
    path_seeds = [None] * total
    strategy_seeds = list(range(10_000, 10_000 + total))
    model = _RecordingMonteCarloModel()
    _stub_mixture_path_evaluation(monkeypatch, runner)

    evals, errors = runner._run_mixture(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        strategy_seeds=strategy_seeds,
        progress_callback=None,
        jobs=1,
    )

    assert not errors
    assert len(evals) == total
    call_log = model.call_log
    assert len(call_log) == 1
    assert call_log[0]["n_paths"] == total
    assert call_log[0]["seed"] == scenario.monte_carlo.seed


def test_run_mixture_uses_per_path_generation_when_path_seeds_diverge(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    n_periods = runner._compute_n_periods()
    total = scenario.monte_carlo.n_paths
    assert total is not None
    strategies = runner._resolve_strategies()
    path_seeds, strategy_seeds = runner._build_seeds()
    assert path_seeds[0] is not None
    divergent_seeds = list(path_seeds)
    divergent_seeds[0] = int(path_seeds[0]) + 1
    model = _RecordingMonteCarloModel()
    _stub_mixture_path_evaluation(monkeypatch, runner)

    with caplog.at_level(logging.DEBUG, logger="trend_analysis.monte_carlo"):
        evals, errors = runner._run_mixture(
            model=model,
            n_periods=n_periods,
            strategies=strategies,
            path_seeds=divergent_seeds,
            strategy_seeds=strategy_seeds,
            progress_callback=None,
            jobs=1,
        )

    assert not errors
    assert len(evals) == total
    call_log = model.call_log
    assert len(call_log) == total
    assert all(call["n_paths"] == 1 for call in call_log)
    assert [call["seed"] for call in call_log] == divergent_seeds
    assert "Mixture mode path generation selected mode=per-path" in caplog.text


def test_run_mixture_mode_selection_debug_log_is_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    n_periods = runner._compute_n_periods()
    strategies = runner._resolve_strategies()
    path_seeds, strategy_seeds = runner._build_seeds()
    assert path_seeds[0] is not None
    divergent_seeds = list(path_seeds)
    divergent_seeds[0] = int(path_seeds[0]) + 1
    _stub_mixture_path_evaluation(monkeypatch, runner)

    mode_messages: list[str] = []
    with caplog.at_level(logging.DEBUG, logger="trend_analysis.monte_carlo"):
        for _ in range(2):
            model = _RecordingMonteCarloModel()
            runner._run_mixture(
                model=model,
                n_periods=n_periods,
                strategies=strategies,
                path_seeds=divergent_seeds,
                strategy_seeds=strategy_seeds,
                progress_callback=None,
                jobs=1,
            )
            message = next(
                record.getMessage()
                for record in reversed(caplog.records)
                if "Mixture mode path generation selected mode=" in record.getMessage()
            )
            mode_messages.append(message)

    assert mode_messages[0] == mode_messages[1]


def test_run_mixture_mode_selection_debug_capture_does_not_change_outputs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    n_periods = runner._compute_n_periods()
    strategies = runner._resolve_strategies()
    path_seeds, strategy_seeds = runner._build_seeds()
    _stub_mixture_path_evaluation(monkeypatch, runner)

    evals_without_log_capture, _ = runner._run_mixture(
        model=_RecordingMonteCarloModel(),
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        strategy_seeds=strategy_seeds,
        progress_callback=None,
        jobs=1,
    )
    with caplog.at_level(logging.DEBUG, logger="trend_analysis.monte_carlo"):
        evals_with_log_capture, _ = runner._run_mixture(
            model=_RecordingMonteCarloModel(),
            n_periods=n_periods,
            strategies=strategies,
            path_seeds=path_seeds,
            strategy_seeds=strategy_seeds,
            progress_callback=None,
            jobs=1,
        )

    frame_without_log_capture = _sorted_frame(build_results_frame(evals_without_log_capture))
    frame_with_log_capture = _sorted_frame(build_results_frame(evals_with_log_capture))
    pd.testing.assert_frame_equal(frame_without_log_capture, frame_with_log_capture)


def test_run_mixture_strategy_seeds_do_not_control_path_generation_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    n_periods = runner._compute_n_periods()
    total = scenario.monte_carlo.n_paths
    assert total is not None
    strategies = runner._resolve_strategies()
    path_seeds, _ = runner._build_seeds()
    divergent_strategy_seeds = [idx + 10_000 for idx in range(total)]
    model = _RecordingMonteCarloModel()
    _stub_mixture_path_evaluation(monkeypatch, runner)

    evals, errors = runner._run_mixture(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=path_seeds,
        strategy_seeds=divergent_strategy_seeds,
        progress_callback=None,
        jobs=1,
    )

    assert not errors
    assert len(evals) == total
    call_log = model.call_log
    assert len(call_log) == 1
    assert call_log[0]["n_paths"] == total
    assert call_log[0]["seed"] == scenario.monte_carlo.seed


def test_run_mixture_divergent_path_seeds_ignore_strategy_seed_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    n_periods = runner._compute_n_periods()
    total = scenario.monte_carlo.n_paths
    assert total is not None
    strategies = runner._resolve_strategies()
    path_seeds, _ = runner._build_seeds()
    divergent_path_seeds = [(seed + 1 if seed is not None else 1) for seed in path_seeds]
    uniform_strategy_seeds = [7] * total
    model = _RecordingMonteCarloModel()
    _stub_mixture_path_evaluation(monkeypatch, runner)

    evals, errors = runner._run_mixture(
        model=model,
        n_periods=n_periods,
        strategies=strategies,
        path_seeds=divergent_path_seeds,
        strategy_seeds=uniform_strategy_seeds,
        progress_callback=None,
        jobs=1,
    )

    assert not errors
    assert len(evals) == total
    call_log = model.call_log
    assert len(call_log) == total
    assert all(call["n_paths"] == 1 for call in call_log)
    assert [call["seed"] for call in call_log] == divergent_path_seeds


def test_score_frame_uses_rf_override(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": True,
        "rf_rate_annual": 0.12,
    }
    returns = _returns_with_rf()
    expected = (1.0 + 0.12) ** (1.0 / 12.0) - 1.0

    def _fake_single_period_run(*_args, **kwargs) -> pd.DataFrame:
        assert kwargs["risk_free"] == pytest.approx(expected)
        return pd.DataFrame({"sharpe_ratio": [1.0]}, index=["A"])

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.single_period_run",
        _fake_single_period_run,
    )

    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    frame = runner._compute_score_frame(returns)
    assert not frame.empty


def test_score_frame_uses_configured_rf_series(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"]}
    cfg["data"] = {
        "date_column": "Date",
        "frequency": "M",
        "risk_free_column": "RF",
        "allow_risk_free_fallback": True,
    }
    returns = _returns_with_rf()
    expected = pd.Series(
        returns["RF"].to_numpy(),
        index=pd.to_datetime(returns["Date"].values),
        name="RF",
    )

    def _fake_single_period_run(*_args, **kwargs) -> pd.DataFrame:
        rf = kwargs["risk_free"]
        assert isinstance(rf, pd.Series)
        pd.testing.assert_series_equal(rf, expected)
        return pd.DataFrame({"sharpe_ratio": [1.0]}, index=["A"])

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.single_period_run",
        _fake_single_period_run,
    )

    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    frame = runner._compute_score_frame(returns)
    assert not frame.empty


def test_score_frame_uses_fallback_rf_series(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"]}
    cfg["data"] = {
        "date_column": "Date",
        "frequency": "M",
        "risk_free_column": None,
        "allow_risk_free_fallback": True,
    }
    returns = _returns_without_rf()
    expected = pd.Series(
        returns["B"].to_numpy(),
        index=pd.to_datetime(returns["Date"].values),
        name="B",
    )

    def _fake_single_period_run(*_args, **kwargs) -> pd.DataFrame:
        rf = kwargs["risk_free"]
        assert isinstance(rf, pd.Series)
        pd.testing.assert_series_equal(rf, expected)
        return pd.DataFrame({"sharpe_ratio": [1.0]}, index=["A"])

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.single_period_run",
        _fake_single_period_run,
    )

    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    frame = runner._compute_score_frame(returns)
    assert not frame.empty


def test_should_resolve_risk_free_gate_truth_table() -> None:
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=_base_config())

    assert (
        runner._should_resolve_risk_free(
            data_settings={"risk_free_column": None, "allow_risk_free_fallback": False},
            metrics_settings={"rf_override_enabled": True},
        )
        is True
    )
    assert (
        runner._should_resolve_risk_free(
            data_settings={"risk_free_column": "RF", "allow_risk_free_fallback": False},
            metrics_settings={"rf_override_enabled": False},
        )
        is True
    )
    assert (
        runner._should_resolve_risk_free(
            data_settings={"risk_free_column": None, "allow_risk_free_fallback": True},
            metrics_settings={"rf_override_enabled": False},
        )
        is True
    )
    assert (
        runner._should_resolve_risk_free(
            data_settings={"risk_free_column": None, "allow_risk_free_fallback": False},
            metrics_settings={"rf_override_enabled": False},
        )
        is False
    )


def test_should_resolve_risk_free_treats_blank_column_as_unset() -> None:
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=_base_config())

    assert (
        runner._should_resolve_risk_free(
            data_settings={
                "risk_free_column": "   ",
                "allow_risk_free_fallback": False,
            },
            metrics_settings={"rf_override_enabled": False},
        )
        is False
    )


def test_should_inject_cash_is_gated_by_override_flag() -> None:
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=_base_config())

    assert runner._should_inject_cash(metrics_settings={"rf_override_enabled": True}) is True
    assert runner._should_inject_cash(metrics_settings={"rf_override_enabled": False}) is False
    assert runner._should_inject_cash(metrics_settings={}) is False
    assert runner._should_inject_cash(metrics_settings={"rf_override_enabled": None}) is False


def test_apply_cash_handling_injects_cash_when_override_gate_enabled() -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": True,
        "rf_rate_annual": 0.12,
    }
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    returns = _returns_without_rf()

    injected = runner._apply_cash_handling(returns)

    expected_periodic = (1.0 + 0.12) ** (1.0 / 12.0) - 1.0
    assert "CASH" in injected.columns
    np.testing.assert_allclose(
        injected["CASH"].to_numpy(dtype=float, copy=False),
        np.full(len(returns), expected_periodic, dtype=float),
    )


def test_cash_injection_when_condition_met() -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": True,
        "rf_rate_annual": 0.06,
    }
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    injected = runner._apply_cash_handling(_returns_without_rf())

    assert "CASH" in injected.columns


def test_apply_cash_handling_skips_when_override_disabled_even_with_risk_free_column() -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": False,
    }
    cfg["data"]["risk_free_column"] = "RF"
    cfg["data"]["allow_risk_free_fallback"] = False
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    returns = _returns_with_rf()

    injected = runner._apply_cash_handling(returns)

    assert "CASH" not in injected.columns


def test_apply_cash_handling_skips_when_override_disabled_even_with_fallback_enabled() -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": False,
    }
    cfg["data"]["risk_free_column"] = None
    cfg["data"]["allow_risk_free_fallback"] = True
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    injected = runner._apply_cash_handling(_returns_without_rf())

    assert "CASH" not in injected.columns


def test_apply_cash_handling_does_not_resolve_rf_when_override_gate_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": False,
        "rf_rate_annual": 0.12,
    }
    cfg["data"]["risk_free_column"] = "RF"
    cfg["data"]["allow_risk_free_fallback"] = True
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    resolver_called = False

    def _resolver_should_not_run(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal resolver_called
        resolver_called = True
        return RiskFreeResolution(source="override", risk_free=0.01)

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.resolve_risk_free_source",
        _resolver_should_not_run,
    )

    injected = runner._apply_cash_handling(_returns_with_rf())

    assert "CASH" not in injected.columns
    assert resolver_called is False


def test_apply_cash_handling_skips_when_override_missing_even_with_rf_sources() -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"]}
    cfg["data"]["risk_free_column"] = "RF"
    cfg["data"]["allow_risk_free_fallback"] = True
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    injected = runner._apply_cash_handling(_returns_with_rf())

    assert "CASH" not in injected.columns


def test_cash_injection_when_condition_not_met() -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": False}
    cfg["data"]["allow_risk_free_fallback"] = False
    cfg["data"]["risk_free_column"] = None
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    injected = runner._apply_cash_handling(_returns_without_rf())

    assert "CASH" not in injected.columns


def test_apply_cash_handling_skips_when_override_gate_disabled() -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": False,
        "rf_rate_annual": 0.12,
    }
    cfg["data"]["allow_risk_free_fallback"] = False
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    injected = runner._apply_cash_handling(_returns_without_rf())

    assert "CASH" not in injected.columns


def test_apply_cash_handling_logs_gate_components_when_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": False,
    }
    cfg["data"]["risk_free_column"] = "   "
    cfg["data"]["allow_risk_free_fallback"] = False
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    with caplog.at_level(logging.WARNING):
        injected = runner._apply_cash_handling(_returns_without_rf())

    assert "CASH" not in injected.columns
    assert "gate=false" in caplog.text
    assert "metrics.rf_override_enabled=False" in caplog.text


def test_cash_uses_correct_risk_free_rate() -> None:
    cfg = _base_config()
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": True,
        "rf_rate_annual": 0.12,
    }
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    injected = runner._apply_cash_handling(_returns_without_rf())

    expected = np.full(6, (1.12 ** (1.0 / 12.0)) - 1.0, dtype=float)
    np.testing.assert_allclose(injected["CASH"].to_numpy(dtype=float, copy=False), expected)


def test_apply_cash_handling_handles_missing_metrics_nulls_and_empty_inputs() -> None:
    cfg = _base_config()
    cfg.pop("metrics", None)
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    injected_missing_metrics = runner._apply_cash_handling(_returns_without_rf())
    assert "CASH" not in injected_missing_metrics.columns

    null_returns = _returns_without_rf()
    null_returns.loc[1, "B"] = np.nan
    injected_null = runner._apply_cash_handling(null_returns)
    assert "CASH" not in injected_null.columns

    empty_returns = _returns_without_rf().iloc[:0].copy()
    injected_empty = runner._apply_cash_handling(empty_returns)
    assert injected_empty.empty
    assert "CASH" not in injected_empty.columns


def test_apply_cash_handling_returns_unchanged_when_cash_already_present() -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": True}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    returns = _returns_without_rf().copy()
    returns["CASH"] = 0.001

    injected = runner._apply_cash_handling(returns)

    pd.testing.assert_frame_equal(injected, returns)


def test_apply_cash_handling_returns_unchanged_when_legacy_lowercase_cash_present() -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": True}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    returns = _returns_without_rf().copy()
    returns["cash"] = 0.001

    injected = runner._apply_cash_handling(returns)

    pd.testing.assert_frame_equal(injected, returns)


def test_issue_5171_cash_policy_gate_matrix(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #5171: CASH injection is gated only by metrics.rf_override_enabled."""
    cfg = _base_config()
    cfg["data"]["allow_risk_free_fallback"] = True
    cfg["metrics"] = {
        "registry": ["sharpe_ratio"],
        "rf_override_enabled": False,
        "rf_rate_annual": 0.12,
    }
    returns = _returns_without_rf()

    with caplog.at_level(logging.WARNING):
        skipped = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)._apply_cash_handling(
            returns
        )

    assert "CASH" not in skipped.columns
    assert "gate=false" in caplog.text

    cfg["metrics"]["rf_override_enabled"] = True
    injected = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)._apply_cash_handling(
        returns
    )
    expected = np.full(len(returns), (1.12 ** (1.0 / 12.0)) - 1.0, dtype=float)
    np.testing.assert_allclose(injected["CASH"].to_numpy(dtype=float, copy=False), expected)

    existing_cash = returns.copy()
    existing_cash["CASH"] = 0.0042
    preserved = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)._apply_cash_handling(
        existing_cash
    )
    pd.testing.assert_frame_equal(preserved, existing_cash)

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.resolve_risk_free_source",
        lambda *_args, **_kwargs: RiskFreeResolution(source="bad", risk_free=["bad"]),
    )
    unsupported = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)._apply_cash_handling(
        returns
    )
    assert "CASH" not in unsupported.columns


def test_apply_cash_handling_skips_when_base_config_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": True}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    class _BrokenConfig:
        def __init__(self, **_kwargs: Any) -> None:
            raise ValueError("bad config")

    monkeypatch.setattr(runner_module, "Config", _BrokenConfig)

    injected = runner._apply_cash_handling(_returns_without_rf())

    assert "CASH" not in injected.columns


def test_apply_cash_handling_skips_without_parsing_config_when_override_gate_disabled(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=_base_config())

    class _BrokenConfig:
        def __init__(self, **_kwargs: Any) -> None:
            raise ValueError("bad config")

    monkeypatch.setattr(runner_module, "Config", _BrokenConfig)

    with caplog.at_level(logging.WARNING):
        injected = runner._apply_cash_handling(_returns_without_rf())

    assert "CASH" not in injected.columns
    assert "gate=false" in caplog.text
    assert "failed to parse base config" not in caplog.text


def test_apply_cash_handling_skips_when_rf_resolution_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": True}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("resolver failed")

    monkeypatch.setattr("trend_analysis.monte_carlo.runner.resolve_risk_free_source", _boom)

    injected = runner._apply_cash_handling(_returns_without_rf())

    assert "CASH" not in injected.columns


def test_apply_cash_handling_skips_when_rf_resolution_returns_unsupported_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": True}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    returns = _returns_without_rf()

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.resolve_risk_free_source",
        lambda *_args, **_kwargs: RiskFreeResolution(source="test", risk_free=["bad"]),
    )

    injected = runner._apply_cash_handling(returns)

    assert "CASH" not in injected.columns


def test_apply_cash_handling_skips_when_rf_series_alignment_introduces_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": True}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    returns = _returns_without_rf()
    bad_series = pd.Series([0.001] * (len(returns) - 1), name="RF")

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.resolve_risk_free_source",
        lambda *_args, **_kwargs: RiskFreeResolution(source="test", risk_free=bad_series),
    )

    injected = runner._apply_cash_handling(returns)

    assert "CASH" not in injected.columns


def test_apply_cash_handling_skips_when_rf_series_contains_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": True}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    returns = _returns_without_rf()
    nan_series = pd.Series([0.001, np.nan, 0.001, 0.001, 0.001, 0.001], name="RF")

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.resolve_risk_free_source",
        lambda *_args, **_kwargs: RiskFreeResolution(source="test", risk_free=nan_series),
    )

    injected = runner._apply_cash_handling(returns)

    assert "CASH" not in injected.columns


def test_apply_cash_handling_aligns_rf_series_by_returns_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _base_config()
    cfg["metrics"] = {"registry": ["sharpe_ratio"], "rf_override_enabled": True}
    runner = MonteCarloRunner(_scenario("two_layer"), base_config=cfg)
    returns = _returns_without_rf()

    rf_values = pd.Series(
        [0.002, 0.003, 0.004, 0.005, 0.006, 0.007],
        index=pd.Index([5, 4, 3, 2, 1, 0]),
        name="RF",
    )

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.resolve_risk_free_source",
        lambda *_args, **_kwargs: RiskFreeResolution(source="test", risk_free=rf_values),
    )

    injected = runner._apply_cash_handling(returns)

    np.testing.assert_allclose(
        injected["CASH"].to_numpy(dtype=float, copy=False),
        np.array([0.007, 0.006, 0.005, 0.004, 0.003, 0.002], dtype=float),
    )


def test_run_mixture_requires_matching_seed_lengths() -> None:
    scenario = _scenario("mixture")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    model = runner._build_price_model()
    n_periods = runner._compute_n_periods()
    strategies = runner._resolve_strategies()

    with pytest.raises(ValueError, match="strategy_seeds must align with path_seeds"):
        runner._run_mixture(
            model=model,
            n_periods=n_periods,
            strategies=strategies,
            path_seeds=[101, 202],
            strategy_seeds=[303],
            progress_callback=None,
            jobs=1,
        )


def test_execute_paths_handles_unexpected_failure() -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )
    path_seeds = [101, 202]

    def _boom(path_id: int, seed: int | None) -> tuple[list[Any], list[MonteCarloPathError]]:
        if path_id == 1:
            raise RuntimeError("boom")
        return [], []

    results = list(runner._execute_paths(path_seeds, _boom, jobs=1))

    assert results[0][1] == []
    assert results[0][2] == []
    assert results[1][1] == []
    assert len(results[1][2]) == 1
    assert results[1][2][0].error_type == "RuntimeError"


def test_evaluate_strategy_uses_score_frame_mean_when_metrics_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _scenario("two_layer")
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(),
        price_history=_price_history(),
    )

    def _fake_run_simulation(config: Any, returns: pd.DataFrame) -> RunResult:
        return RunResult(metrics=pd.DataFrame(), details={}, seed=0, environment={})

    monkeypatch.setattr(runner_module, "run_simulation", _fake_run_simulation)

    score_frame = pd.DataFrame(
        {"metric_a": [1.0, 3.0], "metric_b": [2.0, 4.0]},
        index=["AssetA", "AssetB"],
    )
    context = runner_module._PathContext(
        path_id=0,
        prices=pd.DataFrame({"AssetA": [1.0], "AssetB": [1.0]}),
        returns=pd.DataFrame(
            {
                "Date": [pd.Timestamp("2020-01-31")],
                "AssetA": [0.01],
                "AssetB": [0.02],
            }
        ),
        score_frame=score_frame,
        path_hash="abc",
        seed=11,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="StrategyA"), context)

    assert evaluation.metric_source == "score_frame_mean"
    assert evaluation.metrics["metric_a"] == pytest.approx(2.0)
    assert evaluation.metrics["metric_b"] == pytest.approx(3.0)


def test_audit_shared_scores_and_sampled_costs_reach_real_strategy_outputs(monkeypatch):
    """The audit joins the production cache and net-output boundaries on one path."""
    from unittest.mock import Mock

    from tests.monte_carlo.test_cache import _real_runner
    from trend_analysis.core import rank_selection

    spy = Mock(wraps=rank_selection._compute_metric_series)
    monkeypatch.setattr(rank_selection, "_compute_metric_series", spy)

    def execute(count):
        runner = _real_runner(count)
        runner.scenario.costs = {
            "kind": "regime_stochastic",
            "calm": {"trade_cost_bps": {"kind": "fixed", "value": 100.0}},
        }
        result = runner.run(jobs=1)
        assert not result.errors, result.errors
        assert len(result.evaluations) == count
        return result

    one = execute(1)
    calls = spy.call_count
    spy.reset_mock()
    three = execute(3)
    assert calls > 0 and spy.call_count == calls
    assert one.evaluations[0].path_hash == three.evaluations[0].path_hash
    # The public bundle deliberately exports one canonical NAV per path.
    assert three.metadata["nav_paths"].shape[1] == 1
    for evaluation in three.evaluations:
        costs = evaluation.diagnostic["costs"]
        assert costs["transaction_costs"].sum() > 0
        assert costs["applied_debits"].sum() > 0
        assert (costs["net_returns"] < costs["gross_returns"]).any()
        net = costs["gross_returns"] - costs["applied_debits"]
        pd.testing.assert_series_equal(costs["net_returns"], net)
        expected_nav = _expected_nav_from_returns(net)
        pd.testing.assert_series_equal(evaluation.nav_series, expected_nav)
        pd.testing.assert_series_equal(
            three.metadata["nav_paths"].iloc[:, 0], expected_nav, check_names=False
        )
        assert evaluation.metrics["cagr"] == pytest.approx(
            float((1.0 + net).prod() ** (12.0 / len(net)) - 1.0)
        )


def _divergent_weighted_price_history() -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    asset_a = np.linspace(100.0, 120.0, len(dates))
    asset_b = 100.0 * np.cumprod(1.0 + np.resize([0.03, -0.01, 0.02, -0.02], len(dates)))
    return pd.DataFrame({"AssetA": asset_a, "AssetB": asset_b}, index=dates)


def _user_weighted_strategy_variants() -> list[StrategyVariant]:
    return [
        StrategyVariant(
            name="w80",
            curated=True,
            overrides={
                "portfolio": {
                    "weighting": {"name": "custom"},
                    "custom_weights": {"AssetA": 80.0, "AssetB": 20.0},
                },
            },
        ),
        StrategyVariant(
            name="w20",
            curated=True,
            overrides={
                "portfolio": {
                    "weighting": {"name": "custom"},
                    "custom_weights": {"AssetA": 20.0, "AssetB": 80.0},
                },
            },
        ),
    ]


def _run_weighted_nav_scenario(
    *,
    scenario_costs: dict[str, Any] | None = None,
    base_bps: float = 0.0,
    monthly_cost: float = 0.0,
) -> tuple[MonteCarloResults, list[RunResult]]:
    scenario = _scenario("two_layer")
    scenario.monte_carlo.n_paths = 1
    scenario.monte_carlo.horizon_years = 2.0
    scenario.strategy_set["curated"] = _user_weighted_strategy_variants()
    if scenario_costs is not None:
        scenario.costs = scenario_costs

    config = _base_config()
    config["portfolio"]["weighting"] = {"name": "custom"}
    config["portfolio"]["custom_weights"] = {"AssetA": 80.0, "AssetB": 20.0}
    config["portfolio"]["cost_model"] = {
        "per_trade_bps": base_bps,
        "half_spread_bps": base_bps,
    }
    config["run"]["monthly_cost"] = monthly_cost

    captured: list[RunResult] = []
    original = runner_module.run_simulation

    def capture(config_arg: Any, returns: pd.DataFrame) -> RunResult:
        result = original(config_arg, returns)
        captured.append(result)
        return result

    runner = MonteCarloRunner(
        scenario,
        base_config=config,
        price_history=_divergent_weighted_price_history(),
    )
    runner_module.run_simulation = capture
    try:
        results = runner.run(jobs=1)
    finally:
        runner_module.run_simulation = original

    assert not results.errors, results.errors
    assert len(captured) == 2
    return results, captured


@pytest.mark.parametrize(
    "index,expected",
    [
        (pd.date_range("2024-01-31", periods=6, freq="ME"), pd.Timestamp("2023-12-31")),
        (
            pd.DatetimeIndex(
                [
                    pd.Timestamp("2024-01-10"),
                    pd.Timestamp("2024-01-12"),
                    pd.Timestamp("2024-01-15"),
                ]
            ),
            pd.Timestamp("2024-01-07 12:00"),
        ),
        (pd.DatetimeIndex([pd.Timestamp("2024-06-30")]), pd.Timestamp("2024-05-30")),
    ],
)
def test_nav_opening_timestamp_fixed_expectations(
    index: pd.DatetimeIndex, expected: pd.Timestamp
) -> None:
    assert MonteCarloRunner._nav_opening_timestamp(pd.DatetimeIndex(index)) == expected


@pytest.mark.parametrize(
    "index,expected",
    [
        (
            pd.date_range("2024-01-31", periods=6, freq="ME"),
            pd.tseries.frequencies.to_offset("ME"),
        ),
        (
            pd.DatetimeIndex(
                [
                    pd.Timestamp("2024-01-10"),
                    pd.Timestamp("2024-01-12"),
                    pd.Timestamp("2024-01-15"),
                ]
            ),
            pd.Timedelta(days=2, hours=12),
        ),
        (pd.DatetimeIndex([pd.Timestamp("2024-06-30")]), pd.DateOffset(months=1)),
    ],
)
def test_nav_period_offset_fixed_expectations(
    index: pd.DatetimeIndex, expected: pd.DateOffset | pd.Timedelta
) -> None:
    assert MonteCarloRunner._nav_period_offset(pd.DatetimeIndex(index)) == expected


def _expected_nav_from_returns(user_returns: pd.Series) -> pd.Series:
    nav_index = pd.DatetimeIndex(pd.to_datetime(user_returns.index))
    nav = (1.0 + user_returns.astype(float)).cumprod()
    opening = MonteCarloRunner._nav_opening_timestamp(nav_index)
    nav = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([opening])), nav])
    nav.name = "NAV"
    return nav


def test_nav_uses_user_weighted_returns_without_scenario_costs(tmp_path: Path) -> None:
    from tests.monte_carlo.test_results import _has_parquet_engine

    no_cost, sim_runs = _run_weighted_nav_scenario()
    assert len(no_cost.evaluations) == 2

    by_strategy = {evaluation.strategy_name: evaluation for evaluation in no_cost.evaluations}
    w80 = by_strategy["w80"]
    w20 = by_strategy["w20"]
    assert w80.path_id == w20.path_id
    assert w80.nav_series is not None and w20.nav_series is not None
    assert not np.allclose(w80.nav_series.to_numpy(), w20.nav_series.to_numpy())

    for evaluation, run_result in zip(no_cost.evaluations, sim_runs, strict=True):
        user_weighted = run_result.details["portfolio_user_weight"]
        assert isinstance(user_weighted, pd.Series) and not user_weighted.empty
        expected_nav = _expected_nav_from_returns(user_weighted)
        pd.testing.assert_series_equal(evaluation.nav_series, expected_nav)

    nav_paths = no_cost.metadata["nav_paths"]
    assert isinstance(nav_paths, pd.DataFrame) and not nav_paths.empty
    pd.testing.assert_series_equal(nav_paths.iloc[:, 0], w80.nav_series, check_names=False)

    if _has_parquet_engine():
        from trend_analysis.monte_carlo.results import export_results

        exported = export_results(no_cost, tmp_path, formats=["csv"])
        loaded = pd.read_parquet(exported["nav_paths_parquet"])
        pd.testing.assert_frame_equal(loaded, nav_paths, check_freq=False, check_names=False)

    zero_bps, _ = _run_weighted_nav_scenario(
        scenario_costs={
            "kind": "regime_stochastic",
            "default_regime": "calm",
            "calm": {"trade_cost_bps": {"kind": "fixed", "value": 0.0}},
        }
    )
    for baseline, adjusted in zip(no_cost.evaluations, zero_bps.evaluations, strict=True):
        assert baseline.strategy_name == adjusted.strategy_name
        pd.testing.assert_series_equal(baseline.nav_series, adjusted.nav_series)

    # Single-period engine costs come from run.monthly_cost; cost-model bps are
    # multi-period-only (issue #6362).
    base_free, _ = _run_weighted_nav_scenario(monthly_cost=0.0)
    base_costly, _ = _run_weighted_nav_scenario(monthly_cost=0.004)
    for free, costly in zip(base_free.evaluations, base_costly.evaluations, strict=True):
        assert free.nav_series is not None and costly.nav_series is not None
        assert costly.nav_series.iloc[-1] < free.nav_series.iloc[-1]


def test_scenario_costs_clear_engine_base_trading_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    """runner.py zeroes engine cost_model when a scenario cost process is active."""
    observed_cost_models: list[dict[str, float]] = []
    original = runner_module.run_simulation

    def capture(config_arg: Any, returns: pd.DataFrame) -> RunResult:
        portfolio = getattr(config_arg, "portfolio", None)
        if isinstance(portfolio, Mapping):
            cost_model = portfolio.get("cost_model")
            if isinstance(cost_model, Mapping):
                observed_cost_models.append(
                    {
                        "per_trade_bps": float(cost_model.get("per_trade_bps", -1.0)),
                        "half_spread_bps": float(cost_model.get("half_spread_bps", -1.0)),
                    }
                )
        return original(config_arg, returns)

    monkeypatch.setattr(runner_module, "run_simulation", capture)
    _run_weighted_nav_scenario(
        base_bps=40.0,
        scenario_costs={
            "kind": "regime_stochastic",
            "default_regime": "calm",
            "calm": {"trade_cost_bps": {"kind": "fixed", "value": 0.0}},
        },
    )
    assert observed_cost_models
    assert all(
        entry["per_trade_bps"] == 0.0 and entry["half_spread_bps"] == 0.0
        for entry in observed_cost_models
    )


def test_nav_extract_receives_gross_returns_when_scenario_costs_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard: passing only net_returns (None) falls back to equal-weight NAV."""

    captured: list[pd.Series | None] = []
    original = MonteCarloRunner._extract_nav_series

    def spy_extract(
        self: MonteCarloRunner,
        run_result: Any,
        context: Any,
        *,
        returns: pd.Series | None = None,
    ) -> pd.Series | None:
        captured.append(returns)
        return original(self, run_result, context, returns=returns)

    monkeypatch.setattr(MonteCarloRunner, "_extract_nav_series", spy_extract)
    _run_weighted_nav_scenario()
    assert len(captured) == 2
    for returns in captured:
        assert isinstance(returns, pd.Series)
        assert not returns.empty


def test_nav_user_weighted_named_regression_fails_when_returns_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate-break guard: pre-fix passes only net_returns (None) into NAV extraction."""

    original = MonteCarloRunner._extract_nav_series
    original_run_sim = runner_module.run_simulation

    def equal_weight_portfolio_run(*args: Any, **kwargs: Any) -> RunResult:
        res = original_run_sim(*args, **kwargs)
        equal_weight = res.details.get("portfolio_equal_weight_combined")
        if isinstance(equal_weight, pd.Series):
            res.portfolio = equal_weight
        return res

    def legacy_nav_extract(
        self: MonteCarloRunner,
        run_result: Any,
        context: Any,
        *,
        returns: pd.Series | None = None,
    ) -> pd.Series | None:
        # Ignore the explicit user-weighted stream; mirror returns=net_returns only.
        return original(self, run_result, context, returns=None)

    monkeypatch.setattr(runner_module, "run_simulation", equal_weight_portfolio_run)
    monkeypatch.setattr(MonteCarloRunner, "_extract_nav_series", legacy_nav_extract)
    results, sim_runs = _run_weighted_nav_scenario()
    with pytest.raises(AssertionError, match="Series are different"):
        for evaluation, run_result in zip(results.evaluations, sim_runs, strict=True):
            user_weighted = run_result.details["portfolio_user_weight"]
            expected_nav = _expected_nav_from_returns(user_weighted)
            pd.testing.assert_series_equal(evaluation.nav_series, expected_nav)


def test_nav_path_metrics_counts_periods_strictly_below_running_peak() -> None:
    dates = pd.date_range("2024-01-31", periods=7, freq="ME")
    # A return to exactly the prior peak (1.2) is not underwater.
    nav = pd.Series([1.0, 1.2, 1.1, 1.2, 0.9, 1.0, 1.3], index=dates)

    metrics = MonteCarloRunner._nav_path_metrics(nav)

    assert metrics["time_underwater"] == 3
    assert isinstance(metrics["time_underwater"], int)
    assert metrics["terminal_wealth"] == pytest.approx(1.3)


def test_nav_path_metrics_normalises_by_initial_nav_and_monotone_is_never_underwater() -> None:
    dates = pd.date_range("2024-01-31", periods=4, freq="ME")
    nav = pd.Series([2.0, 2.2, 2.4, 3.0], index=dates)

    metrics = MonteCarloRunner._nav_path_metrics(nav)

    assert metrics == {"terminal_wealth": pytest.approx(1.5), "time_underwater": 0}


_COST_DATES = pd.date_range("2024-01-31", periods=4, freq="ME")
# Gross returns never draw down; the 3% debit in March pushes net NAV below its peak.
_COST_GROSS_RETURNS = pd.Series([0.0, 0.02, 0.01, 0.01], index=_COST_DATES)
_COST_DEBITS = pd.Series([0.0, 0.0, 0.03, 0.0], index=_COST_DATES)
_COST_TERMINAL_WEALTH = 1.02 * 0.98 * 1.01


def _evaluate_with_scenario_costs(monkeypatch: pytest.MonkeyPatch) -> StrategyEvaluation:
    runner = MonteCarloRunner(
        _scenario("two_layer"), base_config=_base_config(), price_history=_price_history()
    )

    def _fake_run_simulation(_config: Any, _returns: pd.DataFrame) -> RunResult:
        return RunResult(
            metrics=pd.DataFrame({"cagr": [0.2]}, index=["user_weight"]),
            details={
                "portfolio_user_weight": _COST_GROSS_RETURNS,
                "periods_per_year": 12.0,
                "risk_free_out_sample": pd.Series(0.0, index=_COST_DATES),
            },
            seed=0,
            environment={},
        )

    def _fake_costs(*_args: Any) -> CostProcessOutput:
        zeros = pd.Series(0.0, index=_COST_DATES)
        return CostProcessOutput(
            regimes=pd.Series("calm", index=_COST_DATES),
            cost_bps=zeros,
            slippage_multiplier=pd.Series(1.0, index=_COST_DATES),
            turnover=zeros,
            transaction_costs=_COST_DEBITS,
            cost_drag=_COST_DEBITS,
            total_cost_drag=float(_COST_DEBITS.sum()),
        )

    monkeypatch.setattr(runner_module, "run_simulation", _fake_run_simulation)
    monkeypatch.setattr(runner, "_maybe_sample_costs", _fake_costs)
    context = runner_module._PathContext(
        path_id=3,
        prices=pd.DataFrame(),
        returns=pd.DataFrame({"AssetA": _COST_GROSS_RETURNS.to_numpy()}, index=_COST_DATES),
        score_frame=pd.DataFrame(),
        path_hash="cost-hash",
        seed=5,
    )
    return runner._evaluate_strategy(StrategyVariant(name="StrategyA"), context)


def test_evaluate_strategy_nav_metrics_use_net_returns_with_scenario_costs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation = _evaluate_with_scenario_costs(monkeypatch)

    assert evaluation.metric_source == "scenario_cost_net"
    assert evaluation.metrics["total_cost_drag"] == pytest.approx(0.03)
    # Net NAV: 1.0, 1.02, 0.9996, 1.009596 -> two periods below the 1.02 peak.
    assert evaluation.metrics["time_underwater"] == 2
    assert evaluation.metrics["terminal_wealth"] == pytest.approx(_COST_TERMINAL_WEALTH)
    assert evaluation.nav_series is not None
    assert evaluation.metrics["terminal_wealth"] == pytest.approx(evaluation.nav_series.iloc[-1])

    frame = build_results_frame([evaluation])
    assert frame.loc[0, "time_underwater"] == 2
    assert frame.loc[0, "terminal_wealth"] == pytest.approx(_COST_TERMINAL_WEALTH)


def test_evaluate_strategy_omits_nav_metrics_when_nav_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = MonteCarloRunner(
        _scenario("two_layer"), base_config=_base_config(), price_history=_price_history()
    )

    def _fake_run_simulation(_config: Any, _returns: pd.DataFrame) -> RunResult:
        return RunResult(
            metrics=pd.DataFrame({"cagr": [0.2]}, index=["user_weight"]),
            details={},
            seed=0,
            environment={},
        )

    monkeypatch.setattr(runner_module, "run_simulation", _fake_run_simulation)
    context = runner_module._PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=pd.DataFrame({"AssetA": [0.01, 0.02]}, index=_COST_DATES[:2]),
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=1,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="StrategyA"), context)

    assert evaluation.nav_series is None
    assert "terminal_wealth" not in evaluation.metrics
    assert "time_underwater" not in evaluation.metrics


def _multi_asset_daily_price_history() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=600, freq="B")
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "AssetA": 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(dates))),
            "AssetB": 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.008, len(dates))),
            "AssetC": 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.009, len(dates))),
        },
        index=dates,
    )


def test_daily_input_monthly_eval_scenario_cost_annualization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Daily input evaluated monthly must annualize net scenario-cost metrics at 12/yr."""
    from trend_analysis.util.frequency import detect_frequency

    scenario = _scenario("two_layer")
    scenario.monte_carlo.n_paths = 1
    scenario.monte_carlo.horizon_years = 2.0
    scenario.monte_carlo.frequency = "D"
    scenario.monte_carlo.seed = 7
    scenario.strategy_set["curated"] = [StrategyVariant(name="DailyInMonthlyEval", curated=True)]
    scenario.costs = {
        "kind": "regime_stochastic",
        "default_regime": "calm",
        "calm": {"trade_cost_bps": {"kind": "fixed", "value": 50.0}},
    }

    base = _base_config()
    base["data"]["frequency"] = "D"
    base["vol_adjust"] = {"enabled": True, "target_vol": 0.12, "window": {"length": 6}}
    base["multi_period"] = {
        "frequency": "M",
        "in_sample_len": 6,
        "out_sample_len": 3,
        "start": "2020-01",
        "end": "2022-12",
    }

    observed_periods_per_year: list[float] = []
    original_compute_stats = runner_module._compute_stats

    def _spy_compute_stats(
        df: pd.DataFrame,
        rf: pd.Series,
        *,
        periods_per_year: float,
        **kwargs: Any,
    ) -> dict[str, Any]:
        observed_periods_per_year.append(float(periods_per_year))
        return original_compute_stats(df, rf, periods_per_year=periods_per_year, **kwargs)

    monkeypatch.setattr(runner_module, "_compute_stats", _spy_compute_stats)

    runner = MonteCarloRunner(
        scenario,
        base_config=base,
        price_history=_multi_asset_daily_price_history(),
    )
    result = runner.run(jobs=1)

    assert not result.errors, result.errors
    assert result.metadata["simulation_frequency"] == "D"
    assert observed_periods_per_year == [12.0]
    assert len(result.evaluations) == 1

    evaluation = result.evaluations[0]
    assert evaluation.metric_source == "scenario_cost_net"
    costs = evaluation.diagnostic["costs"]
    gross_returns = costs["gross_returns"]
    debits = costs["applied_debits"]
    net_returns = costs["net_returns"]

    assert isinstance(net_returns.index, pd.DatetimeIndex)
    assert len(net_returns) >= 2
    assert detect_frequency(net_returns.index).code == "M"
    assert debits.sum() > 0.0
    pd.testing.assert_series_equal(net_returns, gross_returns.astype(float) - debits)

    expected_cagr = float((1.0 + net_returns).prod() ** (12.0 / len(net_returns)) - 1.0)
    expected_vol = float(net_returns.std(ddof=1) * np.sqrt(12.0))
    daily_cagr = float((1.0 + net_returns).prod() ** (252.0 / len(net_returns)) - 1.0)
    daily_vol = float(net_returns.std(ddof=1) * np.sqrt(252.0))

    assert evaluation.metrics["cagr"] == pytest.approx(expected_cagr)
    assert evaluation.metrics["vol"] == pytest.approx(expected_vol)
    assert not np.isclose(evaluation.metrics["cagr"], daily_cagr)
    assert not np.isclose(evaluation.metrics["vol"], daily_vol)
    assert result.results_frame.loc[0, "cagr"] == pytest.approx(expected_cagr)
    assert result.results_frame.loc[0, "vol"] == pytest.approx(expected_vol)


def test_daily_evaluated_control_retains_cadence_and_scenario_cost_debits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A daily evaluated control keeps 252/yr annualization and leaves cost debits unchanged."""
    daily_dates = pd.date_range("2024-01-02", periods=20, freq="B")
    daily_gross = pd.Series(
        np.resize([0.0020, -0.0010, 0.0030, -0.0005, 0.0015], len(daily_dates)),
        index=daily_dates,
        dtype=float,
    )
    daily_debits = pd.Series(0.0, index=daily_dates, dtype=float)
    daily_debits.iloc[[0, 5, 10, 15]] = [0.0004, 0.0003, 0.0005, 0.0002]
    expected_debits = daily_debits.copy()

    scenario = _scenario("two_layer")
    scenario.monte_carlo.frequency = "D"
    base = _base_config()
    base["data"]["frequency"] = "D"
    runner = MonteCarloRunner(scenario, base_config=base, price_history=_daily_price_history())

    def _fake_run_simulation(_config: Any, _returns: pd.DataFrame) -> RunResult:
        return RunResult(
            metrics=pd.DataFrame({"cagr": [0.1]}, index=["user_weight"]),
            details={
                "portfolio_user_weight": daily_gross,
                "risk_free_out_sample": pd.Series(0.0, index=daily_dates),
            },
            seed=0,
            environment={},
        )

    def _fake_costs(*_args: Any) -> CostProcessOutput:
        zeros = pd.Series(0.0, index=daily_dates)
        return CostProcessOutput(
            regimes=pd.Series("calm", index=daily_dates),
            cost_bps=zeros,
            slippage_multiplier=pd.Series(1.0, index=daily_dates),
            turnover=zeros,
            transaction_costs=daily_debits,
            cost_drag=daily_debits,
            total_cost_drag=float(daily_debits.sum()),
        )

    observed_periods_per_year: list[float] = []
    original_compute_stats = runner_module._compute_stats

    def _spy_compute_stats(
        df: pd.DataFrame,
        rf: pd.Series,
        *,
        periods_per_year: float,
        **kwargs: Any,
    ) -> dict[str, Any]:
        observed_periods_per_year.append(float(periods_per_year))
        return original_compute_stats(df, rf, periods_per_year=periods_per_year, **kwargs)

    monkeypatch.setattr(runner_module, "run_simulation", _fake_run_simulation)
    monkeypatch.setattr(runner, "_maybe_sample_costs", _fake_costs)
    monkeypatch.setattr(runner_module, "_compute_stats", _spy_compute_stats)

    context = runner_module._PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=pd.DataFrame({"AssetA": daily_gross.to_numpy()}, index=daily_dates),
        score_frame=pd.DataFrame(),
        path_hash="daily-control",
        seed=7,
    )
    evaluation = runner._evaluate_strategy(StrategyVariant(name="DailyControl"), context)

    assert evaluation.metric_source == "scenario_cost_net"
    assert observed_periods_per_year == [252.0]

    costs = evaluation.diagnostic["costs"]
    pd.testing.assert_series_equal(costs["transaction_costs"], expected_debits)
    pd.testing.assert_series_equal(costs["applied_debits"], expected_debits)
    expected_net = daily_gross - expected_debits
    pd.testing.assert_series_equal(costs["net_returns"], expected_net)

    expected_cagr = float((1.0 + expected_net).prod() ** (252.0 / len(expected_net)) - 1.0)
    expected_vol = float(expected_net.std(ddof=1) * np.sqrt(252.0))
    monthly_cagr = float((1.0 + expected_net).prod() ** (12.0 / len(expected_net)) - 1.0)
    monthly_vol = float(expected_net.std(ddof=1) * np.sqrt(12.0))

    assert evaluation.metrics["cagr"] == pytest.approx(expected_cagr)
    assert evaluation.metrics["vol"] == pytest.approx(expected_vol)
    assert not np.isclose(evaluation.metrics["cagr"], monthly_cagr)
    assert not np.isclose(evaluation.metrics["vol"], monthly_vol)


def test_resolve_net_periods_per_year_annualization_fallbacks() -> None:
    from types import SimpleNamespace

    daily_cfg = SimpleNamespace(data={"frequency": "D"})
    monthly_cfg = SimpleNamespace(data={"frequency": "M"})

    monthly_series = pd.Series(
        [0.01, 0.02], index=pd.date_range("2024-01-31", periods=2, freq="ME")
    )
    assert MonteCarloRunner._resolve_net_periods_per_year(monthly_series, {}, daily_cfg) == 12.0

    daily_series = pd.Series([0.001, 0.002], index=pd.date_range("2024-01-02", periods=2, freq="B"))
    assert MonteCarloRunner._resolve_net_periods_per_year(daily_series, {}, monthly_cfg) == 252.0

    weekly_series = pd.Series(
        [0.005, 0.004], index=pd.date_range("2024-01-05", periods=2, freq="W-FRI")
    )
    assert MonteCarloRunner._resolve_net_periods_per_year(weekly_series, {}, daily_cfg) == 52.0

    single_obs = pd.Series([0.01], index=pd.DatetimeIndex(["2024-01-31"]))
    assert (
        MonteCarloRunner._resolve_net_periods_per_year(
            single_obs,
            {"period_results": [{"periods_per_year": 12}]},
            daily_cfg,
        )
        == 12.0
    )
    assert MonteCarloRunner._resolve_net_periods_per_year(single_obs, {}, daily_cfg) == 252.0

    numeric_index_series = pd.Series([0.01, 0.02], index=pd.RangeIndex(2))
    assert (
        MonteCarloRunner._resolve_net_periods_per_year(
            numeric_index_series,
            {"periods_per_year": 12.0},
            daily_cfg,
        )
        == 12.0
    )
