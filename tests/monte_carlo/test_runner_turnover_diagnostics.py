from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import trend_analysis.multi_period.engine as mp_engine
from trend.config_schema import CoreConfigError
from trend_analysis.api import RunResult, run_simulation
from trend_analysis.monte_carlo.results import (
    StrategyEvaluation,
    build_diagnostics_frame,
)
from trend_analysis.monte_carlo.runner import MonteCarloRunner, _PathContext
from trend_analysis.monte_carlo.scenario import MonteCarloScenario
from trend_analysis.monte_carlo.strategy import StrategyVariant
from trend_analysis.regimes import normalise_settings
from trend_analysis.risk import periods_per_year_from_code


def _base_config(
    max_turnover: object | None = None,
    *,
    regime_cfg: dict[str, object] | None = None,
    sample_split: dict[str, str] | None = None,
) -> dict[str, object]:
    portfolio: dict[str, object] = {"cost_model": {"per_trade_bps": 0.0, "half_spread_bps": 0.0}}
    if max_turnover is not None:
        portfolio["max_turnover"] = max_turnover
    regime_payload = regime_cfg if regime_cfg is not None else {}
    return {
        "version": "1",
        "data": {
            "date_column": "Date",
            "frequency": "M",
            "risk_free_column": None,
            "allow_risk_free_fallback": True,
        },
        "preprocessing": {},
        "vol_adjust": {},
        "sample_split": sample_split if sample_split is not None else {},
        "portfolio": portfolio,
        "metrics": {},
        "regime": regime_payload,
        "export": {},
        "run": {},
        "benchmarks": {},
    }


def _scenario() -> MonteCarloScenario:
    return MonteCarloScenario(
        name="diagnostic_test",
        base_config="base.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
        },
        return_model={"kind": "stationary_bootstrap"},
        enable_fold_runs=False,
    )


def test_runner_records_turnover_and_binding(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02]})
    turnover = pd.Series([0.1, 0.25], index=dates, name="turnover")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled},
        seed=0,
        environment={},
        turnover=turnover,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(_scenario(), base_config=_base_config(max_turnover=0.2))
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    pdt.assert_series_equal(diagnostic["turnover"], turnover)
    expected_binding = pd.Series(
        [False, True],
        index=dates,
        name="turnover_cap_binding",
    )
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding)
    pdt.assert_series_equal(evaluation.turnover, turnover)
    pdt.assert_series_equal(evaluation.turnover_cap_binding, expected_binding)


def test_runner_records_turnover_per_path(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")

    def _fake_generate_path_context(
        self,
        *,
        path_id: int,
        fold_id: int | None = None,
        **_kwargs,
    ) -> _PathContext:
        if path_id == 0:
            values = [0.01, 0.02]
        else:
            values = [0.03, 0.04]
        returns = pd.DataFrame({"Date": dates, "Asset": values})
        return _PathContext(
            fold_id=fold_id,
            path_id=path_id,
            prices=pd.DataFrame(),
            returns=returns,
            score_frame=pd.DataFrame(),
            path_hash=f"hash-{path_id}",
            seed=path_id,
        )

    def _fake_run_simulation(*_args, **_kwargs):
        returns = _kwargs.get("returns")
        if returns is None and len(_args) > 1:
            returns = _args[1]
        series = pd.Series(
            returns["Asset"].to_numpy(),
            index=pd.to_datetime(returns["Date"].values),
            name="turnover",
        )
        out_scaled = pd.DataFrame({"Asset": returns["Asset"].to_numpy()}, index=series.index)
        metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
        return RunResult(
            metrics=metrics,
            details={"out_sample_scaled": out_scaled},
            seed=0,
            environment={},
            turnover=series,
        )

    monkeypatch.setattr(MonteCarloRunner, "_generate_path_context", _fake_generate_path_context)
    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(_scenario(), base_config=_base_config(max_turnover=1.0))
    strategies = [StrategyVariant(name="base")]
    evaluations, errors = runner._run_two_layer(
        model=object(),
        n_periods=2,
        strategies=strategies,
        path_seeds=[1, 2],
        progress_callback=None,
        jobs=1,
        fold_id=None,
    )

    assert not errors
    assert len(evaluations) == 2
    evaluation_by_path = {evaluation.path_id: evaluation for evaluation in evaluations}
    expected_a = pd.Series([0.01, 0.02], index=dates, name="turnover")
    expected_b = pd.Series([0.03, 0.04], index=dates, name="turnover")
    pdt.assert_series_equal(evaluation_by_path[0].turnover, expected_a, check_freq=False)
    pdt.assert_series_equal(evaluation_by_path[1].turnover, expected_b, check_freq=False)


def test_run_persists_turnover_per_period_and_path(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    price_history = pd.DataFrame(
        {
            "AssetA": [100.0, 101.0, 102.0, 103.0],
            "AssetB": [50.0, 51.0, 52.0, 53.0],
        },
        index=pd.date_range("2020-12-31", periods=4, freq="ME"),
    )

    def _fake_generate_path_context(
        self,
        *,
        path_id: int,
        **_kwargs,
    ) -> _PathContext:
        base = 0.01 if path_id == 0 else 0.04
        returns = pd.DataFrame(
            {
                "Date": dates,
                "Asset": [base, base + 0.01, base + 0.02],
            }
        )
        return _PathContext(
            path_id=path_id,
            prices=pd.DataFrame(),
            returns=returns,
            score_frame=pd.DataFrame(),
            path_hash=f"hash-{path_id}",
            seed=path_id,
        )

    def _fake_run_simulation(*_args, **_kwargs):
        returns = _kwargs.get("returns")
        if returns is None and len(_args) > 1:
            returns = _args[1]
        series = pd.Series(
            returns["Asset"].to_numpy(),
            index=pd.to_datetime(returns["Date"].values),
            name="turnover",
        )
        out_scaled = pd.DataFrame({"Asset": series.to_numpy()}, index=series.index)
        metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
        return RunResult(
            metrics=metrics,
            details={"out_sample_scaled": out_scaled},
            seed=0,
            environment={},
            turnover=series,
        )

    monkeypatch.setattr(MonteCarloRunner, "_generate_path_context", _fake_generate_path_context)
    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        MonteCarloRunner, "_build_seeds", lambda *_args, **_kwargs: ([101, 202], [None, None])
    )
    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    scenario = MonteCarloScenario(
        name="turnover_output",
        base_config="base.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 2,
            "horizon_years": 0.25,
            "frequency": "M",
        },
        return_model={"kind": "stationary_bootstrap"},
        enable_fold_runs=False,
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(max_turnover=1.0),
        price_history=price_history,
    )

    results = runner.run(jobs=1)

    diagnostics = results.diagnostics_frame
    assert diagnostics is not None
    assert len(diagnostics) == 6

    expected_keys = {(path_id, date) for path_id in (0, 1) for date in dates}
    observed_keys = set(zip(diagnostics["path_id"].to_list(), diagnostics["period"].to_list()))
    assert observed_keys == expected_keys
    assert diagnostics["turnover"].notna().all()


def test_run_persists_binding_indicator_per_period_and_path(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    price_history = pd.DataFrame(
        {
            "AssetA": [100.0, 101.0, 102.0, 103.0],
            "AssetB": [50.0, 51.0, 52.0, 53.0],
        },
        index=pd.date_range("2020-12-31", periods=4, freq="ME"),
    )
    cap = 0.2
    near_cap = cap - 5e-13
    below_cap = cap - 2e-6

    def _fake_generate_path_context(
        self,
        *,
        path_id: int,
        **_kwargs,
    ) -> _PathContext:
        values = [near_cap, below_cap, cap] if path_id == 0 else [below_cap, near_cap, cap]
        returns = pd.DataFrame({"Date": dates, "Asset": values})
        return _PathContext(
            path_id=path_id,
            prices=pd.DataFrame(),
            returns=returns,
            score_frame=pd.DataFrame(),
            path_hash=f"hash-{path_id}",
            seed=path_id,
        )

    def _fake_run_simulation(*_args, **_kwargs):
        returns = _kwargs.get("returns")
        if returns is None and len(_args) > 1:
            returns = _args[1]
        series = pd.Series(
            returns["Asset"].to_numpy(),
            index=pd.to_datetime(returns["Date"].values),
            name="turnover",
        )
        out_scaled = pd.DataFrame({"Asset": series.to_numpy()}, index=series.index)
        metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
        return RunResult(
            metrics=metrics,
            details={"out_sample_scaled": out_scaled},
            seed=0,
            environment={},
            turnover=series,
        )

    monkeypatch.setattr(MonteCarloRunner, "_generate_path_context", _fake_generate_path_context)
    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        MonteCarloRunner, "_build_seeds", lambda *_args, **_kwargs: ([7, 13], [None, None])
    )
    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    scenario = MonteCarloScenario(
        name="turnover_binding",
        base_config="base.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 2,
            "horizon_years": 0.25,
            "frequency": "M",
        },
        return_model={"kind": "stationary_bootstrap"},
        enable_fold_runs=False,
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(max_turnover=cap),
        price_history=price_history,
    )

    results = runner.run(jobs=1)
    diagnostics = results.diagnostics_frame
    assert diagnostics is not None
    assert diagnostics["turnover_cap_binding"].notna().all()

    expected_keys = {(path_id, date) for path_id in (0, 1) for date in dates}
    observed_keys = set(zip(diagnostics["path_id"].to_list(), diagnostics["period"].to_list()))
    assert observed_keys == expected_keys

    binding_map = {
        (row.path_id, row.period): bool(row.turnover_cap_binding)
        for row in diagnostics.itertuples(index=False)
    }
    assert binding_map[(0, dates[0])] is True
    assert binding_map[(0, dates[1])] is False
    assert binding_map[(0, dates[2])] is True
    assert binding_map[(1, dates[0])] is False
    assert binding_map[(1, dates[1])] is True
    assert binding_map[(1, dates[2])] is True


def test_runner_records_turnover_from_details_series(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02, 0.03]})
    turnover = pd.Series([0.2], index=dates[:1], name="turnover")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02, 0.03]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled, "turnover": turnover},
        seed=0,
        environment={},
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(_scenario(), base_config=_base_config(max_turnover=1.0))
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    expected_turnover = pd.Series([0.2, 0.0, 0.0], index=dates, name="turnover")

    pdt.assert_series_equal(evaluation.turnover, expected_turnover)
    diagnostic = evaluation.diagnostic or {}
    pdt.assert_series_equal(diagnostic["turnover"], expected_turnover)


def test_runner_run_exposes_realized_turnover(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    returns_by_path = {
        0: [0.01, 0.02],
        1: [0.03, 0.04],
    }
    log_returns = pd.DataFrame(
        {("Asset", path): np.log1p(values) for path, values in returns_by_path.items()},
        index=dates,
    )
    log_returns.columns = pd.MultiIndex.from_tuples(log_returns.columns, names=["asset", "path"])
    prices = np.exp(log_returns).cumprod() * 100.0

    class _StubSample:
        def __init__(self, prices: pd.DataFrame, log_returns: pd.DataFrame) -> None:
            self.prices = prices
            self.log_returns = log_returns

    class _StubModel:
        def sample_prices(
            self,
            *,
            n_periods: int,
            n_paths: int,
            frequency: str,
            seed: int | None,
        ) -> _StubSample:
            assert n_periods == len(dates)
            assert n_paths == len(returns_by_path)
            return _StubSample(prices, log_returns)

    def _fake_build_price_model(*_args, **_kwargs) -> _StubModel:
        return _StubModel()

    def _fake_run_simulation(config, returns, *_args, **_kwargs):
        series = pd.Series(
            returns["Asset"].to_numpy(),
            index=pd.to_datetime(returns["Date"].values),
            name="turnover",
        )
        out_scaled = pd.DataFrame({"Asset": returns["Asset"].to_numpy()}, index=series.index)
        metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
        return RunResult(
            metrics=metrics,
            details={"out_sample_scaled": out_scaled},
            seed=0,
            environment={},
            turnover=series,
        )

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    history = pd.DataFrame(
        {"Asset": [100.0, 101.0, 102.0]},
        index=pd.date_range("2020-01-31", periods=3, freq="ME"),
    )
    scenario = MonteCarloScenario(
        name="diagnostic_test",
        base_config="base.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 2,
            "horizon_years": 2 / 12,
            "frequency": "M",
        },
        return_model={"kind": "stationary_bootstrap"},
        enable_fold_runs=False,
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(max_turnover=1.0),
        price_history=history,
    )

    results = runner.run(jobs=1)

    evaluation_by_path = {evaluation.path_id: evaluation for evaluation in results.evaluations}
    expected_a = pd.Series([0.01, 0.02], index=dates, name="turnover")
    expected_b = pd.Series([0.03, 0.04], index=dates, name="turnover")
    pdt.assert_series_equal(evaluation_by_path[0].turnover, expected_a, check_freq=False)
    pdt.assert_series_equal(evaluation_by_path[1].turnover, expected_b, check_freq=False)


def test_single_period_cap_ignores_out_of_sample_proxy() -> None:
    """Regime turnover caps must follow in-sample proxy data, not future path tail."""
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    fund_a = [0.02, -0.01, 0.03, 0.01, 0.15, -0.15]
    fund_b = [-0.01, 0.02, -0.01, 0.02, -0.15, 0.15]
    in_calm = [0.08, 0.08, 0.08, 0.08]
    oos_stress_tail = [-0.40, -0.40]
    oos_calm_tail = [0.40, 0.40]
    in_stress = [0.08, 0.08, -0.40, -0.40]

    def _returns_frame(regime_proxy: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Date": dates,
                "FundA": fund_a,
                "FundB": fund_b,
                "RegimeProxy": regime_proxy,
                "RF": np.zeros(len(dates)),
            }
        )

    base_config = {
        "version": "1",
        "data": {
            "date_column": "Date",
            "frequency": "M",
            "risk_free_column": "RF",
            "allow_risk_free_fallback": False,
        },
        "preprocessing": {},
        "vol_adjust": {},
        "sample_split": {"method": "ratio", "ratio": 0.7},
        "portfolio": {
            "cost_model": {"per_trade_bps": 0.0, "half_spread_bps": 0.0},
            "max_turnover": {"calm": 0.80, "stress": 0.05},
            "selection_mode": "all",
            "weighting": {"name": "equal"},
            "custom_weights": {"FundA": 70.0, "FundB": 30.0},
            "previous_weights": {"FundA": 30.0, "FundB": 70.0},
        },
        "metrics": {},
        "regime": {
            "enabled": True,
            "proxy": "RegimeProxy",
            "method": "rolling_return",
            "lookback": 1,
            "smoothing": 1,
            "threshold": 0.0,
            "neutral_band": 0.0,
            "risk_on_label": "calm",
            "risk_off_label": "stress",
            "default_label": "calm",
        },
        "export": {},
        "run": {},
        "benchmarks": {},
    }
    runner = MonteCarloRunner(
        _scenario(),
        base_config=base_config,
    )

    def _simulate_path(
        regime_proxy: list[float], path_id: int
    ) -> tuple[float, float, Mapping[str, float]]:
        returns = _returns_frame(regime_proxy)
        context = _PathContext(
            path_id=path_id,
            prices=pd.DataFrame(),
            returns=returns,
            score_frame=pd.DataFrame(),
            path_hash=f"path-{path_id}",
            seed=path_id,
        )
        config = runner._build_strategy_config(
            StrategyVariant(name="base"), seed=1, context=context
        )
        runner._apply_regime_turnover_caps(config, context)
        cap = config.portfolio["max_turnover"]
        assert isinstance(cap, (int, float))
        result = run_simulation(config, returns)
        turnover = result.turnover
        assert turnover is not None and not turnover.empty
        details = result.details or {}
        weights = details.get("fund_weights")
        assert isinstance(weights, Mapping)
        return float(cap), float(turnover.iloc[0]), weights

    cap_a, turnover_a, weights_a = _simulate_path(in_calm + oos_stress_tail, path_id=0)
    cap_b, turnover_b, weights_b = _simulate_path(in_calm + oos_calm_tail, path_id=1)
    cap_ctl, turnover_ctl, weights_ctl = _simulate_path(
        in_stress + oos_stress_tail,
        path_id=2,
    )

    assert cap_a == pytest.approx(0.80)
    assert cap_b == pytest.approx(0.80)
    assert cap_ctl == pytest.approx(0.05)
    assert turnover_a == pytest.approx(turnover_b)
    assert dict(weights_a) == dict(weights_b)
    assert turnover_ctl == pytest.approx(0.05)
    assert turnover_ctl < turnover_a


def test_in_sample_returns_slices_resolved_window() -> None:
    """Regime proxy inputs must match the canonical in-sample window only."""
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": list(range(6))})

    ratio_slice = MonteCarloRunner._in_sample_returns(returns, {"method": "ratio", "ratio": 0.5})
    assert len(ratio_slice) == 3
    assert list(ratio_slice["Date"]) == list(dates[:3])

    explicit_slice = MonteCarloRunner._in_sample_returns(
        returns,
        {
            "in_start": "2020-02",
            "in_end": "2020-04",
            "out_start": "2020-05",
            "out_end": "2020-06",
        },
    )
    assert list(explicit_slice["Asset"]) == [1, 2, 3]
    assert explicit_slice["Date"].iloc[0] == pd.Timestamp("2020-02-29")
    assert explicit_slice["Date"].iloc[-1] == pd.Timestamp("2020-04-30")


def test_runner_resolves_regime_turnover_caps(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, -0.02, -0.03]})
    turnover = pd.Series([0.1, 0.08, 0.2], index=dates, name="turnover")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02, 0.03]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled},
        seed=0,
        environment={},
        turnover=turnover,
    )
    captured: dict[str, object] = {}

    def _fake_run_simulation(config, *_args, **_kwargs):
        captured["max_turnover"] = config.portfolio.get("max_turnover")
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(
        _scenario(),
        base_config=_base_config(
            max_turnover={"calm": 0.15, "stress": 0.12},
            regime_cfg={
                "enabled": True,
                "proxy": "Asset",
                "method": "rolling_return",
                "lookback": 1,
                "smoothing": 1,
                "threshold": 0.0,
                "neutral_band": 0.0,
                "risk_on_label": "calm",
                "risk_off_label": "stress",
                "default_label": "calm",
            },
            sample_split={
                "in_start": "2021-01",
                "in_end": "2021-03",
                "out_start": "2021-03",
                "out_end": "2021-03",
            },
        ),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    assert captured["max_turnover"] == pytest.approx(0.12)
    expected_binding = pd.Series(
        [False, False, True],
        index=dates,
        name="turnover_cap_binding",
    )
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding)


def test_runner_caches_regime_labels(monkeypatch) -> None:
    dates = pd.date_range("2023-01-31", periods=3, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, -0.02, 0.03]})
    call_count = {"count": 0}

    def _fake_compute_regimes(series, settings, *, freq, periods_per_year):
        call_count["count"] += 1
        template = ["calm", "stress", "stress"]
        labels = template[: len(series)]
        return pd.Series(labels, index=series.index, name="regime")

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.compute_regimes",
        _fake_compute_regimes,
    )

    runner = MonteCarloRunner(
        _scenario(),
        base_config=_base_config(
            max_turnover={"calm": 0.2, "stress": 0.1},
            regime_cfg={
                "enabled": True,
                "proxy": "Asset",
                "method": "rolling_return",
                "lookback": 1,
                "smoothing": 1,
                "threshold": 0.0,
                "neutral_band": 0.0,
                "risk_on_label": "calm",
                "risk_off_label": "stress",
                "default_label": "calm",
            },
            sample_split={
                "in_start": "2023-01",
                "in_end": "2023-03",
                "out_start": "2023-03",
                "out_end": "2023-03",
            },
        ),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    config_a = runner._build_strategy_config(StrategyVariant(name="a"), seed=1)
    config_b = runner._build_strategy_config(StrategyVariant(name="b"), seed=2)

    runner._apply_regime_turnover_caps(config_a, context)
    runner._apply_regime_turnover_caps(config_b, context)

    assert call_count["count"] == 1
    assert config_a.portfolio["max_turnover"] == pytest.approx(0.1)
    assert config_b.portfolio["max_turnover"] == pytest.approx(0.1)


def test_resolve_turnover_cap_for_context_selects_regime(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, -0.02]})

    def _fake_compute_regimes(series, _settings, *, freq, periods_per_year):
        del freq, periods_per_year
        labels = ["calm", "stress"][: len(series)]
        if len(labels) == 1:
            labels = ["stress"]
        return pd.Series(labels, index=series.index, name="regime")

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.compute_regimes",
        _fake_compute_regimes,
    )

    runner = MonteCarloRunner(
        _scenario(),
        base_config=_base_config(
            max_turnover={"calm": 0.25, "stress": 0.1},
            regime_cfg={
                "enabled": True,
                "proxy": "Asset",
                "method": "rolling_return",
                "lookback": 1,
                "smoothing": 1,
                "threshold": 0.0,
                "neutral_band": 0.0,
                "risk_on_label": "calm",
                "risk_off_label": "stress",
                "default_label": "calm",
            },
            sample_split={"method": "ratio", "ratio": 0.7},
        ),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )
    config = runner._build_strategy_config(StrategyVariant(name="base"), seed=1, context=context)

    resolved = runner._resolve_turnover_cap_for_context(
        config,
        context,
        config.portfolio["max_turnover"],
    )
    assert resolved == pytest.approx(0.1)


def test_resolve_turnover_cap_for_context_invalid_mapping_raises(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, -0.02]})

    def _fake_compute_regimes(series, _settings, *, freq, periods_per_year):
        del series, freq, periods_per_year
        return pd.Series(["calm", "calm"], index=dates, name="regime")

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.compute_regimes",
        _fake_compute_regimes,
    )

    runner = MonteCarloRunner(
        _scenario(),
        base_config=_base_config(
            max_turnover={"mystery": 0.2},
            regime_cfg={
                "enabled": True,
                "proxy": "Asset",
                "method": "rolling_return",
                "lookback": 1,
                "smoothing": 1,
                "threshold": 0.0,
                "neutral_band": 0.0,
                "risk_on_label": "calm",
                "risk_off_label": "stress",
                "default_label": "calm",
            },
        ),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )
    config = runner._build_strategy_config(StrategyVariant(name="base"), seed=1)

    with pytest.raises(CoreConfigError):
        runner._resolve_turnover_cap_for_context(
            config,
            context,
            config.portfolio["max_turnover"],
        )


def test_runner_regime_cache_key_includes_proxy_window(monkeypatch) -> None:
    dates_a = pd.date_range("2020-01-31", periods=3, freq="ME")
    dates_b = pd.date_range("2021-01-31", periods=3, freq="ME")
    returns_a = pd.DataFrame({"Date": dates_a, "Asset": [0.01, 0.02, 0.03]})
    returns_b = pd.DataFrame({"Date": dates_b, "Asset": [-0.03, 0.02, 0.01]})

    calls: list[pd.Timestamp] = []

    def _fake_compute_regimes(series, settings, *, freq, periods_per_year):
        del freq, periods_per_year
        calls.append(series.index[0])
        return pd.Series([settings.risk_on_label] * len(series), index=series.index, dtype="string")

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.compute_regimes",
        _fake_compute_regimes,
    )

    base_config = _base_config(
        max_turnover={"calm": 0.2},
        regime_cfg={
            "enabled": True,
            "proxy": "Asset",
            "method": "rolling_return",
            "lookback": 1,
            "smoothing": 1,
            "threshold": 0.0,
            "neutral_band": 0.0,
            "risk_on_label": "calm",
            "risk_off_label": "stress",
            "default_label": "calm",
        },
        sample_split={"method": "ratio", "ratio": 0.7},
    )
    runner = MonteCarloRunner(_scenario(), base_config=base_config)
    split_cfg = {"method": "ratio", "ratio": 0.7}

    context_a = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns_a,
        score_frame=pd.DataFrame(),
        path_hash="shared",
        seed=123,
    )
    context_b = _PathContext(
        path_id=1,
        prices=pd.DataFrame(),
        returns=returns_b,
        score_frame=pd.DataFrame(),
        path_hash="shared",
        seed=123,
    )

    config_a = runner._build_strategy_config(
        StrategyVariant(name="base"), seed=1, context=context_a
    )
    config_b = runner._build_strategy_config(
        StrategyVariant(name="base"), seed=2, context=context_b
    )
    max_turnover = config_a.portfolio["max_turnover"]
    runner._resolve_turnover_cap_for_context(config_a, context_a, max_turnover)
    runner._resolve_turnover_cap_for_context(config_b, context_b, max_turnover)

    assert len(calls) == 2

    proxy_a = runner._build_regime_proxy_series(
        runner._in_sample_returns(context_a.returns, split_cfg),
        "Asset",
    )
    proxy_b = runner._build_regime_proxy_series(
        runner._in_sample_returns(context_b.returns, split_cfg),
        "Asset",
    )
    assert proxy_a is not None and proxy_b is not None
    settings = normalise_settings(config_a.regime)

    def _proxy_window(proxy: pd.Series) -> tuple[object, ...]:
        return (
            proxy.index[0],
            proxy.index[-1],
            len(proxy),
            tuple(float(value) for value in proxy.to_numpy()),
        )

    key_a = runner._regime_cache_key(
        context_a,
        "Asset",
        _proxy_window(proxy_a),
        "M",
        periods_per_year_from_code("M"),
        settings,
    )
    key_b = runner._regime_cache_key(
        context_b,
        "Asset",
        _proxy_window(proxy_b),
        "M",
        periods_per_year_from_code("M"),
        settings,
    )

    assert key_a != key_b

    calls.clear()
    shared_dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    returns_calm = pd.DataFrame({"Date": shared_dates, "Asset": [0.01, 0.02, 0.03]})
    returns_stress = pd.DataFrame({"Date": shared_dates, "Asset": [-0.03, -0.02, -0.01]})

    def _classify_regimes(series, settings, *, freq, periods_per_year):
        del freq, periods_per_year
        label = settings.risk_on_label if float(series.iloc[-1]) > 0 else settings.risk_off_label
        calls.append(label)
        return pd.Series([label] * len(series), index=series.index, dtype="string")

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.compute_regimes",
        _classify_regimes,
    )

    for idx, frame in enumerate((returns_calm, returns_stress)):
        ctx = _PathContext(
            path_id=idx,
            prices=pd.DataFrame(),
            returns=frame,
            score_frame=pd.DataFrame(),
            path_hash="same-dates",
            seed=123,
        )
        cfg = runner._build_strategy_config(StrategyVariant(name="base"), seed=1, context=ctx)
        runner._resolve_turnover_cap_for_context(cfg, ctx, cfg.portfolio["max_turnover"])

    assert calls == ["calm", "stress"]

    ctx_repeat = _PathContext(
        path_id=2,
        prices=pd.DataFrame(),
        returns=returns_calm,
        score_frame=pd.DataFrame(),
        path_hash="same-dates",
        seed=123,
    )
    cfg_repeat = runner._build_strategy_config(
        StrategyVariant(name="base"), seed=1, context=ctx_repeat
    )
    runner._resolve_turnover_cap_for_context(
        cfg_repeat, ctx_repeat, cfg_repeat.portfolio["max_turnover"]
    )
    assert calls == ["calm", "stress"]


def test_multi_period_turnover_caps_and_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    history_dates = pd.date_range("2019-06-30", periods=7, freq="ME")
    price_history = pd.DataFrame(
        {
            "Asset": [100.0, 102.0, 101.0, 103.0, 100.0, 98.0, 99.0],
            "AssetB": [90.0, 91.0, 89.0, 90.0, 88.0, 87.0, 88.0],
            "RF": np.full(len(history_dates), 100.0),
        },
        index=history_dates,
    )

    resolved_caps: list[float] = []
    original_resolver = mp_engine._resolve_max_turnover_cap

    def _capture_cap(
        in_df: pd.DataFrame,
        *,
        max_turnover_cfg: Any,
        regime_settings: Any,
        benchmarks_cfg: Mapping[str, Any] | None,
        regime_frequency: str,
        regime_ppy: float,
    ) -> float:
        cap = original_resolver(
            in_df,
            max_turnover_cfg=max_turnover_cfg,
            regime_settings=regime_settings,
            benchmarks_cfg=benchmarks_cfg,
            regime_frequency=regime_frequency,
            regime_ppy=regime_ppy,
        )
        resolved_caps.append(cap)
        return cap

    monkeypatch.setattr(mp_engine, "_resolve_max_turnover_cap", _capture_cap)

    base_config = _base_config(
        max_turnover={"calm": 0.2, "stress": 0.8},
        regime_cfg={
            "enabled": True,
            "proxy": "Asset",
            "method": "rolling_return",
            "lookback": 1,
            "smoothing": 1,
            "threshold": 0.0,
            "neutral_band": 0.0,
            "risk_on_label": "calm",
            "risk_off_label": "stress",
            "default_label": "calm",
        },
    )
    base_config["portfolio"].update(
        {
            "policy": "threshold_hold",
            "selection_mode": "all",
            "weighting": {"name": "equal"},
        }
    )
    base_config["data"]["allow_risk_free_fallback"] = False
    base_config["data"]["risk_free_column"] = "RF"
    base_config["multi_period"] = {
        "frequency": "M",
        "in_sample_len": 2,
        "out_sample_len": 2,
        "start": "2020-01",
        "end": "2020-06",
        "min_funds": 0,
        "max_funds": 2,
    }

    scenario = MonteCarloScenario(
        name="multi_period_regime_caps",
        base_config="base.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 0.5,
            "frequency": "M",
            "seed": 7,
        },
        return_model={"kind": "stationary_bootstrap", "params": {"mean_block_len": 1}},
        enable_fold_runs=False,
    )

    runner = MonteCarloRunner(
        scenario,
        base_config=base_config,
        price_history=price_history,
    )

    results = runner.run(jobs=1)

    assert results.diagnostics_frame is not None
    diagnostics = results.diagnostics_frame
    diagnostics = diagnostics[
        (diagnostics["path_id"] == 0) & (diagnostics["strategy"] == "base")
    ].sort_values("period")

    expected_periods = ["2020-03-31", "2020-05-31"]
    assert diagnostics["period"].tolist() == expected_periods
    assert "turnover_cap_regime" in diagnostics.columns
    diagnostics_regimes = diagnostics["turnover_cap_regime"].tolist()
    assert set(diagnostics_regimes) == {"riskon", "riskoff"}
    assert len(set(diagnostics_regimes)) >= 2
    assert "calm" not in diagnostics["turnover_cap_regime"].tolist()
    assert "stress" not in diagnostics["turnover_cap_regime"].tolist()

    turnover = diagnostics["turnover"].tolist()
    assert sorted(resolved_caps) == [pytest.approx(0.2), pytest.approx(0.8)]

    evaluation = results.evaluations[0]
    expected_index = pd.Index(expected_periods, name="period")
    expected_turnover = pd.Series(turnover, index=expected_index, name="turnover")
    pdt.assert_series_equal(evaluation.turnover, expected_turnover, check_freq=False)

    diagnostic = evaluation.diagnostic or {}
    cap_regimes = diagnostic.get("turnover_cap_regime")
    assert isinstance(cap_regimes, pd.Series)
    cap_regimes = cap_regimes.reindex(expected_index)
    cap_regime_list = cap_regimes.tolist()
    assert set(cap_regime_list) == {"riskon", "riskoff"}
    regime_labels = cap_regime_list
    assert len(set(regime_labels)) >= 2

    cap_series = diagnostic.get("turnover_cap")
    assert isinstance(cap_series, pd.Series)
    cap_series = cap_series.reindex(expected_index)

    caps_by_regime = {"riskon": 0.2, "riskoff": 0.8}
    expected_caps = [caps_by_regime[label] for label in cap_regime_list]
    pdt.assert_series_equal(
        cap_series,
        pd.Series(expected_caps, index=expected_index, name="turnover_cap"),
        check_freq=False,
    )

    binding = [turn >= cap for turn, cap in zip(turnover, cap_series.tolist(), strict=True)]
    assert binding == diagnostics["turnover_cap_binding"].tolist()

    mismatch_config = _base_config(
        max_turnover={"mystery": 0.3},
        regime_cfg=base_config["regime"],
    )
    mismatch_config["portfolio"].update(
        {key: value for key, value in base_config["portfolio"].items() if key != "max_turnover"}
    )
    mismatch_config["data"] = dict(base_config["data"])
    mismatch_config["multi_period"] = dict(base_config["multi_period"])

    mismatch_runner = MonteCarloRunner(
        scenario,
        base_config=mismatch_config,
        price_history=price_history,
    )

    mismatch_results = mismatch_runner.run(jobs=1)
    assert mismatch_results.errors
    assert any("mystery" in error.message for error in mismatch_results.errors)


def test_runner_normalizes_regime_turnover_caps(monkeypatch) -> None:
    dates = pd.date_range("2022-01-31", periods=2, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02]})
    turnover = pd.Series([0.15, 0.12], index=dates, name="turnover")
    regimes = pd.Series(["Risk-On", "Risk-Off"], index=dates, name="regime")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled, "regime_labels_out": regimes},
        seed=0,
        environment={},
        turnover=turnover,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(
        _scenario(),
        base_config=_base_config(max_turnover={"risk_on": 0.2, "risk_off": 0.1}),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    expected_binding = pd.Series(
        [False, True],
        index=dates,
        name="turnover_cap_binding",
    )
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding)


def test_runner_maps_calm_stress_caps_to_risk_labels(monkeypatch) -> None:
    dates = pd.date_range("2022-06-30", periods=2, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02]})
    turnover = pd.Series([0.12, 0.22], index=dates, name="turnover")
    regimes = pd.Series(["Risk-On", "Risk-Off"], index=dates, name="regime")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled, "regime_labels_out": regimes},
        seed=0,
        environment={},
        turnover=turnover,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(
        _scenario(),
        base_config=_base_config(max_turnover={"calm": 0.15, "stress": 0.2}),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    expected_binding = pd.Series(
        [False, True],
        index=dates,
        name="turnover_cap_binding",
    )
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding)


def test_runner_uses_period_results_for_binding(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02]})
    turnover = pd.Series(
        [0.12, 0.3],
        index=pd.Index(["2021-01", "2021-02"], name="period"),
        name="turnover",
    )
    period_results = [
        {
            "period": ("2020-11", "2020-12", "2021-01", "2021-01"),
            "regime_labels_out": pd.Series(["Risk-On"], index=[0]),
        },
        {
            "period": ("2020-12", "2021-01", "2021-02", "2021-02"),
            "regime_labels_out": pd.Series(["Risk-Off"], index=[0]),
        },
    ]
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"period_results": period_results, "turnover": turnover},
        seed=0,
        environment={},
        turnover=turnover,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(
        _scenario(),
        base_config=_base_config(max_turnover={"calm": 0.15, "stress": 0.25}),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    expected_binding = pd.Series(
        [False, True],
        index=turnover.index,
        name="turnover_cap_binding",
    )
    pdt.assert_series_equal(diagnostic["turnover"], turnover)
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding)


def test_runner_resolves_guard_regime_turnover_caps(monkeypatch) -> None:
    dates = pd.date_range("2021-03-31", periods=3, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02, 0.03]})
    turnover = pd.Series([0.1, 0.08, 0.2], index=dates, name="turnover")
    regimes = pd.Series(["Risk-On", "Risk-Off", "Risk-On"], index=dates, name="regime")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02, 0.03]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled, "regime_labels_out": regimes},
        seed=0,
        environment={},
        turnover=turnover,
    )
    captured: dict[str, object] = {}

    def _fake_run_simulation(config, *_args, **_kwargs):
        captured["max_turnover"] = config.portfolio.get("max_turnover")
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    scenario = MonteCarloScenario(
        name="diagnostic_test",
        base_config="base.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
        },
        return_model={"kind": "stationary_bootstrap"},
        enable_fold_runs=False,
        strategy_set={
            "curated": ["base"],
            "guards": {"max_turnover": {"calm": 0.15, "stress": 0.05}},
        },
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(max_turnover=0.2),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    assert captured["max_turnover"] == {"calm": 0.15, "stress": 0.05}
    expected_binding = pd.Series(
        [False, True, True],
        index=dates,
        name="turnover_cap_binding",
    )
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding)


def test_runner_resolves_regime_caps_per_period(monkeypatch) -> None:
    dates = pd.date_range("2021-06-30", periods=3, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02, 0.03]})
    turnover = pd.Series([0.09, 0.09, 0.11], index=dates, name="turnover")
    regimes = pd.Series(["Risk-On", "Risk-Off", "Risk-On"], index=dates, name="regime")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02, 0.03]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled, "regime_labels_out": regimes},
        seed=0,
        environment={},
        turnover=turnover,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(
        _scenario(),
        base_config=_base_config(max_turnover={"calm": 0.1, "stress": 0.08}),
    )
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=456,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    expected_binding = pd.Series(
        [False, True, True],
        index=dates,
        name="turnover_cap_binding",
    )
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding)


def test_runner_uses_risk_diagnostics_turnover_value(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02]})
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={
            "out_sample_scaled": out_scaled,
            "risk_diagnostics": {"turnover_value": 0.3},
        },
        seed=0,
        environment={},
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(_scenario(), base_config=_base_config(max_turnover=0.25))
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    expected_turnover = pd.Series([0.3, 0.0], index=dates, name="turnover")
    expected_binding = pd.Series(
        [True, False],
        index=dates,
        name="turnover_cap_binding",
    )
    pdt.assert_series_equal(diagnostic["turnover"], expected_turnover)
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding)


def test_runner_aligns_sparse_turnover_series_across_periods(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02, 0.03]})
    turnover = pd.Series([0.12], index=[dates[0]], name="turnover")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02, 0.03]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled},
        seed=0,
        environment={},
        turnover=turnover,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(_scenario(), base_config=_base_config(max_turnover=0.2))
    context = _PathContext(
        path_id=1,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=321,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    expected_turnover = pd.Series([0.12, 0.0, 0.0], index=dates, name="turnover")
    pdt.assert_series_equal(diagnostic["turnover"], expected_turnover)


def test_runner_places_scalar_opening_turnover_on_first_date(monkeypatch) -> None:
    dates = pd.date_range("2021-05-31", periods=3, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02, 0.03]})
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={},
        seed=0,
        environment={},
        turnover=0.2,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(_scenario(), base_config=_base_config(max_turnover=0.15))
    context = _PathContext(
        path_id=2,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=999,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}

    expected_turnover = pd.Series([0.2, 0.0, 0.0], index=dates, name="turnover")
    expected_turnover.index.name = "Date"
    expected_binding = pd.Series(
        [True, False, False],
        index=dates,
        name="turnover_cap_binding",
    )
    expected_binding.index.name = "Date"
    pdt.assert_series_equal(diagnostic["turnover"], expected_turnover, check_freq=False)
    pdt.assert_series_equal(diagnostic["turnover_cap_binding"], expected_binding, check_freq=False)
    pdt.assert_series_equal(evaluation.turnover, expected_turnover, check_freq=False)
    pdt.assert_series_equal(evaluation.turnover_cap_binding, expected_binding, check_freq=False)


def test_scalar_opening_turnover_named_regression_fails_when_rebroadcasts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate-break guard: scalar opening turnover must not broadcast across OOS dates."""

    @staticmethod
    def _rebroadcast(value: float, out_index: pd.Index) -> pd.Series:
        return pd.Series(float(value), index=out_index, name="turnover")

    monkeypatch.setattr(MonteCarloRunner, "_sparse_opening_turnover", _rebroadcast)

    dates = pd.date_range("2021-05-31", periods=3, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02, 0.03]})
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={},
        seed=0,
        environment={},
        turnover=0.2,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(_scenario(), base_config=_base_config(max_turnover=0.15))
    context = _PathContext(
        path_id=2,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=999,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostic = evaluation.diagnostic or {}
    expected_turnover = pd.Series([0.2, 0.0, 0.0], index=dates, name="turnover")
    expected_turnover.index.name = "Date"
    with pytest.raises(AssertionError):
        pdt.assert_series_equal(diagnostic["turnover"], expected_turnover, check_freq=False)


def test_results_include_turnover_binding_diagnostics(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    turnover = pd.Series([0.1, 0.25], index=dates, name="turnover")
    binding = pd.Series([False, True], index=dates, name="turnover_cap_binding")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=0,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=123,
        diagnostic={"turnover": turnover, "turnover_cap_binding": binding},
    )

    def _fake_run_mode(*_args, **_kwargs):
        return [evaluation], []

    def _fake_build_price_model(*_args, **_kwargs):
        return object()

    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)
    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)

    history = pd.DataFrame({"Asset": [100.0, 101.0]}, index=dates)
    runner = MonteCarloRunner(_scenario(), base_config=_base_config(), price_history=history)
    results = runner.run()

    diagnostics = results.diagnostics_frame
    assert diagnostics is not None

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [0, 0],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [123, 123],
            "period": list(dates),
            "turnover": [0.1, 0.25],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [False, True],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_runner_diagnostics_frame_reports_binding(monkeypatch) -> None:
    dates = pd.date_range("2021-04-30", periods=2, freq="ME")
    returns = pd.DataFrame({"Date": dates, "Asset": [0.01, 0.02]})
    turnover = pd.Series([0.1, 0.3], index=dates, name="turnover")
    out_scaled = pd.DataFrame({"Asset": [0.01, 0.02]}, index=dates)
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
    run_result = RunResult(
        metrics=metrics,
        details={"out_sample_scaled": out_scaled},
        seed=0,
        environment={},
        turnover=turnover,
    )

    def _fake_run_simulation(*_args, **_kwargs):
        return run_result

    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    runner = MonteCarloRunner(_scenario(), base_config=_base_config(max_turnover=0.2))
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=returns,
        score_frame=pd.DataFrame(),
        path_hash="hash",
        seed=123,
    )

    evaluation = runner._evaluate_strategy(StrategyVariant(name="base"), context)
    diagnostics = build_diagnostics_frame([evaluation]).reset_index(drop=True)

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [0, 0],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [123, 123],
            "period": list(dates),
            "turnover": [0.1, 0.3],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [False, True],
        }
    )
    pdt.assert_frame_equal(diagnostics, expected)


def test_results_include_binding_for_multiple_paths(monkeypatch) -> None:
    dates = pd.date_range("2021-02-28", periods=2, freq="ME")
    turnover_a = pd.Series([0.05, 0.15], index=dates, name="turnover")
    binding_a = pd.Series([False, True], index=dates, name="turnover_cap_binding")
    turnover_b = pd.Series([0.08, 0.04], index=dates, name="turnover")
    binding_b = pd.Series([True, False], index=dates, name="turnover_cap_binding")
    evaluation_a = StrategyEvaluation(
        fold_id=None,
        path_id=0,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash-a",
        seed=123,
        diagnostic={"turnover": turnover_a, "turnover_cap_binding": binding_a},
    )
    evaluation_b = StrategyEvaluation(
        fold_id=None,
        path_id=1,
        strategy_name="alt",
        metrics={"cagr": 0.2},
        metric_source="metrics",
        path_hash="hash-b",
        seed=321,
        diagnostic={"turnover": turnover_b, "turnover_cap_binding": binding_b},
    )

    def _fake_run_mode(*_args, **_kwargs):
        return [evaluation_a, evaluation_b], []

    def _fake_build_price_model(*_args, **_kwargs):
        return object()

    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)
    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)

    history = pd.DataFrame({"Asset": [100.0, 101.0]}, index=dates)
    runner = MonteCarloRunner(_scenario(), base_config=_base_config(), price_history=history)
    results = runner.run()

    diagnostics = results.diagnostics_frame
    assert diagnostics is not None

    expected = pd.DataFrame(
        {
            "fold_id": [None, None, None, None],
            "path_id": [0, 0, 1, 1],
            "strategy": ["base", "base", "alt", "alt"],
            "path_hash": ["hash-a", "hash-a", "hash-b", "hash-b"],
            "seed": [123, 123, 321, 321],
            "period": list(dates) + list(dates),
            "turnover": [0.05, 0.15, 0.08, 0.04],
            "turnover_cap_regime": [None, None, None, None],
            "turnover_cap_binding": [False, True, True, False],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_results_include_binding_from_evaluation_fields(monkeypatch) -> None:
    dates = pd.date_range("2021-08-31", periods=2, freq="ME")
    turnover = pd.Series([0.09, 0.2], index=dates, name="turnover")
    binding = pd.Series([False, True], index=dates, name="turnover_cap_binding")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=3,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=55,
        turnover=turnover,
        turnover_cap_binding=binding,
    )

    def _fake_run_mode(*_args, **_kwargs):
        return [evaluation], []

    def _fake_build_price_model(*_args, **_kwargs):
        return object()

    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)
    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)

    history = pd.DataFrame({"Asset": [100.0, 101.0]}, index=dates)
    runner = MonteCarloRunner(_scenario(), base_config=_base_config(), price_history=history)
    results = runner.run()

    diagnostics = results.diagnostics_frame
    assert diagnostics is not None

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [3, 3],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [55, 55],
            "period": list(dates),
            "turnover": [0.09, 0.2],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [False, True],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_results_expose_turnover_series_on_evaluations(monkeypatch) -> None:
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    turnover = pd.Series([0.12, 0.18], index=dates, name="turnover")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=0,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=123,
        diagnostic={"turnover": turnover},
    )

    def _fake_run_mode(*_args, **_kwargs):
        return [evaluation], []

    def _fake_build_price_model(*_args, **_kwargs):
        return object()

    monkeypatch.setattr(MonteCarloRunner, "_run_mode", _fake_run_mode)
    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)

    history = pd.DataFrame({"Asset": [100.0, 101.0]}, index=dates)
    runner = MonteCarloRunner(_scenario(), base_config=_base_config(), price_history=history)
    results = runner.run()

    assert results.evaluations
    diagnostic = results.evaluations[0].diagnostic or {}
    pdt.assert_series_equal(diagnostic["turnover"], turnover)


def test_build_diagnostics_frame_expands_binding_indicator() -> None:
    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    turnover = pd.Series([0.05, 0.2, 0.1], index=dates, name="turnover")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=1,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=7,
        diagnostic={"turnover": turnover, "turnover_cap_binding": True},
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None, None],
            "path_id": [1, 1, 1],
            "strategy": ["base", "base", "base"],
            "path_hash": ["hash", "hash", "hash"],
            "seed": [7, 7, 7],
            "period": list(dates),
            "turnover": [0.05, 0.2, 0.1],
            "turnover_cap_regime": [None, None, None],
            "turnover_cap_binding": [True, True, True],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_expands_false_binding_indicator() -> None:
    dates = pd.date_range("2021-07-31", periods=2, freq="ME")
    turnover = pd.Series([0.04, 0.06], index=dates, name="turnover")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=4,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=12,
        diagnostic={"turnover": turnover, "turnover_cap_binding": False},
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [4, 4],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [12, 12],
            "period": list(dates),
            "turnover": [0.04, 0.06],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [False, False],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_preserves_fold_id_and_binding() -> None:
    dates = pd.date_range("2021-03-31", periods=2, freq="ME")
    turnover = pd.Series([0.08, 0.12], index=dates, name="turnover")
    binding = pd.Series([True, False], index=dates, name="turnover_cap_binding")
    evaluation = StrategyEvaluation(
        fold_id=1,
        path_id=7,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=21,
        diagnostic={"turnover": turnover, "turnover_cap_binding": binding},
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [1, 1],
            "path_id": [7, 7],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [21, 21],
            "period": list(dates),
            "turnover": [0.08, 0.12],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [True, False],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_includes_binding_without_turnover() -> None:
    dates = pd.date_range("2022-01-31", periods=2, freq="ME")
    binding = pd.Series([True, False], index=dates, name="turnover_cap_binding")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=2,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=11,
        diagnostic={"turnover_cap_binding": binding},
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [2, 2],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [11, 11],
            "period": list(dates),
            "turnover": [None, None],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [True, False],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_includes_turnover_without_binding() -> None:
    dates = pd.date_range("2022-06-30", periods=2, freq="ME")
    turnover = pd.Series([0.11, 0.09], index=dates, name="turnover")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=4,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=17,
        diagnostic={"turnover": turnover},
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [4, 4],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [17, 17],
            "period": list(dates),
            "turnover": [0.11, 0.09],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [None, None],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_includes_binding_for_multiple_paths() -> None:
    dates = pd.date_range("2023-01-31", periods=2, freq="ME")
    turnover_a = pd.Series([0.05, 0.1], index=dates, name="turnover")
    turnover_b = pd.Series([0.2, 0.3], index=dates, name="turnover")
    evaluation_a = StrategyEvaluation(
        fold_id=None,
        path_id=0,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash-a",
        seed=5,
        diagnostic={"turnover": turnover_a, "turnover_cap_binding": False},
    )
    evaluation_b = StrategyEvaluation(
        fold_id=None,
        path_id=1,
        strategy_name="alt",
        metrics={"cagr": 0.2},
        metric_source="metrics",
        path_hash="hash-b",
        seed=6,
        diagnostic={
            "turnover": turnover_b,
            "turnover_cap_binding": pd.Series([True, False], index=dates),
        },
    )

    diagnostics = build_diagnostics_frame([evaluation_a, evaluation_b])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None, None, None],
            "path_id": [0, 0, 1, 1],
            "strategy": ["base", "base", "alt", "alt"],
            "path_hash": ["hash-a", "hash-a", "hash-b", "hash-b"],
            "seed": [5, 5, 6, 6],
            "period": list(dates) + list(dates),
            "turnover": [0.05, 0.1, 0.2, 0.3],
            "turnover_cap_regime": [None, None, None, None],
            "turnover_cap_binding": [False, False, True, False],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_uses_evaluation_fields() -> None:
    dates = pd.date_range("2024-06-30", periods=2, freq="ME")
    turnover = pd.Series([0.07, 0.09], index=dates, name="turnover")
    binding = pd.Series([False, True], index=dates, name="turnover_cap_binding")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=9,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=19,
        turnover=turnover,
        turnover_cap_binding=binding,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [9, 9],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [19, 19],
            "period": list(dates),
            "turnover": [0.07, 0.09],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [False, True],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_uses_evaluation_binding_with_diagnostic_turnover() -> None:
    dates = pd.date_range("2024-09-30", periods=2, freq="ME")
    turnover = pd.Series([0.12, 0.18], index=dates, name="turnover")
    binding = pd.Series([True, False], index=dates, name="turnover_cap_binding")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=10,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=29,
        diagnostic={"turnover": turnover},
        turnover_cap_binding=binding,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [10, 10],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [29, 29],
            "period": list(dates),
            "turnover": [0.12, 0.18],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [True, False],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_expands_scalar_turnover_with_binding_series() -> None:
    dates = pd.date_range("2024-01-31", periods=2, freq="ME")
    binding = pd.Series([True, False], index=dates, name="turnover_cap_binding")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=3,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=13,
        diagnostic={"turnover": 0.2, "turnover_cap_binding": binding},
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [3, 3],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [13, 13],
            "period": list(dates),
            "turnover": [0.2, 0.2],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [True, False],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_build_diagnostics_frame_expands_scalar_binding_from_evaluation() -> None:
    dates = pd.date_range("2025-02-28", periods=2, freq="ME")
    turnover = pd.Series([0.14, 0.16], index=dates, name="turnover")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=11,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=31,
        diagnostic={"turnover": turnover},
        turnover_cap_binding=True,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [11, 11],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [31, 31],
            "period": list(dates),
            "turnover": [0.14, 0.16],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [True, True],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)


def test_monte_carlo_run_records_turnover_for_each_path_period(monkeypatch) -> None:
    dates = pd.date_range("2022-01-31", periods=3, freq="ME")
    returns_by_path = {
        0: [0.01, 0.02, 0.03],
        1: [0.04, 0.05, 0.06],
    }
    log_returns = pd.DataFrame(
        {("Asset", path): np.log1p(values) for path, values in returns_by_path.items()},
        index=dates,
    )
    log_returns.columns = pd.MultiIndex.from_tuples(log_returns.columns, names=["asset", "path"])
    prices = np.exp(log_returns).cumprod() * 100.0

    class _StubSample:
        def __init__(self, prices: pd.DataFrame, log_returns: pd.DataFrame) -> None:
            self.prices = prices
            self.log_returns = log_returns

    class _StubModel:
        def sample_prices(
            self,
            *,
            n_periods: int,
            n_paths: int,
            frequency: str,
            seed: int | None,
        ) -> _StubSample:
            assert n_periods == len(dates)
            assert n_paths == len(returns_by_path)
            return _StubSample(prices, log_returns)

    def _fake_build_price_model(*_args, **_kwargs) -> _StubModel:
        return _StubModel()

    def _fake_run_simulation(config, returns, *_args, **_kwargs):
        series = pd.Series(
            returns["Asset"].to_numpy(),
            index=pd.to_datetime(returns["Date"].values),
            name="turnover",
        )
        out_scaled = pd.DataFrame({"Asset": returns["Asset"].to_numpy()}, index=series.index)
        metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
        return RunResult(
            metrics=metrics,
            details={"out_sample_scaled": out_scaled},
            seed=0,
            environment={},
            turnover=series,
        )

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    history = pd.DataFrame(
        {"Asset": [100.0, 101.0, 102.0]},
        index=pd.date_range("2020-01-31", periods=3, freq="ME"),
    )
    scenario = MonteCarloScenario(
        name="turnover_paths",
        base_config="base.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 2,
            "horizon_years": 3 / 12,
            "frequency": "M",
        },
        return_model={"kind": "stationary_bootstrap"},
        enable_fold_runs=False,
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(max_turnover=1.0),
        price_history=history,
    )

    results = runner.run(jobs=1)

    diagnostics = results.diagnostics_frame
    assert diagnostics is not None
    assert len(diagnostics) == len(dates) * len(returns_by_path)
    for path_id, values in returns_by_path.items():
        subset = diagnostics[diagnostics["path_id"] == path_id]
        assert list(subset["period"]) == list(dates)
        assert np.allclose(subset["turnover"].to_numpy(), np.array(values))


def test_monte_carlo_run_persists_binding_indicator(monkeypatch) -> None:
    dates = pd.date_range("2022-06-30", periods=2, freq="ME")
    log_returns = pd.DataFrame(
        {("Asset", 0): np.log1p([0.01, 0.02])},
        index=dates,
    )
    log_returns.columns = pd.MultiIndex.from_tuples(log_returns.columns, names=["asset", "path"])
    prices = np.exp(log_returns).cumprod() * 100.0

    class _StubSample:
        def __init__(self, prices: pd.DataFrame, log_returns: pd.DataFrame) -> None:
            self.prices = prices
            self.log_returns = log_returns

    class _StubModel:
        def sample_prices(
            self,
            *,
            n_periods: int,
            n_paths: int,
            frequency: str,
            seed: int | None,
        ) -> _StubSample:
            assert n_periods == len(dates)
            assert n_paths == 1
            return _StubSample(prices, log_returns)

    def _fake_build_price_model(*_args, **_kwargs) -> _StubModel:
        return _StubModel()

    def _fake_run_simulation(config, returns, *_args, **_kwargs):
        turnover = pd.Series(
            [0.0999995, 0.099998],
            index=pd.to_datetime(returns["Date"].values),
            name="turnover",
        )
        out_scaled = pd.DataFrame({"Asset": returns["Asset"].to_numpy()}, index=turnover.index)
        metrics = pd.DataFrame({"cagr": [0.1]}, index=["user_weight"])
        return RunResult(
            metrics=metrics,
            details={"out_sample_scaled": out_scaled},
            seed=0,
            environment={},
            turnover=turnover,
        )

    monkeypatch.setattr(MonteCarloRunner, "_build_price_model", _fake_build_price_model)
    monkeypatch.setattr(
        "trend_analysis.monte_carlo.runner.run_simulation",
        _fake_run_simulation,
    )

    history = pd.DataFrame(
        {"Asset": [100.0, 101.0, 102.0]},
        index=pd.date_range("2020-01-31", periods=3, freq="ME"),
    )
    scenario = MonteCarloScenario(
        name="binding_indicator",
        base_config="base.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 2 / 12,
            "frequency": "M",
        },
        return_model={"kind": "stationary_bootstrap"},
        enable_fold_runs=False,
    )
    runner = MonteCarloRunner(
        scenario,
        base_config=_base_config(max_turnover=0.1),
        price_history=history,
    )

    results = runner.run(jobs=1)

    diagnostics = results.diagnostics_frame
    assert diagnostics is not None
    assert list(diagnostics["period"]) == list(dates)
    assert list(diagnostics["turnover_cap_binding"]) == [True, False]


def test_single_period_scenario_costs_preserve_gross_and_debit_opening_once() -> None:
    """End-to-end single-period paths debit opening turnover on the first return only."""
    dates = pd.date_range("2020-01-31", periods=10, freq="ME")
    returns = pd.DataFrame(
        {
            "Date": dates,
            "AssetA": np.linspace(0.01, 0.02, len(dates)),
            "AssetB": np.linspace(0.008, 0.018, len(dates)),
        }
    )
    base_config = _base_config()
    base_config["sample_split"] = {"method": "ratio", "ratio": 0.5}
    base_config["portfolio"] = {
        "selection_mode": "all",
        "weighting": {"name": "equal"},
        "cost_model": {"per_trade_bps": 0.0, "half_spread_bps": 0.0},
        "custom_weights": {"AssetA": 75.0, "AssetB": 25.0},
    }
    scenario = MonteCarloScenario(
        name="single_period_opening_costs",
        base_config="base.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
            "seed": 7,
        },
        strategy_set={"curated": [StrategyVariant(name="opening_cost")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 3}},
        costs={
            "kind": "regime_stochastic",
            "default_regime": "calm",
            "calm": {
                "trade_cost_bps": {"kind": "fixed", "value": 50.0},
                "slippage_multiplier": 1.0,
            },
        },
    )
    history = pd.DataFrame(
        {
            "AssetA": 100.0 * np.cumprod(1.0 + returns.set_index("Date")["AssetA"]),
            "AssetB": 100.0 * np.cumprod(1.0 + returns.set_index("Date")["AssetB"]),
        },
        index=dates,
    )
    runner = MonteCarloRunner(scenario, base_config=base_config, price_history=history)
    result = runner.run(jobs=1)
    assert not result.errors, result.errors
    evaluation = result.evaluations[0]
    costs = evaluation.diagnostic["costs"]
    gross = costs["gross_returns"].astype(float)
    net = costs["net_returns"].astype(float)
    debits = costs["applied_debits"].astype(float)
    turnover = costs["turnover"].astype(float)
    assert gross.notna().all()
    assert turnover.iloc[0] > 0.0
    assert (turnover.iloc[1:] == 0.0).all()
    assert (debits.iloc[1:] == 0.0).all()
    assert debits.iloc[0] > 0.0
    pdt.assert_series_equal(net, gross - debits)
    pdt.assert_series_equal(net[debits == 0.0], gross[debits == 0.0])
    assert evaluation.turnover is not None
    pdt.assert_series_equal(
        evaluation.turnover.reindex(turnover.index).astype(float),
        turnover,
        check_freq=False,
    )
    expected_nav = (1.0 + net).cumprod()
    nav_index = pd.DatetimeIndex(net.index)
    opening = MonteCarloRunner._nav_opening_timestamp(nav_index)
    expected_nav = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([opening])), expected_nav])
    pdt.assert_series_equal(evaluation.nav_series, expected_nav.rename("NAV"), check_freq=False)


def test_build_diagnostics_frame_uses_evaluation_turnover_with_scalar_binding() -> None:
    dates = pd.date_range("2025-06-30", periods=2, freq="ME")
    turnover = pd.Series([0.05, 0.09], index=dates, name="turnover")
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=12,
        strategy_name="base",
        metrics={"cagr": 0.1},
        metric_source="metrics",
        path_hash="hash",
        seed=37,
        turnover=turnover,
        turnover_cap_binding=False,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    expected = pd.DataFrame(
        {
            "fold_id": [None, None],
            "path_id": [12, 12],
            "strategy": ["base", "base"],
            "path_hash": ["hash", "hash"],
            "seed": [37, 37],
            "period": list(dates),
            "turnover": [0.05, 0.09],
            "turnover_cap_regime": [None, None],
            "turnover_cap_binding": [False, False],
        }
    )
    pdt.assert_frame_equal(diagnostics.reset_index(drop=True), expected)
