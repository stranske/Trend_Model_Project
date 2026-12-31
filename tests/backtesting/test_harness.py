"""Tests for the backtesting harness."""

from __future__ import annotations

import json
import math
from typing import Mapping

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from trend_analysis.backtesting import run_backtest
from trend_analysis.backtesting.harness import (
    BacktestResult,
    CostModel,
    _compute_drawdown,
    _compute_metrics,
    _infer_periods_per_year,
    _initial_weights,
    _json_default,
    _normalise_frequency,
    _normalise_weights,
    _prepare_returns,
    _rebalance_calendar,
    _rolling_sharpe,
    _series_to_dict,
    _to_float,
    _weights_to_dict,
)
from trend_analysis.metrics import sharpe_ratio, sortino_ratio, volatility
from trend_analysis.schedules import normalize_frequency, rebalance_calendar


class MeanWinnerStrategy:
    """Allocate all weight to the asset with the highest trailing mean
    return."""

    def __call__(self, window: pd.DataFrame) -> pd.Series:
        means = window.mean()
        winner = means.idxmax()
        weights = pd.Series(0.0, index=window.columns)
        weights[winner] = 1.0
        return weights


class AlternatingStrategy:
    """Alternate between two assets to force turnover for testing costs."""

    def __init__(self) -> None:
        self.toggle = False

    def __call__(self, window: pd.DataFrame) -> pd.Series:
        weights = pd.Series(0.0, index=window.columns)
        if self.toggle:
            weights.iloc[1] = 1.0
        else:
            weights.iloc[0] = 1.0
        self.toggle = not self.toggle
        return weights


def _synthetic_returns(start: str, periods: int, freq: str = "B") -> pd.DataFrame:
    index = pd.date_range(start=start, periods=periods, freq=freq)
    half = periods // 2
    a_returns = np.concatenate(
        [
            np.full(half, 0.001),
            np.full(periods - half, 0.01),
        ]
    )
    b_returns = np.concatenate(
        [
            np.full(half, 0.015),
            np.full(periods - half, -0.004),
        ]
    )
    return pd.DataFrame({"A": a_returns, "B": b_returns}, index=index)


def test_rolling_and_expanding_windows_diverge() -> None:
    returns = _synthetic_returns("2020-01-01", 260)
    strategy = MeanWinnerStrategy()

    expanding = run_backtest(
        returns,
        strategy,
        rebalance_freq="M",
        window_size=60,
        window_mode="expanding",
        transaction_cost_bps=0.0,
        min_trade=0.0,
    )
    rolling = run_backtest(
        returns,
        strategy,
        rebalance_freq="M",
        window_size=60,
        window_mode="rolling",
        transaction_cost_bps=0.0,
        min_trade=0.0,
    )

    assert expanding.equity_curve.iloc[-1] != rolling.equity_curve.iloc[-1]

    for date, (_, window_end) in expanding.training_windows.items():
        assert window_end == date

    summary = expanding.summary()
    expected_metrics = {
        "cagr",
        "volatility",
        "sortino",
        "calmar",
        "max_drawdown",
        "final_value",
        "sharpe",
    }

    assert expanding.metrics.keys() >= expected_metrics

    assert summary["window_mode"] == "expanding"
    assert summary["calendar"]
    first_calendar_entry = summary["calendar"][0]
    assert isinstance(first_calendar_entry, str)
    assert "metrics" in summary
    assert expected_metrics.issubset(summary["metrics"].keys())
    training_windows = summary["training_windows"]
    assert training_windows
    assert first_calendar_entry in training_windows
    first_window = training_windows[first_calendar_entry]
    assert first_window["end"] == first_calendar_entry
    assert first_window["start"] <= first_calendar_entry
    assert "rolling_sharpe" in summary
    assert "turnover" in summary
    assert "transaction_costs" in summary
    assert "returns" in summary
    returns_summary = summary["returns"]
    assert isinstance(returns_summary, dict)
    if returns_summary:
        first_return_value = next(iter(returns_summary.values()))
        assert isinstance(first_return_value, float)
    assert "weights" in summary
    if summary["weights"]:
        first_weight_entry = next(iter(summary["weights"].values()))
        assert isinstance(first_weight_entry, dict)
        if first_weight_entry:
            first_weight_value = next(iter(first_weight_entry.values()))
            assert isinstance(first_weight_value, float)
    assert json.loads(expanding.to_json())["window_mode"] == "expanding"


def test_transaction_costs_applied_to_turnover() -> None:
    index = pd.date_range("2021-01-01", periods=40, freq="B")
    returns = pd.DataFrame({"A": 0.01, "B": -0.005}, index=index)
    strategy = AlternatingStrategy()

    result = run_backtest(
        returns,
        strategy,
        rebalance_freq="W",
        window_size=5,
        transaction_cost_bps=50,
        min_trade=0.0,
    )

    assert not result.transaction_costs.empty
    first_cost = result.transaction_costs.iloc[0]
    second_cost = result.transaction_costs.iloc[1]
    assert np.isclose(first_cost, 0.005)
    assert np.isclose(second_cost, 0.01)

    active_returns = result.returns.dropna()
    assert np.isclose(active_returns.iloc[0], 0.01 - 0.005)
    assert np.isclose(active_returns.iloc[1], 0.01)

    assert result.turnover.iloc[0] == 1.0
    assert result.turnover.iloc[1] == 2.0

    expected_costs = result.turnover * 0.005
    pdt.assert_series_equal(result.transaction_costs, expected_costs)
    assert result.turnover.gt(0).all()
    assert result.transaction_costs.gt(0).all()

    periods_per_year = _infer_periods_per_year(pd.DatetimeIndex(active_returns.index))
    expected_sortino = sortino_ratio(
        active_returns,
        periods_per_year=periods_per_year,
    )
    summary = result.summary()
    assert summary["metrics"]["sortino"] == pytest.approx(expected_sortino)


def test_cost_model_zero_cost_matches_baseline() -> None:
    returns = _synthetic_returns("2021-01-01", 80)
    strategy_a = AlternatingStrategy()
    baseline = run_backtest(
        returns,
        strategy_a,
        rebalance_freq="M",
        window_size=10,
        transaction_cost_bps=0.0,
        min_trade=0.0,
    )
    strategy_b = AlternatingStrategy()
    explicit_zero = run_backtest(
        returns,
        strategy_b,
        rebalance_freq="M",
        window_size=10,
        transaction_cost_bps=0.0,
        min_trade=0.0,
        cost_model=CostModel(bps_per_trade=0.0, slippage_bps=0.0),
    )

    pdt.assert_series_equal(baseline.returns, explicit_zero.returns)
    assert baseline.transaction_costs.equals(explicit_zero.transaction_costs)


def test_cost_model_slippage_costs_returns() -> None:
    index = pd.date_range("2022-01-01", periods=60, freq="B")
    returns = pd.DataFrame({"A": 0.002, "B": -0.001}, index=index)
    baseline = run_backtest(
        returns,
        AlternatingStrategy(),
        rebalance_freq="W",
        window_size=5,
        transaction_cost_bps=0.0,
        min_trade=0.0,
    )
    model = CostModel(bps_per_trade=25.0, slippage_bps=5.0)
    taxed = run_backtest(
        returns,
        AlternatingStrategy(),
        rebalance_freq="W",
        window_size=5,
        transaction_cost_bps=0.0,
        min_trade=0.0,
        cost_model=model,
    )

    assert taxed.transaction_costs.notna().any()
    expected_costs = taxed.turnover * ((model.bps_per_trade + model.slippage_bps) / 10000.0)
    expected_costs = expected_costs.reindex(taxed.transaction_costs.index).fillna(0.0)
    assert np.allclose(taxed.transaction_costs.values, expected_costs.values)

    active_base = baseline.returns.dropna()
    active_taxed = taxed.returns.dropna()
    assert active_taxed.iloc[0] == pytest.approx(
        active_base.iloc[0] - taxed.transaction_costs.iloc[0]
    )
    assert taxed.equity_curve.iloc[-1] < baseline.equity_curve.iloc[-1]


def test_turnover_cap_and_cost_drag_series() -> None:
    index = pd.date_range("2024-01-31", periods=3, freq="ME")
    returns = pd.DataFrame({"A": 0.0, "B": 0.0}, index=index)

    weights = [
        pd.Series({"A": 0.6, "B": 0.4}),
        pd.Series({"A": 0.2, "B": 0.8}),
        pd.Series({"A": 0.2, "B": 0.8}),
    ]

    def scripted_strategy(_: pd.DataFrame, seq=iter(weights)) -> pd.Series:
        try:
            return next(seq)
        except StopIteration:
            return weights[-1]

    model = CostModel(per_trade_bps=10.0, half_spread_bps=5.0)
    result = run_backtest(
        returns,
        scripted_strategy,
        rebalance_freq="M",
        window_size=1,
        min_trade=0.0,
        turnover_cap=0.8,
        initial_weights={"A": 0.0, "B": 1.0},
        cost_model=model,
    )

    cost_multiplier = (model.effective_per_trade_bps + model.effective_half_spread_bps) / 10000.0
    expected_turnover = pd.Series([0.8, 0.4], index=result.turnover.index)
    pdt.assert_series_equal(result.turnover, expected_turnover)

    expected_costs = expected_turnover * cost_multiplier
    pdt.assert_series_equal(result.transaction_costs, expected_costs)

    expected_drag = pd.Series(
        {index[1]: 0.8 * cost_multiplier, index[2]: 0.4 * cost_multiplier}
    ).reindex(index, fill_value=0.0)
    pdt.assert_series_equal(result.cost_drag.reindex(index), expected_drag)


def test_transaction_costs_drive_expected_drawdown() -> None:
    index = pd.date_range("2021-02-01", periods=12, freq="B")
    returns = pd.DataFrame({"A": 0.005}, index=index)

    def buy_and_hold(_: pd.DataFrame) -> Mapping[str, float]:
        return {"A": 1.0}

    baseline = run_backtest(
        returns,
        buy_and_hold,
        rebalance_freq="B",
        window_size=1,
        transaction_cost_bps=0.0,
        min_trade=0.0,
        cost_model=CostModel(bps_per_trade=0.0, slippage_bps=0.0),
    )
    penalty = CostModel(bps_per_trade=150.0, slippage_bps=0.0)
    taxed = run_backtest(
        returns,
        buy_and_hold,
        rebalance_freq="B",
        window_size=1,
        transaction_cost_bps=0.0,
        min_trade=0.0,
        cost_model=penalty,
    )

    assert not taxed.transaction_costs.empty
    first_cost = taxed.transaction_costs.iloc[0]
    expected_returns = baseline.returns.copy()
    first_active = expected_returns.first_valid_index()
    assert first_active is not None
    expected_returns.loc[first_active] -= first_cost

    expected_equity = (1.0 + expected_returns.fillna(0.0)).cumprod()
    expected_drawdown = expected_equity / expected_equity.cummax() - 1.0

    pdt.assert_series_equal(
        taxed.drawdown.round(12),
        expected_drawdown.round(12),
        check_names=False,
    )
    assert taxed.drawdown.loc[first_active] == pytest.approx(expected_returns.loc[first_active])


def test_min_trade_threshold_clamps_micro_churn() -> None:
    returns = _synthetic_returns("2020-01-01", 80)

    def nudging_strategy(window: pd.DataFrame) -> Mapping[str, float]:
        if window.index[-1].day % 2:
            return {"A": 0.55, "B": 0.45}
        return {"A": 0.6, "B": 0.4}

    baseline = run_backtest(
        returns,
        nudging_strategy,
        rebalance_freq="B",
        window_size=5,
        transaction_cost_bps=0.0,
        min_trade=0.0,
    )
    banded = run_backtest(
        returns,
        nudging_strategy,
        rebalance_freq="B",
        window_size=5,
        transaction_cost_bps=0.0,
        min_trade=0.15,
    )

    assert len(baseline.turnover) >= 2
    second_rebalance = baseline.turnover.index[1]
    assert baseline.turnover.loc[second_rebalance] > 0
    assert banded.turnover.loc[second_rebalance] == pytest.approx(0.0)
    live_weights = banded.weights.dropna(how="all")
    stabilized = live_weights.loc[live_weights.abs().sum(axis=1) > 0]
    assert len(stabilized) >= 2
    pdt.assert_series_equal(
        stabilized.iloc[0],
        stabilized.iloc[1],
        check_names=False,
    )
    non_zero_periods = banded.per_period_turnover[banded.per_period_turnover > 0]
    assert not non_zero_periods.empty
    assert non_zero_periods.iloc[0] == pytest.approx(
        banded.turnover.loc[baseline.turnover.index[0]]
    )


def test_run_backtest_validates_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    base_returns = _synthetic_returns("2020-01-01", 40)
    strategy = MeanWinnerStrategy()

    with pytest.raises(ValueError, match="positive integer"):
        run_backtest(
            base_returns,
            strategy,
            rebalance_freq="M",
            window_size=0,
            transaction_cost_bps=0.0,
            min_trade=0.0,
        )

    with pytest.raises(ValueError, match="window_mode"):
        run_backtest(
            base_returns,
            strategy,
            rebalance_freq="M",
            window_size=5,
            window_mode="diagonal",  # type: ignore[arg-type]
            transaction_cost_bps=0.0,
            min_trade=0.0,
        )

    with pytest.raises(ValueError, match="non-negative"):
        run_backtest(
            base_returns,
            strategy,
            rebalance_freq="M",
            window_size=5,
            transaction_cost_bps=-1,
            min_trade=0.0,
        )

    with pytest.raises(ValueError, match="execution_lag"):
        run_backtest(
            base_returns,
            strategy,
            rebalance_freq="M",
            window_size=5,
            transaction_cost_bps=0.0,
            min_trade=0.0,
            execution_lag=0,
        )

    empty_returns = pd.DataFrame(columns=["A", "B"], index=pd.DatetimeIndex([]))
    with pytest.raises(ValueError, match="numeric columns"):
        run_backtest(
            empty_returns,
            strategy,
            rebalance_freq="M",
            window_size=5,
            transaction_cost_bps=0.0,
            min_trade=0.0,
        )

    with monkeypatch.context() as mp:
        mp.setattr(
            "trend_analysis.backtesting.harness._prepare_returns",
            lambda _: pd.DataFrame(
                columns=["A"], index=pd.DatetimeIndex([], name="Date"), dtype=float
            ),
        )
        with pytest.raises(ValueError, match="at least one row"):
            run_backtest(
                base_returns,
                strategy,
                rebalance_freq="B",
                window_size=2,
                transaction_cost_bps=0.0,
                min_trade=0.0,
            )

    sparse_index = pd.to_datetime(["2020-01-02", "2020-02-02", "2020-03-02"])
    sparse_returns = pd.DataFrame({"A": 0.01, "B": 0.02}, index=sparse_index)
    with monkeypatch.context() as mp:
        mp.setattr(
            "trend_analysis.backtesting.harness._rebalance_calendar",
            lambda *_: pd.DatetimeIndex([]),
        )
        with pytest.raises(ValueError, match="produced no dates"):
            run_backtest(
                sparse_returns,
                strategy,
                rebalance_freq="M",
                window_size=2,
                transaction_cost_bps=0.0,
                min_trade=0.0,
            )

    with pytest.raises(ValueError, match="window_size/execution_lag"):
        run_backtest(
            base_returns.iloc[:5],
            strategy,
            rebalance_freq="B",
            window_size=10,
            transaction_cost_bps=0.0,
            min_trade=0.0,
        )


def test_run_backtest_handles_duplicate_index_slices() -> None:
    index = pd.to_datetime(
        [
            "2020-01-01",
            "2020-01-01",
            "2020-01-02",
            "2020-01-02",
            "2020-01-03",
        ]
    )
    returns = pd.DataFrame({"A": [0.01, 0.02, 0.0, 0.03, 0.04], "B": 0.0}, index=index)

    def constant_strategy(window: pd.DataFrame) -> pd.Series:
        return pd.Series(0.5, index=window.columns)

    result = run_backtest(
        returns,
        constant_strategy,
        rebalance_freq="D",
        window_size=2,
        transaction_cost_bps=10,
        min_trade=0.0,
    )

    # Duplicate index values exercise the slice-handling logic and ensure
    # rebalance windows are still recorded for each date.
    assert result.calendar.tolist() == sorted(result.calendar.tolist())
    assert set(result.training_windows) == set(result.calendar)
    # Verify costs applied once per rebalance despite duplicate slices.
    assert list(result.transaction_costs.index) == list(result.calendar)
    assert np.isclose(result.transaction_costs.iloc[0], 0.001)
    assert np.isclose(result.transaction_costs.iloc[1], 0.0)
    assert np.isclose(result.transaction_costs.iloc[-1], 0.0)


def test_execution_lag_two_constant_returns_no_interior_gaps() -> None:
    index = pd.date_range("2026-01-05", periods=25, freq="B")
    returns = pd.DataFrame({"A": 0.01}, index=index)

    def buy_and_hold(_: pd.DataFrame) -> pd.Series:
        return pd.Series({"A": 1.0})

    result = run_backtest(
        returns,
        buy_and_hold,
        rebalance_freq="W",
        window_size=3,
        transaction_cost_bps=10.0,
        min_trade=0.0,
        execution_lag=2,
    )

    live = result.returns.dropna()
    assert len(live) == 19
    assert live.isna().sum() == 0

    cost_mask = result.cost_drag.reindex(live.index).fillna(0.0) > 0.0
    assert cost_mask.sum() == 1
    cost_bar = live.index[cost_mask.argmax()]
    assert live.loc[cost_bar] == pytest.approx(0.009)
    assert result.cost_drag.loc[cost_bar] == pytest.approx(0.001)
    non_cost = live.drop(cost_bar)
    assert np.allclose(non_cost.values, 0.01)

    expected_equity = 1.009 * (1.01**18)
    assert result.equity_curve.iloc[-1] == pytest.approx(expected_equity)


def test_execution_lag_two_weight_change_on_execution_bar() -> None:
    index = pd.bdate_range("2026-01-05", periods=12)
    returns = pd.DataFrame({"A": 0.02, "B": 0.0}, index=index)

    signal_date = index[6]

    def switch_on_signal(window: pd.DataFrame) -> pd.Series:
        if window.index[-1] < signal_date:
            return pd.Series({"A": 1.0, "B": 0.0})
        return pd.Series({"A": 0.0, "B": 1.0})

    result = run_backtest(
        returns,
        switch_on_signal,
        rebalance_freq="B",
        window_size=3,
        transaction_cost_bps=10.0,
        min_trade=0.0,
        execution_lag=2,
    )

    rebalance_on_signal = min(
        (date for date in result.calendar if date >= signal_date),
        default=None,
    )
    assert rebalance_on_signal is not None
    decision_pos = index.get_loc(rebalance_on_signal)
    if isinstance(decision_pos, slice):
        decision_pos = decision_pos.stop - 1
    decision_pos = int(decision_pos)
    execution_bar = index[decision_pos + 2]

    intervening = result.returns.loc[rebalance_on_signal:execution_bar].iloc[:-1].dropna()
    assert not intervening.empty
    assert np.allclose(intervening.values, 0.02)
    intervening_cost = result.cost_drag.reindex(intervening.index).fillna(0.0)
    assert (intervening_cost == 0.0).all()

    assert result.returns.loc[execution_bar] == pytest.approx(-0.002)
    assert result.turnover.loc[rebalance_on_signal] == pytest.approx(2.0)
    assert result.per_period_turnover.loc[execution_bar] == pytest.approx(2.0)
    assert result.cost_drag.loc[execution_bar] == pytest.approx(0.002)

    after = result.returns.loc[execution_bar:].iloc[1:].dropna()
    assert not after.empty
    assert np.allclose(after.values, 0.0)


def test_run_backtest_shifts_reported_weights_by_execution_lag() -> None:
    returns = _synthetic_returns("2020-01-01", 80)

    def constant_strategy(window: pd.DataFrame) -> pd.Series:
        return pd.Series(0.5, index=window.columns)

    result = run_backtest(
        returns,
        constant_strategy,
        rebalance_freq="W",
        window_size=20,
        transaction_cost_bps=0.0,
        min_trade=0.0,
        execution_lag=2,
    )

    assert result.weights.attrs["execution_lag"] == 2
    assert not result.weights.empty
    leading = result.weights.head(2)
    assert np.allclose(leading.abs().sum(axis=1), 0.0)
    assert result.weights.iloc[2].sum() == pytest.approx(1.0)


def test_run_backtest_raises_when_execution_lag_needs_future_data() -> None:
    returns = _synthetic_returns("2020-01-01", 40)

    with pytest.raises(ValueError, match="look-ahead"):
        run_backtest(
            returns,
            MeanWinnerStrategy(),
            rebalance_freq="M",
            window_size=5,
            transaction_cost_bps=0.0,
            min_trade=0.0,
            execution_lag=25,
        )


def test_execution_lag_prunes_rebalances_without_future_data() -> None:
    returns = _synthetic_returns("2020-01-01", 60)

    def constant_strategy(window: pd.DataFrame) -> pd.Series:
        return pd.Series(0.5, index=window.columns)

    result = run_backtest(
        returns,
        constant_strategy,
        rebalance_freq="B",
        window_size=15,
        transaction_cost_bps=0.0,
        min_trade=0.0,
        execution_lag=5,
    )

    assert not result.calendar.empty
    last_allowed = returns.index[-1 - 5]
    assert result.calendar.max() <= last_allowed
    assert all(result.training_windows[date][1] == date for date in result.calendar)


def test_prepare_returns_validates_structure() -> None:
    numeric = _prepare_returns(
        pd.DataFrame(
            {
                "Date": pd.to_datetime(["2020-01-02", "2020-01-01"]),
                "A": [1, 2],
                "Text": ["x", "y"],
            }
        )
    )
    assert list(numeric.columns) == ["A"]
    assert numeric.index.is_monotonic_increasing

    with pytest.raises(ValueError, match="DatetimeIndex"):
        _prepare_returns(pd.DataFrame({"A": [1, 2]}, index=[1, 2]))

    with pytest.raises(ValueError, match="numeric columns"):
        _prepare_returns(
            pd.DataFrame(
                {
                    "Date": pd.to_datetime(["2020-01-01"]),
                    "Text": ["not numeric"],
                }
            )
        )


@pytest.mark.parametrize(
    "freq,expected",
    [
        ("M", "ME"),
        ("ME", "ME"),
        (" q ", "QE"),
        ("2Y", "2YE"),
        ("QM", "QM"),
        ("7", "7"),
    ],
)
def test_normalise_frequency(freq: str, expected: str) -> None:
    assert _normalise_frequency(freq) == expected


def test_rebalance_calendar_intersects_index() -> None:
    index = pd.date_range("2020-01-01", periods=10, freq="B")
    calendar = _rebalance_calendar(index, "2B")
    assert calendar.equals(index[1::2])


def test_infer_periods_per_year_handles_various_spacings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daily = pd.date_range("2020-01-01", periods=10, freq="B")
    weekly = pd.date_range("2020-01-01", periods=10, freq="W")
    monthly = pd.date_range("2020-01-01", periods=10, freq="ME")
    quarterly = pd.date_range("2020-01-01", periods=5, freq="QE")
    sparse = pd.DatetimeIndex([pd.Timestamp("2020-01-01")])
    descending = pd.DatetimeIndex(
        [
            pd.Timestamp("2020-01-02"),
            pd.Timestamp("2020-01-01"),
        ]
    )
    very_sparse = pd.date_range("2020-01-01", periods=2, freq="36ME")

    assert _infer_periods_per_year(daily) == 252
    assert _infer_periods_per_year(weekly) == 52
    assert _infer_periods_per_year(monthly) == 12
    assert _infer_periods_per_year(quarterly) == 4
    assert _infer_periods_per_year(sparse) == 1
    assert _infer_periods_per_year(descending) == 1
    assert _infer_periods_per_year(very_sparse) == 1

    with monkeypatch.context() as mp:
        mp.setattr("numpy.diff", lambda _: np.array([], dtype=float))
        assert _infer_periods_per_year(daily) == 1


def test_weight_helpers_cover_all_branches() -> None:
    columns = ["A", "B", "C"]
    initial = _initial_weights(columns, {"A": 0.2, "D": 0.3})
    assert math.isclose(initial.loc["A"], 0.2)
    assert initial.loc["B"] == 0
    assert initial.loc["C"] == 0

    from_series = _normalise_weights(pd.Series({"A": 0.5, "C": 0.5}), columns)
    from_mapping = _normalise_weights({"A": 0.3, "B": 0.7, "D": 1.0}, columns)
    assert math.isclose(from_series.sum(), 1.0)
    assert math.isclose(from_mapping.loc["A"], 0.3)
    assert math.isclose(from_mapping.loc["B"], 0.7)
    assert from_mapping.loc["C"] == 0.0


def test_compute_drawdown_and_metrics_variants() -> None:
    equity = pd.Series([1.0, 1.1, 1.05], index=pd.date_range("2020-01-01", periods=3))
    drawdown = _compute_drawdown(equity)
    assert drawdown.min() <= 0

    returns = pd.Series([0.01, -0.02, 0.03], index=equity.index)
    active_mask = pd.Series([True, False, True], index=equity.index)
    metrics = _compute_metrics(
        returns,
        equity,
        drawdown,
        periods_per_year=12,
        active_mask=active_mask,
    )
    assert set(metrics) == {
        "cagr",
        "volatility",
        "sortino",
        "calmar",
        "max_drawdown",
        "final_value",
        "sharpe",
    }
    active_returns = returns[active_mask]
    assert metrics["volatility"] == pytest.approx(volatility(active_returns, periods_per_year=12))
    assert metrics["sharpe"] == pytest.approx(sharpe_ratio(active_returns, periods_per_year=12))

    empty_metrics = _compute_metrics(
        pd.Series(dtype=float),
        pd.Series([1.0], index=equity.index[:1]),
        pd.Series(dtype=float),
        periods_per_year=0,
        active_mask=pd.Series([False], index=equity.index[:1]),
    )
    assert math.isnan(empty_metrics["cagr"])


def test_compute_metrics_sortino_matches_canonical_metric() -> None:
    index = pd.date_range("2024-01-31", periods=6, freq="ME")
    active_returns = pd.Series(
        [0.012, -0.018, 0.006, -0.009, 0.015, 0.004],
        index=index,
    )
    equity = (1.0 + active_returns).cumprod()
    drawdown = _compute_drawdown(equity)

    metrics = _compute_metrics(
        active_returns,
        equity,
        drawdown,
        periods_per_year=12,
        active_mask=pd.Series(True, index=index),
    )

    assert metrics["sortino"] == pytest.approx(sortino_ratio(active_returns, periods_per_year=12))


def test_rolling_sharpe_and_series_weights_dict_helpers() -> None:
    idx = pd.date_range("2020-01-01", periods=5)
    returns = pd.Series([0.0, 0.01, -0.01, 0.02, -0.02], index=idx)
    sharpe = _rolling_sharpe(returns, periods_per_year=12, window=1)
    assert sharpe.isna().iloc[0]

    assert _series_to_dict(pd.Series(dtype=float)) == {}
    series_dict = _series_to_dict(returns)
    assert series_dict

    weights = pd.DataFrame(
        {
            idx[0]: {"A": 0.0, "B": 0.1},
            idx[1]: {"A": np.nan, "B": 0.0},
        }
    ).T
    weights_dict = _weights_to_dict(weights)
    assert list(weights_dict.keys()) == [idx[0].isoformat()]
    assert _weights_to_dict(pd.DataFrame()) == {}


def test_harness_calendar_uses_shared_schedule_helpers() -> None:
    idx = pd.bdate_range("2020-01-01", periods=45)

    assert _normalise_frequency("M") == normalize_frequency("M")
    pdt.assert_index_equal(_rebalance_calendar(idx, "M"), rebalance_calendar(idx, "M"))


def test_json_default_and_to_float_helpers() -> None:
    ts = pd.Timestamp("2020-01-01")
    delta = pd.Timedelta(days=1)
    assert _json_default(ts) == ts.isoformat()
    assert _json_default(delta) == delta.isoformat()
    assert math.isclose(_json_default(np.float64(1.2)), 1.2)

    with pytest.raises(TypeError):
        _json_default(object())

    assert math.isnan(_to_float(None))
    assert math.isclose(_to_float(np.float32(1.5)), 1.5)


def test_backtest_result_summary_filters_weights() -> None:
    idx = pd.date_range("2020-01-01", periods=2, freq="D")
    result = BacktestResult(
        returns=pd.Series([0.1, 0.2], index=idx),
        equity_curve=pd.Series([1.0, 1.2], index=idx),
        weights=pd.DataFrame({"A": [0.0, 0.5], "B": [np.nan, 0.0]}, index=idx),
        turnover=pd.Series([0.0, 1.0], index=idx),
        per_period_turnover=pd.Series([0.0, 1.0], index=idx),
        transaction_costs=pd.Series([0.0, 0.001], index=idx),
        cost_drag=pd.Series([0.0, 0.001], index=idx),
        rolling_sharpe=pd.Series([np.nan, 1.0], index=idx),
        drawdown=pd.Series([0.0, -0.1], index=idx),
        metrics={"sharpe": 1.0},
        calendar=idx,
        window_mode="rolling",
        window_size=2,
        training_windows={idx[0]: (idx[0], idx[0]), idx[1]: (idx[0], idx[1])},
        cost_model=CostModel(),
    )

    summary = result.summary()
    weights_summary = summary["weights"]
    assert list(weights_summary) == [idx[1].isoformat()]
    assert summary["metrics"]["sharpe"] == 1.0


def test_run_backtest_respects_initial_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    index = pd.date_range("2020-01-01", periods=20, freq="B")
    returns = pd.DataFrame({"A": 0.01, "B": 0.005}, index=index)

    def strategy(window: pd.DataFrame) -> Mapping[str, float]:
        # Keep the strategy deterministic so the turnover expectation is stable.
        return {"A": 0.6, "B": 0.4}

    recorded_window: list[int] = []

    def capture_sharpe(series: pd.Series, periods_per_year: int, window: int) -> pd.Series:
        recorded_window.append(window)
        return pd.Series(0.0, index=series.index)

    with monkeypatch.context() as mp:
        mp.setattr(
            "trend_analysis.backtesting.harness._rolling_sharpe",
            capture_sharpe,
        )
        result = run_backtest(
            returns,
            strategy,
            rebalance_freq="2B",
            window_size=5,
            rolling_sharpe_window=3,
            initial_weights={"A": 1.0},
            transaction_cost_bps=0.0,
            min_trade=0.0,
        )

    # The custom rolling window should be forwarded to the helper exactly once.
    assert recorded_window == [3]

    # Initial weights of 100% in ``A`` should result in an initial turnover of 0.8
    # when the strategy moves to a 60/40 mix.
    first_turnover = result.turnover.iloc[0]
    assert math.isclose(first_turnover, 0.8, rel_tol=1e-9)

    # Confirm that weights recorded in the result respect the strategy output.
    non_zero_weights = result.weights.loc[result.weights.abs().sum(axis=1) > 0]
    first_weights = non_zero_weights.iloc[0]
    assert math.isclose(first_weights["A"], 0.6)
    assert math.isclose(first_weights["B"], 0.4)
