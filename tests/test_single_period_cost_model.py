"""Single-period runs ignore turnover-based cost-model bps and warn (issue #6362)."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from trend_analysis import api
from trend_analysis.config import Config
from trend_analysis.config_contract import (
    SINGLE_PERIOD_IGNORED_COST_WARNING_CODE,
    resolve_pipeline_monthly_cost,
)
from trend_analysis.multi_period.engine import _resolve_pipeline_monthly_cost
from trend_analysis.pipeline_entrypoints import _resolve_single_period_monthly_cost


def _returns_frame() -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    return pd.DataFrame(
        {
            "Date": dates,
            "RF": 0.0,
            "A": [0.01, 0.02, -0.01, 0.015, 0.005, 0.01],
            "B": [0.02, -0.005, 0.01, 0.0, 0.02, 0.01],
            "C": [0.005, 0.01, 0.0, 0.02, -0.01, 0.015],
        }
    )


def _single_period_cfg(cost_model: dict[str, float], run: dict[str, float] | None = None) -> Config:
    return Config(
        version="1",
        data={
            "risk_free_column": "RF",
            "allow_risk_free_fallback": False,
            "date_column": "Date",
            "frequency": "M",
        },
        preprocessing={},
        vol_adjust={"target_vol": 1.0},
        sample_split={
            "in_start": "2020-01",
            "in_end": "2020-03",
            "out_start": "2020-04",
            "out_end": "2020-06",
        },
        portfolio={"cost_model": dict(cost_model)},
        metrics={},
        export={},
        run=dict(run or {}),
    )


def _bps(per_trade: float) -> dict[str, float]:
    return {"per_trade_bps": per_trade, "half_spread_bps": 0.0}


def _run(cfg: Config) -> tuple[api.RunResult, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simulation(cfg, _returns_frame())
    return result, list(caught)


def _cost_warnings(caught: list[warnings.WarningMessage], field: str) -> list[str]:
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, UserWarning)
        and f"portfolio.cost_model.{field}" in str(w.message)
        and "ignored on single-period runs" in str(w.message)
    ]


def test_per_trade_bps_ignored_with_warning() -> None:
    zero, zero_caught = _run(_single_period_cfg({"per_trade_bps": 0.0, "half_spread_bps": 0.0}))
    charged, charged_caught = _run(
        _single_period_cfg({"per_trade_bps": 100.0, "half_spread_bps": 25.0})
    )

    # Zero portfolio impact: the bps are not translated into a flat monthly cost.
    assert zero.portfolio is not None and charged.portfolio is not None
    pd.testing.assert_series_equal(charged.portfolio, zero.portfolio)
    pd.testing.assert_series_equal(
        charged.details["portfolio_user_weight"], zero.details["portfolio_user_weight"]
    )

    # A UserWarning names each positive cost-model field.
    assert _cost_warnings(charged_caught, "per_trade_bps")
    assert _cost_warnings(charged_caught, "half_spread_bps")
    assert not _cost_warnings(zero_caught, "per_trade_bps")
    assert not _cost_warnings(zero_caught, "half_spread_bps")

    # The structured warning is surfaced on the run result.
    structured = [
        w for w in charged.warnings or [] if w["code"] == SINGLE_PERIOD_IGNORED_COST_WARNING_CODE
    ]
    assert structured == [
        {
            "code": SINGLE_PERIOD_IGNORED_COST_WARNING_CODE,
            "ignored": {"per_trade_bps": 100.0, "half_spread_bps": 25.0},
            "charged_monthly_cost": 0.0,
        }
    ]
    assert not any(
        w["code"] == SINGLE_PERIOD_IGNORED_COST_WARNING_CODE for w in zero.warnings or []
    )


@pytest.mark.parametrize("field", ["per_trade_bps", "half_spread_bps"])
def test_each_cost_field_warns_independently(field: str) -> None:
    other = "half_spread_bps" if field == "per_trade_bps" else "per_trade_bps"
    with pytest.warns(UserWarning, match=f"portfolio.cost_model.{field}=") as record:
        cost = _resolve_single_period_monthly_cost({"cost_model": {field: 10.0}}, {})
    assert cost == 0.0
    assert not any(f"portfolio.cost_model.{other}" in str(w.message) for w in record)


def test_run_monthly_cost_still_charged_alongside_ignored_bps() -> None:
    base, _ = _run(_single_period_cfg(_bps(0.0), {"monthly_cost": 0.0}))
    flat, _ = _run(_single_period_cfg(_bps(0.0), {"monthly_cost": 0.002}))
    both, caught = _run(_single_period_cfg(_bps(100.0), {"monthly_cost": 0.002}))

    assert base.portfolio is not None and flat.portfolio is not None
    assert both.portfolio is not None
    assert flat.portfolio.mean() < base.portfolio.mean()
    pd.testing.assert_series_equal(both.portfolio, flat.portfolio)
    assert _cost_warnings(caught, "per_trade_bps")


def test_multi_period_keeps_bps_monthly_equivalence() -> None:
    portfolio = {"cost_model": {"per_trade_bps": 12.0, "half_spread_bps": 3.0}}
    run = {"monthly_cost": 0.0}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _resolve_pipeline_monthly_cost(run, portfolio) == pytest.approx(0.0015)
        assert resolve_pipeline_monthly_cost(run, portfolio) == pytest.approx(0.0015)
    assert resolve_pipeline_monthly_cost(
        {"monthly_cost": 0.0025}, portfolio, allow_bps_monthly=False
    ) == pytest.approx(0.0025)
