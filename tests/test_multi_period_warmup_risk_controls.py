"""Warm-up fallback in multi-period runs must keep volatility targeting (issue #6440)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from trend_analysis.multi_period import engine as mp_engine
from trend_analysis.risk import RiskWindow, realised_volatility

WARNING_CODE = "signal_insufficient_history"


@dataclass
class WarmupRiskConfig:
    multi_period: dict[str, object] = field(
        default_factory=lambda: {
            "frequency": "M",
            "in_sample_len": 6,
            "out_sample_len": 2,
            "start": "2020-01",
            "end": "2020-12",
        }
    )
    data: dict[str, object] = field(
        default_factory=lambda: {
            "csv_path": "unused.csv",
            "risk_free_column": "RF",
        }
    )
    portfolio: dict[str, object] = field(
        default_factory=lambda: {
            "policy": "threshold_hold",
            "selection_mode": "rank",
            "cost_model": {"per_trade_bps": 0.0, "half_spread_bps": 0},
            "threshold_hold": {
                "target_n": 2,
                "metric": "Sharpe",
                "z_entry_soft": 0.01,
                "z_exit_soft": -0.5,
                "soft_strikes": 1,
                "entry_soft_strikes": 1,
            },
            "constraints": {"max_funds": 3, "min_weight": 0.05, "max_weight": 0.8},
            "rank": {"inclusion_approach": "top_n"},
            "weighting": {"name": "equal"},
        }
    )
    vol_adjust: dict[str, object] = field(
        default_factory=lambda: {
            "enabled": True,
            "target_vol": 0.5,
            "window": {"length": 6, "decay": "ewma", "lambda": 0.94},
        }
    )
    signals: dict[str, object] = field(
        default_factory=lambda: {
            "kind": "tsmom",
            "window": 63,
            "min_periods": 63,
            "lag": 1,
        }
    )
    benchmarks: dict[str, object] = field(default_factory=dict)
    run: dict[str, object] = field(default_factory=lambda: {"monthly_cost": 0.0})
    performance: dict[str, object] = field(default_factory=dict)
    seed: int = 11

    def model_dump(self) -> dict[str, object]:
        return {
            "multi_period": dict(self.multi_period),
            "portfolio": dict(self.portfolio),
            "vol_adjust": dict(self.vol_adjust),
            "signals": dict(self.signals),
        }


def _volatile_returns() -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    idx = np.arange(len(dates), dtype=float)
    fund_a = 0.02 + 0.12 * np.sin(idx / 2.0)
    fund_b = 0.015 + 0.15 * np.sin(idx / 2.0 + 0.4)
    fund_c = 0.01 + 0.10 * np.cos(idx / 2.5)
    rf = np.full(len(dates), 0.001)
    return pd.DataFrame(
        {
            "Date": dates,
            "FundA": fund_a,
            "FundB": fund_b,
            "FundC": fund_c,
            "RF": rf,
        }
    )


def test_warmup_fallback_keeps_volatility_target() -> None:
    returns = _volatile_returns()
    cfg_high = WarmupRiskConfig()
    cfg_low = WarmupRiskConfig()
    cfg_low.vol_adjust["target_vol"] = 0.02

    high_results = mp_engine.run(cfg_high, returns)
    low_results = mp_engine.run(cfg_low, returns)

    assert len(high_results) > 1
    for high_period, low_period in zip(high_results, low_results, strict=True):
        assert low_period["period"] == high_period["period"]
        assert high_period["risk_diagnostics"]["exposure"] == pytest.approx(1.0)
        exposure = low_period["risk_diagnostics"]["exposure"]
        assert 0.0 < exposure < 1.0

        high_weights = high_period["fund_weights"]
        low_weights = low_period["fund_weights"]
        assert 0.0 < sum(low_weights.values()) < sum(high_weights.values())
        assert low_weights == pytest.approx(
            {fund: weight * exposure for fund, weight in high_weights.items()}
        )

        for period in (high_period, low_period):
            pipeline_weights = period["risk_diagnostics"]["final_weights"]
            assert not pipeline_weights.empty
            assert pipeline_weights.eq(0.0).all()

            warmup = period["signal_warmup"]
            assert warmup["code"] == WARNING_CODE
            assert warmup["window"] == 63
            assert max(warmup["available_periods"].values()) < warmup["min_periods"]
            assert warmup["all_cash"] is False
            message = warmup["message"].lower()
            assert "held entirely in cash" not in message
            assert "intended holdings" in message
            assert "trend signals were not applied" in message


def test_warmup_fallback_portfolio_returns_match_published_weights_without_rebalance() -> None:
    """Without rebalance_freq, OOS returns must follow published fund_weights (issue #6444)."""

    returns = _volatile_returns()
    cfg = WarmupRiskConfig()
    cfg.vol_adjust["target_vol"] = 0.02

    period = mp_engine.run(cfg, returns)[0]
    fund_total = sum(period["fund_weights"].values())
    assert fund_total > 0
    assert period["signal_warmup"]["all_cash"] is False

    out_scaled = period["out_sample_scaled"]
    weights = pd.Series(period["fund_weights"]).reindex(out_scaled.columns, fill_value=0.0)
    rf_series = returns.set_index("Date")["RF"].reindex(out_scaled.index).fillna(0.0)
    cash_weight = 1.0 - fund_total
    expected_returns = (out_scaled * weights).sum(axis=1) + rf_series * cash_weight

    assert period["portfolio_user_weight"].to_numpy() == pytest.approx(
        expected_returns.to_numpy(), rel=1e-9, abs=1e-12
    )
    assert not np.allclose(
        period["portfolio_user_weight"].to_numpy(),
        rf_series.to_numpy(),
    )

    window_cfg = cfg.vol_adjust["window"]
    window_spec = RiskWindow(
        length=int(window_cfg["length"]),
        decay=str(window_cfg["decay"]),
        ewma_lambda=float(window_cfg["lambda"]),
    )
    expected_vol = realised_volatility(
        period["portfolio_user_weight"].to_frame("portfolio"),
        window_spec,
        periods_per_year=12,
    )["portfolio"]
    reported_vol = period["risk_diagnostics"]["portfolio_volatility"]
    pd.testing.assert_series_equal(reported_vol, expected_vol, check_freq=False)
    assert float(reported_vol.dropna().iloc[-1]) > 0.0


def test_warmup_fallback_preserves_exposure_just_below_full_investment() -> None:
    returns = _volatile_returns()
    cfg = WarmupRiskConfig()
    fully_invested = mp_engine.run(cfg, returns)[0]

    binding_target = 0.02
    cfg.vol_adjust["target_vol"] = binding_target
    binding = mp_engine.run(cfg, returns)[0]
    # Calibrate the next target against the first period's uncapped volatility.
    uncapped_vol = binding_target / binding["risk_diagnostics"]["exposure"]

    expected_exposure = 1.0 - 5e-9
    cfg.vol_adjust["target_vol"] = uncapped_vol * expected_exposure
    near_full = mp_engine.run(cfg, returns)[0]

    exposure = near_full["risk_diagnostics"]["exposure"]
    full_total = sum(fully_invested["fund_weights"].values())
    invested_total = sum(near_full["fund_weights"].values())
    assert exposure == pytest.approx(expected_exposure, rel=0, abs=1e-12)
    assert invested_total == pytest.approx(full_total * exposure, rel=0, abs=1e-12)


def test_warmup_fallback_rebalance_snapshots_keep_volatility_exposure() -> None:
    returns = _volatile_returns()
    cfg_high = WarmupRiskConfig()
    cfg_high.multi_period["out_sample_len"] = 6
    cfg_high.multi_period["end"] = "2021-12"
    cfg_high.portfolio["rebalance_freq"] = "Q"
    cfg_high.portfolio["max_turnover"] = 2.0
    cfg_high.portfolio["constraints"]["min_weight"] = 0.0
    cfg_high.portfolio["weighting"] = {"name": "risk_parity"}

    cfg_low = WarmupRiskConfig()
    cfg_low.multi_period["out_sample_len"] = 6
    cfg_low.multi_period["end"] = "2021-12"
    cfg_low.portfolio["rebalance_freq"] = "Q"
    cfg_low.portfolio["max_turnover"] = 2.0
    cfg_low.portfolio["constraints"]["min_weight"] = 0.0
    cfg_low.portfolio["weighting"] = {"name": "risk_parity"}
    cfg_low.vol_adjust["target_vol"] = 0.02

    high_results = mp_engine.run(cfg_high, returns)
    low_results = mp_engine.run(cfg_low, returns)

    assert len(low_results) >= 1
    for high_period, low_period in zip(high_results, low_results, strict=True):
        exposure = float(low_period["risk_diagnostics"]["exposure"])
        assert 0.0 < exposure < 1.0

        fund_total = sum(low_period["fund_weights"].values())
        rebalance_frame = low_period["rebalance_weights"]
        assert isinstance(rebalance_frame, pd.DataFrame)
        assert len(rebalance_frame) >= 2
        row_totals = rebalance_frame.sum(axis=1)
        assert row_totals.to_numpy() == pytest.approx(
            np.full(len(rebalance_frame), fund_total), rel=1e-9, abs=1e-12
        )

        high_frame = high_period["rebalance_weights"]
        assert isinstance(high_frame, pd.DataFrame)
        assert row_totals.to_numpy() == pytest.approx(
            high_frame.sum(axis=1).to_numpy() * exposure, rel=1e-9, abs=1e-12
        )

        cash_series = low_period["cash_weight_series"]
        assert cash_series.to_numpy() == pytest.approx(
            np.full(len(cash_series), 1.0 - fund_total), rel=1e-9, abs=1e-12
        )

        out_scaled = low_period["out_sample_scaled"]
        weights_by_date = (
            rebalance_frame.reindex(out_scaled.index)
            .ffill()
            .fillna(0.0)
            .reindex(columns=out_scaled.columns, fill_value=0.0)
        )
        rf_series = returns.set_index("Date")["RF"].reindex(out_scaled.index).fillna(0.0)
        expected_returns = (out_scaled * weights_by_date).sum(axis=1) + rf_series * cash_series
        assert low_period["portfolio_user_weight"].to_numpy() == pytest.approx(
            expected_returns.to_numpy(), rel=1e-9, abs=1e-12
        )
        assert not np.allclose(
            low_period["portfolio_user_weight"].to_numpy(),
            high_period["portfolio_user_weight"].to_numpy(),
        )


def test_warmup_fallback_custom_rebalance_preserves_weights_and_exposure() -> None:
    returns = _volatile_returns()
    cfg_high = WarmupRiskConfig()
    cfg_high.multi_period["out_sample_len"] = 6
    cfg_high.multi_period["end"] = "2021-12"
    cfg_high.portfolio["rebalance_freq"] = "Q"
    cfg_high.portfolio["max_turnover"] = 2.0
    cfg_high.portfolio["constraints"]["min_weight"] = 0.0
    cfg_high.portfolio["weighting"] = {"name": "custom"}
    cfg_high.portfolio["custom_weights"] = {"FundA": 0.7, "FundB": 0.3, "FundC": 0.2}

    cfg_low = WarmupRiskConfig()
    cfg_low.multi_period["out_sample_len"] = 6
    cfg_low.multi_period["end"] = "2021-12"
    cfg_low.portfolio["rebalance_freq"] = "Q"
    cfg_low.portfolio["max_turnover"] = 2.0
    cfg_low.portfolio["constraints"]["min_weight"] = 0.0
    cfg_low.portfolio["weighting"] = {"name": "custom"}
    cfg_low.portfolio["custom_weights"] = {"FundA": 0.7, "FundB": 0.3, "FundC": 0.2}
    cfg_low.vol_adjust["target_vol"] = 0.02

    high_results = mp_engine.run(cfg_high, returns)
    low_results = mp_engine.run(cfg_low, returns)
    assert len(low_results) >= 1
    for high_period, low_period in zip(high_results, low_results, strict=True):
        exposure = float(low_period["risk_diagnostics"]["exposure"])
        assert 0.0 < exposure < 1.0
        fund_weights = low_period["fund_weights"]
        high_frame = high_period["rebalance_weights"]
        low_frame = low_period["rebalance_weights"]
        assert isinstance(high_frame, pd.DataFrame)
        assert isinstance(low_frame, pd.DataFrame)
        assert len(low_frame) >= 2
        for (_, high_row), (_, low_row) in zip(
            high_frame.iterrows(), low_frame.iterrows(), strict=True
        ):
            assert low_row.to_dict() == pytest.approx(fund_weights, rel=1e-9, abs=1e-12)
            assert low_row.to_dict() == pytest.approx(
                {k: float(v) * exposure for k, v in high_row.items()},
                rel=1e-9,
                abs=1e-12,
            )
