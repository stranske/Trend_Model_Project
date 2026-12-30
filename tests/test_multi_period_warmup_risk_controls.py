"""Warm-up fallback in multi-period runs must keep volatility targeting (issue #6440)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from trend_analysis.multi_period import engine as mp_engine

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


def _warmup_period(results: list[dict[str, object]]) -> dict[str, object]:
    for result in results:
        warmup = result.get("signal_warmup")
        if isinstance(warmup, dict) and warmup.get("code") == WARNING_CODE:
            weights = result.get("fund_weights")
            if isinstance(weights, dict) and any(float(v) > 0.0 for v in weights.values()):
                return result
    raise AssertionError("Expected a warm-up period with non-zero published weights.")


def _invested_total(result: dict[str, object]) -> float:
    weights = result.get("fund_weights")
    assert isinstance(weights, dict) and weights, result
    return float(sum(float(v) for v in weights.values()))


def test_warmup_fallback_keeps_volatility_target() -> None:
    returns = _volatile_returns()
    cfg_high = WarmupRiskConfig()
    cfg_low = WarmupRiskConfig()
    cfg_low.vol_adjust["target_vol"] = 0.02

    high_results = mp_engine.run(cfg_high, returns)
    low_results = mp_engine.run(cfg_low, returns)

    high_period = _warmup_period(high_results)
    low_period = _warmup_period(low_results)

    high_invested = _invested_total(high_period)
    low_invested = _invested_total(low_period)
    assert low_invested < high_invested - 1e-4, (low_invested, high_invested)

    warmup = high_period["signal_warmup"]
    assert isinstance(warmup, dict)
    assert warmup.get("all_cash") is False
    message = str(warmup.get("message", ""))
    assert "held entirely in cash" not in message.lower()
    assert (
        "intended holdings" in message.lower()
        or "trend signals were not applied" in message.lower()
    )

    risk_diag = high_period.get("risk_diagnostics") or {}
    if isinstance(risk_diag, dict):
        exposure = float(risk_diag.get("exposure", 1.0))
        if exposure < 1.0 - 1e-6:
            assert np.isclose(high_invested, exposure, rtol=0.05, atol=0.05)


def test_warmup_fallback_exposure_scales_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: removing exposure scaling must reduce invested totals."""

    returns = _volatile_returns()
    cfg = WarmupRiskConfig()
    cfg.vol_adjust["target_vol"] = 0.02

    baseline = _invested_total(_warmup_period(mp_engine.run(cfg, returns)))

    original = mp_engine._risk_exposure_from_payload

    def _unit_exposure(_payload: object) -> float:
        return 1.0

    monkeypatch.setattr(mp_engine, "_risk_exposure_from_payload", _unit_exposure)
    broken = _invested_total(_warmup_period(mp_engine.run(cfg, returns)))
    assert broken > baseline + 1e-4

    monkeypatch.setattr(mp_engine, "_risk_exposure_from_payload", original)
    restored = _invested_total(_warmup_period(mp_engine.run(cfg, returns)))
    assert np.isclose(restored, baseline, rtol=1e-5, atol=1e-6)
