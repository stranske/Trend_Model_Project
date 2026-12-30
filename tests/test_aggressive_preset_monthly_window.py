"""Aggressive preset warm-up on short monthly in-sample windows (issue #6364).

The pipeline resamples every input to month-end, so preset signal warm-ups
count months.  The aggressive preset used to ship a trading-day warm-up of 30,
which left every fund at 0% weight whenever fewer than 30 in-sample months
were available, with no explanation in the run output.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from trend.commands.report_export import _summary_text
from trend_analysis import presets as preset_module
from trend_analysis.api import run_simulation
from trend_analysis.config.models import load_config
from trend_analysis.presets import apply_trend_preset, get_trend_preset

REPO_ROOT = Path(__file__).resolve().parents[1]
FUNDS = ["Mgr_01", "Mgr_02", "Mgr_03"]
WARNING_CODE = "signal_insufficient_history"


@pytest.fixture(autouse=True)
def _fresh_preset_registry() -> Any:
    preset_module._preset_registry.cache_clear()
    yield
    preset_module._preset_registry.cache_clear()


def _returns() -> pd.DataFrame:
    frame = pd.read_csv(REPO_ROOT / "demo" / "demo_returns.csv")[["Date", *FUNDS, "RF"]]
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame


def _config(in_start: str, tmp_path: Path) -> Any:
    base = yaml.safe_load((REPO_ROOT / "config" / "single_period.yml").read_text())
    cfg = copy.deepcopy(base)
    cfg["sample_split"].update(
        in_start=in_start, in_end="2022-07", out_start="2022-08", out_end="2024-12"
    )
    cfg["vol_adjust"].update(enabled=True, target_vol=0.15)
    cfg["portfolio"]["selection_mode"] = "all"
    cfg["portfolio"]["rank"]["n"] = 2
    cfg["portfolio"]["selector"]["params"]["top_n"] = 2
    cfg["data"]["risk_free_column"] = "RF"
    cfg["data"]["csv_path"] = str(REPO_ROOT / "demo" / "demo_returns.csv")
    cfg["export"]["directory"] = str(tmp_path / "out")
    cfg["benchmarks"] = {}
    cfg.pop("regime", None)
    return load_config(cfg)


def _run(in_start: str, tmp_path: Path, preset_slug: str) -> tuple[Any, Any]:
    cfg = _config(in_start, tmp_path)
    apply_trend_preset(cfg, get_trend_preset(preset_slug))
    return cfg, run_simulation(cfg, _returns())


def _warmup_warnings(result: Any) -> list[dict[str, Any]]:
    return [w for w in (result.warnings or []) if w.get("code") == WARNING_CODE]


def _write_monthly_preset(directory: Path, *, min_periods: int) -> None:
    """Copy the aggressive preset with a longer lookback and explicit warm-up."""

    payload = yaml.safe_load((REPO_ROOT / "config" / "presets" / "aggressive.yml").read_text())
    payload["name"] = "Aggressive long warm-up"
    payload["lookback_periods"] = 36
    payload["signals"]["min_periods"] = min_periods
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "aggressive_long_warmup.yml").write_text(yaml.safe_dump(payload))


@pytest.mark.parametrize(("in_start", "in_months"), [("2020-03", 29), ("2020-01", 31)])
def test_short_in_sample_emits_warning_not_zero_weights(
    in_start: str, in_months: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shipped aggressive preset must fire on both panels: its warm-up is
    # counted in months, not trading days.
    aggressive = get_trend_preset("aggressive")
    assert aggressive.trend_spec.min_periods is not None
    assert aggressive.trend_spec.min_periods < in_months

    cfg, result = _run(in_start, tmp_path, "aggressive")
    in_sample = result.details["in_sample_scaled"]
    assert len(in_sample.index) == in_months
    weights = result.details["fund_weights"]
    assert all(weights[fund] > 0.0 for fund in FUNDS), weights
    assert sum(weights.values()) == pytest.approx(1.0)
    assert result.details["signal_warmup"] is None
    assert _warmup_warnings(result) == []
    assert "Signal warnings:" not in _summary_text(cfg, result.details)

    # A genuine 30-month warm-up cannot fire on 29 months of history.  That run
    # must say so in the structured warnings and the summary instead of
    # silently reporting an all-cash portfolio; 31 months is enough history.
    preset_dir = tmp_path / "presets"
    _write_monthly_preset(preset_dir, min_periods=30)
    monkeypatch.setenv("TREND_PRESETS_DIR", str(preset_dir))
    preset_module._preset_registry.cache_clear()

    cfg, result = _run(in_start, tmp_path, "aggressive_long_warmup")
    weights = result.details["fund_weights"]
    warnings = _warmup_warnings(result)
    summary = _summary_text(cfg, result.details)
    if in_months < 30:
        assert all(weights[fund] == 0.0 for fund in FUNDS), weights
        assert len(warnings) == 1
        warning = warnings[0]
        assert warning["min_periods"] == 30
        assert warning["required_periods"] == 30
        assert warning["available_periods"] == {fund: in_months for fund in FUNDS}
        assert warning["affected_funds"] == FUNDS
        assert warning["all_cash"] is True
        assert "Signal warnings:" in summary
        assert warning["message"] in summary
        assert "trend signals were not applied" in summary.lower()
    else:
        assert all(weights[fund] > 0.0 for fund in FUNDS), weights
        assert warnings == []
        assert "Signal warnings:" not in summary


@pytest.mark.parametrize(
    ("slug", "monthly_min_periods"),
    [("aggressive", 2), ("balanced", 3), ("conservative", 5), ("cash_constrained", 2)],
)
def test_shipped_presets_use_monthly_min_periods(slug: str, monthly_min_periods: int) -> None:
    preset = get_trend_preset(slug)
    lookback = preset.form_defaults()["lookback_periods"]
    assert preset.trend_spec.min_periods == monthly_min_periods
    assert preset.trend_spec.min_periods <= lookback


def test_trading_day_min_periods_are_rescaled_to_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    payload = yaml.safe_load((REPO_ROOT / "config" / "presets" / "aggressive.yml").read_text())
    payload["name"] = "Daily leftover"
    payload["signals"]["min_periods"] = 30  # trading days; lookback_periods is 24 months
    (tmp_path / "daily_leftover.yml").write_text(yaml.safe_dump(payload))
    monkeypatch.setenv("TREND_PRESETS_DIR", str(tmp_path))
    preset_module._preset_registry.cache_clear()

    with caplog.at_level("WARNING", logger=preset_module.LOGGER.name):
        preset = get_trend_preset("daily_leftover")

    assert preset.trend_spec.min_periods == 2
    assert preset.signals_mapping()["min_periods"] == 2
    assert any("treating it as trading days" in rec.getMessage() for rec in caplog.records)
