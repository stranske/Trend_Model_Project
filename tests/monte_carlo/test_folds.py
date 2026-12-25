from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from trend_analysis.monte_carlo.folds import (
    FoldGenerator,
    _align_to_index,
    _previous_in_index,
    count_calibration_observations,
)
from trend_analysis.monte_carlo.history import load_price_history
from trend_analysis.monte_carlo.models.bootstrap import StationaryBootstrapModel
from trend_analysis.monte_carlo.results import export_results
from trend_analysis.monte_carlo.runner import MonteCarloRunner
from trend_analysis.monte_carlo.scenario import MonteCarloScenario
from trend_analysis.monte_carlo.strategy import StrategyVariant


def test_from_config_returns_none_when_disabled() -> None:
    generator = FoldGenerator.from_config({"enabled": False, "mode": "explicit"})

    assert generator is None


def test_generate_sorts_and_drops_timezone_from_index() -> None:
    index = pd.DatetimeIndex(
        [
            "2021-03-31",
            "2021-01-31",
            "2021-02-28",
        ]
    ).tz_localize("UTC")
    generator = FoldGenerator(mode="count_spaced", start="2021-02-15", n_folds=1)

    folds = generator.generate(index)

    assert folds[0].forecast_start == pd.Timestamp("2021-02-28")
    assert folds[0].calibration_end == pd.Timestamp("2021-01-31")
    assert folds[0].calibration_start == pd.Timestamp("2021-01-31")


def test_explicit_mode_requires_fold_starts() -> None:
    index = pd.date_range("2020-01-31", periods=6, freq="ME")

    with pytest.raises(ValueError, match="fold_starts"):
        FoldGenerator(mode="explicit").generate(index)


def test_explicit_mode_dedupes_and_aligns_starts() -> None:
    index = pd.date_range("2020-01-31", periods=6, freq="ME")
    generator = FoldGenerator(
        mode="explicit",
        fold_starts=["2020-05-31", "2020-03-31", "2020-05-31"],
    )

    folds = generator.generate(index)

    assert [fold.fold_id for fold in folds] == [1, 2]
    assert [fold.forecast_start for fold in folds] == [
        pd.Timestamp("2020-03-31"),
        pd.Timestamp("2020-05-31"),
    ]
    assert folds[0].calibration_end == pd.Timestamp("2020-02-29")
    assert folds[0].calibration_start == pd.Timestamp("2020-01-31")
    assert folds[0].label == "2020-03"


def test_rolling_mode_builds_calibration_windows_and_alignment() -> None:
    index = pd.date_range("2020-01-31", periods=12, freq="ME")
    generator = FoldGenerator(
        mode="rolling",
        start="2020-03-15",
        end="2020-09-30",
        step_months=3,
        calibration_lookback_years=1.0,
    )

    folds = generator.generate(index)

    assert [fold.forecast_start for fold in folds] == [
        pd.Timestamp("2020-03-31"),
        pd.Timestamp("2020-06-30"),
        pd.Timestamp("2020-09-30"),
    ]
    assert folds[0].calibration_end == pd.Timestamp("2020-02-29")
    assert folds[0].calibration_start == pd.Timestamp("2020-01-31")
    assert folds[1].calibration_end == pd.Timestamp("2020-05-31")
    assert folds[1].calibration_start == pd.Timestamp("2020-01-31")


def test_rolling_mode_step_years_and_n_folds_limit() -> None:
    index = pd.date_range("2020-01-31", periods=18, freq="ME")
    generator = FoldGenerator(
        mode="rolling",
        start="2020-02-29",
        end="2021-12-31",
        step_years=0.5,
        n_folds=2,
    )

    folds = generator.generate(index)

    assert [fold.forecast_start for fold in folds] == [
        pd.Timestamp("2020-02-29"),
        pd.Timestamp("2020-08-31"),
    ]


def test_count_spaced_mode_applies_lookback_and_calibration_window() -> None:
    index = pd.date_range("2020-01-31", periods=24, freq="ME")
    generator = FoldGenerator(
        mode="count_spaced",
        start="2021-01-31",
        end="2021-12-31",
        n_folds=2,
        calibration_lookback_years=1.0,
    )

    folds = generator.generate(index)

    assert [fold.forecast_start for fold in folds] == [
        pd.Timestamp("2021-01-31"),
        pd.Timestamp("2021-12-31"),
    ]
    assert folds[0].calibration_end == pd.Timestamp("2020-12-31")
    assert folds[0].calibration_start == pd.Timestamp("2020-01-31")
    assert folds[1].calibration_end == pd.Timestamp("2021-11-30")
    assert folds[1].calibration_start == pd.Timestamp("2020-11-30")


def test_count_spaced_mode_shifts_start_for_lookback() -> None:
    index = pd.date_range("2020-01-31", periods=24, freq="ME")
    generator = FoldGenerator(
        mode="count_spaced",
        start="2020-01-31",
        end="2021-12-31",
        n_folds=2,
        calibration_lookback_years=1.5,
    )

    folds = generator.generate(index)

    assert [fold.forecast_start for fold in folds] == [
        pd.Timestamp("2021-07-31"),
        pd.Timestamp("2021-12-31"),
    ]
    assert folds[0].calibration_end == pd.Timestamp("2021-06-30")
    assert folds[0].calibration_start == pd.Timestamp("2020-01-31")


def test_count_spaced_mode_single_fold_respects_lookback() -> None:
    index = pd.date_range("2020-01-31", periods=36, freq="ME")
    generator = FoldGenerator(
        mode="count_spaced",
        start="2020-01-31",
        end="2022-12-31",
        n_folds=1,
        calibration_lookback_years=1.0,
    )

    folds = generator.generate(index)

    assert len(folds) == 1
    assert folds[0].forecast_start == pd.Timestamp("2021-01-31")
    assert folds[0].calibration_end == pd.Timestamp("2020-12-31")
    assert folds[0].calibration_start == pd.Timestamp("2020-01-31")


def test_count_spaced_mode_rejects_invalid_range() -> None:
    index = pd.date_range("2020-01-31", periods=6, freq="ME")
    generator = FoldGenerator(
        mode="count_spaced",
        start="2021-01-31",
        end="2020-12-31",
        n_folds=2,
    )

    with pytest.raises(ValueError, match="fold start must be before fold end"):
        generator.generate(index)


def test_align_to_index_exact_match() -> None:
    index = pd.date_range("2020-01-31", periods=3, freq="ME")

    assert _align_to_index(pd.Timestamp("2020-02-29"), index) == pd.Timestamp("2020-02-29")


def test_align_to_index_before_first_returns_first() -> None:
    index = pd.date_range("2020-01-31", periods=3, freq="ME")

    assert _align_to_index(pd.Timestamp("2019-12-15"), index) == pd.Timestamp("2020-01-31")


def test_align_to_index_between_returns_next() -> None:
    index = pd.date_range("2020-01-31", periods=4, freq="ME")

    assert _align_to_index(pd.Timestamp("2020-02-10"), index) == pd.Timestamp("2020-02-29")


def test_align_to_index_after_last_returns_last() -> None:
    index = pd.date_range("2020-01-31", periods=3, freq="ME")

    assert _align_to_index(pd.Timestamp("2020-06-30"), index) == pd.Timestamp("2020-03-31")


def test_align_to_index_with_duplicates_skips_to_next_unique() -> None:
    index = pd.DatetimeIndex(
        [
            "2020-01-31",
            "2020-02-29",
            "2020-02-29",
            "2020-03-31",
        ]
    )

    assert _align_to_index(pd.Timestamp("2020-03-01"), index) == pd.Timestamp("2020-03-31")


def test_align_to_index_with_duplicates_exact_match_returns_value() -> None:
    index = pd.DatetimeIndex(
        [
            "2020-01-31",
            "2020-02-29",
            "2020-02-29",
            "2020-03-31",
        ]
    )

    assert _align_to_index(pd.Timestamp("2020-02-29"), index) == pd.Timestamp("2020-02-29")


def test_align_to_index_empty_index_raises() -> None:
    index = pd.DatetimeIndex([])

    with pytest.raises(ValueError, match="history_index must contain at least one date"):
        _align_to_index(pd.Timestamp("2020-01-31"), index)


def test_previous_in_index_between_returns_previous() -> None:
    index = pd.date_range("2020-01-31", periods=4, freq="ME")

    assert _previous_in_index(pd.Timestamp("2020-02-10"), index) == pd.Timestamp("2020-01-31")


def test_previous_in_index_exact_value_returns_previous() -> None:
    index = pd.date_range("2020-01-31", periods=4, freq="ME")

    assert _previous_in_index(pd.Timestamp("2020-03-31"), index) == pd.Timestamp("2020-02-29")


def test_previous_in_index_with_duplicates_between_returns_duplicate() -> None:
    index = pd.DatetimeIndex(
        [
            "2020-01-31",
            "2020-02-29",
            "2020-02-29",
            "2020-03-31",
        ]
    )

    assert _previous_in_index(pd.Timestamp("2020-03-01"), index) == pd.Timestamp("2020-02-29")


def test_previous_in_index_after_last_returns_last() -> None:
    index = pd.date_range("2020-01-31", periods=3, freq="ME")

    assert _previous_in_index(pd.Timestamp("2020-12-31"), index) == pd.Timestamp("2020-03-31")


def test_previous_in_index_before_first_raises() -> None:
    index = pd.date_range("2020-01-31", periods=3, freq="ME")

    with pytest.raises(ValueError, match="fold_start must be after the earliest history date"):
        _previous_in_index(pd.Timestamp("2019-12-31"), index)


def test_previous_in_index_singleton_after_returns_only_value() -> None:
    index = pd.DatetimeIndex(["2020-01-31"])

    assert _previous_in_index(pd.Timestamp("2020-02-15"), index) == pd.Timestamp("2020-01-31")


def test_previous_in_index_at_start_raises() -> None:
    index = pd.date_range("2020-01-31", periods=3, freq="ME")

    with pytest.raises(ValueError, match="fold_start must be after the earliest history date"):
        _previous_in_index(pd.Timestamp("2020-01-31"), index)


def test_previous_in_index_empty_index_raises() -> None:
    index = pd.DatetimeIndex([])

    with pytest.raises(ValueError, match="history_index must contain at least one date"):
        _previous_in_index(pd.Timestamp("2020-01-31"), index)


def _runner_base_config(csv_path: Path) -> dict[str, Any]:
    return {
        "version": "0.1.0",
        "data": {
            "csv_path": str(csv_path),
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


def _runner_for_folds(csv_path: Path, folds_config: dict[str, Any]) -> MonteCarloRunner:
    scenario = MonteCarloScenario(
        name="fold_default_start_check",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 2,
            "horizon_years": 0.5,
            "frequency": "M",
            "seed": 42,
            "jobs": 1,
        },
        strategy_set={"curated": [StrategyVariant(name="EqualWeight")]},
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 2}},
        folds=folds_config,
    )
    return MonteCarloRunner(scenario, base_config=_runner_base_config(csv_path))


def test_default_start_has_feasible_calibration_history() -> None:
    fixture_path = Path("tests/fixtures/regime_lookback_sensitive.csv")
    history = load_price_history(fixture_path)

    # Pin the previous implicit-start behavior (defaulting omitted start to index.min()):
    # using the earliest history date (2020-01-31) fails in both rolling and count_spaced modes,
    # whereas omitting start now derives 2020-03-31 on the exact same fixture.
    legacy_default_start = str(history.index.min().date())
    for legacy_cfg in (
        {"enabled": True, "mode": "rolling", "start": legacy_default_start, "step_months": 3},
        {"enabled": True, "mode": "count_spaced", "start": legacy_default_start, "n_folds": 2},
    ):
        legacy_gen = FoldGenerator.from_config(legacy_cfg)
        assert legacy_gen is not None
        with pytest.raises(
            ValueError,
            match=(
                r"Insufficient calibration history.*2020-01-31.*"
                r"available history: 2020-01-31 to 2020-08-31"
            ),
        ):
            legacy_gen.generate(history.index)

    # Both implicit-date modes derive the earliest start with >= 2 calibration observations
    # when min_calibration_observations is pinned for short fixtures.
    rolling_cfg = {
        "enabled": True,
        "mode": "rolling",
        "step_months": 3,
        "min_calibration_observations": 2,
    }
    rolling_gen = FoldGenerator.from_config(rolling_cfg)
    assert rolling_gen is not None
    rolling_folds = rolling_gen.generate(history.index)
    assert [fold.forecast_start for fold in rolling_folds] == [
        pd.Timestamp("2020-03-31"),
        pd.Timestamp("2020-06-30"),
    ]
    assert rolling_folds[0].calibration_start == pd.Timestamp("2020-01-31")
    assert rolling_folds[0].calibration_end == pd.Timestamp("2020-02-29")
    rolling_window = history.loc[
        rolling_folds[0].calibration_start : rolling_folds[0].calibration_end
    ]
    assert len(rolling_window) == 2
    assert len(StationaryBootstrapModel().fit(rolling_window).historical_log_returns) == 1

    spaced_cfg = {
        "enabled": True,
        "mode": "count_spaced",
        "n_folds": 2,
        "min_calibration_observations": 2,
    }
    spaced_gen = FoldGenerator.from_config(spaced_cfg)
    assert spaced_gen is not None
    spaced_folds = spaced_gen.generate(history.index)
    assert [fold.forecast_start for fold in spaced_folds] == [
        pd.Timestamp("2020-03-31"),
        pd.Timestamp("2020-08-31"),
    ]
    assert spaced_folds[0].calibration_start == pd.Timestamp("2020-01-31")
    assert spaced_folds[0].calibration_end == pd.Timestamp("2020-02-29")
    spaced_window = history.loc[spaced_folds[0].calibration_start : spaced_folds[0].calibration_end]
    assert len(spaced_window) == 2
    assert len(StationaryBootstrapModel().fit(spaced_window).historical_log_returns) == 1

    # Runner passes bootstrap block size (block_size=2), raising the implicit minimum to 4 obs.
    for cfg in (rolling_cfg, spaced_cfg):
        results = _runner_for_folds(fixture_path, cfg).run(jobs=1)
        assert results.errors == []
        assert results.metadata["n_folds"] == 2
        assert results.metadata["folds"][0]["forecast_start"].startswith("2020-05-31")

    # Compatibility controls: supported explicit dates and calibration windows are retained.
    explicit_cfg = {"enabled": True, "mode": "explicit", "fold_starts": ["2020-05-31"]}
    explicit_gen = FoldGenerator.from_config(explicit_cfg)
    assert explicit_gen is not None
    explicit_folds = explicit_gen.generate(history.index)
    assert [fold.forecast_start for fold in explicit_folds] == [pd.Timestamp("2020-05-31")]
    assert explicit_folds[0].calibration_start == pd.Timestamp("2020-01-31")
    assert explicit_folds[0].calibration_end == pd.Timestamp("2020-04-30")
    explicit_results = _runner_for_folds(fixture_path, explicit_cfg).run(jobs=1)
    assert explicit_results.errors == []
    assert explicit_results.metadata["n_folds"] == 1
    assert explicit_results.metadata["folds"][0]["forecast_start"].startswith("2020-05-31")

    explicit_rolling_gen = FoldGenerator.from_config(
        {"enabled": True, "mode": "rolling", "start": "2020-02-29", "n_folds": 1}
    )
    assert explicit_rolling_gen is not None
    explicit_rolling_folds = explicit_rolling_gen.generate(history.index)
    assert [fold.forecast_start for fold in explicit_rolling_folds] == [pd.Timestamp("2020-02-29")]
    assert explicit_rolling_folds[0].calibration_start == pd.Timestamp("2020-01-31")
    assert explicit_rolling_folds[0].calibration_end == pd.Timestamp("2020-01-31")
    # Pin why the default start cannot stop at the second date (2020-02-29): a single-row
    # calibration slice has zero returns and cannot fit the bootstrap model.
    single_row_window = history.loc[
        explicit_rolling_folds[0].calibration_start : explicit_rolling_folds[0].calibration_end
    ]
    assert len(single_row_window) == 1
    with pytest.raises(ValueError, match="at least two usable observations"):
        StationaryBootstrapModel().fit(single_row_window)

    explicit_spaced_gen = FoldGenerator.from_config(
        {"enabled": True, "mode": "count_spaced", "start": "2020-04-30", "n_folds": 2}
    )
    assert explicit_spaced_gen is not None
    explicit_spaced_folds = explicit_spaced_gen.generate(history.index)
    assert [fold.forecast_start for fold in explicit_spaced_folds] == [
        pd.Timestamp("2020-04-30"),
        pd.Timestamp("2020-08-31"),
    ]

    # Explicitly impossible dates and bounds raise actionable insufficient-history errors
    # naming the missing history (including the legacy index.min() boundary 2020-01-31).
    impossible_cases: list[tuple[dict[str, Any], tuple[str, ...]]] = [
        (
            {"enabled": True, "mode": "explicit", "fold_starts": ["2020-01-31"]},
            ("insufficient calibration history", "2020-01-31"),
        ),
        (
            {"enabled": True, "mode": "rolling", "start": "2019-12-31"},
            ("insufficient calibration history", "2019-12-31", "2020-01-31"),
        ),
        (
            {"enabled": True, "mode": "count_spaced", "start": "2020-01-31", "n_folds": 2},
            ("insufficient calibration history", "2020-01-31"),
        ),
        (
            {"enabled": True, "mode": "explicit", "fold_starts": ["2021-01-31"]},
            ("insufficient calibration history", "2021-01-31", "2020-08-31"),
        ),
        (
            {"enabled": True, "mode": "rolling", "start": "2021-01-31"},
            ("insufficient calibration history", "2021-01-31", "2020-08-31"),
        ),
        (
            {
                "enabled": True,
                "mode": "rolling",
                "end": "2020-02-29",
                "min_calibration_observations": 2,
            },
            ("insufficient calibration history", "2020-02-29", "2020-03-31"),
        ),
        (
            {"enabled": True, "mode": "count_spaced", "end": "2020-01-31", "n_folds": 1},
            ("insufficient calibration history", "2020-01-31", "2020-08-31"),
        ),
        (
            {
                "enabled": True,
                "mode": "count_spaced",
                "n_folds": 2,
                "calibration_lookback_years": 2.0,
                "min_calibration_observations": 2,
            },
            ("insufficient calibration history", "2022-01-31", "2020-01-31 to 2020-08-31"),
        ),
    ]
    for impossible_cfg, expected_tokens in impossible_cases:
        gen = FoldGenerator.from_config(impossible_cfg)
        assert gen is not None
        with pytest.raises(ValueError) as exc_info:
            gen.generate(history.index)
        message = str(exc_info.value)
        for token in expected_tokens:
            assert token.lower() in message.lower(), f"Missing {token!r} in {message!r}"

    # Runner entry point propagates the same actionable insufficient-history errors across modes.
    for runner_impossible_cfg, runner_pattern in (
        (
            {
                "enabled": True,
                "mode": "rolling",
                "end": "2020-02-29",
                "min_calibration_observations": 2,
            },
            r"Insufficient calibration history.*2020-02-29.*2020-05-31",
        ),
        (
            {"enabled": True, "mode": "count_spaced", "start": "2020-01-31", "n_folds": 2},
            r"Insufficient calibration history.*2020-01-31.*2020-01-31 to 2020-08-31",
        ),
        (
            {"enabled": True, "mode": "explicit", "fold_starts": ["2020-01-31"]},
            r"Insufficient calibration history.*2020-01-31.*2020-01-31 to 2020-08-31",
        ),
    ):
        with pytest.raises(ValueError, match=runner_pattern):
            _runner_for_folds(fixture_path, runner_impossible_cfg).run(jobs=1)


def test_default_start_on_minimal_three_point_checked_in_series() -> None:
    sample_path = Path("data/raw/managers/sample_manager.csv")
    history = load_price_history(sample_path)

    min_two_obs = {"min_calibration_observations": 2}
    for cfg in (
        {"enabled": True, "mode": "rolling", **min_two_obs},
        {"enabled": True, "mode": "count_spaced", "n_folds": 1, **min_two_obs},
        {"enabled": True, "mode": "count_spaced", "n_folds": 2, **min_two_obs},
    ):
        gen = FoldGenerator.from_config(cfg)
        assert gen is not None
        folds = gen.generate(history.index)
        assert len(folds) == 1
        assert folds[0].forecast_start == pd.Timestamp("2023-03-31")
        assert folds[0].calibration_start == pd.Timestamp("2023-01-31")
        assert folds[0].calibration_end == pd.Timestamp("2023-02-28")
        window = history.loc[folds[0].calibration_start : folds[0].calibration_end]
        assert len(StationaryBootstrapModel().fit(window).historical_log_returns) == 1

    two_point_index = history.index[:2]
    for mode_cfg in (
        {"enabled": True, "mode": "rolling", **min_two_obs},
        {"enabled": True, "mode": "count_spaced", "n_folds": 1, **min_two_obs},
    ):
        gen = FoldGenerator.from_config(mode_cfg)
        assert gen is not None
        with pytest.raises(
            ValueError,
            match=r"Insufficient calibration history.*requires at least 3.*2023-01-31 to 2023-02-28",
        ):
            gen.generate(two_point_index)


def test_two_date_monthly_index_without_min_calibration_observations_raises() -> None:
    """Two-date monthly index without min_calibration_observations uses default 36, causing ValueError."""
    two_point_monthly_index = pd.DatetimeIndex(["2020-01-31", "2020-02-29"])
    for mode_cfg in (
        {"enabled": True, "mode": "rolling"},
        {"enabled": True, "mode": "count_spaced", "n_folds": 1},
    ):
        gen = FoldGenerator.from_config(mode_cfg)
        assert gen is not None
        with pytest.raises(
            ValueError,
            match=r"Insufficient calibration history.*requires at least 37.*2020-01-31 to 2020-02-29",
        ):
            gen.generate(two_point_monthly_index)


def test_rolling_default_start_respects_calibration_lookback_years() -> None:
    index = pd.date_range("2020-01-31", periods=24, freq="ME")
    generator = FoldGenerator(
        mode="rolling",
        step_months=6,
        calibration_lookback_years=1.0,
        min_calibration_observations=2,
    )

    folds = generator.generate(index)

    assert [fold.forecast_start for fold in folds] == [
        pd.Timestamp("2021-01-31"),
        pd.Timestamp("2021-07-31"),
    ]
    assert folds[0].calibration_start == pd.Timestamp("2020-01-31")
    assert folds[0].calibration_end == pd.Timestamp("2020-12-31")


def test_default_start_advances_past_single_observation_lookback_window() -> None:
    gapped_index = pd.DatetimeIndex(
        [
            "2020-01-31",
            "2020-07-31",
            "2020-08-31",
            "2020-09-30",
        ]
    )

    pin_min = {"min_calibration_observations": 2}
    for cfg in (
        {"enabled": True, "mode": "rolling", "calibration_lookback_years": 0.25, **pin_min},
        {
            "enabled": True,
            "mode": "count_spaced",
            "n_folds": 1,
            "calibration_lookback_years": 0.25,
            **pin_min,
        },
    ):
        gen = FoldGenerator.from_config(cfg)
        assert gen is not None
        folds = gen.generate(gapped_index)
        assert [fold.forecast_start for fold in folds] == [pd.Timestamp("2020-09-30")]
        assert folds[0].calibration_start == pd.Timestamp("2020-07-31")
        assert folds[0].calibration_end == pd.Timestamp("2020-08-31")


def test_default_start_raises_when_lookback_window_never_has_two_observations() -> None:
    quarterly_index = pd.date_range("2020-03-31", periods=4, freq="QE")

    for cfg in (
        {"enabled": True, "mode": "rolling", "calibration_lookback_years": 0.08},
        {"enabled": True, "mode": "count_spaced", "n_folds": 1, "calibration_lookback_years": 0.08},
    ):
        gen = FoldGenerator.from_config(cfg)
        assert gen is not None
        with pytest.raises(
            ValueError,
            match=(
                r"Insufficient calibration history for calibration_lookback_years=0\.08.*"
                r"at least 2 distinct calibration observations.*2020-03-31 to 2020-12-31"
            ),
        ):
            gen.generate(quarterly_index)


def test_explicit_bounds_normalize_timezone_aware_timestamps() -> None:
    index = pd.date_range("2020-01-31", periods=6, freq="ME")
    generator = FoldGenerator(
        mode="rolling",
        start="2020-03-31T00:00:00Z",
        end="2020-06-30T00:00:00Z",
        step_months=3,
    )

    folds = generator.generate(index)

    assert [fold.forecast_start for fold in folds] == [
        pd.Timestamp("2020-03-31"),
        pd.Timestamp("2020-06-30"),
    ]


def test_count_calibration_observations_counts_distinct_dates() -> None:
    index = pd.DatetimeIndex(["2020-01-31", "2020-01-31", "2020-02-29", "2020-03-31", "2020-03-31"])
    assert (
        count_calibration_observations(
            pd.Timestamp("2020-01-31"),
            pd.Timestamp("2020-03-31"),
            index,
        )
        == 3
    )


def test_effective_min_calibration_observations_defaults_on_monthly_demo() -> None:
    """Default implicit-fold floor is 36 month-ends on the demo index (monthly)."""
    history = load_price_history(Path("demo/demo_returns.csv"))
    generator = FoldGenerator.from_config({"enabled": True, "mode": "rolling"})
    assert generator is not None

    effective_min = generator.effective_min_calibration_observations(history.index)
    assert effective_min >= 36


def test_effective_min_calibration_observations_never_below_twice_block_length() -> None:
    """Bootstrap mean block length raises the implicit-fold floor above a low configured minimum."""
    history = load_price_history(Path("demo/demo_returns.csv"))
    generator = FoldGenerator(
        enabled=True,
        mode="rolling",
        min_calibration_observations=2,
        bootstrap_mean_block_len=20.0,
    )
    effective_min = generator.effective_min_calibration_observations(history.index)
    assert effective_min == 40


def test_runner_summary_csv_includes_fold_calibration_observations(tmp_path: Path) -> None:
    demo_path = Path("demo/demo_returns.csv")
    cfg = {"enabled": True, "mode": "count_spaced", "n_folds": 1}
    results = _runner_for_folds(demo_path, cfg).run(jobs=1)

    assert results.errors == []
    summary = results.summary_frame
    assert "calibration_observations" in summary.columns
    fold_obs = summary.drop_duplicates(subset=["fold_id"])[["fold_id", "calibration_observations"]]
    assert fold_obs.loc[fold_obs["fold_id"] == 1, "calibration_observations"].iloc[0] >= 36

    exported = export_results(results, tmp_path, formats=["csv"])
    csv_summary = pd.read_csv(exported["summary_csv"])
    assert "calibration_observations" in csv_summary.columns
    csv_fold_obs = csv_summary.drop_duplicates(subset=["fold_id"])
    assert csv_fold_obs.loc[csv_fold_obs["fold_id"] == 1, "calibration_observations"].iloc[0] >= 36


def test_runner_warns_when_explicit_fold_calibration_below_minimum(
    caplog: pytest.LogCaptureFixture,
) -> None:
    demo_path = Path("demo/demo_returns.csv")
    history = load_price_history(demo_path)
    early_start = str(history.index[2].date())
    runner = _runner_for_folds(
        demo_path,
        {
            "enabled": True,
            "mode": "explicit",
            "fold_starts": [early_start],
        },
    )

    caplog.set_level(logging.WARNING, logger="trend_analysis.monte_carlo")

    folds = runner._resolve_folds(history)

    assert len(folds) == 1
    expected_label = folds[0].label
    assert expected_label is not None
    warning_messages = [record.message for record in caplog.records]
    assert any(
        expected_label in message and "calibration observations" in message and "minimum" in message
        for message in warning_messages
    ), f"expected fold label {expected_label!r} in warnings: {warning_messages!r}"


# Alias for acceptance path tests/monte_carlo/test_folds.py::… (#6373).
from . import test_folds_implicit_calibration_minimum as _implicit_calibration_minimum  # noqa: E402

test_first_implicit_fold_has_enough_calibration_history = (
    _implicit_calibration_minimum.test_first_implicit_fold_has_enough_calibration_history
)
