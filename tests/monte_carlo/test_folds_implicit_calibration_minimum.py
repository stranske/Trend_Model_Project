"""Acceptance tests for implicit-fold minimum calibration history (#6373)."""

from __future__ import annotations

from pathlib import Path

from trend_analysis.monte_carlo.folds import FoldGenerator
from trend_analysis.monte_carlo.history import load_price_history


def _distinct_calibration_dates(calibration_start, calibration_end, index):
    window = index[(index >= calibration_start) & (index <= calibration_end)]
    return int(window.unique().size)


def test_first_implicit_fold_has_enough_calibration_history() -> None:
    history = load_price_history(Path("demo/demo_returns.csv"))
    index = history.index

    for cfg in (
        {"enabled": True, "mode": "count_spaced", "n_folds": 3},
        {"enabled": True, "mode": "rolling", "step_years": 1.0, "n_folds": 3},
    ):
        gen = FoldGenerator.from_config(cfg)
        assert gen is not None
        folds = gen.generate(index)
        assert folds, f"expected folds for config {cfg!r}"
        fold_one = folds[0]
        obs = _distinct_calibration_dates(
            fold_one.calibration_start,
            fold_one.calibration_end,
            index,
        )
        assert obs >= 36, f"fold 1 has {obs} calibration observations for {cfg!r}"
