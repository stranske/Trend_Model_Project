from __future__ import annotations

from typing import Any, cast

import pandas as pd
import pytest

import trend_analysis.monte_carlo.runner as runner_module
from tests.monte_carlo.test_runner import _base_config, _price_history, _scenario
from trend_analysis.api import RunResult
from trend_analysis.monte_carlo.results import (
    RESULT_BASE_COLUMNS,
    MonteCarloResults,
    StrategyEvaluation,
    build_cross_fold_summary_frame,
    build_diagnostics_frame,
    build_pooled_distribution_frame,
    build_pooled_summary_frame,
    build_results_frame,
    build_summary_frame,
    export_results,
)
from trend_analysis.monte_carlo.runner import MonteCarloRunner, _PathContext
from trend_analysis.monte_carlo.strategy import StrategyVariant


def _has_parquet_engine() -> bool:
    for module in ("pyarrow", "fastparquet"):
        try:
            __import__(module)
        except Exception:
            continue
        return True
    return False


def test_build_results_frame_includes_fold_id_and_base_columns() -> None:
    evaluation = StrategyEvaluation(
        fold_id=2,
        fold_label="2020-02",
        path_id=7,
        strategy_name="StrategyA",
        metrics={"alpha": 1.5, "beta": 0.8},
        metric_source="unit_test",
        path_hash="hash",
        seed=123,
    )

    frame = build_results_frame([evaluation])

    assert "fold_id" in frame.columns
    assert list(frame.columns[: len(RESULT_BASE_COLUMNS)]) == list(RESULT_BASE_COLUMNS)
    assert frame.loc[0, "fold_id"] == 2
    assert frame.loc[0, "fold_label"] == "2020-02"
    assert frame.loc[0, "path_id"] == 7
    assert frame.loc[0, "strategy"] == "StrategyA"


def test_build_results_frame_empty_has_base_columns() -> None:
    frame = build_results_frame([])

    assert list(frame.columns) == list(RESULT_BASE_COLUMNS)
    assert frame.empty


def test_build_results_frame_metric_columns_ignore_evaluation_order() -> None:
    shared = {
        "path_id": 0,
        "strategy_name": "StrategyA",
        "metric_source": "unit_test",
        "path_hash": "hash-order",
        "seed": 1,
    }
    first = StrategyEvaluation(fold_id=None, metrics={"alpha": 1.0, "zeta": 3.0}, **shared)
    second = StrategyEvaluation(fold_id=None, metrics={"beta": 2.0}, **shared)

    forward = build_results_frame([first, second])
    reversed_order = build_results_frame([second, first])

    assert list(forward.columns) == list(reversed_order.columns)
    assert list(forward.columns[: len(RESULT_BASE_COLUMNS)]) == list(RESULT_BASE_COLUMNS)


def test_build_results_frame_missing_fold_id_keeps_column() -> None:
    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=9,
        strategy_name="StrategyB",
        metrics={"alpha": 2.5},
        metric_source="unit_test",
        path_hash="hash-2",
        seed=456,
    )

    frame = build_results_frame([evaluation])

    assert "fold_id" in frame.columns
    assert pd.isna(frame.loc[0, "fold_id"])
    assert pd.isna(frame.loc[0, "fold_label"])


def test_build_summary_frame_groups_by_fold_id() -> None:
    frame = pd.DataFrame(
        [
            {"fold_id": 1, "fold_label": "2020-01", "path_id": 1, "strategy": "A", "metric": 1.0},
            {"fold_id": 1, "fold_label": "2020-01", "path_id": 2, "strategy": "A", "metric": 3.0},
            {"fold_id": 2, "fold_label": "2020-02", "path_id": 3, "strategy": "A", "metric": 2.0},
            {"fold_id": 2, "fold_label": "2020-02", "path_id": 4, "strategy": "B", "metric": 4.0},
        ]
    )

    summary = build_summary_frame(frame).sort_values(["fold_id", "strategy"]).reset_index(drop=True)

    assert list(summary.columns[:3]) == ["fold_id", "fold_label", "strategy"]
    assert summary.loc[0, "paths"] == 2
    assert summary.loc[0, "metric"] == 2.0


def test_build_summary_frame_maps_fold_calibration_observations() -> None:
    frame = pd.DataFrame(
        [
            {"fold_id": 1, "fold_label": "2020-01", "path_id": 1, "strategy": "A", "metric": 1.0},
            {"fold_id": 2, "fold_label": "2020-02", "path_id": 2, "strategy": "A", "metric": 3.0},
        ]
    )

    summary = (
        build_summary_frame(
            frame,
            fold_calibration_observations={1: 36, 2: 48},
        )
        .sort_values("fold_id")
        .reset_index(drop=True)
    )

    assert "calibration_observations" in summary.columns
    assert summary.loc[0, "calibration_observations"] == 36
    assert summary.loc[1, "calibration_observations"] == 48


def test_build_summary_frame_empty_includes_fold_id_if_present() -> None:
    frame = pd.DataFrame(columns=list(RESULT_BASE_COLUMNS))

    summary = build_summary_frame(frame)

    assert list(summary.columns) == [
        "fold_id",
        "fold_label",
        "strategy",
        "paths",
        "paths_usable",
        "paths_failed",
    ]
    assert summary.empty


def test_build_summary_frame_excludes_paths_and_folds_columns() -> None:
    frame = pd.DataFrame(
        [
            {
                "fold_id": 1,
                "fold_label": "2020-01",
                "path_id": 1,
                "strategy": "A",
                "metric": 1.0,
                "paths": 99,
                "folds": 7,
            },
            {
                "fold_id": 1,
                "fold_label": "2020-01",
                "path_id": 2,
                "strategy": "A",
                "metric": 3.0,
                "paths": 99,
                "folds": 7,
            },
        ]
    )

    summary = build_summary_frame(frame)

    assert "folds" not in summary.columns
    assert summary.loc[0, "paths"] == 2
    assert summary.loc[0, "metric"] == 2.0


def test_build_summary_frame_coerces_numeric_string_metrics() -> None:
    frame = pd.DataFrame(
        [
            {"fold_id": 1, "path_id": 1, "strategy": "A", "metric": "1.0", "note": "x"},
            {"fold_id": 1, "path_id": 2, "strategy": "A", "metric": "3.0", "note": "y"},
        ]
    )

    summary = build_summary_frame(frame)

    assert "metric" in summary.columns
    assert "note" not in summary.columns
    assert summary.loc[0, "metric"] == 2.0


def test_build_pooled_summary_frame_ignores_folds() -> None:
    frame = pd.DataFrame(
        [
            {"fold_id": 1, "fold_label": "2020-01", "path_id": 1, "strategy": "A", "metric": 1.0},
            {"fold_id": 1, "fold_label": "2020-01", "path_id": 2, "strategy": "A", "metric": 3.0},
            {"fold_id": 2, "fold_label": "2020-02", "path_id": 3, "strategy": "A", "metric": 5.0},
            {"fold_id": 2, "fold_label": "2020-02", "path_id": 4, "strategy": "A", "metric": 7.0},
        ]
    )

    pooled = build_pooled_summary_frame(frame)

    assert pooled.loc[0, "scope"] == "pooled"
    assert pooled.loc[0, "pooled_scope"] == "summary"
    assert "fold_id" in pooled.columns
    assert pd.isna(pooled.loc[0, "fold_id"])
    assert "fold_label" in pooled.columns
    assert pd.isna(pooled.loc[0, "fold_label"])
    assert pooled.loc[0, "strategy"] == "A"
    assert pooled.loc[0, "metric"] == 4.0
    assert pooled.loc[0, "paths"] == 4
    assert pooled.loc[0, "folds"] == 2


def test_build_pooled_summary_frame_empty_returns_columns() -> None:
    pooled = build_pooled_summary_frame(pd.DataFrame())

    assert list(pooled.columns) == [
        "scope",
        "pooled_scope",
        "fold_id",
        "fold_label",
        "strategy",
        "paths",
        "paths_usable",
        "paths_failed",
        "folds",
    ]
    assert pooled.empty


def test_build_pooled_distribution_frame_includes_labels() -> None:
    frame = pd.DataFrame(
        [
            {
                "fold_id": 1,
                "fold_label": "2020-01",
                "path_id": 1,
                "strategy": "A",
                "metric": 1.0,
            },
            {
                "fold_id": 2,
                "fold_label": "2020-02",
                "path_id": 2,
                "strategy": "A",
                "metric": 2.0,
            },
        ]
    )

    pooled = build_pooled_distribution_frame(frame)

    assert pooled.loc[0, "scope"] == "pooled"
    assert pooled.loc[0, "pooled_scope"] == "distribution"
    assert pooled.loc[0, "fold_id"] == 1
    assert pooled.loc[0, "fold_label"] == "2020-01"


def test_build_pooled_distribution_frame_empty_returns_columns() -> None:
    pooled = build_pooled_distribution_frame(pd.DataFrame())

    assert list(pooled.columns) == ["scope", "pooled_scope", *RESULT_BASE_COLUMNS]
    assert pooled.empty


def test_build_cross_fold_summary_frame_reports_fold_stats() -> None:
    frame = pd.DataFrame(
        [
            {"fold_id": 1, "path_id": 1, "strategy": "A", "metric": 1.0, "metric2": 2.0},
            {"fold_id": 1, "path_id": 2, "strategy": "A", "metric": 3.0, "metric2": 6.0},
            {"fold_id": 2, "path_id": 3, "strategy": "A", "metric": 5.0, "metric2": 10.0},
            {"fold_id": 2, "path_id": 4, "strategy": "A", "metric": 7.0, "metric2": 14.0},
            {"fold_id": 3, "path_id": 5, "strategy": "A", "metric": 9.0, "metric2": 18.0},
            {"fold_id": 3, "path_id": 6, "strategy": "A", "metric": 11.0, "metric2": 22.0},
        ]
    )

    cross_fold = build_cross_fold_summary_frame(frame)

    assert cross_fold.loc[0, "scope"] == "cross_fold"
    assert "fold_id" in cross_fold.columns
    assert pd.isna(cross_fold.loc[0, "fold_id"])
    assert cross_fold.loc[0, "strategy"] == "A"
    assert cross_fold.loc[0, "folds"] == 3
    assert cross_fold.loc[0, "metric_mean"] == 6.0
    assert cross_fold.loc[0, "metric_std"] == 4.0
    assert cross_fold.loc[0, "metric_min"] == 2.0
    assert cross_fold.loc[0, "metric_max"] == 10.0
    assert cross_fold.loc[0, "metric_median"] == 6.0
    assert cross_fold.loc[0, "metric2_mean"] == 12.0
    assert cross_fold.loc[0, "metric2_std"] == 8.0
    assert cross_fold.loc[0, "metric2_min"] == 4.0
    assert cross_fold.loc[0, "metric2_max"] == 20.0
    assert cross_fold.loc[0, "metric2_median"] == 12.0
    assert cross_fold.loc[0, "paths_mean"] == 2.0
    assert cross_fold.loc[0, "paths_std"] == 0.0
    assert cross_fold.loc[0, "paths_min"] == 2.0
    assert cross_fold.loc[0, "paths_max"] == 2.0
    assert cross_fold.loc[0, "paths_median"] == 2.0


def test_build_cross_fold_summary_frame_counts_folds_per_strategy() -> None:
    frame = pd.DataFrame(
        [
            {"fold_id": 1, "path_id": 1, "strategy": "A", "metric": 1.0},
            {"fold_id": 2, "path_id": 2, "strategy": "A", "metric": 2.0},
            {"fold_id": 2, "path_id": 3, "strategy": "B", "metric": 3.0},
        ]
    )

    cross_fold = (
        build_cross_fold_summary_frame(frame).sort_values("strategy").reset_index(drop=True)
    )

    assert cross_fold.loc[0, "strategy"] == "A"
    assert cross_fold.loc[0, "folds"] == 2
    assert cross_fold.loc[1, "strategy"] == "B"
    assert cross_fold.loc[1, "folds"] == 1


def test_build_cross_fold_summary_frame_empty_without_fold_id() -> None:
    frame = pd.DataFrame(
        [
            {"path_id": 1, "strategy": "A", "metric": 1.0},
            {"path_id": 2, "strategy": "A", "metric": 2.0},
        ]
    )

    cross_fold = build_cross_fold_summary_frame(frame)

    assert list(cross_fold.columns) == ["scope", "fold_id", "strategy", "folds"]
    assert cross_fold.empty


def test_export_results_writes_pooled_summary(tmp_path) -> None:
    frame = pd.DataFrame(
        [
            {"fold_id": 1, "fold_label": "2020-01", "path_id": 1, "strategy": "A", "metric": 1.0},
            {"fold_id": 1, "fold_label": "2020-01", "path_id": 2, "strategy": "A", "metric": 3.0},
            {"fold_id": 2, "fold_label": "2020-02", "path_id": 3, "strategy": "A", "metric": 5.0},
        ]
    )
    summary = build_summary_frame(frame)
    pooled = build_pooled_summary_frame(frame)
    pooled_distribution = build_pooled_distribution_frame(frame)
    cross_fold = build_cross_fold_summary_frame(frame)
    results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=frame,
        summary_frame=summary,
        cross_fold_summary_frame=cross_fold,
        pooled_summary_frame=pooled,
        pooled_distribution_frame=pooled_distribution,
        metadata={},
    )

    exported = export_results(results, tmp_path, formats=["csv"])

    results_path = exported["results_csv"]
    results_frame = pd.read_csv(results_path)
    assert "fold_id" in results_frame.columns
    assert "fold_label" in results_frame.columns
    assert set(results_frame["fold_id"].tolist()) == {1, 2}
    assert set(results_frame["fold_label"].tolist()) == {"2020-01", "2020-02"}

    summary_path = exported["summary_csv"]
    summary_frame = pd.read_csv(summary_path)
    assert "fold_id" in summary_frame.columns
    assert "fold_label" in summary_frame.columns
    assert set(summary_frame["fold_id"].tolist()) == {1, 2}
    assert set(summary_frame["fold_label"].tolist()) == {"2020-01", "2020-02"}

    cross_path = exported["cross_fold_summary_csv"]
    cross_frame = pd.read_csv(cross_path)
    assert cross_frame.loc[0, "scope"] == "cross_fold"
    assert "fold_id" in cross_frame.columns
    assert pd.isna(cross_frame.loc[0, "fold_id"])

    pooled_path = exported["pooled_summary_csv"]
    assert pooled_path.exists()
    pooled_frame = pd.read_csv(pooled_path)
    assert pooled_frame.loc[0, "scope"] == "pooled"
    assert pooled_frame.loc[0, "pooled_scope"] == "summary"
    assert "fold_id" in pooled_frame.columns
    assert pd.isna(pooled_frame.loc[0, "fold_id"])
    assert "fold_label" in pooled_frame.columns
    assert pd.isna(pooled_frame.loc[0, "fold_label"])
    assert pooled_frame.loc[0, "paths"] == 3
    assert pooled_frame.loc[0, "folds"] == 2

    pooled_dist_path = exported["pooled_distributions_csv"]
    assert pooled_dist_path.exists()
    pooled_dist = pd.read_csv(pooled_dist_path)
    assert pooled_dist.loc[0, "scope"] == "pooled"
    assert pooled_dist.loc[0, "pooled_scope"] == "distribution"
    assert "fold_id" in pooled_dist.columns


@pytest.mark.skipif(not _has_parquet_engine(), reason="parquet engine required")
def test_export_results_writes_nav_paths_parquet(tmp_path) -> None:
    nav_index = pd.date_range("2024-01-31", periods=2, freq="ME")
    nav_paths = pd.DataFrame(
        {
            0: [1.0, 1.1],
            1: [1.0, 0.9],
        },
        index=nav_index,
    )
    frame = pd.DataFrame([{"path_id": 1, "strategy": "A", "metric": 1.0}])
    summary = build_summary_frame(frame)
    results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=frame,
        summary_frame=summary,
        metadata={"nav_paths": nav_paths},
    )

    exported = export_results(results, tmp_path, formats=["csv"])

    nav_path = exported["nav_paths_parquet"]
    assert nav_path.exists()
    loaded = pd.read_parquet(nav_path)
    assert list(loaded.index) == list(nav_index)
    assert set(loaded.columns) == {0, 1}


@pytest.mark.skipif(not _has_parquet_engine(), reason="parquet engine required")
def test_export_results_writes_nav_paths_by_fold_parquet(tmp_path) -> None:
    nav_index = pd.date_range("2024-02-29", periods=2, freq="ME")
    fold_one = pd.DataFrame({0: [1.0, 1.05]}, index=nav_index)
    fold_two = pd.DataFrame({0: [1.0, 0.95]}, index=nav_index)
    frame = pd.DataFrame([{"path_id": 1, "strategy": "A", "metric": 1.0}])
    summary = build_summary_frame(frame)
    results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=frame,
        summary_frame=summary,
        metadata={"nav_paths_by_fold": {1: fold_one, 2: fold_two}},
    )

    exported = export_results(results, tmp_path, formats=["csv"])

    fold_one_path = exported["nav_paths_fold_1_parquet"]
    fold_two_path = exported["nav_paths_fold_2_parquet"]
    assert fold_one_path.exists()
    assert fold_two_path.exists()
    assert pd.read_parquet(fold_one_path).iloc[-1, 0] == pytest.approx(1.05)
    assert pd.read_parquet(fold_two_path).iloc[-1, 0] == pytest.approx(0.95)


def test_export_results_skips_pooled_summary_when_missing(tmp_path) -> None:
    frame = pd.DataFrame(
        [
            {"fold_id": 1, "path_id": 1, "strategy": "A", "metric": 1.0},
            {"fold_id": 1, "path_id": 2, "strategy": "A", "metric": 3.0},
        ]
    )
    summary = build_summary_frame(frame)
    cross_fold = build_cross_fold_summary_frame(frame)
    results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=frame,
        summary_frame=summary,
        cross_fold_summary_frame=cross_fold,
        pooled_summary_frame=None,
        pooled_distribution_frame=None,
        metadata={},
    )

    exported = export_results(results, tmp_path, formats=["csv"])

    assert "pooled_summary_csv" not in exported
    assert "pooled_distributions_csv" not in exported


def test_export_results_writes_diagnostics_frame(tmp_path) -> None:
    frame = pd.DataFrame(
        [
            {"path_id": 1, "strategy": "A", "metric": 1.0},
        ]
    )
    summary = build_summary_frame(frame)
    diagnostics_frame = pd.DataFrame(
        [
            {
                "fold_id": None,
                "path_id": 1,
                "strategy": "A",
                "path_hash": "hash",
                "seed": 7,
                "period": pd.Timestamp("2021-01-31"),
                "turnover": 0.2,
                "turnover_cap_binding": True,
            }
        ]
    )
    results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=frame,
        summary_frame=summary,
        diagnostics_frame=diagnostics_frame,
        metadata={},
    )

    exported = export_results(results, tmp_path, formats=["csv"])

    diagnostics_path = exported["diagnostics_csv"]
    diagnostics = pd.read_csv(diagnostics_path, true_values=["True"], false_values=["False"])
    assert "turnover_cap_binding" in diagnostics.columns
    assert diagnostics.loc[0, "turnover_cap_binding"]


def test_build_diagnostics_frame_uses_evaluation_fields() -> None:
    dates = pd.date_range("2022-01-31", periods=2, freq="ME")
    turnover = pd.Series([0.12, 0.08], index=dates, name="turnover")
    binding = pd.Series([False, True], index=dates, name="turnover_cap_binding")

    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=3,
        strategy_name="demo",
        metrics={},
        metric_source=None,
        path_hash="hash",
        seed=42,
        diagnostic=None,
        turnover=turnover,
        turnover_cap_binding=binding,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    assert diagnostics["turnover"].tolist() == [0.12, 0.08]
    assert diagnostics["turnover_cap_binding"].tolist() == [False, True]


def test_build_diagnostics_frame_includes_evaluation_binding_without_turnover() -> None:
    dates = pd.date_range("2022-03-31", periods=2, freq="ME")
    binding = pd.Series([True, False], index=dates, name="turnover_cap_binding")

    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=5,
        strategy_name="demo",
        metrics={},
        metric_source=None,
        path_hash="hash",
        seed=11,
        diagnostic=None,
        turnover=None,
        turnover_cap_binding=binding,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    assert diagnostics["turnover"].tolist() == [None, None]
    assert diagnostics["turnover_cap_binding"].tolist() == [True, False]


def test_build_diagnostics_frame_expands_scalar_binding() -> None:
    dates = pd.date_range("2022-06-30", periods=3, freq="ME")
    turnover = pd.Series([0.05, 0.06, 0.07], index=dates, name="turnover")
    diagnostic = {"turnover": turnover, "turnover_cap_binding": pd.Series(True).iloc[0]}

    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=4,
        strategy_name="demo",
        metrics={},
        metric_source=None,
        path_hash="hash",
        seed=7,
        diagnostic=diagnostic,
        turnover=None,
        turnover_cap_binding=None,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    assert diagnostics["turnover"].tolist() == [0.05, 0.06, 0.07]
    assert diagnostics["turnover_cap_binding"].tolist() == [True, True, True]


def test_build_diagnostics_frame_uses_evaluation_binding_when_missing_in_diagnostic() -> None:
    dates = pd.date_range("2022-08-31", periods=2, freq="ME")
    turnover = pd.Series([0.11, 0.09], index=dates, name="turnover")
    binding = pd.Series([True, False], index=dates, name="turnover_cap_binding")

    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=6,
        strategy_name="demo",
        metrics={},
        metric_source=None,
        path_hash="hash",
        seed=3,
        diagnostic={"turnover": turnover},
        turnover=None,
        turnover_cap_binding=binding,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    assert diagnostics["turnover"].tolist() == [0.11, 0.09]
    assert diagnostics["turnover_cap_binding"].tolist() == [True, False]


def test_build_diagnostics_frame_includes_cost_regimes_with_turnover() -> None:
    dates = pd.date_range("2022-08-31", periods=3, freq="ME")
    turnover = pd.Series([0.11, 0.09, 0.05], index=dates, name="turnover")
    cost_regimes = pd.Series(["calm", "stress", None], index=dates, name="regimes")

    evaluation = StrategyEvaluation(
        fold_id=None,
        path_id=8,
        strategy_name="demo",
        metrics={},
        metric_source=None,
        path_hash="hash",
        seed=9,
        diagnostic={"turnover": turnover, "costs": {"regimes": cost_regimes}},
        turnover=None,
        turnover_cap_binding=None,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    assert "cost_regime" in diagnostics.columns
    assert diagnostics["period"].tolist() == list(dates)
    assert diagnostics["turnover"].tolist() == [0.11, 0.09, 0.05]
    assert diagnostics["cost_regime"].iloc[:2].tolist() == ["calm", "stress"]
    assert pd.isna(diagnostics["cost_regime"].iloc[2])


def test_build_diagnostics_frame_includes_cost_regimes_without_turnover_or_binding() -> None:
    dates = pd.date_range("2022-09-30", periods=2, freq="ME")
    cost_regimes = pd.Series(["calm", "stress"], index=dates, name="regimes")

    evaluation = StrategyEvaluation(
        fold_id=1,
        path_id=9,
        strategy_name="demo",
        metrics={},
        metric_source=None,
        path_hash="hash",
        seed=10,
        diagnostic={"costs": {"regimes": cost_regimes}},
        turnover=None,
        turnover_cap_binding=None,
    )

    diagnostics = build_diagnostics_frame([evaluation])

    assert len(diagnostics) == 2
    assert diagnostics["period"].tolist() == list(dates)
    assert diagnostics["cost_regime"].tolist() == ["calm", "stress"]
    assert diagnostics["turnover"].tolist() == [None, None]
    assert diagnostics["turnover_cap_regime"].tolist() == [None, None]
    assert diagnostics["turnover_cap_binding"].tolist() == [None, None]
    assert "cost_regime" in build_diagnostics_frame([]).columns


_NAV_DATES = pd.date_range("2024-01-31", periods=6, freq="ME")
# The first return is non-zero so normalising by ``nav.iloc[0]`` is observable.
_DRAWDOWN_RETURNS = pd.Series([0.05, 0.10, -0.20, 0.05, 0.25, 0.02], index=_NAV_DATES)
_MONOTONE_RETURNS = pd.Series([0.01] * 6, index=_NAV_DATES)


def _evaluate_with_user_returns(
    monkeypatch: pytest.MonkeyPatch, user_returns: pd.Series, name: str
) -> StrategyEvaluation:
    runner = MonteCarloRunner(
        _scenario("two_layer"), base_config=_base_config(), price_history=_price_history()
    )

    def _fake_run_simulation(_config: Any, _returns: pd.DataFrame) -> RunResult:
        return RunResult(
            metrics=pd.DataFrame({"cagr": [0.1]}, index=["user_weight"]),
            details={"portfolio_user_weight": user_returns},
            seed=0,
            environment={},
        )

    monkeypatch.setattr(runner_module, "run_simulation", _fake_run_simulation)
    context = _PathContext(
        path_id=0,
        prices=pd.DataFrame(),
        returns=pd.DataFrame({"AssetA": user_returns.to_numpy()}, index=_NAV_DATES),
        score_frame=pd.DataFrame(),
        path_hash=f"hash-{name}",
        seed=1,
    )
    return runner._evaluate_strategy(StrategyVariant(name=name), context)


def test_results_frame_includes_terminal_wealth_and_time_underwater(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drawdown = _evaluate_with_user_returns(monkeypatch, _DRAWDOWN_RETURNS, "drawdown")
    monotone = _evaluate_with_user_returns(monkeypatch, _MONOTONE_RETURNS, "monotone")

    frame = build_results_frame([drawdown, monotone]).set_index("strategy")

    assert {"terminal_wealth", "time_underwater"} <= set(frame.columns)
    # Opening NAV 1.0, then compounded path. Peak 1.155 is breached for two periods
    # (0.924, 0.9702) before recovering.
    assert frame.loc["drawdown", "time_underwater"] == 2
    assert frame.loc["drawdown", "terminal_wealth"] == pytest.approx(
        1.05 * 1.10 * 0.80 * 1.05 * 1.25 * 1.02
    )
    assert drawdown.nav_series is not None
    assert frame.loc["drawdown", "terminal_wealth"] == pytest.approx(
        drawdown.nav_series.iloc[-1] / drawdown.nav_series.iloc[0]
    )
    assert frame.loc["monotone", "time_underwater"] == 0
    assert frame.loc["monotone", "terminal_wealth"] == pytest.approx(1.01**6)


@pytest.mark.parametrize("fmt", ["csv", "json", "parquet"])
def test_export_results_round_trips_terminal_wealth_and_time_underwater(
    tmp_path, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    if fmt == "parquet" and not _has_parquet_engine():
        pytest.skip("parquet engine not available")
    evaluation = _evaluate_with_user_returns(monkeypatch, _DRAWDOWN_RETURNS, "drawdown")
    results_frame = build_results_frame([evaluation])
    results = MonteCarloResults(
        mode="two_layer",
        evaluations=[evaluation],
        errors=[],
        results_frame=results_frame,
        summary_frame=build_summary_frame(results_frame),
    )

    exported = export_results(results, tmp_path, formats=[fmt])

    readers = {"csv": pd.read_csv, "json": pd.read_json, "parquet": pd.read_parquet}
    loaded = readers[fmt](exported[f"results_{fmt}"])
    summary = readers[fmt](exported[f"summary_{fmt}"])
    for frame in (loaded, summary):
        assert frame.loc[0, "time_underwater"] == 2
        assert frame.loc[0, "terminal_wealth"] == pytest.approx(1.237005)


def test_terminal_wealth_includes_the_first_period(monkeypatch: pytest.MonkeyPatch) -> None:
    tail = [0.01, 0.01, 0.01, 0.01, 0.01]
    mild_first = pd.Series([0.005, *tail], index=_NAV_DATES)
    severe_first = pd.Series([-0.50, *tail], index=_NAV_DATES)

    mild = _evaluate_with_user_returns(monkeypatch, mild_first, "mild")
    severe = _evaluate_with_user_returns(monkeypatch, severe_first, "severe")

    mild_product = float((1.0 + mild_first).prod())
    severe_product = float((1.0 + severe_first).prod())
    assert mild.metrics["terminal_wealth"] == pytest.approx(mild_product)
    assert severe.metrics["terminal_wealth"] == pytest.approx(severe_product)
    assert mild.metrics["time_underwater"] == 0
    assert severe.metrics["time_underwater"] > 0
    for evaluation in (mild, severe):
        assert evaluation.nav_series is not None
        assert float(evaluation.nav_series.iloc[0]) == pytest.approx(1.0)
        assert evaluation.nav_series.index[0] == pd.Timestamp("2023-12-31")
        assert len(evaluation.nav_series) == len(_NAV_DATES) + 1


def test_terminal_wealth_first_period_regression_fails_with_legacy_nav_division(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate-break guard: dividing by the first compounded value drops the first return."""
    import numpy as np

    def legacy_nav_extract(
        self: MonteCarloRunner,
        run_result: Any,
        context: _PathContext,
        *,
        returns: pd.Series | None = None,
    ) -> pd.Series | None:
        if returns is None:
            returns = self._resolve_nav_return_series(run_result)
        if not isinstance(returns, pd.Series) or returns.empty:
            return None
        returns = returns.astype(float)
        returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
        if returns.empty:
            return None
        nav_index = self._coerce_nav_index(returns.index, run_result, context, len(returns))
        if nav_index is None:
            return None
        returns = pd.Series(returns.to_numpy(), index=nav_index, name=returns.name)
        nav = (1.0 + returns.fillna(0.0)).cumprod()
        nav = nav.replace([np.inf, -np.inf], np.nan).dropna()
        if nav.empty:
            return None
        first = float(nav.iloc[0])
        if not np.isfinite(first) or first <= 0.0:
            return None
        nav = nav / first
        nav.name = "NAV"
        return nav

    monkeypatch.setattr(MonteCarloRunner, "_extract_nav_series", legacy_nav_extract)
    tail = [0.01, 0.01, 0.01, 0.01, 0.01]
    mild_first = pd.Series([0.005, *tail], index=_NAV_DATES)
    mild = _evaluate_with_user_returns(monkeypatch, mild_first, "mild-legacy")
    expected = float((1.0 + mild_first).prod())
    with pytest.raises(AssertionError):
        assert mild.metrics["terminal_wealth"] == pytest.approx(expected)


def test_no_result_evaluation_carries_reason_code_and_null_cost_drag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from trend.diagnostics import DiagnosticPayload
    from trend_analysis.monte_carlo.costs import CostProcess

    failed_eval = StrategyEvaluation(
        fold_id=1,
        fold_label="2024",
        path_id=0,
        strategy_name="FailingStrategy",
        metrics={"total_cost_drag": float("nan")},
        metric_source=None,
        path_hash="hash-fail",
        seed=10,
        diagnostic={"reason_code": "PIPELINE_NO_FUNDS_SELECTED"},
    )
    ok_eval = StrategyEvaluation(
        fold_id=1,
        fold_label="2024",
        path_id=0,
        strategy_name="UsableStrategy",
        metrics={"cagr": 0.12, "total_cost_drag": 0.004},
        metric_source="scenario_cost_net",
        path_hash="hash-ok",
        seed=10,
        diagnostic=None,
    )

    frame = build_results_frame([failed_eval, ok_eval])
    assert "reason_code" in RESULT_BASE_COLUMNS
    assert list(frame.columns[: len(RESULT_BASE_COLUMNS)]) == list(RESULT_BASE_COLUMNS)
    by_strategy = frame.set_index("strategy")
    assert by_strategy.loc["FailingStrategy", "reason_code"] == "PIPELINE_NO_FUNDS_SELECTED"
    assert pd.isna(by_strategy.loc["FailingStrategy", "total_cost_drag"])
    assert pd.isna(by_strategy.loc["UsableStrategy", "reason_code"])
    assert by_strategy.loc["UsableStrategy", "total_cost_drag"] == pytest.approx(0.004)

    summary = build_summary_frame(frame).set_index("strategy")
    assert summary.loc["FailingStrategy", "paths"] == 1
    assert summary.loc["FailingStrategy", "paths_usable"] == 0
    assert summary.loc["FailingStrategy", "paths_failed"] == 1
    assert pd.isna(summary.loc["FailingStrategy", "total_cost_drag"])
    assert summary.loc["UsableStrategy", "paths"] == 1
    assert summary.loc["UsableStrategy", "paths_usable"] == 1
    assert summary.loc["UsableStrategy", "paths_failed"] == 0
    assert summary.loc["UsableStrategy", "total_cost_drag"] == pytest.approx(0.004)

    pooled = build_pooled_summary_frame(frame).set_index("strategy")
    assert pooled.loc["FailingStrategy", "paths"] == 1
    assert pooled.loc["FailingStrategy", "paths_usable"] == 0
    assert pooled.loc["FailingStrategy", "paths_failed"] == 1
    assert pd.isna(pooled.loc["FailingStrategy", "total_cost_drag"])
    assert pooled.loc["UsableStrategy", "paths_usable"] == 1
    assert pooled.loc["UsableStrategy", "paths_failed"] == 0

    # Verify runner._evaluate_strategy emits null total_cost_drag (not 0.0) and
    # skips score_frame_mean fallback when run_simulation returns a diagnostic failure.
    scenario = _scenario("two_layer")
    scenario.costs = {
        "kind": "regime_stochastic",
        "default_regime": "calm",
        "calm": {"trade_cost_bps": {"kind": "fixed", "value": 10.0}, "slippage_multiplier": 1.0},
    }
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=_price_history())

    def _no_result_simulation(_config: Any, _returns: pd.DataFrame) -> RunResult:
        return RunResult(
            metrics=pd.DataFrame(),
            details={},
            seed=0,
            environment={},
            diagnostic=DiagnosticPayload(
                reason_code="PIPELINE_NO_FUNDS_SELECTED",
                message="No investable funds satisfy the selection filters.",
            ),
        )

    monkeypatch.setattr(runner_module, "run_simulation", _no_result_simulation)
    context = _PathContext(
        path_id=1,
        prices=pd.DataFrame({"AssetA": [100.0, 101.0]}, index=_NAV_DATES[:2]),
        returns=pd.DataFrame({"Date": _NAV_DATES[:2], "AssetA": [0.01, 0.02]}),
        score_frame=pd.DataFrame({"cagr": [0.15]}, index=["AssetA"]),
        path_hash="hash-no-result",
        seed=7,
    )
    evaluated = runner._evaluate_strategy(StrategyVariant(name="NoFunds"), context)
    assert evaluated.diagnostic is not None
    assert evaluated.diagnostic["reason_code"] == "PIPELINE_NO_FUNDS_SELECTED"
    assert evaluated.metric_source is None
    assert "cagr" not in evaluated.metrics
    assert pd.isna(evaluated.metrics["total_cost_drag"])
    assert evaluated.diagnostic["costs"]["total_cost_drag"] is None

    eval_frame = build_results_frame([evaluated])
    assert eval_frame.loc[0, "reason_code"] == "PIPELINE_NO_FUNDS_SELECTED"
    assert pd.isna(eval_frame.loc[0, "total_cost_drag"])

    # CostProcess.sample on an empty index emits None, not 0.0.
    process = CostProcess.from_config(scenario.costs)
    assert process is not None
    empty_sample = process.sample(
        regimes=None,
        turnover=None,
        index=pd.DatetimeIndex([]),
        rng=np.random.default_rng(0),
    )
    assert empty_sample.total_cost_drag is None


def test_no_result_mixed_paths_exclude_failed_metrics_and_count_failed_evaluations() -> None:
    from trend_analysis.monte_carlo.results import (
        MonteCarloResults,
        count_failed_evaluations,
    )

    evaluations = [
        StrategyEvaluation(
            fold_id=1,
            fold_label="2024",
            path_id=0,
            strategy_name="MixedStrategy",
            metrics={"cagr": 0.10, "total_cost_drag": 0.002},
            metric_source="scenario_cost_net",
            path_hash="h0",
            seed=1,
            diagnostic=None,
        ),
        StrategyEvaluation(
            fold_id=1,
            fold_label="2024",
            path_id=1,
            strategy_name="MixedStrategy",
            metrics={"cagr": 0.20, "total_cost_drag": 0.004},
            metric_source="scenario_cost_net",
            path_hash="h1",
            seed=2,
            diagnostic={"reason_code": "   "},
        ),
        StrategyEvaluation(
            fold_id=1,
            fold_label="2024",
            path_id=2,
            strategy_name="MixedStrategy",
            metrics={"cagr": 0.99, "total_cost_drag": 0.0},
            metric_source=None,
            path_hash="h2",
            seed=3,
            diagnostic={"reason_code": "PIPELINE_NO_FUNDS_SELECTED"},
        ),
    ]

    frame = build_results_frame(evaluations)
    assert pd.isna(frame.loc[0, "reason_code"])
    assert pd.isna(frame.loc[1, "reason_code"])
    assert frame.loc[2, "reason_code"] == "PIPELINE_NO_FUNDS_SELECTED"

    summary = build_summary_frame(frame).set_index("strategy")
    assert summary.loc["MixedStrategy", "paths"] == 3
    assert summary.loc["MixedStrategy", "paths_usable"] == 2
    assert summary.loc["MixedStrategy", "paths_failed"] == 1
    assert summary.loc["MixedStrategy", "cagr"] == pytest.approx(0.15)
    assert summary.loc["MixedStrategy", "total_cost_drag"] == pytest.approx(0.003)

    pooled = build_pooled_summary_frame(frame).set_index("strategy")
    assert pooled.loc["MixedStrategy", "paths"] == 3
    assert pooled.loc["MixedStrategy", "paths_usable"] == 2
    assert pooled.loc["MixedStrategy", "paths_failed"] == 1
    assert pooled.loc["MixedStrategy", "cagr"] == pytest.approx(0.15)
    assert pooled.loc["MixedStrategy", "total_cost_drag"] == pytest.approx(0.003)

    results = MonteCarloResults(
        mode="two_layer",
        evaluations=evaluations,
        errors=[],
        results_frame=frame,
        summary_frame=summary.reset_index(),
    )
    assert count_failed_evaluations(results) == 1

    legacy_results = MonteCarloResults(
        mode="two_layer",
        evaluations=evaluations,
        errors=[],
        results_frame=frame.drop(columns=["reason_code"]),
        summary_frame=summary.reset_index(),
    )
    assert count_failed_evaluations(legacy_results) == 1


def test_no_result_empty_multi_period_returns_diagnostic_and_skips_score_frame_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import trend_analysis.multi_period as multi_period
    from trend_analysis.diagnostics import PipelineReasonCode
    from trend_analysis.monte_carlo.results import (
        MonteCarloResults,
        count_failed_evaluations,
    )

    mp_calls: list[bool] = []

    def _empty_multi_period(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        mp_calls.append(True)
        return []

    monkeypatch.setattr(multi_period, "run", _empty_multi_period)

    dates = pd.date_range("2024-01-31", periods=24, freq="ME")
    base_config = _base_config()
    base_config["multi_period"] = {
        "frequency": "M",
        "in_sample_len": 6,
        "out_sample_len": 3,
        "start": "2024-01",
        "end": "2025-12",
    }
    scenario = _scenario("two_layer")
    scenario.costs = None
    runner = MonteCarloRunner(scenario, base_config=base_config, price_history=_price_history())
    context = _PathContext(
        path_id=1,
        prices=pd.DataFrame({"AssetA": [100.0 + i for i in range(len(dates))]}, index=dates),
        returns=pd.DataFrame({"Date": dates, "AssetA": [0.01] * len(dates)}),
        score_frame=pd.DataFrame({"cagr": [0.25]}, index=["AssetA"]),
        path_hash="hash-mp-empty",
        seed=7,
    )

    evaluated = runner._evaluate_strategy(StrategyVariant(name="EmptyMultiPeriod"), context)

    assert mp_calls == [True]
    assert evaluated.diagnostic is not None
    assert evaluated.diagnostic["reason_code"] == PipelineReasonCode.NO_FUNDS_SELECTED.value
    assert evaluated.metric_source is None
    assert "cagr" not in evaluated.metrics

    eval_frame = build_results_frame([evaluated])
    assert eval_frame.loc[0, "reason_code"] == PipelineReasonCode.NO_FUNDS_SELECTED.value

    summary = build_summary_frame(eval_frame).set_index("strategy")
    assert summary.loc["EmptyMultiPeriod", "paths"] == 1
    assert summary.loc["EmptyMultiPeriod", "paths_usable"] == 0
    assert summary.loc["EmptyMultiPeriod", "paths_failed"] == 1

    mc_results = MonteCarloResults(
        mode="two_layer",
        evaluations=[evaluated],
        errors=[],
        results_frame=eval_frame,
        summary_frame=summary.reset_index(),
    )
    assert count_failed_evaluations(mc_results) == 1


def test_no_result_runner_ignores_whitespace_only_reason_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trend.diagnostics import DiagnosticPayload
    from trend_analysis.monte_carlo.results import (
        MonteCarloResults,
        count_failed_evaluations,
    )

    def _blank_reason_simulation(_config: Any, _returns: pd.DataFrame) -> RunResult:
        return RunResult(
            metrics=pd.DataFrame(),
            details={},
            seed=0,
            environment={},
            diagnostic=DiagnosticPayload(
                reason_code="   ",
                message="Blank diagnostic reason code.",
            ),
        )

    monkeypatch.setattr(runner_module, "run_simulation", _blank_reason_simulation)

    scenario = _scenario("two_layer")
    scenario.costs = None
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=_price_history())
    context = _PathContext(
        path_id=1,
        prices=pd.DataFrame({"AssetA": [100.0, 101.0]}, index=_NAV_DATES[:2]),
        returns=pd.DataFrame({"Date": _NAV_DATES[:2], "AssetA": [0.01, 0.02]}),
        score_frame=pd.DataFrame({"cagr": [0.15]}, index=["AssetA"]),
        path_hash="hash-blank-reason",
        seed=7,
    )

    evaluated = runner._evaluate_strategy(StrategyVariant(name="BlankReason"), context)

    assert evaluated.metric_source == "score_frame_mean"
    assert evaluated.metrics["cagr"] == pytest.approx(0.15)

    eval_frame = build_results_frame([evaluated])
    assert pd.isna(eval_frame.loc[0, "reason_code"])

    summary = build_summary_frame(eval_frame).set_index("strategy")
    assert summary.loc["BlankReason", "paths"] == 1
    assert summary.loc["BlankReason", "paths_usable"] == 1
    assert summary.loc["BlankReason", "paths_failed"] == 0

    mc_results = MonteCarloResults(
        mode="two_layer",
        evaluations=[evaluated],
        errors=[],
        results_frame=eval_frame,
        summary_frame=summary.reset_index(),
    )
    assert count_failed_evaluations(mc_results) == 0


def test_no_result_normalizes_nan_and_padded_reason_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trend.diagnostics import DiagnosticPayload
    from trend_analysis.monte_carlo.results import (
        MonteCarloResults,
        count_failed_evaluations,
    )

    evaluations = [
        StrategyEvaluation(
            fold_id=1,
            fold_label="2024",
            path_id=0,
            strategy_name="Alpha",
            metrics={"cagr": 0.12},
            metric_source="portfolio",
            path_hash="h0",
            seed=1,
            diagnostic={"reason_code": float("nan")},
        ),
        StrategyEvaluation(
            fold_id=1,
            fold_label="2024",
            path_id=1,
            strategy_name="Alpha",
            metrics={"cagr": 0.18},
            metric_source="portfolio",
            path_hash="h1",
            seed=2,
            diagnostic={"reason_code": pd.NA},
        ),
        StrategyEvaluation(
            fold_id=1,
            fold_label="2024",
            path_id=2,
            strategy_name="Alpha",
            metrics={"cagr": 0.99},
            metric_source=None,
            path_hash="h2",
            seed=3,
            diagnostic={"reason_code": "  PIPELINE_NO_FUNDS_SELECTED  "},
        ),
    ]

    frame = build_results_frame(evaluations)
    assert pd.isna(frame.loc[0, "reason_code"])
    assert pd.isna(frame.loc[1, "reason_code"])
    assert frame.loc[2, "reason_code"] == "PIPELINE_NO_FUNDS_SELECTED"

    summary = build_summary_frame(frame).set_index("strategy")
    assert summary.loc["Alpha", "paths"] == 3
    assert summary.loc["Alpha", "paths_usable"] == 2
    assert summary.loc["Alpha", "paths_failed"] == 1
    assert summary.loc["Alpha", "cagr"] == pytest.approx(0.15)

    legacy_results = MonteCarloResults(
        mode="two_layer",
        evaluations=evaluations,
        errors=[],
        results_frame=frame.drop(columns=["reason_code"]),
        summary_frame=summary.reset_index(),
    )
    assert count_failed_evaluations(legacy_results) == 1

    def _nan_reason_simulation(_config: Any, _returns: pd.DataFrame) -> RunResult:
        return RunResult(
            metrics=pd.DataFrame(),
            details={},
            seed=0,
            environment={},
            diagnostic=DiagnosticPayload(
                reason_code=cast(Any, float("nan")),
                message="NaN diagnostic reason code.",
            ),
        )

    monkeypatch.setattr(runner_module, "run_simulation", _nan_reason_simulation)
    scenario = _scenario("two_layer")
    scenario.costs = None
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=_price_history())
    context = _PathContext(
        path_id=1,
        prices=pd.DataFrame({"AssetA": [100.0, 101.0]}, index=_NAV_DATES[:2]),
        returns=pd.DataFrame({"Date": _NAV_DATES[:2], "AssetA": [0.01, 0.02]}),
        score_frame=pd.DataFrame({"cagr": [0.15]}, index=["AssetA"]),
        path_hash="hash-nan-reason",
        seed=7,
    )
    evaluated = runner._evaluate_strategy(StrategyVariant(name="NaNReason"), context)
    assert evaluated.metric_source == "score_frame_mean"
    assert evaluated.metrics["cagr"] == pytest.approx(0.15)


def test_no_result_multi_period_exception_returns_diagnostic_and_skips_score_frame_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import trend_analysis.multi_period as multi_period
    from trend_analysis.monte_carlo.results import (
        MonteCarloResults,
        count_failed_evaluations,
    )

    def _boom_multi_period(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("boom in multi-period")

    monkeypatch.setattr(multi_period, "run", _boom_multi_period)

    dates = pd.date_range("2024-01-31", periods=24, freq="ME")
    base_config = _base_config()
    base_config["multi_period"] = {
        "frequency": "M",
        "in_sample_len": 6,
        "out_sample_len": 3,
        "start": "2024-01",
        "end": "2025-12",
    }
    scenario = _scenario("two_layer")
    scenario.costs = None
    runner = MonteCarloRunner(scenario, base_config=base_config, price_history=_price_history())
    context = _PathContext(
        path_id=1,
        prices=pd.DataFrame({"AssetA": [100.0 + i for i in range(len(dates))]}, index=dates),
        returns=pd.DataFrame({"Date": dates, "AssetA": [0.01] * len(dates)}),
        score_frame=pd.DataFrame({"cagr": [0.25]}, index=["AssetA"]),
        path_hash="hash-mp-error",
        seed=7,
    )

    evaluated = runner._evaluate_strategy(StrategyVariant(name="BoomMultiPeriod"), context)

    assert evaluated.diagnostic is not None
    assert evaluated.diagnostic["reason_code"] == "PIPELINE_MULTI_PERIOD_ERROR"
    assert evaluated.metric_source is None
    assert "cagr" not in evaluated.metrics

    eval_frame = build_results_frame([evaluated])
    assert eval_frame.loc[0, "reason_code"] == "PIPELINE_MULTI_PERIOD_ERROR"

    summary = build_summary_frame(eval_frame).set_index("strategy")
    assert summary.loc["BoomMultiPeriod", "paths"] == 1
    assert summary.loc["BoomMultiPeriod", "paths_usable"] == 0
    assert summary.loc["BoomMultiPeriod", "paths_failed"] == 1

    mc_results = MonteCarloResults(
        mode="two_layer",
        evaluations=[evaluated],
        errors=[],
        results_frame=eval_frame,
        summary_frame=summary.reset_index(),
    )
    assert count_failed_evaluations(mc_results) == 1


def test_no_result_build_results_frame_converts_none_metric_to_missing() -> None:
    standalone_none_eval = StrategyEvaluation(
        fold_id=1,
        fold_label="2024",
        path_id=0,
        strategy_name="UsableNoneCostOnly",
        metrics=cast(Any, {"total_cost_drag": None}),
        metric_source="scenario_cost_net",
        path_hash="hash-standalone-none-metric",
        seed=10,
        diagnostic=None,
    )
    standalone_frame = build_results_frame([standalone_none_eval])
    assert pd.api.types.is_float_dtype(standalone_frame["total_cost_drag"])
    assert pd.isna(standalone_frame.loc[0, "total_cost_drag"])

    standalone_summary = build_summary_frame(standalone_frame).set_index("strategy")
    assert standalone_summary.loc["UsableNoneCostOnly", "paths"] == 1
    assert standalone_summary.loc["UsableNoneCostOnly", "paths_usable"] == 1
    assert standalone_summary.loc["UsableNoneCostOnly", "paths_failed"] == 0
    assert "total_cost_drag" in standalone_summary.columns
    assert pd.isna(standalone_summary.loc["UsableNoneCostOnly", "total_cost_drag"])

    standalone_pooled = build_pooled_summary_frame(standalone_frame).set_index("strategy")
    assert standalone_pooled.loc["UsableNoneCostOnly", "paths_usable"] == 1
    assert standalone_pooled.loc["UsableNoneCostOnly", "paths_failed"] == 0
    assert "total_cost_drag" in standalone_pooled.columns
    assert pd.isna(standalone_pooled.loc["UsableNoneCostOnly", "total_cost_drag"])

    none_cost_eval = StrategyEvaluation(
        fold_id=1,
        fold_label="2024",
        path_id=0,
        strategy_name="NoneCostStrategy",
        metrics=cast(Any, {"total_cost_drag": None}),
        metric_source=None,
        path_hash="hash-none-metric",
        seed=11,
        diagnostic={"reason_code": "PIPELINE_NO_FUNDS_SELECTED"},
    )
    usable_none_cost_eval = StrategyEvaluation(
        fold_id=1,
        fold_label="2024",
        path_id=0,
        strategy_name="UsableMissingCostStrategy",
        metrics=cast(Any, {"cagr": 0.12, "total_cost_drag": None}),
        metric_source="scenario_cost_net",
        path_hash="hash-usable-none-metric",
        seed=11,
        diagnostic=None,
    )
    ok_eval = StrategyEvaluation(
        fold_id=1,
        fold_label="2024",
        path_id=0,
        strategy_name="UsableStrategy",
        metrics={"cagr": 0.10, "total_cost_drag": 0.005},
        metric_source="scenario_cost_net",
        path_hash="hash-ok-metric",
        seed=11,
        diagnostic=None,
    )

    frame = build_results_frame([none_cost_eval, usable_none_cost_eval, ok_eval])
    by_strategy = frame.set_index("strategy")
    assert by_strategy.loc["NoneCostStrategy", "reason_code"] == "PIPELINE_NO_FUNDS_SELECTED"
    assert pd.isna(by_strategy.loc["NoneCostStrategy", "total_cost_drag"])
    assert pd.isna(by_strategy.loc["UsableMissingCostStrategy", "reason_code"])
    assert by_strategy.loc["UsableMissingCostStrategy", "cagr"] == pytest.approx(0.12)
    assert pd.isna(by_strategy.loc["UsableMissingCostStrategy", "total_cost_drag"])
    assert by_strategy.loc["UsableStrategy", "total_cost_drag"] == pytest.approx(0.005)

    summary = build_summary_frame(frame).set_index("strategy")
    assert summary.loc["NoneCostStrategy", "paths"] == 1
    assert summary.loc["NoneCostStrategy", "paths_usable"] == 0
    assert summary.loc["NoneCostStrategy", "paths_failed"] == 1
    assert pd.isna(summary.loc["NoneCostStrategy", "total_cost_drag"])
    assert summary.loc["UsableMissingCostStrategy", "paths"] == 1
    assert summary.loc["UsableMissingCostStrategy", "paths_usable"] == 1
    assert summary.loc["UsableMissingCostStrategy", "paths_failed"] == 0
    assert summary.loc["UsableMissingCostStrategy", "cagr"] == pytest.approx(0.12)
    assert pd.isna(summary.loc["UsableMissingCostStrategy", "total_cost_drag"])
    assert summary.loc["UsableStrategy", "total_cost_drag"] == pytest.approx(0.005)

    pooled = build_pooled_summary_frame(frame).set_index("strategy")
    assert pooled.loc["NoneCostStrategy", "paths_usable"] == 0
    assert pooled.loc["NoneCostStrategy", "paths_failed"] == 1
    assert pd.isna(pooled.loc["NoneCostStrategy", "total_cost_drag"])
    assert pooled.loc["UsableMissingCostStrategy", "paths_usable"] == 1
    assert pooled.loc["UsableMissingCostStrategy", "paths_failed"] == 0
    assert pooled.loc["UsableMissingCostStrategy", "cagr"] == pytest.approx(0.12)
    assert pd.isna(pooled.loc["UsableMissingCostStrategy", "total_cost_drag"])
