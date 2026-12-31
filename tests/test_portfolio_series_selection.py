from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import trend.commands.report_export as report_export
from trend_analysis.reporting.portfolio_series import select_primary_portfolio_series


def test_select_primary_portfolio_series_single_period_prefers_evaluated_user_weight() -> None:
    combined = pd.Series([0.05, 0.02, 0.01, 0.03], index=[0, 1, 2, 3])
    user = pd.Series([0.1, 0.03], index=[2, 3])
    equal_combined = pd.Series([0.2, 0.04, 0.02, 0.01], index=[0, 1, 2, 3])
    equal = pd.Series([0.3, 0.05], index=[2, 3])
    res = {
        "portfolio_user_weight_combined": combined,
        "portfolio_user_weight": user,
        "portfolio_equal_weight_combined": equal_combined,
        "portfolio_equal_weight": equal,
    }

    selected = select_primary_portfolio_series(res)

    pd.testing.assert_series_equal(selected, user)

    single_period_wrapped = {
        **res,
        "period_count": 1,
        "period_results": [{"period": ("2022-01", "2022-12", "2023-01", "2024-12")}],
    }
    pd.testing.assert_series_equal(
        select_primary_portfolio_series(single_period_wrapped),
        user,
    )


def test_select_primary_portfolio_series_stitched_walk_forward_prefers_combined() -> None:
    combined = pd.Series([0.05, 0.02, 0.04, -0.01], index=[0, 1, 2, 3])
    user = pd.Series([0.1, 0.03], index=[2, 3])
    equal_combined = pd.Series([0.2, 0.04, 0.01, 0.02], index=[0, 1, 2, 3])
    equal = pd.Series([0.3, 0.05], index=[2, 3])
    stitched_res = {
        "period_count": 2,
        "period_results": [
            {"period": ("2020-01", "2021-12", "2022-01", "2022-12")},
            {"period": ("2021-01", "2022-12", "2023-01", "2023-12")},
        ],
        "portfolio_user_weight_combined": combined,
        "portfolio_user_weight": user,
        "portfolio_equal_weight_combined": equal_combined,
        "portfolio_equal_weight": equal,
    }

    pd.testing.assert_series_equal(select_primary_portfolio_series(stitched_res), combined)

    stitched_only_combined = {
        "portfolio_user_weight_combined": combined,
        "portfolio_equal_weight_combined": equal_combined,
    }
    pd.testing.assert_series_equal(
        select_primary_portfolio_series(stitched_only_combined),
        combined,
    )

    stitched_equal_only = {
        "period_count": 2,
        "portfolio_equal_weight_combined": equal_combined,
        "portfolio_equal_weight": equal,
    }
    pd.testing.assert_series_equal(
        select_primary_portfolio_series(stitched_equal_only),
        equal_combined,
    )


def test_select_primary_portfolio_series_falls_back_to_fund_weights() -> None:
    out_sample_scaled = pd.DataFrame(
        {"A": [0.1, 0.0], "B": [0.05, 0.02]},
        index=pd.date_range("2024-01-31", periods=2, freq="ME"),
    )
    res = {
        "out_sample_scaled": out_sample_scaled,
        "fund_weights": {"A": 2.0, "B": 1.0},
    }

    selected = select_primary_portfolio_series(res)

    expected_weights = pd.Series({"A": 2.0 / 3.0, "B": 1.0 / 3.0})
    expected = out_sample_scaled.mul(expected_weights, axis=1).sum(axis=1)
    pd.testing.assert_series_equal(selected, expected)


def test_select_primary_portfolio_series_single_period_prefers_equal_weight_over_combined() -> None:
    equal_combined = pd.Series([0.02, 0.01, 0.04, 0.03], index=[0, 1, 2, 3])
    equal = pd.Series([0.05, 0.03], index=[2, 3])
    res = {
        "portfolio_equal_weight_combined": equal_combined,
        "portfolio_equal_weight": equal,
    }

    selected = select_primary_portfolio_series(res)

    pd.testing.assert_series_equal(selected, equal)


def test_select_primary_portfolio_series_falls_back_to_equal_weight_combined() -> None:
    equal_combined = pd.Series([0.02, 0.01], index=[0, 1])
    res = {
        "portfolio_equal_weight_combined": equal_combined,
    }

    selected = select_primary_portfolio_series(res)

    pd.testing.assert_series_equal(selected, equal_combined)


def test_select_primary_portfolio_series_uses_ew_weights_when_fund_missing() -> None:
    out_sample_scaled = pd.DataFrame(
        {"A": [0.1, 0.0], "B": [0.05, 0.02]},
        index=pd.date_range("2024-01-31", periods=2, freq="ME"),
    )
    res = {
        "out_sample_scaled": out_sample_scaled,
        "ew_weights": {"A": 1.0, "B": 3.0},
    }

    selected = select_primary_portfolio_series(res)

    expected_weights = pd.Series({"A": 0.25, "B": 0.75})
    expected = out_sample_scaled.mul(expected_weights, axis=1).sum(axis=1)
    pd.testing.assert_series_equal(selected, expected)


def test_select_primary_portfolio_series_defaults_to_equal_weights() -> None:
    out_sample_scaled = pd.DataFrame(
        {"A": [0.1, 0.0], "B": [0.05, 0.02]},
        index=pd.date_range("2024-01-31", periods=2, freq="ME"),
    )
    res = {"out_sample_scaled": out_sample_scaled}

    selected = select_primary_portfolio_series(res)

    expected_weights = pd.Series({"A": 0.5, "B": 0.5})
    expected = out_sample_scaled.mul(expected_weights, axis=1).sum(axis=1)
    pd.testing.assert_series_equal(selected, expected)


def test_select_primary_portfolio_series_scales_for_cash_weight() -> None:
    out_sample_scaled = pd.DataFrame(
        {"A": [0.1, 0.0], "B": [0.05, 0.02]},
        index=pd.date_range("2024-01-31", periods=2, freq="ME"),
    )
    res = {
        "out_sample_scaled": out_sample_scaled,
        "fund_weights": {"A": 0.6, "B": 0.4},
        "cash_weight": 0.1,
        "risk_free_out_sample": pd.Series([0.02, 0.01], index=out_sample_scaled.index),
    }

    selected = select_primary_portfolio_series(res)

    expected_weights = pd.Series({"A": 0.54, "B": 0.36})
    expected = out_sample_scaled.mul(expected_weights, axis=1).sum(axis=1)
    expected = expected + res["risk_free_out_sample"] * 0.1
    pd.testing.assert_series_equal(selected, expected)


def test_select_primary_portfolio_series_accepts_numpy_cash_weight() -> None:
    out_sample_scaled = pd.DataFrame(
        {"A": [0.1, 0.0], "B": [0.05, 0.02]},
        index=pd.date_range("2024-01-31", periods=2, freq="ME"),
    )
    res = {
        "out_sample_scaled": out_sample_scaled,
        "fund_weights": {"A": 0.6, "B": 0.4},
        "cash_weight": np.float64(0.2),
        "risk_free_out_sample": pd.Series([0.02, 0.01], index=out_sample_scaled.index),
    }

    selected = select_primary_portfolio_series(res)

    expected_weights = pd.Series({"A": 0.48, "B": 0.32})
    expected = out_sample_scaled.mul(expected_weights, axis=1).sum(axis=1)
    expected = expected + res["risk_free_out_sample"] * 0.2
    pd.testing.assert_series_equal(selected, expected)


def test_report_export_analysis_absent_fallback_selects_evaluated_series(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    oos_user = pd.Series(
        [0.02, -0.01],
        index=pd.date_range("2024-01-31", periods=2, freq="ME"),
    )
    combined_is_oos = pd.Series(
        [0.04, 0.03, 0.02, -0.01],
        index=pd.date_range("2023-11-30", periods=4, freq="ME"),
    )
    stitched_walk_forward = pd.Series(
        [0.01, 0.02, 0.03, 0.04],
        index=pd.date_range("2023-01-31", periods=4, freq="ME"),
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(report_export, "maybe_log_step", lambda *a, **k: None)
    monkeypatch.setattr(report_export, "_handle_exports", lambda *a, **k: None)
    monkeypatch.setattr(
        report_export,
        "_persist_turnover_ledger",
        lambda *a, **k: SimpleNamespace(diagnostic=None),
    )

    cfg = SimpleNamespace(
        export={},
        sample_split={},
        portfolio={"cost_model": {"per_trade_bps": 0.0, "half_spread_bps": 0.0}},
    )
    returns_df = pd.DataFrame({"FundA": [0.01, 0.02]}, index=pd.RangeIndex(2))

    # Single-period payload with analysis=None should backfill evaluated out-of-sample series.
    single_result = SimpleNamespace(
        analysis=None,
        metrics=pd.DataFrame({"Sharpe": [1.0]}),
        details={
            "portfolio_user_weight": oos_user,
            "portfolio_user_weight_combined": combined_is_oos,
            "portfolio_equal_weight_combined": combined_is_oos,
        },
    )
    monkeypatch.setattr(report_export, "run_simulation", lambda *_a, **_k: single_result)

    out_single, _run_id, _log_path = report_export._run_pipeline(
        cfg,
        returns_df,
        source_path=Path("returns.csv"),
        log_file=None,
        structured_log=False,
        bundle=None,
    )
    assert out_single.portfolio is oos_user

    # Walk-forward payload with analysis=None should backfill stitched combined series.
    walk_forward_result = SimpleNamespace(
        analysis=None,
        metrics=pd.DataFrame({"Sharpe": [1.0]}),
        details={
            "period_count": 2,
            "period_results": [
                {"period": ("2021-01", "2022-12", "2023-01", "2023-12")},
                {"period": ("2022-01", "2023-12", "2024-01", "2024-12")},
            ],
            "portfolio_user_weight_combined": stitched_walk_forward,
            "portfolio_user_weight": oos_user,
        },
    )
    monkeypatch.setattr(report_export, "run_simulation", lambda *_a, **_k: walk_forward_result)

    out_wf, _run_id, _log_path = report_export._run_pipeline(
        cfg,
        returns_df,
        source_path=Path("returns.csv"),
        log_file=None,
        structured_log=False,
        bundle=None,
    )
    assert out_wf.portfolio is stitched_walk_forward
