import zipfile
from collections import UserDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import trend.commands.report_export as report_export
from trend_analysis.reporting.portfolio_series import (
    portfolio_selection_payload,
    select_primary_portfolio_series,
)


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


def test_select_primary_portfolio_series_preserves_user_weight_over_equal_weight_fallback() -> None:
    user_combined = pd.Series([0.05, 0.02, 0.01, 0.03], index=[0, 1, 2, 3])
    user_oos = pd.Series([0.01, 0.03], index=[2, 3])
    equal_oos = pd.Series([0.3, 0.05], index=[2, 3])
    equal_combined = pd.Series([0.2, 0.04, 0.3, 0.05], index=[0, 1, 2, 3])

    # Single-period payload with user combined + equal OOS (no user OOS) keeps user weighting.
    single_missing_user_oos = {
        "portfolio_user_weight_combined": user_combined,
        "portfolio_equal_weight": equal_oos,
        "portfolio_equal_weight_combined": equal_combined,
    }
    pd.testing.assert_series_equal(
        select_primary_portfolio_series(single_missing_user_oos),
        user_combined,
    )

    # Walk-forward payload with user OOS + equal combined (no user combined) keeps user weighting.
    walk_forward_missing_user_combined = {
        "period_count": 2,
        "portfolio_user_weight": user_oos,
        "portfolio_equal_weight_combined": equal_combined,
        "portfolio_equal_weight": equal_oos,
    }
    pd.testing.assert_series_equal(
        select_primary_portfolio_series(walk_forward_missing_user_combined),
        user_oos,
    )


def test_portfolio_selection_payload_recovers_walk_forward_metadata_from_result() -> None:
    stitched = pd.Series([0.01, 0.02, 0.03, 0.04], index=[0, 1, 2, 3])
    single = pd.Series([0.03, 0.04], index=[2, 3])
    details = {
        "period_count": 0,
        "period_results": [],
        "portfolio_user_weight_combined": stitched,
        "portfolio_user_weight": single,
    }
    result = SimpleNamespace(period_count=4, details=details)

    enriched = portfolio_selection_payload(result, details)
    pd.testing.assert_series_equal(select_primary_portfolio_series(enriched), stitched)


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


def test_report_export_analysis_absent_fallback_variants_and_analysis_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    oos_user = pd.Series([0.02, -0.01], index=pd.date_range("2024-01-31", periods=2, freq="ME"))
    oos_ew = pd.Series([0.015, 0.005], index=pd.date_range("2024-01-31", periods=2, freq="ME"))
    combined_is_oos = pd.Series(
        [0.04, 0.03, 0.02, -0.01],
        index=pd.date_range("2023-11-30", periods=4, freq="ME"),
    )
    stitched_wf = pd.Series(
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

    # Equal-weight only single-period prefers evaluated equal-weight series over combined.
    ew_single = SimpleNamespace(
        analysis=None,
        metrics=pd.DataFrame({"Sharpe": [1.0]}),
        details={
            "portfolio_equal_weight": oos_ew,
            "portfolio_equal_weight_combined": combined_is_oos,
        },
    )
    monkeypatch.setattr(report_export, "run_simulation", lambda *_a, **_k: ew_single)
    out_ew, _, _ = report_export._run_pipeline(
        cfg, returns_df, source_path=None, log_file=None, structured_log=False, bundle=None
    )
    assert out_ew.portfolio is oos_ew

    # Equal-weight combined-only payload still populates portfolio.
    ew_combined_only = SimpleNamespace(
        analysis=None,
        metrics=pd.DataFrame({"Sharpe": [1.0]}),
        details={"portfolio_equal_weight_combined": combined_is_oos},
    )
    monkeypatch.setattr(report_export, "run_simulation", lambda *_a, **_k: ew_combined_only)
    out_ew_comb, _, _ = report_export._run_pipeline(
        cfg, returns_df, source_path=None, log_file=None, structured_log=False, bundle=None
    )
    assert out_ew_comb.portfolio is combined_is_oos

    # Walk-forward period_count on result (even if absent from details) still picks stitched series.
    wf_attr_only = SimpleNamespace(
        analysis=None,
        period_count=2,
        metrics=pd.DataFrame({"Sharpe": [1.0]}),
        details={
            "portfolio_user_weight_combined": stitched_wf,
            "portfolio_user_weight": oos_user,
        },
    )
    monkeypatch.setattr(report_export, "run_simulation", lambda *_a, **_k: wf_attr_only)
    out_wf_attr, _, _ = report_export._run_pipeline(
        cfg, returns_df, source_path=None, log_file=None, structured_log=False, bundle=None
    )
    assert out_wf_attr.portfolio is stitched_wf

    # Non-dict Mapping details still backfill evaluated series when analysis is absent.
    mapping_result = SimpleNamespace(
        analysis=None,
        metrics=pd.DataFrame({"Sharpe": [1.0]}),
        details=UserDict(
            {
                "portfolio_user_weight": oos_user,
                "portfolio_user_weight_combined": combined_is_oos,
            }
        ),
    )
    monkeypatch.setattr(report_export, "run_simulation", lambda *_a, **_k: mapping_result)
    out_mapping, _, _ = report_export._run_pipeline(
        cfg, returns_df, source_path=None, log_file=None, structured_log=False, bundle=None
    )
    assert out_mapping.portfolio is oos_user

    # When analysis is already present, _run_pipeline preserves existing portfolio without overwrite.
    existing = pd.Series([0.09, 0.08], index=oos_user.index)
    with_analysis = SimpleNamespace(
        analysis=SimpleNamespace(returns=existing),
        portfolio=existing,
        metrics=pd.DataFrame({"Sharpe": [1.0]}),
        details={
            "portfolio_user_weight": oos_user,
            "portfolio_user_weight_combined": combined_is_oos,
        },
    )
    monkeypatch.setattr(report_export, "run_simulation", lambda *_a, **_k: with_analysis)
    out_with_analysis, _, _ = report_export._run_pipeline(
        cfg, returns_df, source_path=None, log_file=None, structured_log=False, bundle=None
    )
    assert out_with_analysis.portfolio is existing


def test_report_export_analysis_absent_fallback_single_period_config_and_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from trend_analysis.api import RunResult, run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "single_period.yml")
    returns_df = load_csv(str(root / "demo" / "demo_returns.csv"))
    sim_result = run_simulation(cfg, returns_df)
    expected = sim_result.details["portfolio_user_weight"]

    analysis_absent = RunResult(
        metrics=sim_result.metrics,
        details=sim_result.details,
        seed=sim_result.seed,
        environment=sim_result.environment,
        analysis=None,
        portfolio=None,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(report_export, "run_simulation", lambda *_a, **_k: analysis_absent)
    monkeypatch.setattr(report_export, "maybe_log_step", lambda *a, **k: None)
    monkeypatch.setattr(report_export, "_handle_exports", lambda *a, **k: None)
    monkeypatch.setattr(
        report_export,
        "_persist_turnover_ledger",
        lambda *a, **k: SimpleNamespace(diagnostic=None),
    )

    bundle_path = tmp_path / "single_period_bundle.zip"
    out_result, _run_id, _log_path = report_export._run_pipeline(
        cfg,
        returns_df,
        source_path=root / "demo" / "demo_returns.csv",
        log_file=None,
        structured_log=False,
        bundle=bundle_path,
    )

    assert out_result.portfolio is not None
    pd.testing.assert_series_equal(out_result.portfolio, expected)
    assert len(out_result.portfolio) == 24
    assert float((1.0 + out_result.portfolio).prod() - 1.0) == pytest.approx(0.12773066, abs=1e-4)

    with zipfile.ZipFile(bundle_path) as zf:
        with zf.open("results/portfolio.csv") as fh:
            bundled = pd.read_csv(fh, comment="#")
    assert len(bundled) == 24
    assert str(bundled.iloc[0, 0]).startswith("2023-01-31")
    assert str(bundled.iloc[-1, 0]).startswith("2024-12-31")
