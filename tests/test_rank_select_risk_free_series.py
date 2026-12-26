"""Regression tests for rank selection with a risk-free rate series (issue #6363)."""

from __future__ import annotations

from unittest import mock

import pandas as pd
import pytest

from tests._pipeline_test_utils import run_analysis_payload
from trend_analysis.core import rank_selection as rs
from trend_analysis.core.metric_cache import clear_metric_cache
from trend_analysis.core.rank_selection import RiskStatsConfig
from trend_analysis.stages import portfolio as portfolio_stage


def _bundled_fixture() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Returns frame, RF for window 1, inverted RF for window 1, RF for window 2, inverted RF for w2."""

    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    df = pd.DataFrame(
        {
            "FundA": [0.02, 0.025, 0.015, 0.02, 0.025, 0.015],
            "FundB": [0.04, 0.01, 0.04, 0.01, 0.04, 0.01],
        },
        index=dates,
    )
    rf_w1 = pd.Series([0.02, 0.02, 0.0], index=dates[:3])
    rf_w1_inverted = pd.Series([0.0, 0.0, 0.02], index=dates[:3])
    rf_w2 = pd.Series([0.0, 0.0, 0.02], index=dates[3:])
    rf_w2_inverted = pd.Series([0.02, 0.02, 0.0], index=dates[3:])
    return df, rf_w1, rf_w1_inverted, rf_w2, rf_w2_inverted


def _sharpe_top_n(
    frame: pd.DataFrame,
    rf: pd.Series,
    cfg: RiskStatsConfig,
    n: int = 1,
) -> list[str]:
    scores = rs._path_metric_series(frame, "Sharpe", cfg, risk_free_override=rf)
    return scores.sort_values(ascending=False).head(n).index.tolist()


def _rank_with_primed_bundle(
    frame: pd.DataFrame,
    rf: pd.Series,
    cfg: RiskStatsConfig,
    *,
    window_start: str,
    window_end: str,
) -> list[str]:
    rs.clear_window_metric_cache()
    window_key = rs.make_window_key(window_start, window_end, frame.columns, cfg)
    rs.rank_select_funds(
        frame,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key,
    )
    bundle = rs.get_window_metric_bundle(window_key)
    assert bundle is not None
    selected = rs.rank_select_funds(
        frame,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        bundle=bundle,
        window_key=window_key,
        risk_free=rf,
    )
    return list(selected)


def _rank_with_primed_window_cache(
    frame: pd.DataFrame,
    rf: pd.Series,
    cfg: RiskStatsConfig,
    *,
    window_start: str,
    window_end: str,
) -> list[str]:
    """Prime the window metric cache, then rank using only ``window_key`` (no explicit bundle)."""
    rs.clear_window_metric_cache()
    window_key = rs.make_window_key(window_start, window_end, frame.columns, cfg)
    rs.rank_select_funds(
        frame,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key,
    )
    selected = rs.rank_select_funds(
        frame,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key,
        risk_free=rf,
    )
    return list(selected)


def test_risk_free_cache_fingerprint_distinguishes_series_from_cfg_scalar() -> None:
    """A zero RF series must not share the same bundle metric key as cfg.risk_free=0."""
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    zeros = pd.Series(0.0, index=pd.date_range("2020-01-31", periods=3, freq="ME"))
    default_key = rs._risk_free_cache_fingerprint(None, cfg)
    series_key = rs._risk_free_cache_fingerprint(zeros, cfg)
    assert default_key != series_key
    assert series_key.startswith("series:")


def test_bundle_ensure_metric_rejects_stale_rf_sharpe_column() -> None:
    """Cached Sharpe must not be reused when the effective risk-free key changes."""
    df, rf_w1, rf_w1_inv, _, _ = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    window_one = df.iloc[:3]
    bundle = rs.WindowMetricBundle(
        key=None,
        start="2020-01",
        end="2020-03",
        freq="M",
        stats_cfg_hash=rs._stats_cfg_hash(cfg),
        universe=tuple(window_one.columns),
        in_sample_df=window_one.copy(),
        _metrics=pd.DataFrame(index=window_one.columns, dtype=float),
    )
    default_sharpe = bundle.ensure_metric("Sharpe", cfg)
    rf_sharpe = bundle.ensure_metric("Sharpe", cfg, risk_free_override=rf_w1)
    inverted_sharpe = bundle.ensure_metric("Sharpe", cfg, risk_free_override=rf_w1_inv)
    assert not default_sharpe.equals(rf_sharpe)
    assert not rf_sharpe.equals(inverted_sharpe)
    assert inverted_sharpe.idxmax() == "FundB"
    assert rf_sharpe.idxmax() == "FundA"


def test_rank_select_forwards_risk_free_override_to_ensure_metric() -> None:
    """rank_select_funds must wire risk_free into bundle.ensure_metric for non-default RF."""
    df, rf_w1, _, _, _ = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    window_one = df.iloc[:3]
    rs.clear_window_metric_cache()
    window_key = rs.make_window_key("2020-01", "2020-03", window_one.columns, cfg)
    rs.rank_select_funds(
        window_one,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key,
    )
    bundle = rs.get_window_metric_bundle(window_key)
    assert bundle is not None

    captured: list[object] = []
    original_ensure = rs.WindowMetricBundle.ensure_metric

    def _recording_ensure(self, metric_name, stats_cfg, **kwargs):
        captured.append(kwargs.get("risk_free_override"))
        return original_ensure(self, metric_name, stats_cfg, **kwargs)

    with mock.patch.object(rs.WindowMetricBundle, "ensure_metric", _recording_ensure):
        rs.rank_select_funds(
            window_one,
            cfg,
            inclusion_approach="top_n",
            n=1,
            score_by="Sharpe",
            bundle=bundle,
            window_key=window_key,
            risk_free=rf_w1,
        )
        rs.rank_select_funds(
            window_one,
            cfg,
            inclusion_approach="top_n",
            n=1,
            score_by="Sharpe",
            bundle=bundle,
            window_key=window_key,
            risk_free=0.03,
        )

    assert len(captured) == 2
    pd.testing.assert_series_equal(captured[0], rf_w1)
    assert captured[1] == 0.03


def test_bundle_ensure_metric_recomputes_when_scalar_rf_differs_from_cfg() -> None:
    """A scalar risk_free override must not reuse Sharpe cached under stats_cfg.risk_free."""
    df, _, _, _, _ = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    window_one = df.iloc[:3]
    bundle = rs.WindowMetricBundle(
        key=None,
        start="2020-01",
        end="2020-03",
        freq="M",
        stats_cfg_hash=rs._stats_cfg_hash(cfg),
        universe=tuple(window_one.columns),
        in_sample_df=window_one.copy(),
        _metrics=pd.DataFrame(index=window_one.columns, dtype=float),
    )
    default_sharpe = bundle.ensure_metric("Sharpe", cfg)
    elevated_rf_sharpe = bundle.ensure_metric("Sharpe", cfg, risk_free_override=0.03)
    assert not default_sharpe.equals(elevated_rf_sharpe)

    rs.clear_window_metric_cache()
    window_key = rs.make_window_key("2020-01", "2020-03", window_one.columns, cfg)
    rs.rank_select_funds(
        window_one,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key,
    )
    selected = rs.rank_select_funds(
        window_one,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key,
        risk_free=0.03,
    )
    assert selected == _sharpe_top_n(window_one, pd.Series(0.03, index=window_one.index), cfg)


def test_rank_select_honors_rf_series_from_window_cache_only() -> None:
    """Cached bundles resolved via window_key must not reuse default-RF Sharpe."""
    df, rf_w1, rf_w1_inv, rf_w2, rf_w2_inv = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    window_one = df.iloc[:3]
    window_two = df.iloc[3:]

    assert _rank_with_primed_window_cache(
        window_one, rf_w1, cfg, window_start="2020-01", window_end="2020-03"
    ) == _sharpe_top_n(window_one, rf_w1, cfg)
    assert _rank_with_primed_window_cache(
        window_one, rf_w1_inv, cfg, window_start="2020-01", window_end="2020-03"
    ) == _sharpe_top_n(window_one, rf_w1_inv, cfg)
    assert _rank_with_primed_window_cache(
        window_two, rf_w2, cfg, window_start="2020-04", window_end="2020-06"
    ) == _sharpe_top_n(window_two, rf_w2, cfg)
    assert _rank_with_primed_window_cache(
        window_two, rf_w2_inv, cfg, window_start="2020-04", window_end="2020-06"
    ) == _sharpe_top_n(window_two, rf_w2_inv, cfg)


def test_rank_select_honors_rf_series() -> None:
    df, rf_w1, rf_w1_inv, rf_w2, rf_w2_inv = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)

    window_one = df.iloc[:3]
    expected_w1 = _sharpe_top_n(window_one, rf_w1, cfg)
    assert expected_w1 == ["FundA"]
    selected_w1 = _rank_with_primed_bundle(
        window_one,
        rf_w1,
        cfg,
        window_start="2020-01",
        window_end="2020-03",
    )
    assert selected_w1 == expected_w1

    expected_w1_inverted = _sharpe_top_n(window_one, rf_w1_inv, cfg)
    assert expected_w1_inverted == ["FundB"]
    selected_w1_inverted = _rank_with_primed_bundle(
        window_one,
        rf_w1_inv,
        cfg,
        window_start="2020-01",
        window_end="2020-03",
    )
    assert selected_w1_inverted == expected_w1_inverted

    window_two = df.iloc[3:]
    rs.clear_window_metric_cache()
    window_key_w2 = rs.make_window_key("2020-04", "2020-06", window_two.columns, cfg)
    rs.rank_select_funds(
        window_two,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key_w2,
    )
    bundle_w2 = rs.get_window_metric_bundle(window_key_w2)
    assert bundle_w2 is not None
    default_sharpe_w2 = bundle_w2.ensure_metric("Sharpe", cfg)
    rf_sharpe_w2 = bundle_w2.ensure_metric("Sharpe", cfg, risk_free_override=rf_w2)
    assert not default_sharpe_w2.equals(rf_sharpe_w2)
    assert rf_sharpe_w2.equals(
        rs._path_metric_series(window_two, "Sharpe", cfg, risk_free_override=rf_w2)
    )

    expected_w2 = _sharpe_top_n(window_two, rf_w2, cfg)
    assert expected_w2 == ["FundA"]
    selected_w2 = _rank_with_primed_bundle(
        window_two,
        rf_w2,
        cfg,
        window_start="2020-04",
        window_end="2020-06",
    )
    assert selected_w2 == expected_w2

    expected_w2_inverted = _sharpe_top_n(window_two, rf_w2_inv, cfg)
    assert expected_w2_inverted == ["FundA"]
    w2_sharpe = rs._path_metric_series(window_two, "Sharpe", cfg, risk_free_override=rf_w2)
    w2_inv_sharpe = rs._path_metric_series(window_two, "Sharpe", cfg, risk_free_override=rf_w2_inv)
    assert not w2_sharpe.equals(w2_inv_sharpe)
    selected_w2_inverted = _rank_with_primed_bundle(
        window_two,
        rf_w2_inv,
        cfg,
        window_start="2020-04",
        window_end="2020-06",
    )
    assert selected_w2_inverted == expected_w2_inverted


def test_single_bundle_successive_risk_free_transitions() -> None:
    """One cached bundle must track every RF transition without clearing the cache.

    Sequence: configured default -> series -> inverted series -> configured default ->
    differing scalar override. Each step is compared against an independent computation.
    """
    df, rf_w1, rf_w1_inv, _, _ = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    window_one = df.iloc[:3]
    scalar_rf = 0.03

    rs.clear_window_metric_cache()
    clear_metric_cache()
    window_key = rs.make_window_key("2020-01", "2020-03", window_one.columns, cfg)
    rs.rank_select_funds(
        window_one,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key,
    )
    bundle = rs.get_window_metric_bundle(window_key)
    assert bundle is not None

    steps: list[tuple[str, float | pd.Series | None, pd.Series]] = [
        ("configured", None, pd.Series(cfg.risk_free, index=window_one.index)),
        ("series", rf_w1, rf_w1),
        ("inverted_series", rf_w1_inv, rf_w1_inv),
        ("configured_restored", None, pd.Series(cfg.risk_free, index=window_one.index)),
        ("scalar_override", scalar_rf, pd.Series(scalar_rf, index=window_one.index)),
    ]
    picks: dict[str, list[str]] = {}
    for label, rf_arg, rf_independent in steps:
        expected_scores = rs._path_metric_series(
            window_one, "Sharpe", cfg, risk_free_override=rf_independent
        )
        expected_pick = _sharpe_top_n(window_one, rf_independent, cfg)

        selected = rs.rank_select_funds(
            window_one,
            cfg,
            inclusion_approach="top_n",
            n=1,
            score_by="Sharpe",
            bundle=bundle,
            window_key=window_key,
            risk_free=rf_arg,
        )
        assert rs.get_window_metric_bundle(window_key) is bundle, label
        assert list(selected) == expected_pick, label

        bundle_scores = bundle.ensure_metric("Sharpe", cfg, risk_free_override=rf_arg)
        pd.testing.assert_series_equal(
            bundle_scores, expected_scores, check_names=False, obj=f"Sharpe[{label}]"
        )
        picks[label] = list(selected)

    # The sequence must actually exercise distinct answers, or staleness would be invisible.
    assert picks["series"] != picks["inverted_series"]
    assert picks["configured_restored"] == picks["configured"]
    configured_scores = rs._path_metric_series(window_one, "Sharpe", cfg)
    scalar_scores = rs._path_metric_series(
        window_one,
        "Sharpe",
        cfg,
        risk_free_override=pd.Series(scalar_rf, index=window_one.index),
    )
    assert not configured_scores.equals(scalar_scores)


def _pipeline_rank_pick_for_window(
    rf_in_sample: pd.Series,
    *,
    in_start: str,
    in_end: str,
    out_start: str,
    out_end: str,
) -> tuple[list[str], pd.DataFrame]:
    df, *_ = _bundled_fixture()
    dates = df.index
    rf_col = pd.Series(0.0, index=dates)
    rf_col.loc[rf_in_sample.index] = rf_in_sample
    panel = pd.DataFrame(
        {
            "Date": dates,
            "RF": rf_col.values,
            "FundA": df["FundA"].values,
            "FundB": df["FundB"].values,
        }
    )
    res = run_analysis_payload(
        panel,
        in_start,
        in_end,
        out_start,
        out_end,
        1.0,
        0.0,
        risk_free_column="RF",
        allow_risk_free_fallback=False,
        selection_mode="rank",
        rank_kwargs={"inclusion_approach": "top_n", "n": 1, "score_by": "Sharpe"},
    )
    assert res is not None
    return list(res["selected_funds"]), res["score_frame"]


def test_blended_rank_honors_rf_series_on_primed_bundle() -> None:
    """Blended scores must pass risk_free_override through bundle.ensure_metric."""
    df, rf_w1, rf_w1_inv, *_ = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    window_one = df.iloc[:3]
    rs.clear_window_metric_cache()
    window_key = rs.make_window_key("2020-01", "2020-03", window_one.columns, cfg)
    rs.rank_select_funds(
        window_one,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="Sharpe",
        window_key=window_key,
    )
    bundle = rs.get_window_metric_bundle(window_key)
    assert bundle is not None

    selected_rf = rs.rank_select_funds(
        window_one,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="blended",
        blended_weights={"Sharpe": 1.0},
        bundle=bundle,
        window_key=window_key,
        risk_free=rf_w1,
    )
    selected_inv = rs.rank_select_funds(
        window_one,
        cfg,
        inclusion_approach="top_n",
        n=1,
        score_by="blended",
        blended_weights={"Sharpe": 1.0},
        bundle=bundle,
        window_key=window_key,
        risk_free=rf_w1_inv,
    )
    assert selected_rf == _sharpe_top_n(window_one, rf_w1, cfg)
    assert selected_inv == _sharpe_top_n(window_one, rf_w1_inv, cfg)
    assert selected_rf != selected_inv


def test_pipeline_picks_match_score_table_sharpe() -> None:
    df, rf_w1, rf_w1_inv, rf_w2, rf_w2_inv = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    window_one = df.iloc[:3]
    window_two = df.iloc[3:]

    selected, score_frame = _pipeline_rank_pick_for_window(
        rf_w1,
        in_start="2020-01",
        in_end="2020-03",
        out_start="2020-04",
        out_end="2020-06",
    )
    sharpe_leader = score_frame["Sharpe"].idxmax()
    assert selected[0] == sharpe_leader
    assert selected[0] == _sharpe_top_n(window_one, rf_w1, cfg)[0]

    selected_inv, score_frame_inv = _pipeline_rank_pick_for_window(
        rf_w1_inv,
        in_start="2020-01",
        in_end="2020-03",
        out_start="2020-04",
        out_end="2020-06",
    )
    sharpe_leader_inv = score_frame_inv["Sharpe"].idxmax()
    assert selected_inv[0] == sharpe_leader_inv
    assert selected_inv[0] == _sharpe_top_n(window_one, rf_w1_inv, cfg)[0]
    assert selected_inv[0] != selected[0]

    selected_w2, score_frame_w2 = _pipeline_rank_pick_for_window(
        rf_w2,
        in_start="2020-04",
        in_end="2020-06",
        out_start="2020-01",
        out_end="2020-03",
    )
    assert selected_w2[0] == score_frame_w2["Sharpe"].idxmax()
    assert selected_w2[0] == _sharpe_top_n(window_two, rf_w2, cfg)[0]

    selected_w2_inv, score_frame_w2_inv = _pipeline_rank_pick_for_window(
        rf_w2_inv,
        in_start="2020-04",
        in_end="2020-06",
        out_start="2020-01",
        out_end="2020-03",
    )
    assert selected_w2_inv[0] == score_frame_w2_inv["Sharpe"].idxmax()
    assert selected_w2_inv[0] == _sharpe_top_n(window_two, rf_w2_inv, cfg)[0]


def test_rank_select_matches_manual_sharpe_for_rf_column_window() -> None:
    df, rf_w1, *_ = _bundled_fixture()
    dates = df.index
    rf_col = pd.concat([rf_w1, pd.Series(0.0, index=dates[3:])])
    panel = pd.DataFrame(
        {
            "Date": dates,
            "RF": rf_col.values,
            "FundA": df["FundA"].values,
            "FundB": df["FundB"].values,
        }
    )
    rf = rf_w1
    res = run_analysis_payload(
        panel,
        "2020-01",
        "2020-03",
        "2020-04",
        "2020-06",
        1.0,
        0.0,
        risk_free_column="RF",
        allow_risk_free_fallback=False,
        selection_mode="rank",
        rank_kwargs={"inclusion_approach": "top_n", "n": 1, "score_by": "Sharpe"},
    )
    assert res is not None
    in_mask = (panel["Date"] >= pd.Timestamp("2020-01-31")) & (
        panel["Date"] <= pd.Timestamp("2020-03-31")
    )
    window = panel.loc[in_mask].set_index("Date")[["FundA", "FundB"]]
    rf_aligned = rf.reindex(window.index).fillna(0.0)
    manual_sharpe = {
        col: portfolio_stage.sharpe_ratio(window[col], risk_free=rf_aligned, periods_per_year=12)
        for col in window.columns
    }
    assert res["selected_funds"][0] == max(manual_sharpe, key=manual_sharpe.get)
    assert res["score_frame"].loc["FundA", "Sharpe"] == pytest.approx(manual_sharpe["FundA"])


def test_scalar_metric_cache_key_includes_rf_fingerprint() -> None:
    """Scalar metric cache keys must include the effective risk-free fingerprint.

    When enable_metric_cache is True, ensure_metric must produce different cache
    keys for different risk_free_override values, so that a primed cache with
    default RF does not return stale Sharpe for a non-default RF series.
    """
    df, rf_w1, rf_w1_inv, _, _ = _bundled_fixture()
    cfg = RiskStatsConfig(risk_free=0.0, periods_per_year=12)
    # Enable scalar metric cache
    setattr(cfg, "enable_metric_cache", True)

    window_one = df.iloc[:3]
    bundle = rs.WindowMetricBundle(
        key=None,
        start="2020-01",
        end="2020-03",
        freq="M",
        stats_cfg_hash=rs._stats_cfg_hash(cfg),
        universe=tuple(window_one.columns),
        in_sample_df=window_one.copy(),
        _metrics=pd.DataFrame(index=window_one.columns, dtype=float),
    )

    clear_metric_cache()

    # Compute default Sharpe (with cfg.risk_free=0.0)
    default_sharpe = bundle.ensure_metric("Sharpe", cfg)

    # Compute Sharpe with RF series override - must differ from default
    rf_sharpe = bundle.ensure_metric("Sharpe", cfg, risk_free_override=rf_w1)

    # Verify they are different
    assert not default_sharpe.equals(rf_sharpe)

    # Verify the RF-override Sharpe equals what _path_metric_series would produce
    expected_rf_sharpe = rs._path_metric_series(window_one, "Sharpe", cfg, risk_free_override=rf_w1)
    pd.testing.assert_series_equal(rf_sharpe, expected_rf_sharpe, check_names=False)
