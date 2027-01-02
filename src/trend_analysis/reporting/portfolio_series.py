"""Shared helpers for selecting portfolio return series from run results."""

from __future__ import annotations

import math
import numbers
from typing import Any, Literal, Mapping, Sequence, overload

import pandas as pd

_SINGLE_PERIOD_PORTFOLIO_SERIES_KEYS = (
    "portfolio_user_weight",
    "portfolio_user_weight_combined",
    "portfolio_equal_weight",
    "portfolio_equal_weight_combined",
)

_WALK_FORWARD_PORTFOLIO_SERIES_KEYS = (
    "portfolio_user_weight_combined",
    "portfolio_user_weight",
    "portfolio_equal_weight_combined",
    "portfolio_equal_weight",
)

_PORTFOLIO_SERIES_KEYS = _SINGLE_PERIOD_PORTFOLIO_SERIES_KEYS


def portfolio_selection_payload(result: Any, details: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a details mapping carrying multi-period metadata from ``result`` if needed."""

    if _is_walk_forward_payload(details):
        return details
    period_count = getattr(result, "period_count", None)
    period_results = getattr(result, "period_results", None)
    if not period_count and not period_results:
        return details
    enriched = dict(details)
    if period_count is not None:
        enriched["period_count"] = period_count
    if period_results is not None:
        enriched["period_results"] = period_results
    return enriched if _is_walk_forward_payload(enriched) else details


def _is_walk_forward_payload(res: Mapping[str, Any]) -> bool:
    """Return True when ``res`` represents a multi-period walk-forward run."""
    period_results = res.get("period_results")
    if isinstance(period_results, Sequence) and not isinstance(
        period_results, (str, bytes, bytearray)
    ):
        if len(period_results) > 1:
            return True

    period_count = res.get("period_count")
    if isinstance(period_count, numbers.Integral) and not isinstance(period_count, bool):
        if int(period_count) > 1:
            return True

    return False


def _series_is_empty(series: pd.Series) -> bool:
    return bool(series.empty) or bool(series.dropna().empty)


def _coerce_series(value: Any) -> pd.Series | None:
    if value is None:
        return None
    if isinstance(value, pd.Series):
        series = value.copy()
        if _series_is_empty(series):
            return None
        try:
            return series.astype(float)
        except (TypeError, ValueError):
            return None
    if isinstance(value, Mapping):
        if "series" in value:
            nested = _coerce_series(value.get("series"))
            if nested is not None:
                return nested
        try:
            series = pd.Series(dict(value), dtype=float)
        except (TypeError, ValueError):
            return None
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        try:
            series = pd.Series(list(value), dtype=float)
        except (TypeError, ValueError):
            return None
    else:
        series_like = getattr(value, "series", None)
        if isinstance(series_like, pd.Series) and not _series_is_empty(series_like):
            try:
                return series_like.copy().astype(float)
            except (TypeError, ValueError):
                return None
        return None
    if _series_is_empty(series):
        return None
    try:
        return series.astype(float)
    except (TypeError, ValueError):
        return None


def _normalise_weights(
    weights: Mapping[str, float],
    *,
    target_total: float | None = None,
) -> pd.Series:
    series = pd.Series({str(k): float(v) for k, v in weights.items()})
    series = series.replace([math.inf, -math.inf], math.nan).dropna()
    series = series[series.abs() > 0]
    total = float(series.sum())
    if target_total is not None:
        if not math.isfinite(target_total) or target_total < 0:
            target_total = None
    if total:
        if target_total is None:
            series = series / total
        else:
            series = series * (target_total / total)
    return series


def _weighted_portfolio(
    out_df: pd.DataFrame | None,
    weights: Mapping[str, float] | None,
    *,
    cash_weight: float | None = None,
    risk_free: pd.Series | None = None,
) -> tuple[pd.Series | None, bool]:
    """Return reconstructed returns and whether they used the supplied weights."""
    if out_df is None or out_df.empty:
        return None, False
    if weights is not None:
        target_total = None
        if isinstance(cash_weight, numbers.Real):
            cash_value = float(cash_weight)
            if math.isfinite(cash_value) and 0 <= cash_value < 1:
                target_total = 1.0 - cash_value
            elif math.isfinite(cash_value) and cash_value >= 1:
                target_total = 0.0
        raw_series = _normalise_weights(weights)
        if not raw_series.empty:
            aligned_weights = raw_series.reindex(out_df.columns, fill_value=0.0)
            aligned = _normalise_weights(
                aligned_weights.to_dict(),
                target_total=target_total,
            )
            aligned = aligned.reindex(out_df.columns, fill_value=0.0)
            portfolio = out_df.mul(aligned, axis=1).sum(axis=1)
            if isinstance(cash_weight, numbers.Real) and isinstance(risk_free, pd.Series):
                cash_series = risk_free.reindex(out_df.index).fillna(0.0)
                portfolio = portfolio + cash_series * float(cash_weight)
            return portfolio, True
    if not len(out_df.columns):
        return None, False
    equal_weight = pd.Series(1.0 / float(len(out_df.columns)), index=out_df.columns)
    portfolio = out_df.mul(equal_weight, axis=1).sum(axis=1)
    if isinstance(cash_weight, numbers.Real) and isinstance(risk_free, pd.Series):
        cash_series = risk_free.reindex(out_df.index).fillna(0.0)
        portfolio = portfolio + cash_series * float(cash_weight)
    return portfolio, False


def weighted_sum(df: pd.DataFrame | None, weights: Mapping[str, float] | None) -> pd.Series | None:
    """Return a weighted row-wise portfolio series with equal-weight fallback."""

    series, _ = _weighted_portfolio(df, weights)
    return series


@overload
def select_primary_portfolio_series(
    res: Mapping[str, Any], *, prefer_raw: Literal[False] = False
) -> pd.Series | None: ...


@overload
def select_primary_portfolio_series(
    res: Mapping[str, Any], *, prefer_raw: Literal[True]
) -> Any | None: ...


def select_primary_portfolio_series(
    res: Mapping[str, Any], *, prefer_raw: bool = False
) -> pd.Series | Any | None:
    """Select the preferred portfolio series from a run result payload.

    User-weighted series are always preferred over equal-weight fallbacks so
    fallback resolution never silently switches weighting schemes. Within a
    weighting scheme, single-period runs prefer evaluated out-of-sample series
    over combined in-sample+out-of-sample series, while multi-period
    walk-forward runs prefer the stitched combined out-of-sample series across
    periods.
    """
    series, _ = _select_portfolio_series(res, prefer_raw=prefer_raw)
    return series


def select_primary_portfolio_with_stats(
    res: Mapping[str, Any], *, fallback_portfolio: Any = None
) -> tuple[pd.Series | None, Any]:
    """Select returns and engine statistics for the same portfolio and sample."""
    series, stats_key = _select_portfolio_series(res)
    if series is not None:
        return series, res.get(stats_key) if stats_key is not None else None

    # A generic return series carries no weighting or sample information.
    series = _coerce_series(fallback_portfolio)
    if series is None:
        series = _coerce_series(res.get("portfolio"))
    return series, None


def _select_portfolio_series(
    res: Mapping[str, Any], *, prefer_raw: bool = False
) -> tuple[Any, str | None]:
    walk_forward = _is_walk_forward_payload(res)
    keys = (
        _WALK_FORWARD_PORTFOLIO_SERIES_KEYS
        if walk_forward
        else _SINGLE_PERIOD_PORTFOLIO_SERIES_KEYS
    )
    stats_key: str | None
    for key in keys:
        raw_value = res.get(key)
        series = _coerce_series(raw_value)
        if series is not None:
            stats_key = (
                "out_user_stats" if key.startswith("portfolio_user_weight") else "out_ew_stats"
            )
            combined = key.endswith("_combined")
            if combined != walk_forward:
                # A single-period combined series can contain training returns, and an
                # unstitched walk-forward fallback can cover only part of the evaluation.
                period_results = res.get("period_results")
                if combined and isinstance(period_results, Sequence) and len(period_results) == 1:
                    period = period_results[0]
                    evaluated = (
                        _coerce_series(period.get(key.removesuffix("_combined")))
                        if isinstance(period, Mapping)
                        else None
                    )
                    if evaluated is None or not series.sort_index().equals(evaluated.sort_index()):
                        stats_key = None
                else:
                    stats_key = None
            return (raw_value if prefer_raw else series), stats_key

    out_df = res.get("out_sample_scaled")
    out_df = out_df if isinstance(out_df, pd.DataFrame) else None
    weights = res.get("fund_weights")
    cash_weight = res.get("cash_weight") if isinstance(weights, Mapping) else None
    stats_key = "out_user_stats" if isinstance(weights, Mapping) and weights else None
    if not isinstance(weights, Mapping):
        weights = res.get("ew_weights")
        stats_key = "out_ew_stats" if isinstance(weights, Mapping) and weights else None
    if not isinstance(weights, Mapping):
        weights = None

    series, used_supplied_weights = _weighted_portfolio(
        out_df,
        weights,
        cash_weight=float(cash_weight) if isinstance(cash_weight, numbers.Real) else None,
        risk_free=(
            res.get("risk_free_out_sample")
            if isinstance(res.get("risk_free_out_sample"), pd.Series)
            else None
        ),
    )
    return series, stats_key if used_supplied_weights and not walk_forward else None
