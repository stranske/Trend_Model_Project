"""Shared risk-control helpers for volatility targeting and constraints.

This module centralises volatility targeting, weight normalisation, and
turnover enforcement so that both the CLI pipeline and the Streamlit app
operate with the exact same risk logic.  Functions are intentionally
stateless – callers supply the relevant slices of returns and any
previous-period weights and receive normalised, constraint-aware weights
alongside diagnostics that power reporting layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, MutableMapping

import numpy as np
import pandas as pd

from .constants import NUMERICAL_TOLERANCE_HIGH
from .engine import optimizer as optimizer_mod

PERIODS_PER_YEAR: Mapping[str, float] = {
    "D": 252.0,
    "W": 52.0,
    "M": 12.0,
    "Q": 4.0,
    "Y": 1.0,
}


@dataclass(slots=True)
class RiskWindow:
    """Specification for realised-volatility lookback windows."""

    length: int
    decay: str = "simple"
    ewma_lambda: float = 0.94


@dataclass(slots=True)
class RiskDiagnostics:
    """Diagnostics emitted by :func:`compute_constrained_weights`."""

    asset_volatility: pd.DataFrame
    portfolio_volatility: pd.Series
    turnover: pd.Series
    turnover_value: float
    scale_factors: pd.Series


def periods_per_year_from_code(code: str | None) -> float:
    """Return periods-per-year scaling given a frequency code."""

    if not code:
        return 12.0
    return PERIODS_PER_YEAR.get(code.upper(), 12.0)


def _ensure_series(weights: Mapping[str, float] | pd.Series) -> pd.Series:
    if isinstance(weights, pd.Series):
        series = weights.astype(float).copy()
    else:
        series = pd.Series({str(k): float(v) for k, v in weights.items()}, dtype=float)
    return series.sort_index()


def realised_volatility(
    returns: pd.DataFrame,
    window: RiskWindow,
    *,
    periods_per_year: float = 12.0,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Compute realised volatility per asset across ``returns``.

    The helper supports both simple rolling windows and an EWMA variant
    that mirrors common risk engines.
    """

    if returns.empty:
        raise ValueError("returns cannot be empty")

    min_periods_val = 1 if not min_periods else int(min_periods)
    rolling_kwargs: MutableMapping[str, object] = {
        "min_periods": min_periods_val,
    }

    if window.length <= 0:
        raise ValueError("window length must be positive")

    returns = returns.astype(float)

    if window.decay.lower() == "ewma":
        lam = float(window.ewma_lambda)
        alpha = 1.0 - lam
        if not (0.0 < alpha < 1.0):
            raise ValueError(
                f"ewma_lambda must be between 0 and 1 (got {lam}); "
                f"computed alpha = 1 - ewma_lambda = {alpha:.4f} must be between 0 and 1"
            )

        def _ewma_std(values: np.ndarray[Any, Any]) -> float:
            series = pd.Series(values, dtype=float)
            return float(series.ewm(alpha=alpha, adjust=False).std(bias=False).iloc[-1])

        vol = returns.rolling(window=window.length, min_periods=min_periods_val).apply(
            _ewma_std, raw=True
        )
    else:
        vol = returns.rolling(window=window.length, **rolling_kwargs).std(ddof=0)

    return vol.mul(np.sqrt(periods_per_year))


def _scale_factors(
    latest_vol: pd.Series,
    target_vol: float | None,
    *,
    floor_vol: float | None = None,
) -> pd.Series:
    if target_vol is None:
        return pd.Series(1.0, index=latest_vol.index, dtype=float)
    try:
        target = float(target_vol)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return pd.Series(1.0, index=latest_vol.index, dtype=float)
    if target <= 0:
        return pd.Series(1.0, index=latest_vol.index, dtype=float)

    vol = latest_vol.astype(float).replace(0.0, np.nan)
    if floor_vol is not None and floor_vol > 0:
        vol = vol.clip(lower=float(floor_vol))
    factors = pd.Series(target, index=vol.index, dtype=float).div(vol)
    factors = factors.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return factors


def _normalise(weights: pd.Series) -> pd.Series:
    total = float(weights.sum())
    if total == 0.0:
        return weights.copy()
    return weights / total


def _apply_turnover_penalty(
    target: pd.Series,
    prev: pd.Series | None,
    lambda_tc: float | None,
) -> pd.Series:
    """Blend ``target`` towards ``prev`` when ``lambda_tc`` is positive."""

    if prev is None:
        return target
    if lambda_tc is None:
        return target
    try:
        lam = float(lambda_tc)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        lam = 0.0
    if lam <= 0.0:
        return target
    if lam >= 1.0:
        return _normalise(prev.reindex(target.index.union(prev.index), fill_value=0.0))

    aligned_index = target.index.union(prev.index)
    prev_aligned = prev.reindex(aligned_index, fill_value=0.0).astype(float)
    target_aligned = target.reindex(aligned_index, fill_value=0.0).astype(float)
    return prev_aligned + (target_aligned - prev_aligned) * (1.0 - lam)


def _enforce_turnover_cap(
    target: pd.Series,
    prev: pd.Series | None,
    max_turnover: float | None,
) -> tuple[pd.Series, float]:
    target = target.astype(float)
    if prev is None:
        turnover = float(target.abs().sum())
        return target, turnover

    aligned_index = target.index.union(prev.index)
    prev_aligned = prev.reindex(aligned_index, fill_value=0.0)
    target_aligned = target.reindex(aligned_index, fill_value=0.0)
    trades = target_aligned - prev_aligned
    turnover = float(trades.abs().sum())
    if max_turnover is None or max_turnover <= 0 or turnover <= max_turnover:
        return target_aligned, turnover
    scale = max_turnover / turnover if turnover > 0 else 0.0
    adjusted = prev_aligned + trades * scale
    return adjusted, float((adjusted - prev_aligned).abs().sum())


def _enforce_max_active(
    weights: pd.Series,
    max_active: int | None,
) -> pd.Series:
    if max_active is None:
        return weights
    try:
        max_active_val = int(max_active)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return weights
    if max_active_val <= 0:
        return weights
    if weights.empty:
        return weights

    cash_label = "CASH"
    has_cash = cash_label in weights.index
    working = weights.drop(labels=[cash_label]) if has_cash else weights
    active = working[working.abs() > 0]
    if len(active) <= max_active_val:
        return weights

    keep = active.abs().sort_values(ascending=False, kind="mergesort").head(max_active_val).index
    trimmed = working.copy()
    trimmed.loc[~trimmed.index.isin(keep)] = 0.0

    if has_cash:
        cash_weight = float(weights.loc[cash_label])
        remaining = 1.0 - cash_weight
        if remaining < 0:
            remaining = 0.0
        trimmed_sum = float(trimmed.sum())
        if trimmed_sum != 0 and remaining > 0:
            trimmed = trimmed * (remaining / trimmed_sum)
        result = trimmed.copy()
        result.loc[cash_label] = cash_weight
        return result.reindex(weights.index)

    return trimmed.reindex(weights.index)


def _assert_group_caps_after_turnover(
    weights: pd.Series,
    group_caps: Mapping[str, float] | None,
    groups: Mapping[str, str] | None,
) -> None:
    """Fail closed when turnover capping leaves group weights above their caps."""

    if not group_caps or not groups:
        return

    for group, cap in group_caps.items():
        try:
            cap_value = float(cap)
        except (TypeError, ValueError) as exc:
            raise optimizer_mod.ConstraintViolation("group_caps values must be numeric") from exc
        if not np.isfinite(cap_value):
            raise optimizer_mod.ConstraintViolation("group_caps must be finite")
        if cap_value < 0:
            raise optimizer_mod.ConstraintViolation("group_caps must be non-negative")

        group_weight = 0.0
        for asset, weight in weights.items():
            if groups.get(asset) == group:
                group_weight += float(weight)
        if group_weight > cap_value + NUMERICAL_TOLERANCE_HIGH:
            raise optimizer_mod.ConstraintViolation(
                "Group caps cannot be satisfied together with max_turnover: "
                f"{group!r} weight {group_weight:.6f} exceeds cap {cap_value:.6f}"
            )


def compute_constrained_weights(
    base_weights: Mapping[str, float] | pd.Series,
    returns: pd.DataFrame,
    *,
    window: RiskWindow,
    target_vol: float | None,
    periods_per_year: float,
    floor_vol: float | None,
    long_only: bool,
    max_weight: float | None,
    max_active_positions: int | None = None,
    previous_weights: Mapping[str, float] | pd.Series | None = None,
    lambda_tc: float | None = None,
    max_turnover: float | None = None,
    group_caps: Mapping[str, float] | None = None,
    groups: Mapping[str, str] | None = None,
) -> tuple[pd.Series, RiskDiagnostics]:
    """Apply risk controls and return final weights plus diagnostics.

    Volatility targeting has one owner: this allocation step tilts capital
    weights by inverse realised volatility.  Callers must apply the returned
    weights to raw asset returns rather than rescaling those returns again.
    """

    if returns.empty:
        raise ValueError("returns cannot be empty")

    base = _ensure_series(base_weights)
    if base.empty:
        raise ValueError("base_weights cannot be empty")

    base = _normalise(base)

    effective_max_weight = max_weight
    if max_weight is not None:
        try:
            max_weight_val = float(max_weight)
        except (TypeError, ValueError):
            max_weight_val = None
        if max_weight_val is not None and max_weight_val > 0 and len(base) > 0:
            min_cap = 1.0 / len(base)
            if max_weight_val * len(base) < 1.0 - NUMERICAL_TOLERANCE_HIGH:
                max_weight_val = min_cap
        effective_max_weight = max_weight_val

    constraint_payload = {
        "long_only": bool(long_only),
        "max_weight": effective_max_weight,
        "group_caps": group_caps,
        "groups": groups,
    }
    constrained_base = optimizer_mod.apply_constraints(base, constraint_payload)
    constrained_base = constrained_base.reindex(base.index, fill_value=0.0)
    constrained_base = _normalise(constrained_base)

    realised = realised_volatility(returns, window, periods_per_year=periods_per_year)
    latest = realised.iloc[-1].reindex(base.index).ffill().bfill()
    latest = latest.reindex(base.index).fillna(realised.mean(axis=0))
    positive = latest[latest > 0]
    fallback = float(positive.min()) if not positive.empty else 1.0
    latest = latest.fillna(fallback)

    scale_factors = _scale_factors(latest, target_vol, floor_vol=floor_vol)
    scaled = _normalise(constrained_base.mul(scale_factors))
    constrained = optimizer_mod.apply_constraints(scaled, constraint_payload)
    constrained = _normalise(constrained)

    aligned_returns = returns.reindex(columns=constrained.index, fill_value=0.0)
    fully_invested_returns = aligned_returns.mul(constrained, axis=1).sum(axis=1)
    fully_invested_vol = realised_volatility(
        fully_invested_returns.to_frame("portfolio"),
        window,
        periods_per_year=periods_per_year,
    )["portfolio"]

    # Inverse-volatility weights determine the relative allocation.  Preserve
    # the target's *magnitude* separately as an exposure limit: otherwise the
    # normalisation above cancels a common target_vol multiplier and every
    # positive target produces the same fully invested portfolio.  This engine
    # is long-only and has no leverage path, so high targets remain fully
    # invested while lower targets leave the residual in the stage's cash leg.
    exposure = 1.0
    try:
        target = float(target_vol) if target_vol is not None else None
    except (TypeError, ValueError):  # pragma: no cover - defensive
        target = None
    latest_portfolio_vol = (
        float(fully_invested_vol.dropna().iloc[-1])
        if not fully_invested_vol.dropna().empty
        else float("nan")
    )
    if (
        target is not None
        and target > 0
        and np.isfinite(latest_portfolio_vol)
        and latest_portfolio_vol > 0
    ):
        exposure = min(1.0, target / latest_portfolio_vol)
    constrained = constrained * exposure

    prev_series = _ensure_series(previous_weights) if previous_weights is not None else None
    constrained = _apply_turnover_penalty(constrained, prev_series, lambda_tc)
    constrained, turnover_value = _enforce_turnover_cap(constrained, prev_series, max_turnover)
    constrained = constrained.reindex(base.index, fill_value=0.0)
    _assert_group_caps_after_turnover(constrained, group_caps, groups)
    # Dropping positions must not move their weight to cash: spread it over the
    # survivors so the invested total (the volatility exposure) is unchanged.
    invested = float(constrained.sum())
    constrained = _enforce_max_active(constrained, max_active_positions)
    remaining = float(constrained.sum())
    if remaining > 0 and invested > remaining:
        constrained = constrained * (invested / remaining)

    portfolio_returns = aligned_returns.mul(constrained, axis=1).sum(axis=1)
    portfolio_vol = realised_volatility(
        portfolio_returns.to_frame("portfolio"),
        window,
        periods_per_year=periods_per_year,
    )["portfolio"]

    turnover_index: Iterable[pd.Timestamp]
    if isinstance(returns.index, pd.DatetimeIndex) and len(returns.index) > 0:
        turnover_index = [returns.index[-1]]
    else:
        turnover_index = [pd.Timestamp("1970-01-01")]  # dummy timestamp

    turnover_series = pd.Series(
        [turnover_value],
        index=pd.Index(turnover_index, name="rebalance"),
        name="turnover",
    )

    diagnostics = RiskDiagnostics(
        asset_volatility=realised,
        portfolio_volatility=portfolio_vol,
        turnover=turnover_series,
        turnover_value=float(turnover_value),
        scale_factors=scale_factors.reindex(constrained.index).fillna(0.0),
    )

    return constrained, diagnostics


__all__ = [
    "RiskDiagnostics",
    "RiskWindow",
    "compute_constrained_weights",
    "periods_per_year_from_code",
    "realised_volatility",
]
