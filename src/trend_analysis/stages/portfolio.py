from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from analysis.results import build_metadata

from ..config_contract import normalise_weighting_name
from ..diagnostics import PipelineReasonCode, PipelineResult, pipeline_failure, pipeline_success
from ..metrics import (
    annual_return,
    information_ratio,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    volatility,
)
from ..portfolio import apply_weight_policy
from ..regimes import build_regime_payload
from ..risk import (
    RiskDiagnostics,
    RiskWindow,
    compute_constrained_weights,
    realised_volatility,
)
from ..signals import TrendSpec, compute_trend_signals
from ..weighting import (
    AdaptiveBayesWeighting,
    BaseWeighting,
    ScorePropBayesian,
    ScorePropSimple,
)
from .preprocessing import _PreprocessStage, _WindowStage
from .selection import _SelectionStage

logger = logging.getLogger("trend_analysis.pipeline")

__all__ = [
    "_ComputationStage",
    "_Stats",
    "_assemble_analysis_output",
    "_compute_stats",
    "_compute_weights_and_stats",
    "calc_portfolio_returns",
]


def _default_avg_corr_handler(
    in_scaled: pd.DataFrame,
    out_scaled: pd.DataFrame,
    fund_cols: list[str],
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    corr_in = in_scaled[fund_cols].corr()
    corr_out = out_scaled[fund_cols].corr()
    n_f = len(fund_cols)
    is_avg_corr: dict[str, float] = {}
    os_avg_corr: dict[str, float] = {}
    denominator = float(n_f - 1) if n_f > 1 else 1.0
    for f in fund_cols:
        in_sum = cast(float, corr_in.loc[f].sum())
        out_sum = cast(float, corr_out.loc[f].sum())
        in_val = (in_sum - 1.0) / denominator
        out_val = (out_sum - 1.0) / denominator
        is_avg_corr[f] = float(in_val)
        os_avg_corr[f] = float(out_val)
    return is_avg_corr, os_avg_corr


avg_corr_handler = _default_avg_corr_handler

_SCORE_WEIGHTING_NAMES = {"score", "score_prop", "score_prop_simple"}
_BAYES_WEIGHTING_NAMES = {"bayes", "score_bayes", "score_prop_bayes"}
_ADAPTIVE_WEIGHTING_NAMES = {"adaptive", "adaptive_bayes"}


def _score_weighting_percentages(
    weighting_scheme: str,
    score_frame: pd.DataFrame,
    fund_cols: list[str],
    params: Mapping[str, Any] | None,
) -> dict[str, float] | None:
    """Resolve score-family weights for a single-period run.

    Risk engines consume a covariance matrix, while the advertised score and
    Bayesian schemes consume the in-sample score frame. Returning ``None``
    leaves non-score names on the risk-engine path.
    """

    scheme = normalise_weighting_name(weighting_scheme)
    if scheme not in (_SCORE_WEIGHTING_NAMES | _BAYES_WEIGHTING_NAMES | _ADAPTIVE_WEIGHTING_NAMES):
        return None

    options = dict(params or {})
    column = str(options.get("column", "Sharpe"))
    candidates = score_frame.reindex(fund_cols)
    weighting: BaseWeighting
    if scheme in _SCORE_WEIGHTING_NAMES:
        weighting = ScorePropSimple(column=column)
    elif scheme in _BAYES_WEIGHTING_NAMES:
        weighting = ScorePropBayesian(
            column=column,
            shrink_tau=float(options.get("shrink_tau", 0.25)),
        )
    else:
        adaptive_cap = {"max_w": options["max_w"]} if "max_w" in options else {}
        adaptive_weighting = AdaptiveBayesWeighting(
            half_life=int(options.get("half_life", 90)),
            obs_sigma=float(options.get("obs_sigma", 0.25)),
            prior_mean=options.get("prior_mean", "equal"),
            prior_tau=float(options.get("prior_tau", 1.0)),
            **adaptive_cap,
        )
        if column not in candidates.columns:
            raise KeyError(column)
        adaptive_weighting.update(candidates[column], days=0)
        weighting = adaptive_weighting

    weights = weighting.weight(candidates)["weight"].reindex(fund_cols).fillna(0.0)
    return {fund: float(weights.loc[fund] * 100.0) for fund in fund_cols}


@dataclass
class _Stats:
    """Container for performance metrics.

    AvgCorr fields are optional and only populated when the user explicitly
    requests the ``AvgCorr`` metric (Issue #1160). They remain ``None`` to
    preserve the current output contract and avoid altering column order when the
    feature is not in use.
    """

    cagr: float
    vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    information_ratio: float
    is_avg_corr: float | None = None
    os_avg_corr: float | None = None

    def __eq__(self, other: object) -> bool:  # pragma: no cover - exercised via tests
        if not isinstance(other, _Stats):
            return NotImplemented

        def _equal(a: float | None, b: float | None) -> bool:
            if a is None or b is None:
                return a is b
            if a == b:
                return True
            return math.isnan(a) and math.isnan(b)

        return (
            _equal(self.cagr, other.cagr)
            and _equal(self.vol, other.vol)
            and _equal(self.sharpe, other.sharpe)
            and _equal(self.sortino, other.sortino)
            and _equal(self.max_drawdown, other.max_drawdown)
            and _equal(self.information_ratio, other.information_ratio)
            and _equal(self.is_avg_corr, other.is_avg_corr)
            and _equal(self.os_avg_corr, other.os_avg_corr)
        )


@dataclass(slots=True)
class _ComputationStage:
    weights_series: pd.Series
    cash_weight: float
    risk_diagnostics: RiskDiagnostics
    weight_engine_fallback: dict[str, Any] | None
    weight_engine_diagnostics: dict[str, Any] | None
    turnover_cap: float | None
    in_scaled: pd.DataFrame
    out_scaled: pd.DataFrame
    rf_in: pd.Series
    rf_out: pd.Series
    in_stats: dict[str, _Stats]
    out_stats: dict[str, _Stats]
    out_stats_raw: dict[str, _Stats]
    in_ew_stats: _Stats
    out_ew_stats: _Stats
    out_ew_stats_raw: _Stats
    in_user_stats: _Stats
    out_user_stats: _Stats
    out_user_stats_raw: _Stats
    ew_weights: dict[str, float]
    user_weights: dict[str, float]
    score_frame: pd.DataFrame
    weight_policy: dict[str, Any]
    signal_frame: pd.DataFrame
    effective_signal_spec: TrendSpec
    signal_warmup: dict[str, Any] | None = None


def calc_portfolio_returns(
    weights: NDArray[Any],
    returns_df: pd.DataFrame,
    *,
    cash_weight: float = 0.0,
    cash_returns: pd.Series | None = None,
) -> pd.Series:
    """Calculate weighted portfolio returns (including optional cash)."""
    portfolio = returns_df.mul(weights, axis=1).sum(axis=1)
    if cash_weight:
        if cash_returns is None:
            raise ValueError("cash_returns must be provided when cash_weight is non-zero")
        cash_series = cash_returns.reindex(portfolio.index).fillna(0.0)
        portfolio = portfolio + cash_series * float(cash_weight)
    return portfolio


def _compute_stats(
    df: pd.DataFrame,
    rf: pd.Series,
    *,
    periods_per_year: float,
    in_sample_avg_corr: dict[str, float] | None = None,
    out_sample_avg_corr: dict[str, float] | None = None,
) -> dict[str, _Stats]:
    # Metrics expect 1D Series; iterating keeps the logic simple for a handful
    # of columns and avoids reshaping into higher-dimensional arrays.
    annualisation_periods = int(periods_per_year)
    stats: dict[str, _Stats] = {}
    for col in df:
        key = str(col)
        stats[key] = _Stats(
            cagr=float(annual_return(df[col], annualisation_periods)),
            vol=float(volatility(df[col], annualisation_periods)),
            sharpe=float(sharpe_ratio(df[col], rf, annualisation_periods)),
            sortino=float(sortino_ratio(df[col], rf, annualisation_periods)),
            max_drawdown=float(max_drawdown(df[col])),
            information_ratio=float(information_ratio(df[col], rf, annualisation_periods)),
            is_avg_corr=(in_sample_avg_corr or {}).get(col),
            os_avg_corr=(out_sample_avg_corr or {}).get(col),
        )
    return stats


def _signal_warmup_diagnostic(
    signal_inputs: pd.DataFrame,
    signal_snapshot: pd.Series | None,
    fund_cols: list[str],
    spec: TrendSpec,
) -> dict[str, Any] | None:
    """Describe funds whose signal cannot fire because history is too short.

    ``signal_snapshot`` is the signal row used to validate weights.  A signal
    at date ``t`` is the rolling statistic at ``t - lag``, so it needs
    ``min_periods`` observations up to that row.  Funds whose snapshot is
    missing for that reason are reported; ``None`` means every signal fired
    (or was missing for another reason, such as absent data).
    """

    if signal_snapshot is None or signal_inputs.empty or not fund_cols:
        return None
    snapshot = signal_snapshot.reindex(fund_cols).astype(float)
    missing = [fund for fund in fund_cols if not np.isfinite(snapshot.get(fund, np.nan))]
    if not missing:
        return None

    as_of = signal_snapshot.name
    try:
        history = signal_inputs.reindex(columns=fund_cols).loc[signal_inputs.index < as_of]
        as_of_label = str(pd.Timestamp(as_of).date())
    except (TypeError, ValueError):  # pragma: no cover - non-datetime signal index
        return None
    # The last ``lag - 1`` rows before ``as_of`` are not yet visible to a
    # signal that is shifted by ``lag``.
    if spec.lag > 1:
        history = history.iloc[: max(len(history) - (spec.lag - 1), 0)]
    observed = history.notna().sum()
    min_periods = spec.min_periods if spec.min_periods is not None else spec.window
    short = [fund for fund in missing if int(observed.get(fund, 0)) < min_periods]
    if not short:
        return None

    available = {fund: int(observed.get(fund, 0)) for fund in short}
    required = min_periods + spec.lag - 1
    fewest = min(available.values())
    message = (
        f"Trend signals could not fire for {len(short)} of {len(fund_cols)} selected "
        f"funds: signals.min_periods={min_periods} (lag={spec.lag}) needs {required} "
        f"periods of history before {as_of_label}, but only {fewest} "
        f"{'is' if fewest == 1 else 'are'} available."
    )
    return {
        "code": "signal_insufficient_history",
        "message": message,
        "as_of": as_of_label,
        "window": int(spec.window),
        "min_periods": int(min_periods),
        "lag": int(spec.lag),
        "required_periods": int(required),
        "available_periods": available,
        "affected_funds": list(short),
    }


def _compute_weights_and_stats(
    preprocess: _PreprocessStage,
    window: _WindowStage,
    selection: _SelectionStage,
    *,
    target_vol: float | None,
    monthly_cost: float,
    custom_weights: dict[str, float] | None,
    weighting_scheme: str | None,
    constraints: Mapping[str, Any] | None,
    risk_window: Mapping[str, Any] | None,
    previous_weights: Mapping[str, float] | None,
    lambda_tc: float | None,
    max_turnover: float | None,
    signal_spec: TrendSpec | None,
    weight_policy: Mapping[str, Any] | None,
    warmup: int,
    min_floor: float,
    stats_cfg: Any,
    weight_engine_params: Mapping[str, Any] | None,
    risk_free_override: float | pd.Series | None = None,
) -> _ComputationStage | PipelineResult:
    fund_cols = selection.fund_cols

    def _enforce_window_bounds(
        frame: pd.DataFrame,
        label: str,
        allowed_start: pd.Timestamp,
        allowed_end: pd.Timestamp,
    ) -> None:
        if frame.empty:
            return
        idx = frame.index
        outside_mask = (idx < allowed_start) | (idx > allowed_end)
        if bool(outside_mask.any()):
            oob_index = idx[outside_mask]
            first = pd.Timestamp(oob_index.min())
            last = pd.Timestamp(oob_index.max())
            msg = (
                f"{label} contain dates outside the active analysis window: "
                f"[{first} → {last}] not within [{allowed_start} → {allowed_end}]"
            )
            raise ValueError(msg)

    _enforce_window_bounds(
        window.in_df,
        label="In-sample returns",
        allowed_start=window.in_start,
        allowed_end=window.in_end,
    )
    _enforce_window_bounds(
        window.out_df,
        label="Out-of-sample returns",
        allowed_start=window.out_start,
        allowed_end=window.out_end,
    )

    def _scoped_signal_inputs() -> pd.DataFrame:
        if not fund_cols:
            return pd.DataFrame(dtype=float)

        allowed_start = window.in_start
        allowed_end = window.out_end

        def _filter_window(frame: pd.DataFrame, *, strict: bool) -> pd.DataFrame:
            outside_mask = (frame.index < allowed_start) | (frame.index > allowed_end)
            if strict and bool(outside_mask.any()):
                first = pd.Timestamp(frame.index[outside_mask].min())
                last = pd.Timestamp(frame.index[outside_mask].max())
                msg = (
                    "Signal inputs contain dates outside the active analysis window: "
                    f"[{first} → {last}] not within [{allowed_start} → {allowed_end}]"
                )
                raise ValueError(msg)

            scoped = frame.loc[(frame.index >= allowed_start) & (frame.index <= allowed_end)]
            scoped = scoped.loc[:, ~scoped.columns.duplicated()]
            scoped = scoped.reindex(columns=fund_cols)
            return scoped.astype(float)

        signal_source: pd.DataFrame | None = None
        strict_enforcement = True
        try:
            scoped_cols = [preprocess.date_col, *fund_cols]
            # Copy before ``set_index`` so DataFrame subclasses (see
            # ``tests.test_pipeline_helpers_additional.SignalFrame``) can signal
            # that no usable signal data are available.
            subset = preprocess.df[scoped_cols].copy()
            signal_source = subset.set_index(preprocess.date_col)
            strict_enforcement = False
        except Exception:
            signal_source = None

        if signal_source is None:
            signal_source = (
                pd.concat([window.in_df, window.out_df]).sort_index().reindex(columns=fund_cols)
            )

        return _filter_window(signal_source, strict=strict_enforcement)

    custom_weights_input = custom_weights is not None
    weight_engine_used = False
    weight_engine_fallback: dict[str, Any] | None = None
    weight_engine_diagnostics: dict[str, Any] | None = None
    if custom_weights is None and weighting_scheme and weighting_scheme.lower() != "equal":
        try:
            custom_weights = _score_weighting_percentages(
                weighting_scheme,
                selection.score_frame,
                fund_cols,
                weight_engine_params,
            )
            if custom_weights is None:
                from ..plugins import create_weight_engine

                cov = window.in_df[fund_cols].cov()
                engine = create_weight_engine(
                    weighting_scheme.lower(), **(weight_engine_params or {})
                )
                w_series = engine.weight(cov).reindex(fund_cols).fillna(0.0)
                custom_weights = {c: float(w_series.get(c, 0.0) * 100.0) for c in fund_cols}
                weight_engine_diagnostics = getattr(engine, "diagnostics", None)
            else:
                weight_engine_diagnostics = {
                    "engine": normalise_weighting_name(weighting_scheme),
                    "source": "in_sample_score_frame",
                }
            weight_engine_used = True
            if (
                weight_engine_diagnostics
                and isinstance(weight_engine_diagnostics, Mapping)
                and weight_engine_diagnostics.get("used_safe_mode")
            ):
                safe_mode = weight_engine_diagnostics.get("safe_mode")
                condition_number = weight_engine_diagnostics.get("condition_number")
                condition_threshold = weight_engine_diagnostics.get("condition_threshold")
                condition_source = weight_engine_diagnostics.get("condition_source")
                raw_condition_number = weight_engine_diagnostics.get("raw_condition_number")
                shrunk_condition_number = weight_engine_diagnostics.get("shrunk_condition_number")
                shrinkage_info = weight_engine_diagnostics.get("shrinkage")
                fallback_reason = weight_engine_diagnostics.get("fallback_reason", "safe_mode")
                weight_engine_fallback = {
                    "engine": str(weighting_scheme),
                    "reason": str(fallback_reason),
                    "safe_mode": safe_mode,
                    "condition_number": condition_number,
                    "condition_threshold": condition_threshold,
                    "condition_source": condition_source,
                }
                if raw_condition_number is not None:
                    weight_engine_fallback["raw_condition_number"] = raw_condition_number
                if shrunk_condition_number is not None:
                    weight_engine_fallback["shrunk_condition_number"] = shrunk_condition_number
                if isinstance(shrinkage_info, Mapping):
                    weight_engine_fallback["shrinkage"] = dict(shrinkage_info)
                if isinstance(condition_number, (int, float)) and isinstance(
                    condition_threshold, (int, float)
                ):
                    logger.warning(
                        "Weight engine '%s' switched to safe mode '%s' "
                        "(%s condition number %.2e > threshold %.2e).",
                        weighting_scheme,
                        safe_mode,
                        condition_source or "covariance",
                        condition_number,
                        condition_threshold,
                    )
                else:
                    logger.warning(
                        "Weight engine '%s' switched to safe mode '%s'.",
                        weighting_scheme,
                        safe_mode,
                    )
            logger.debug(
                "Successfully created %s weight engine",
                weighting_scheme,
                extra={"weight_engine": weighting_scheme},
            )
        except Exception as e:  # pragma: no cover - exercised via tests
            msg = "Weight engine '%s' failed (%s: %s); falling back to equal weights" % (
                weighting_scheme,
                type(e).__name__,
                e,
            )
            logger.warning(msg)
            logger.debug("Weight engine creation failed, falling back to equal weights: %s", e)
            weight_engine_fallback = {
                "engine": str(weighting_scheme),
                "error_type": type(e).__name__,
                "error": str(e),
                "logger_level": logging.getLevelName(logger.getEffectiveLevel()),
            }
            custom_weights = None

    if custom_weights is None:
        custom_weights = {c: 100 / len(fund_cols) for c in fund_cols}

    constraints_cfg = constraints or {}
    if not isinstance(constraints_cfg, Mapping):
        constraints_cfg = {}
    long_only = bool(constraints_cfg.get("long_only", True))
    raw_max_weight = constraints_cfg.get("max_weight")
    try:
        max_weight_val = float(raw_max_weight) if raw_max_weight is not None else None
    except (TypeError, ValueError):
        max_weight_val = None
    raw_max_active = constraints_cfg.get("max_active_positions")
    if raw_max_active is None:
        raw_max_active = constraints_cfg.get("max_active")
    try:
        max_active_val = int(raw_max_active) if raw_max_active is not None else None
    except (TypeError, ValueError):
        max_active_val = None
    if max_active_val is not None and max_active_val <= 0:
        max_active_val = None
    raw_group_caps = constraints_cfg.get("group_caps")
    group_caps_map: dict[str, float] | None = None
    if raw_group_caps is not None and not isinstance(raw_group_caps, Mapping):
        logger.error(
            "Group cap constraints must be a mapping, got %s", type(raw_group_caps).__name__
        )
        return pipeline_failure(
            PipelineReasonCode.GROUP_CAPS_FAILED,
            message=f"Group cap constraints must be a mapping, got {type(raw_group_caps).__name__}.",
            context={
                "group_caps": raw_group_caps,
                "selected_funds": list(fund_cols),
            },
        )
    if isinstance(raw_group_caps, Mapping):
        try:
            group_caps_map = {str(k): float(v) for k, v in raw_group_caps.items()}
        except (TypeError, ValueError) as exc:
            logger.error("Group cap constraints could not be parsed: %s", exc, exc_info=True)
            return pipeline_failure(
                PipelineReasonCode.GROUP_CAPS_FAILED,
                message=f"Group cap constraints could not be applied: {exc}",
                context={
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "group_caps": dict(raw_group_caps),
                    "selected_funds": list(fund_cols),
                },
            )
    raw_groups = constraints_cfg.get("groups")
    groups_map = (
        {str(k): str(v) for k, v in raw_groups.items()} if isinstance(raw_groups, Mapping) else None
    )
    if group_caps_map:
        # Reject non-mapping groups container when group_caps are present
        if raw_groups is not None and not isinstance(raw_groups, Mapping):
            logger.error(
                "Group mapping must be a mapping when group_caps is set, got %s",
                type(raw_groups).__name__,
            )
            return pipeline_failure(
                PipelineReasonCode.GROUP_CAPS_FAILED,
                message=f"Group mapping must be a mapping, got {type(raw_groups).__name__}.",
                context={
                    "group_caps": dict(group_caps_map),
                    "groups": raw_groups,
                    "selected_funds": list(fund_cols),
                },
            )
        # Reject non-string or blank values in groups mapping when group_caps are present
        if groups_map and isinstance(raw_groups, Mapping):
            for asset_name, group_val in raw_groups.items():
                if not isinstance(group_val, str) or not str(group_val).strip():
                    logger.error(
                        "Group mapping contains non-string or blank value for asset '%s'",
                        asset_name,
                    )
                    return pipeline_failure(
                        PipelineReasonCode.GROUP_CAPS_FAILED,
                        message=f"Group mapping for '{asset_name}' must be a non-empty string.",
                        context={
                            "group_caps": dict(group_caps_map),
                            "groups": dict(raw_groups) if raw_groups else None,
                            "invalid_asset": asset_name,
                            "invalid_value": group_val,
                            "selected_funds": list(fund_cols),
                        },
                    )
        if not groups_map:
            logger.error("Group cap constraints require portfolio.constraints.groups")
            return pipeline_failure(
                PipelineReasonCode.GROUP_CAPS_FAILED,
                message="Group mapping is required when group_caps is set.",
                context={
                    "group_caps": dict(group_caps_map),
                    "groups": None,
                    "selected_funds": list(fund_cols),
                },
            )
        missing_group_assets = [col for col in fund_cols if col not in groups_map]
        if missing_group_assets:
            listed = ", ".join(missing_group_assets)
            logger.error("Missing group mapping for selected assets: %s", listed)
            return pipeline_failure(
                PipelineReasonCode.GROUP_CAPS_FAILED,
                message=f"Missing group mapping for assets: {listed}",
                context={
                    "group_caps": dict(group_caps_map),
                    "groups": dict(groups_map),
                    "missing_assets": missing_group_assets,
                    "selected_funds": list(fund_cols),
                },
            )

    base_series = pd.Series(
        {c: float(custom_weights.get(c, 0.0)) / 100.0 for c in fund_cols},
        dtype=float,
    )
    if float(base_series.sum()) <= 0:
        base_series = pd.Series(
            np.repeat(1.0 / len(fund_cols), len(fund_cols)),
            index=fund_cols,
            dtype=float,
        )
    target_total = None
    if custom_weights_input and long_only:
        base_total = float(base_series.clip(lower=0.0).sum())
        if 0 < base_total < 1.0 - 1e-10:
            target_total = base_total

    negative_assets = base_series[base_series < 0].index.tolist()
    if negative_assets:
        if weight_engine_used:
            source = f"weight engine '{weighting_scheme}'"
        elif custom_weights_input:
            source = "custom weights"
        else:
            source = "base weights"
        action = "clip negatives to zero" if long_only else "allow short allocations"
        logger.info(
            "%s produced %d negative weights; long_only=%s so pipeline will %s.",
            source,
            len(negative_assets),
            long_only,
            action,
        )

    window_cfg = dict(risk_window or {})
    try:
        window_length = int(window_cfg.get("length", len(window.in_df)))
    except (TypeError, ValueError):
        window_length = len(window.in_df)
    if window_length <= 0:
        window_length = max(len(window.in_df), 1)
    decay_mode = str(window_cfg.get("decay", "simple"))
    lambda_value = window_cfg.get("lambda", window_cfg.get("ewma_lambda", 0.94))
    try:
        ewma_lambda = float(lambda_value)
    except (TypeError, ValueError):
        ewma_lambda = 0.94
    window_spec = RiskWindow(length=window_length, decay=decay_mode, ewma_lambda=ewma_lambda)

    turnover_cap = None
    if max_turnover is not None:
        try:
            mt = float(max_turnover)
        except (TypeError, ValueError):
            mt = None
        if mt is not None and mt > 0:
            turnover_cap = mt

    effective_signal_spec = signal_spec or TrendSpec(
        window=window_spec.length,
        min_periods=None,
        lag=1,
        vol_adjust=False,
        vol_target=None,
        zscore=False,
    )
    signal_inputs = _scoped_signal_inputs()
    if not signal_inputs.empty:
        signal_frame = compute_trend_signals(signal_inputs, effective_signal_spec)
    else:
        signal_frame = pd.DataFrame(dtype=float)

    try:
        weights_series, risk_diagnostics = compute_constrained_weights(
            base_series,
            window.in_df[fund_cols],
            window=window_spec,
            target_vol=target_vol,
            periods_per_year=window.periods_per_year,
            floor_vol=min_floor if min_floor > 0 else None,
            long_only=long_only,
            max_weight=max_weight_val,
            max_active_positions=max_active_val,
            previous_weights=previous_weights,
            lambda_tc=lambda_tc,
            max_turnover=turnover_cap,
            group_caps=group_caps_map,
            groups=groups_map,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        if group_caps_map:
            logger.error(
                "Group cap constraints could not be applied: %s",
                exc,
                exc_info=True,
            )
            return pipeline_failure(
                PipelineReasonCode.GROUP_CAPS_FAILED,
                message=f"Group cap constraints could not be applied: {exc}",
                context={
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "group_caps": dict(group_caps_map),
                    "groups": dict(groups_map) if groups_map is not None else None,
                    "selected_funds": list(fund_cols),
                },
            )
        logger.warning("Risk controls failed; falling back to base weights: %s", exc, exc_info=True)
        weights_series = base_series.copy()
        asset_vol = realised_volatility(
            window.in_df[fund_cols],
            window_spec,
            periods_per_year=window.periods_per_year,
        )
        latest_vol = asset_vol.iloc[-1].reindex(fund_cols)
        latest_vol = latest_vol.ffill().bfill()
        positive = latest_vol[latest_vol > 0]
        fallback_vol = float(positive.min()) if not positive.empty else 1.0
        latest_vol = latest_vol.fillna(fallback_vol)
        if min_floor > 0:
            latest_vol = latest_vol.clip(lower=min_floor)
        if target_vol is None:
            scale_factors = pd.Series(1.0, index=fund_cols, dtype=float)
        else:
            scale_factors = (
                pd.Series(target_vol, index=fund_cols, dtype=float)
                .div(latest_vol)
                .replace([np.inf, -np.inf], 0.0)
                .fillna(0.0)
            )
        scaled_returns = window.in_df[fund_cols].mul(scale_factors, axis=1)
        portfolio_returns = scaled_returns.mul(weights_series, axis=1).sum(axis=1)
        portfolio_vol = realised_volatility(
            portfolio_returns.to_frame("portfolio"),
            window_spec,
            periods_per_year=window.periods_per_year,
        )["portfolio"]
        risk_diagnostics = RiskDiagnostics(
            asset_volatility=asset_vol,
            portfolio_volatility=portfolio_vol,
            turnover=pd.Series(dtype=float, name="turnover"),
            turnover_value=float("nan"),
            scale_factors=scale_factors,
        )

    # A volatility target below realised volatility leaves part of the portfolio
    # in cash. The weight policy renormalises to 1.0, so cap it at that exposure.
    # Scaling down cannot break an upper limit (max weight, group, turnover).
    # min_weight is a share of the invested portfolio: cash can take a position's
    # share of the total below it, as compute_constrained_weights already does.
    risk_total = getattr(risk_diagnostics, "exposure", 1.0) if long_only else 1.0

    policy_cfg = dict(weight_policy or {})
    policy_mode = str(policy_cfg.get("mode", policy_cfg.get("policy", "drop"))).lower()
    min_assets_policy = int(policy_cfg.get("min_assets", 1) or 0)

    signal_snapshot: pd.Series | None = None
    if not signal_frame.empty:
        try:
            target_index = (
                window.out_df.index[0] if len(window.out_df.index) else signal_frame.index[-1]
            )
            aligned = signal_frame.reindex(columns=fund_cols)
            if target_index in aligned.index:
                signal_snapshot = aligned.loc[target_index]
            elif not aligned.empty:
                signal_snapshot = aligned.iloc[-1]
        except Exception:  # pragma: no cover - defensive
            signal_snapshot = None

    signal_warmup = _signal_warmup_diagnostic(
        signal_inputs, signal_snapshot, fund_cols, effective_signal_spec
    )

    weights_series = (
        apply_weight_policy(
            weights_series,
            signal_snapshot,
            mode=policy_mode,
            min_assets=min_assets_policy,
            previous=previous_weights,
        )
        .reindex(fund_cols)
        .fillna(0.0)
    )

    if risk_total < 1.0 - 1e-10:
        target_total = risk_total if target_total is None else min(target_total, risk_total)

    if target_total is not None:
        raw_total = float(weights_series.sum())
        if np.isfinite(raw_total) and raw_total > target_total + 1e-10 and raw_total > 0.0:
            weights_series = weights_series * (target_total / raw_total)

    cash_weight = 0.0
    if long_only:
        total_weight = float(weights_series.sum())
        if not np.isfinite(total_weight):
            total_weight = 0.0
        if total_weight > 1.0 + 1e-10:
            weights_series = weights_series / total_weight
            total_weight = 1.0
        cash_weight = 1.0 - total_weight
        if abs(cash_weight) <= 1e-10 or cash_weight < 0.0:
            cash_weight = 0.0

    if signal_warmup is not None:
        invested_total = float(weights_series.abs().sum())
        all_cash = bool(invested_total <= 1e-12)
        outcome = (
            "Trend signals were not applied to their weights."
            if all_cash
            else f"Their weights were handled by the '{policy_mode}' weight policy."
        )
        signal_warmup["all_cash"] = all_cash
        signal_warmup["weight_policy"] = policy_mode
        signal_warmup["message"] = (
            f"{signal_warmup['message']} {outcome} Lengthen the in-sample window or "
            "lower signals.min_periods."
        )
        logger.warning(signal_warmup["message"])

    scale_factors = risk_diagnostics.scale_factors.reindex(fund_cols).fillna(0.0)

    # ``compute_constrained_weights`` owns volatility targeting by tilting
    # capital weights.  Returns remain raw here: multiplying them by the same
    # per-asset factors would apply the volatility adjustment twice.
    in_scaled = window.in_df[fund_cols] - monthly_cost
    out_scaled = window.out_df[fund_cols] - monthly_cost
    in_scaled = in_scaled.clip(lower=-1.0)
    out_scaled = out_scaled.clip(lower=-1.0)

    if warmup > 0:
        warmup_in = min(warmup, len(in_scaled))
        warmup_out = min(warmup, len(out_scaled))
        if warmup_in:
            in_scaled.iloc[:warmup_in] = 0.0
        if warmup_out:
            out_scaled.iloc[:warmup_out] = 0.0

    in_scaled = in_scaled.fillna(0.0)
    out_scaled = out_scaled.fillna(0.0)

    if risk_free_override is None:
        rf_in = window.in_df[selection.rf_col]
        rf_out = window.out_df[selection.rf_col]
    elif isinstance(risk_free_override, pd.Series):
        rf_in = risk_free_override.reindex(window.in_df.index).fillna(0.0)
        rf_out = risk_free_override.reindex(window.out_df.index).fillna(0.0)
    else:
        rf_val = float(risk_free_override)
        rf_in = pd.Series(rf_val, index=window.in_df.index, name=selection.rf_col, dtype=float)
        rf_out = pd.Series(rf_val, index=window.out_df.index, name=selection.rf_col, dtype=float)

    want_avg_corr = False
    try:
        reg = getattr(stats_cfg, "metrics_to_run", []) or []
        want_avg_corr = "AvgCorr" in reg
    except Exception:  # pragma: no cover - defensive
        want_avg_corr = False

    is_avg_corr: dict[str, float] | None = None
    os_avg_corr: dict[str, float] | None = None
    if want_avg_corr and len(fund_cols) > 1:
        try:
            is_avg_corr, os_avg_corr = avg_corr_handler(in_scaled, out_scaled, fund_cols)
        except Exception:  # pragma: no cover - defensive
            is_avg_corr = None
            os_avg_corr = None

    in_stats = _compute_stats(
        in_scaled,
        rf_in,
        periods_per_year=window.periods_per_year,
        in_sample_avg_corr=is_avg_corr,
        out_sample_avg_corr=None,
    )
    out_stats = _compute_stats(
        out_scaled,
        rf_out,
        periods_per_year=window.periods_per_year,
        in_sample_avg_corr=None,
        out_sample_avg_corr=os_avg_corr,
    )
    out_stats_raw = _compute_stats(
        window.out_df[fund_cols],
        rf_out,
        periods_per_year=window.periods_per_year,
        in_sample_avg_corr=None,
        out_sample_avg_corr=os_avg_corr,
    )

    ew_weights = np.repeat(1.0 / len(fund_cols), len(fund_cols))
    ew_w_dict = {c: w for c, w in zip(fund_cols, ew_weights)}
    in_ew = calc_portfolio_returns(ew_weights, in_scaled)
    out_ew = calc_portfolio_returns(ew_weights, out_scaled)
    out_ew_raw = calc_portfolio_returns(ew_weights, window.out_df[fund_cols])

    in_ew_stats = _compute_stats(
        pd.DataFrame({"ew": in_ew}), rf_in, periods_per_year=window.periods_per_year
    )["ew"]
    out_ew_stats = _compute_stats(
        pd.DataFrame({"ew": out_ew}), rf_out, periods_per_year=window.periods_per_year
    )["ew"]
    out_ew_stats_raw = _compute_stats(
        pd.DataFrame({"ew": out_ew_raw}), rf_out, periods_per_year=window.periods_per_year
    )["ew"]

    user_w = weights_series.to_numpy(dtype=float, copy=False)
    user_w_dict = {c: float(weights_series[c]) for c in fund_cols}

    in_user = calc_portfolio_returns(
        user_w,
        in_scaled,
        cash_weight=cash_weight,
        cash_returns=rf_in,
    )
    out_user = calc_portfolio_returns(
        user_w,
        out_scaled,
        cash_weight=cash_weight,
        cash_returns=rf_out,
    )
    out_user_raw = calc_portfolio_returns(
        user_w,
        window.out_df[fund_cols],
        cash_weight=cash_weight,
        cash_returns=rf_out,
    )

    # The published diagnostic must describe the exported user-return series,
    # after the final allocation policy and cash treatment have been applied.
    risk_diagnostics.portfolio_volatility = realised_volatility(
        out_user.to_frame("portfolio"),
        window_spec,
        periods_per_year=window.periods_per_year,
    )["portfolio"]

    turnover_value = float(risk_diagnostics.turnover_value)
    if len(window.out_df.index) > 0 and np.isfinite(turnover_value):
        first_return_date = window.out_df.index[0]
        dated_turnover = pd.Series(
            [turnover_value],
            index=pd.Index([first_return_date], name="rebalance"),
            name="turnover",
        )
        risk_diagnostics = RiskDiagnostics(
            asset_volatility=risk_diagnostics.asset_volatility,
            portfolio_volatility=risk_diagnostics.portfolio_volatility,
            turnover=dated_turnover,
            turnover_value=turnover_value,
            scale_factors=risk_diagnostics.scale_factors,
            exposure=getattr(risk_diagnostics, "exposure", 1.0),
        )

    in_user_stats = _compute_stats(
        pd.DataFrame({"user": in_user}), rf_in, periods_per_year=window.periods_per_year
    )["user"]
    out_user_stats = _compute_stats(
        pd.DataFrame({"user": out_user}), rf_out, periods_per_year=window.periods_per_year
    )["user"]
    out_user_stats_raw = _compute_stats(
        pd.DataFrame({"user": out_user_raw}), rf_out, periods_per_year=window.periods_per_year
    )["user"]

    return _ComputationStage(
        weights_series=weights_series,
        cash_weight=cash_weight,
        risk_diagnostics=risk_diagnostics,
        weight_engine_fallback=weight_engine_fallback,
        weight_engine_diagnostics=weight_engine_diagnostics,
        turnover_cap=turnover_cap,
        in_scaled=in_scaled,
        out_scaled=out_scaled,
        rf_in=rf_in,
        rf_out=rf_out,
        in_stats=in_stats,
        out_stats=out_stats,
        out_stats_raw=out_stats_raw,
        in_ew_stats=in_ew_stats,
        out_ew_stats=out_ew_stats,
        out_ew_stats_raw=out_ew_stats_raw,
        in_user_stats=in_user_stats,
        out_user_stats=out_user_stats,
        out_user_stats_raw=out_user_stats_raw,
        ew_weights=ew_w_dict,
        user_weights=user_w_dict,
        score_frame=selection.score_frame,
        weight_policy=policy_cfg,
        signal_frame=signal_frame,
        effective_signal_spec=effective_signal_spec,
        signal_warmup=signal_warmup,
    )


def _opening_turnover_series_for_export(
    risk_diagnostics: RiskDiagnostics,
    out_index: pd.Index,
) -> pd.Series:
    """Align opening-turnover diagnostics onto the out-of-sample return calendar."""
    if len(out_index) == 0:
        return pd.Series(dtype=float, name="turnover")
    turnover_raw = risk_diagnostics.turnover
    if isinstance(turnover_raw, pd.Series) and len(turnover_raw) > 0:
        return turnover_raw.reindex(out_index).fillna(0.0).astype(float).rename("turnover")
    series = pd.Series(0.0, index=out_index, name="turnover", dtype=float)
    turnover_value = float(risk_diagnostics.turnover_value)
    if np.isfinite(turnover_value):
        series.iloc[0] = turnover_value
    return series


def _assemble_analysis_output(
    preprocess: _PreprocessStage,
    window: _WindowStage,
    selection: _SelectionStage,
    computation: _ComputationStage,
    *,
    benchmarks: Mapping[str, str] | None,
    regime_cfg: Mapping[str, Any] | None,
    target_vol: float | None,
    monthly_cost: float,
    min_floor: float,
) -> PipelineResult:
    fund_cols = selection.fund_cols
    rf_col = selection.rf_col
    benchmark_stats = {}
    benchmark_ir = {}
    out_df = window.out_df
    in_df = window.in_df

    benchmarks = benchmarks or {}
    indices_list = selection.indices_list
    all_benchmarks = benchmarks if benchmarks else {}
    if indices_list:
        index_map = {idx: idx for idx in indices_list}
        index_map.update(benchmarks)
        all_benchmarks = index_map

    out_user = calc_portfolio_returns(
        computation.weights_series.to_numpy(dtype=float, copy=False),
        computation.out_scaled,
        cash_weight=computation.cash_weight,
        cash_returns=computation.rf_out,
    )
    out_user_raw = calc_portfolio_returns(
        computation.weights_series.to_numpy(dtype=float, copy=False),
        out_df[fund_cols],
        cash_weight=computation.cash_weight,
        cash_returns=computation.rf_out,
    )
    out_ew = calc_portfolio_returns(
        np.repeat(1.0 / len(fund_cols), len(fund_cols)), computation.out_scaled
    )
    out_ew_raw = calc_portfolio_returns(
        np.repeat(1.0 / len(fund_cols), len(fund_cols)), out_df[fund_cols]
    )

    for label, col in all_benchmarks.items():
        if col not in in_df.columns or col not in out_df.columns:
            continue
        benchmark_stats[label] = {
            "in_sample": _compute_stats(
                pd.DataFrame({label: in_df[col]}),
                computation.rf_in,
                periods_per_year=window.periods_per_year,
            )[label],
            "out_sample": _compute_stats(
                pd.DataFrame({label: out_df[col]}),
                computation.rf_out,
                periods_per_year=window.periods_per_year,
            )[label],
        }
        ir_series = information_ratio(
            computation.out_scaled[fund_cols], out_df[col], window.periods_per_year
        )
        ir_dict = (
            ir_series.to_dict()
            if isinstance(ir_series, pd.Series)
            else {fund_cols[0]: float(ir_series)}
        )
        try:
            ir_eq = information_ratio(out_ew_raw, out_df[col], window.periods_per_year)
            ir_usr = information_ratio(out_user_raw, out_df[col], window.periods_per_year)
            ir_dict["equal_weight"] = (
                float(ir_eq) if isinstance(ir_eq, (float, int, np.floating)) else float("nan")
            )
            ir_dict["user_weight"] = (
                float(ir_usr) if isinstance(ir_usr, (float, int, np.floating)) else float("nan")
            )
        except Exception:
            pass
        benchmark_ir[label] = ir_dict

    regime_returns_map: dict[str, pd.Series] = {
        "User": out_user.astype(float, copy=False),
        "Equal-Weight": out_ew.astype(float, copy=False),
    }
    cash_weight_series = pd.Series(
        float(computation.cash_weight),
        index=out_df.index,
        name="cash_weight",
        dtype=float,
    )
    regime_payload = build_regime_payload(
        data=preprocess.df,
        out_index=out_df.index,
        returns_map=regime_returns_map,
        risk_free=computation.rf_out,
        config=regime_cfg,
        freq_code=preprocess.freq_summary.target,
        periods_per_year=window.periods_per_year,
    )

    metadata = build_metadata(
        universe=preprocess.value_cols_all,
        selected=fund_cols,
        lookbacks={
            "in_start": window.in_start,
            "in_end": window.in_end,
            "out_start": window.out_start,
            "out_end": window.out_end,
        },
        costs={
            "monthly_cost": monthly_cost,
            "target_vol": target_vol,
            "floor_vol": min_floor if min_floor > 0 else None,
            "max_turnover": computation.turnover_cap,
        },
    )
    metadata["frequency"] = preprocess.frequency_payload
    metadata["missing_data"] = preprocess.missing_payload
    metadata["risk_free_column"] = rf_col
    metadata["indices"] = {
        "requested": selection.requested_indices,
        "accepted": selection.indices_list,
        "missing": selection.missing_indices,
    }

    turnover_for_costs = _opening_turnover_series_for_export(
        computation.risk_diagnostics,
        out_df.index,
    )

    return pipeline_success(
        {
            "selected_funds": fund_cols,
            "risk_free_column": rf_col,
            "risk_free_source": selection.rf_source,
            "periods_per_year": window.periods_per_year,
            "risk_free_in_sample": computation.rf_in,
            "risk_free_out_sample": computation.rf_out,
            "in_sample_scaled": computation.in_scaled,
            "out_sample_scaled": computation.out_scaled,
            "in_sample_stats": computation.in_stats,
            "out_sample_stats": computation.out_stats,
            "out_sample_stats_raw": computation.out_stats_raw,
            "in_ew_stats": computation.in_ew_stats,
            "out_ew_stats": computation.out_ew_stats,
            "out_ew_stats_raw": computation.out_ew_stats_raw,
            "in_user_stats": computation.in_user_stats,
            "out_user_stats": computation.out_user_stats,
            "out_user_stats_raw": computation.out_user_stats_raw,
            "portfolio_user_weight": out_user,
            "portfolio_equal_weight": out_ew,
            "portfolio_user_weight_raw": out_user_raw,
            "portfolio_equal_weight_raw": out_ew_raw,
            "ew_weights": computation.ew_weights,
            "fund_weights": computation.user_weights,
            "cash_weight": computation.cash_weight,
            "cash_weight_series": cash_weight_series,
            "benchmark_stats": benchmark_stats,
            "benchmark_ir": benchmark_ir,
            "score_frame": computation.score_frame,
            "weight_engine_fallback": computation.weight_engine_fallback,
            "weight_engine_diagnostics": computation.weight_engine_diagnostics,
            "preprocessing": preprocess.preprocess_info,
            "preprocessing_summary": preprocess.preprocess_info.get("summary"),
            "turnover": turnover_for_costs,
            "risk_diagnostics": {
                "asset_volatility": computation.risk_diagnostics.asset_volatility,
                "portfolio_volatility": computation.risk_diagnostics.portfolio_volatility,
                "turnover": computation.risk_diagnostics.turnover,
                "turnover_value": computation.risk_diagnostics.turnover_value,
                "scale_factors": computation.risk_diagnostics.scale_factors,
                "exposure": float(getattr(computation.risk_diagnostics, "exposure", 1.0)),
                "final_weights": computation.weights_series,
            },
            "signal_frame": computation.signal_frame,
            "signal_spec": computation.effective_signal_spec,
            "signal_warmup": computation.signal_warmup,
            "performance_by_regime": regime_payload.get("table", pd.DataFrame()),
            "regime_labels": regime_payload.get("labels", pd.Series(dtype="string")),
            "regime_labels_out": regime_payload.get("out_labels", pd.Series(dtype="string")),
            "regime_notes": regime_payload.get("notes", []),
            "regime_settings": regime_payload.get("settings", {}),
            "regime_summary": regime_payload.get("summary"),
            "metadata": metadata,
        }
    )
