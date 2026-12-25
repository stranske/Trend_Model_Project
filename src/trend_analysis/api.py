from __future__ import annotations

import logging
import random
import sys
import time
from collections.abc import Mapping, Sequence, Sized
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, SupportsInt, cast

import numpy as np
import pandas as pd

from analysis import Results
from trend.diagnostics import DiagnosticPayload

if TYPE_CHECKING:  # pragma: no cover - for static type checking only
    from .config.models import ConfigProtocol as ConfigType
else:  # Runtime: avoid importing typing-only names
    from typing import Any as ConfigType

from trend.validation import (
    assert_execution_lag,
    build_validation_frame,
    validate_prices_frame,
)

from .config_contract import (
    SINGLE_PERIOD_IGNORED_COST_WARNING_CODE,
    resolve_portfolio_weighting_name,
    resolve_portfolio_weighting_params,
    resolve_single_period_monthly_cost,
    single_period_ignored_cost_bps,
)
from .diagnostics import PipelineReasonCode, coerce_pipeline_result
from .llm.analysis_fleet import record_analysis_run
from .logging import log_step as _log_step  # lightweight import
from .pipeline_helpers import (
    _build_trend_spec,
    _policy_from_config,
    _resolve_sample_split,
    _resolve_target_vol,
)
from .pipeline_runner import _run_analysis_with_diagnostics
from .regimes import build_regime_payload
from .risk import periods_per_year_from_code
from .stages.portfolio import calc_portfolio_returns
from .timefreq import MONTHLY_DATE_FREQ
from .util.hash import normalise_for_json as _normalise_for_json
from .util.frequency import detect_frequency
from .util.risk_free import resolve_risk_free_settings
from .util.weights import normalize_weights
from .weights.robust_config import weight_engine_params_from_robustness

logger = logging.getLogger(__name__)


def _safe_len(obj: Any) -> int:
    """Return len(obj) when supported, otherwise zero."""

    return len(obj) if isinstance(obj, Sized) else 0


def _attach_reporting_metadata(res_dict: dict[str, Any], config: ConfigType) -> None:
    """Attach reporting-only metadata from config without affecting computation."""

    portfolio = getattr(config, "portfolio", None)
    if not isinstance(portfolio, Mapping):
        return
    ci_level = portfolio.get("ci_level")
    if ci_level is None:
        return
    if isinstance(ci_level, str) and ci_level == "":
        return
    try:
        ci_level_val = float(ci_level)
    except (TypeError, ValueError):
        return
    if ci_level_val <= 0:
        return
    metadata = res_dict.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        res_dict["metadata"] = metadata
    reporting = metadata.get("reporting")
    if not isinstance(reporting, dict):
        reporting = {}
        metadata["reporting"] = reporting
    reporting["ci_level"] = ci_level_val


@dataclass
class RunResult:
    """Container for simulation output.

    Attributes
    ----------
    metrics : pd.DataFrame
        Summary metrics table.
    details : dict[str, Any]
        Full result payload returned by the pipeline.
    seed : int
        Random seed used for reproducibility.
    environment : dict[str, Any]
        Environment metadata (python/numpy/pandas versions).
    fallback_info : dict[str, Any] | None
        Present when a requested weight engine failed and the system
        reverted to equal weights.  Includes keys: ``engine``,
        ``error_type`` and ``error``.
    """

    metrics: pd.DataFrame
    details: dict[str, Any]
    seed: int
    environment: dict[str, Any]
    fallback_info: dict[str, Any] | None = None
    analysis: Results | None = None
    portfolio: pd.Series | None = None
    weights: pd.Series | None = None
    exposures: pd.Series | None = None
    turnover: pd.Series | None = None
    costs: dict[str, float] | None = None
    metadata: dict[str, Any] | None = None
    details_sanitized: Any | None = None
    diagnostic: DiagnosticPayload | None = None
    # Multi-period specific fields
    period_results: list[dict[str, Any]] | None = None
    period_count: int = 0
    # Wall-clock timing of the pipeline dispatch (e.g. ``{"wall_ms": 12.3}``).
    # Optional/``None``-defaulted so existing positional constructors stay valid.
    timings: dict[str, float] | None = None
    # Structured warnings collected during the run (e.g. weight-engine
    # fallback, missing-data policy). Each entry carries at least a ``code``.
    warnings: list[dict[str, Any]] | None = None


def _merge_multi_period_drop_reporting(
    details: dict[str, Any],
    period_results: Sequence[Mapping[str, Any]],
) -> None:
    """Combine per-period excluded-fund rows onto the aggregated details payload."""

    from .reporting.dropped_assets import collect_dropped_asset_entries

    merged: list[dict[str, str]] = []
    seen: set[str] = set()
    existing = details.get("dropped_asset_details")
    if isinstance(existing, list):
        for item in existing:
            if isinstance(item, Mapping):
                name = str(item.get("name") or item.get("label") or "").strip()
                if name and name not in seen:
                    seen.add(name)
                    merged.append(
                        {
                            "name": name,
                            "reason": str(item.get("reason") or "missing_data_policy"),
                        }
                    )
    for period in period_results:
        for entry in collect_dropped_asset_entries(period):
            name = entry["name"]
            if name in seen:
                continue
            seen.add(name)
            merged.append(entry)
    if merged:
        details["dropped_asset_details"] = merged


def _collect_missing_data_policy_warning(
    res_dict: Mapping[str, Any],
    *,
    returns: pd.DataFrame | None,
) -> dict[str, Any] | None:
    """Build the structured missing-data policy warning when funds were excluded."""

    from .reporting.dropped_assets import collect_dropped_asset_entries

    dropped_entries = collect_dropped_asset_entries(res_dict, returns=returns)
    policy_summary: Any = None
    if returns is not None:
        try:
            policy_summary = returns.attrs.get("market_data_missing_policy_summary")
        except AttributeError:  # pragma: no cover - defensive (non-frame input)
            policy_summary = None
    if not policy_summary:
        preprocessing = res_dict.get("preprocessing")
        if isinstance(preprocessing, Mapping):
            policy_summary = preprocessing.get("summary")
            if not policy_summary:
                nested = preprocessing.get("missing_data_policy")
                if isinstance(nested, Mapping):
                    policy_summary = nested.get("summary")
    if not dropped_entries and not policy_summary:
        return None
    policy_warning: dict[str, Any] = {
        "code": "missing_data_policy",
        "summary": _normalise_for_json(policy_summary or ""),
    }
    if dropped_entries:
        policy_warning["dropped_assets"] = [entry["name"] for entry in dropped_entries]
        policy_warning["dropped"] = [_normalise_for_json(entry) for entry in dropped_entries]
    return policy_warning


def _finalize_drop_reporting(
    res_dict: dict[str, Any],
    *,
    returns: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    """Attach ``data_quality`` metadata and return structured drop warnings."""

    from .reporting.dropped_assets import attach_data_quality_reporting

    attach_data_quality_reporting(res_dict, returns=returns)
    warning = _collect_missing_data_policy_warning(res_dict, returns=returns)
    return [warning] if warning is not None else []


def _run_multi_period_simulation(
    config: ConfigType,
    returns: pd.DataFrame,
    env: dict[str, Any],
    seed: int,
) -> RunResult:
    """Execute multi-period simulation and aggregate results.

    Parameters
    ----------
    config : Config
        Configuration object with multi_period settings.
    returns : pd.DataFrame
        DataFrame of returns including a ``Date`` column.
    env : dict
        Environment metadata.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    RunResult
        Aggregated results from all periods.
    """
    from .export import combined_summary_result
    from .multi_period import run as run_multi_period
    from .multi_period.loaders import load_membership

    run_id = getattr(config, "run_id", None) or "api_multi_run"
    _log_step(run_id, "multi_period_start", "Starting multi-period simulation")

    membership_df = load_membership(config)
    membership_arg = membership_df if not membership_df.empty else None

    _dispatch_start = time.perf_counter()
    try:
        period_results = run_multi_period(config, returns, membership=membership_arg)
    except Exception as exc:
        logger.error("Multi-period simulation failed: %s", exc)
        return RunResult(
            metrics=pd.DataFrame(),
            details={"error": str(exc)},
            seed=seed,
            environment=env,
            diagnostic=DiagnosticPayload(
                reason_code="PIPELINE_MULTI_PERIOD_ERROR",
                message=f"Multi-period simulation failed: {exc}",
                context={"error": str(exc), "error_type": type(exc).__name__},
            ),
            timings={"wall_ms": (time.perf_counter() - _dispatch_start) * 1000.0},
        )
    timings: dict[str, float] = {"wall_ms": (time.perf_counter() - _dispatch_start) * 1000.0}

    if not period_results:
        logger.warning("Multi-period simulation returned no results")
        return RunResult(
            metrics=pd.DataFrame(),
            details={},
            seed=seed,
            environment=env,
            diagnostic=DiagnosticPayload(
                reason_code=PipelineReasonCode.NO_FUNDS_SELECTED.value,
                message="Multi-period simulation returned no results.",
            ),
            timings=timings,
        )

    _log_step(
        run_id,
        "multi_period_complete",
        f"Multi-period simulation complete with {len(period_results)} periods",
    )

    # Build combined turnover series from all periods
    turnover_series = _build_multi_period_turnover(period_results)

    # Build combined portfolio returns series
    portfolio_series = _build_multi_period_portfolio(period_results)
    equal_weight_series = _combine_multi_period_series(
        period_results,
        "portfolio_equal_weight",
    )
    risk_free_series = _combine_multi_period_series(
        period_results,
        "risk_free_out_sample",
    )

    # Aggregate results across all periods (may fail if period results lack keys)
    try:
        summary = combined_summary_result(period_results)
        summary = dict(summary)
    except Exception as exc:
        logger.warning("Failed to aggregate multi-period results: %s", exc)
        summary = {}

    # Build metrics DataFrame from aggregated stats
    stats_obj = summary.get("out_sample_stats")
    if isinstance(stats_obj, dict):
        stats_items = list(stats_obj.items())
    else:
        stats_items = list(getattr(stats_obj, "items", lambda: [])())

    metrics_df = pd.DataFrame()
    if stats_items:
        try:
            metrics_df = pd.DataFrame({k: vars(v) for k, v in stats_items}).T
        except Exception as exc:
            logger.warning("Failed to build metrics DataFrame: %s", exc)

    # Combine all period details into the summary
    details = dict(summary)
    details["period_results"] = period_results
    details["period_count"] = len(period_results)
    if portfolio_series is not None:
        details["portfolio_user_weight_combined"] = portfolio_series
    if equal_weight_series is not None:
        details["portfolio_equal_weight_combined"] = equal_weight_series
    if turnover_series is not None:
        details["turnover"] = turnover_series

    regime_returns: dict[str, pd.Series] = {}
    if portfolio_series is not None:
        regime_returns["User"] = portfolio_series
    if equal_weight_series is not None:
        regime_returns["Equal-Weight"] = equal_weight_series
    if regime_returns:
        data_cfg = getattr(config, "data", {}) or {}
        multi_period_cfg = getattr(config, "multi_period", {}) or {}
        frequency = str(data_cfg.get("frequency") or multi_period_cfg.get("frequency") or "M")
        period_ppy: float | None = None
        for period_result in period_results:
            candidate = period_result.get("periods_per_year")
            if isinstance(candidate, (int, float)):
                period_ppy = float(candidate)
                break
        if period_ppy is None:
            period_ppy = float(periods_per_year_from_code(frequency))
        regime_index = pd.DatetimeIndex(
            pd.to_datetime(next(iter(regime_returns.values())).index, utc=True)
        ).tz_localize(None)
        regime_data = _prepare_multi_period_regime_data(returns, regime_index)
        normalised_regime_returns = {
            name: series.set_axis(
                pd.DatetimeIndex(pd.to_datetime(series.index, utc=True)).tz_localize(None)
            )
            for name, series in regime_returns.items()
        }
        normalised_risk_free = risk_free_series
        if risk_free_series is not None:
            normalised_risk_free = risk_free_series.set_axis(
                pd.DatetimeIndex(pd.to_datetime(risk_free_series.index, utc=True)).tz_localize(None)
            )
        regime_payload = build_regime_payload(
            data=regime_data,
            out_index=regime_index,
            returns_map=normalised_regime_returns,
            risk_free=normalised_risk_free if normalised_risk_free is not None else 0.0,
            config=getattr(config, "regime", {}) or {},
            freq_code=frequency,
            periods_per_year=period_ppy,
        )
        details["performance_by_regime"] = regime_payload.get("table", pd.DataFrame())
        details["regime_labels"] = regime_payload.get("labels", pd.Series(dtype="string"))
        details["regime_labels_out"] = regime_payload.get("out_labels", pd.Series(dtype="string"))
        details["regime_notes"] = regime_payload.get("notes", [])
        details["regime_settings"] = regime_payload.get("settings", {})
        details["regime_summary"] = regime_payload.get("summary")

    # Surface a silent risk-weighting -> equal-weight fallback recorded by the
    # multi-period engine so the Results page banner fires (see
    # multi_period/engine.py and 3_Results.py).
    mp_fallback: dict[str, Any] | None = next(
        (
            res["weight_engine_fallback"]
            for res in period_results
            if isinstance(res, dict) and isinstance(res.get("weight_engine_fallback"), dict)
        ),
        None,
    )
    if mp_fallback is not None:
        logger.warning(
            "Multi-period weight engine fallback used (engine=%s, error=%s); "
            "equal weights applied.",
            mp_fallback.get("engine"),
            mp_fallback.get("error") or mp_fallback.get("error_type"),
        )

    collected_warnings: list[dict[str, Any]] = []
    if isinstance(mp_fallback, Mapping):
        collected_warnings.append(
            {
                "code": "weight_engine_fallback",
                "engine": mp_fallback.get("engine"),
                "error": mp_fallback.get("error") or mp_fallback.get("error_type"),
            }
        )
    _merge_multi_period_drop_reporting(details, period_results)
    collected_warnings.extend(_finalize_drop_reporting(details, returns=returns))

    # Build structured Results object if possible
    structured: Results | None = None
    try:
        structured = Results.from_payload(details)
    except Exception as exc:
        logger.debug("Failed to build structured Results for multi-period: %s", exc)

    rr = RunResult(
        metrics=metrics_df,
        details=details,
        seed=seed,
        environment=env,
        analysis=structured,
        turnover=turnover_series,
        portfolio=portfolio_series,
        period_results=period_results,
        period_count=len(period_results),
        timings=timings,
        fallback_info=mp_fallback,
        warnings=collected_warnings or None,
    )

    if structured is not None:
        try:
            rr.weights = structured.weights
            rr.exposures = structured.exposures
            if rr.turnover is None:
                rr.turnover = structured.turnover
            rr.costs = dict(structured.costs)
            rr.metadata = structured.metadata
        except Exception:
            pass

    return rr


def _build_multi_period_turnover(
    period_results: list[dict[str, Any]],
) -> pd.Series | None:
    """Build a combined turnover series from multi-period results."""
    turnover_data: dict[str, float] = {}

    for res in period_results:
        period = res.get("period")
        if period is None:
            continue
        # Use out-sample start date as the rebalance date
        out_start = period[2] if len(period) > 2 else None
        if out_start is None:
            continue

        # Try to extract turnover from various possible locations
        turnover_val = res.get("turnover")
        if turnover_val is None:
            risk_diag = res.get("risk_diagnostics")
            if isinstance(risk_diag, dict):
                turnover_val = risk_diag.get("turnover")

        if isinstance(turnover_val, (int, float)):
            turnover_data[out_start] = float(turnover_val)
        elif isinstance(turnover_val, pd.Series) and not turnover_val.empty:
            # Take the last turnover value from this period
            turnover_data[out_start] = float(turnover_val.iloc[-1])

    if not turnover_data:
        return None

    return pd.Series(turnover_data, name="turnover").sort_index()


def _build_multi_period_portfolio(
    period_results: list[dict[str, Any]],
) -> pd.Series | None:
    """Build combined portfolio returns from multi-period out-sample results.

    Uses the actual fund weights applied during the simulation (not equal weights)
    to compute the weighted portfolio returns for each out-of-sample period.
    """
    out_series_list: list[pd.Series] = []

    for res in period_results:
        user_series = res.get("portfolio_user_weight")
        if isinstance(user_series, pd.Series) and not user_series.empty:
            out_series_list.append(user_series.astype(float))
            continue

        out_df = res.get("out_sample_scaled")
        # Use actual fund weights (user weights) instead of equal weights
        # fund_weights contains the weights actually applied during the simulation
        fund_weights = normalize_weights(res.get("fund_weights"))
        # Fall back to ew_weights only if fund_weights is empty
        if not fund_weights:
            fund_weights = normalize_weights(res.get("ew_weights"))

        if not isinstance(out_df, pd.DataFrame) or out_df.empty:
            continue
        if not fund_weights:
            continue

        try:
            cols = list(out_df.columns)
            w = np.array([fund_weights.get(c, 0.0) for c in cols])
            cash_weight = res.get("cash_weight")
            rf_out = res.get("risk_free_out_sample")
            if isinstance(cash_weight, (int, float)) and isinstance(rf_out, pd.Series):
                port_ret = calc_portfolio_returns(
                    w,
                    out_df,
                    cash_weight=float(cash_weight),
                    cash_returns=rf_out,
                )
            else:
                port_ret = calc_portfolio_returns(w, out_df)
            out_series_list.append(port_ret)
        except Exception:
            continue

    if not out_series_list:
        return None

    combined = pd.concat(out_series_list)
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def _combine_multi_period_series(
    period_results: list[dict[str, Any]],
    key: str,
) -> pd.Series | None:
    """Combine a named out-of-sample series across multi-period results."""

    series = [
        value.astype(float)
        for result in period_results
        if isinstance((value := result.get(key)), pd.Series) and not value.empty
    ]
    if not series:
        return None

    combined = pd.concat(series)
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def _prepare_multi_period_regime_data(
    returns: pd.DataFrame,
    out_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Align regime inputs with the multi-period engine's reporting calendar."""

    prepared = returns.copy()
    prepared["Date"] = pd.to_datetime(prepared["Date"], utc=True).dt.tz_localize(None)
    prepared.sort_values("Date", inplace=True)
    prepared = prepared.groupby("Date", as_index=False, sort=True).last()

    if detect_frequency(prepared["Date"]).resampled and not detect_frequency(out_index).resampled:
        value_columns = [column for column in prepared.columns if column != "Date"]
        numeric = prepared[value_columns].apply(pd.to_numeric, errors="coerce")
        numeric.index = pd.DatetimeIndex(prepared["Date"], name="Date")
        monthly = (1 + numeric).resample(MONTHLY_DATE_FREQ).prod(min_count=1) - 1
        prepared = monthly.reset_index()

    return prepared


def _build_combined_portfolio_series(
    weights: Mapping[str, float] | None,
    in_df: pd.DataFrame | None,
    out_df: pd.DataFrame | None,
    *,
    cash_weight: float | None = None,
    rf_in: pd.Series | None = None,
    rf_out: pd.Series | None = None,
) -> pd.Series | None:
    """Build a combined in/out-sample portfolio series from weights."""
    if not isinstance(weights, Mapping) or not weights:
        return None
    if not isinstance(in_df, pd.DataFrame) or not isinstance(out_df, pd.DataFrame):
        return None
    if in_df.empty or out_df.empty:
        return None

    try:
        in_cols = list(in_df.columns)
        in_weights = np.array([weights.get(c, 0.0) for c in in_cols])
        if isinstance(cash_weight, (int, float)) and isinstance(rf_in, pd.Series):
            port_is = calc_portfolio_returns(
                in_weights,
                in_df,
                cash_weight=float(cash_weight),
                cash_returns=rf_in,
            )
        else:
            port_is = calc_portfolio_returns(in_weights, in_df)

        out_cols = list(out_df.columns)
        out_weights = np.array([weights.get(c, 0.0) for c in out_cols])
        if isinstance(cash_weight, (int, float)) and isinstance(rf_out, pd.Series):
            port_os = calc_portfolio_returns(
                out_weights,
                out_df,
                cash_weight=float(cash_weight),
                cash_returns=rf_out,
            )
        else:
            port_os = calc_portfolio_returns(out_weights, out_df)
    except Exception:
        return None

    combined = pd.concat([port_is, port_os])
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def run_simulation(config: ConfigType, returns: pd.DataFrame) -> RunResult:
    """Execute the analysis pipeline using pre-loaded returns data.

    Parameters
    ----------
    config : Config
        Configuration object controlling the run.
    returns : pd.DataFrame
        DataFrame of returns including a ``Date`` column.

    Returns
    -------
    RunResult
        Structured results with the summary metrics and detailed payload.
    """
    logger.info("run_simulation start")
    run_id = getattr(config, "run_id", None) or "api_run"
    _log_step(run_id, "api_start", "run_simulation invoked")

    seed = getattr(config, "seed", 42)
    random.seed(seed)
    np.random.seed(seed)

    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    # Check for multi-period mode and delegate if enabled
    multi_period_cfg = getattr(config, "multi_period", None)
    if multi_period_cfg is not None and isinstance(multi_period_cfg, dict):
        result = _run_multi_period_simulation(config, returns, env, seed)
        record_analysis_run(
            config=config,
            returns=returns,
            result=result,
            latency_ms=(result.timings or {}).get("wall_ms"),
        )
        return result

    portfolio_cfg = getattr(config, "portfolio", {}) or {}
    run_cfg = getattr(config, "run", {}) or {}
    # Turnover-based cost-model bps are charged only by the multi-period engine;
    # the single-period pipeline charges ``run.monthly_cost`` alone.
    ignored_cost_bps = single_period_ignored_cost_bps(portfolio_cfg)
    monthly_cost = resolve_single_period_monthly_cost(run_cfg, portfolio_cfg)

    validation_frame = validate_prices_frame(build_validation_frame(returns))

    data_settings = getattr(config, "data", {}) or {}
    risk_free_column, allow_risk_free_fallback = resolve_risk_free_settings(data_settings)
    max_lag_days = data_settings.get("max_lag_days")
    lag_limit: int | None = None
    if max_lag_days not in (None, ""):
        try:
            as_int_like = cast(SupportsInt | str, max_lag_days)
            lag_limit = int(as_int_like)
        except (TypeError, ValueError) as exc:
            raise ValueError("data.max_lag_days must be an integer") from exc

    split = config.sample_split
    metrics_list = config.metrics.get("registry")
    rf_override_enabled = bool(config.metrics.get("rf_override_enabled", False))
    rf_rate_annual = float(config.metrics.get("rf_rate_annual", 0.0) or 0.0)
    risk_free_override: float | None = None
    # Fund ranking honours the configured ``metrics.rf_rate_annual`` (converted to
    # a periodic rate) regardless of ``rf_override_enabled``. Previously the
    # ranking risk-free was 0.0 unless the override was on, so a configured annual
    # RF was silently ignored for ranking Sharpe and could change *which* funds
    # were selected versus user expectation (issue #5398 / A18). ``rf_override_enabled``
    # only controls whether the manual rate also overrides the data RF column on the
    # portfolio-stats path -- that ``risk_free_override`` wiring is left untouched.
    frequency = str(data_settings.get("frequency") or "M")
    periods_per_year = float(periods_per_year_from_code(frequency))
    rf_rate_periodic = (1.0 + rf_rate_annual) ** (1.0 / periods_per_year) - 1.0
    rf_rate_fallback = float(rf_rate_periodic)
    if rf_override_enabled:
        risk_free_override = float(rf_rate_periodic)
    stats_cfg = None
    if metrics_list:
        from .core.rank_selection import RiskStatsConfig, canonical_metric_list

        stats_cfg = RiskStatsConfig(
            metrics_to_run=canonical_metric_list(metrics_list),
            risk_free=rf_rate_fallback,
        )

    regime_cfg = getattr(config, "regime", {}) or {}
    vol_adjust_cfg = getattr(config, "vol_adjust", {}) or {}
    signals_cfg = getattr(config, "signals", None)
    if not isinstance(signals_cfg, Mapping):
        signals_cfg = None

    preprocessing_section = getattr(config, "preprocessing", {}) or {}
    missing_section = (
        preprocessing_section.get("missing_data")
        if isinstance(preprocessing_section, Mapping)
        else None
    )
    policy_spec, limit_spec = _policy_from_config(
        missing_section if isinstance(missing_section, Mapping) else None
    )

    weighting_scheme = resolve_portfolio_weighting_name(portfolio_cfg)
    robustness_cfg = config.portfolio.get("robustness")
    if not isinstance(robustness_cfg, Mapping):
        robustness_cfg = getattr(config, "robustness", None)
    weight_engine_params = weight_engine_params_from_robustness(
        weighting_scheme,
        robustness_cfg if isinstance(robustness_cfg, Mapping) else None,
    )
    weight_engine_params.update(resolve_portfolio_weighting_params(portfolio_cfg))

    if lag_limit is not None:
        as_of_candidate = (
            data_settings.get("as_of")
            or data_settings.get("as_of_date")
            or split.get("out_end")
            or split.get("in_end")
        )
        assert_execution_lag(
            validation_frame,
            as_of=as_of_candidate,
            max_lag_days=lag_limit,
        )

    _log_step(run_id, "analysis_start", "_run_analysis_with_diagnostics dispatch")
    resolved_split = _resolve_sample_split(returns, split)

    # Build signal_spec from signals_cfg and vol_adjust_cfg if present
    signal_spec = None
    if signals_cfg is not None:
        signal_spec = _build_trend_spec({"signals": signals_cfg}, vol_adjust_cfg or {})

    _dispatch_start = time.perf_counter()
    pipeline_output = _run_analysis_with_diagnostics(
        returns,
        resolved_split["in_start"],
        resolved_split["in_end"],
        resolved_split["out_start"],
        resolved_split["out_end"],
        _resolve_target_vol(vol_adjust_cfg),
        monthly_cost,
        floor_vol=vol_adjust_cfg.get("floor_vol"),
        warmup_periods=int(vol_adjust_cfg.get("warmup_periods", 0) or 0),
        selection_mode=config.portfolio.get("selection_mode", "all"),
        random_n=config.portfolio.get("random_n", 8),
        custom_weights=config.portfolio.get("custom_weights"),
        rank_kwargs=config.portfolio.get("rank"),
        manual_funds=config.portfolio.get("manual_list"),
        indices_list=config.portfolio.get("indices_list"),
        benchmarks=config.benchmarks,
        seed=seed,
        weighting_scheme=weighting_scheme,
        constraints=config.portfolio.get("constraints"),
        stats_cfg=stats_cfg,
        missing_policy=policy_spec,
        missing_limit=limit_spec,
        risk_window=vol_adjust_cfg.get("window"),
        previous_weights=config.portfolio.get("previous_weights"),
        lambda_tc=config.portfolio.get("lambda_tc"),
        max_turnover=config.portfolio.get("max_turnover"),
        signal_spec=signal_spec,
        regime_cfg=regime_cfg,
        risk_free_column=risk_free_column,
        allow_risk_free_fallback=allow_risk_free_fallback,
        risk_free_override=risk_free_override,
        weight_engine_params=weight_engine_params,
    )
    timings: dict[str, float] = {"wall_ms": (time.perf_counter() - _dispatch_start) * 1000.0}
    diag_hint = cast(DiagnosticPayload | None, getattr(pipeline_output, "diagnostic", None))
    try:
        payload, diag = coerce_pipeline_result(pipeline_output)
    except TypeError as exc:
        logger.warning(
            "Unexpected pipeline result type (%s); returning empty payload",
            exc,
        )
        diagnostic = diag_hint or DiagnosticPayload(
            reason_code="PIPELINE_UNEXPECTED_RESULT_TYPE",
            message="Analysis pipeline returned an unsupported result type.",
            context={"error": str(exc), "result_type": type(pipeline_output).__name__},
        )
        result = RunResult(pd.DataFrame(), {}, seed, env, diagnostic=diagnostic, timings=timings)
        record_analysis_run(
            config=config,
            returns=returns,
            result=result,
            latency_ms=timings.get("wall_ms"),
        )
        return result
    if payload is None:
        # Prefer NO_FUNDS_SELECTED when the input has no investable fund columns
        # (e.g. Date + RF only), even if the configured split yields an empty
        # window. This is the most actionable diagnostic for API callers.
        if diag and diag.reason_code == PipelineReasonCode.SAMPLE_WINDOW_EMPTY.value:
            date_col = str(data_settings.get("date_column", "Date") or "Date")
            excluded = {date_col}
            if risk_free_column:
                excluded.add(str(risk_free_column))
            indices_list = config.portfolio.get("indices_list")
            if isinstance(indices_list, list):
                excluded |= {str(x) for x in indices_list}
            investable_cols = [c for c in returns.columns if str(c) not in excluded]
            if not investable_cols:
                diag = DiagnosticPayload(
                    reason_code=PipelineReasonCode.NO_FUNDS_SELECTED.value,
                    message="No investable funds satisfy the selection filters.",
                    context=getattr(diag, "context", None),
                )

        if diag:
            logger.warning(
                "run_simulation produced no result (%s): %s",
                diag.reason_code,
                diag.message,
            )
        else:
            logger.warning("run_simulation produced no result (unknown reason)")
        result = RunResult(pd.DataFrame(), {}, seed, env, diagnostic=diag, timings=timings)
        record_analysis_run(
            config=config,
            returns=returns,
            result=result,
            latency_ms=timings.get("wall_ms"),
        )
        return result
    res_dict = cast(dict[str, Any], payload)
    if isinstance(res_dict, dict):
        _attach_reporting_metadata(res_dict, config)

    _log_step(run_id, "metrics_build", "Building metrics dataframe")
    stats_obj = res_dict.get("out_sample_stats")
    if isinstance(stats_obj, dict):
        stats_items = list(stats_obj.items())
    else:
        stats_items = list(getattr(stats_obj, "items", lambda: [])())
    metrics_df = pd.DataFrame({k: vars(v) for k, v in stats_items}).T
    bench_ir_obj = res_dict.get("benchmark_ir", {})
    bench_ir_items = bench_ir_obj.items() if isinstance(bench_ir_obj, dict) else []
    for label, ir_map in bench_ir_items:
        col = f"ir_{label}"
        metrics_df[col] = pd.Series(
            {k: v for k, v in ir_map.items() if k not in {"equal_weight", "user_weight"}}
        )

    # Collect structured warnings rather than only logging them, so they can be
    # surfaced in the replayable run envelope (see export/run_envelope.py).
    collected_warnings: list[dict[str, Any]] = []
    fallback_raw = res_dict.get("weight_engine_fallback")
    fallback_info: dict[str, Any] | None = fallback_raw if isinstance(fallback_raw, dict) else None
    if fallback_info:
        logger.warning(
            "Weight engine fallback used (engine=%s, safe_mode=%s, "
            "condition_number=%s, threshold=%s).",
            fallback_info.get("engine"),
            fallback_info.get("safe_mode"),
            fallback_info.get("condition_number"),
            fallback_info.get("condition_threshold"),
        )
        collected_warnings.append(
            {
                "code": "weight_engine_fallback",
                "engine": fallback_info.get("engine"),
                "safe_mode": fallback_info.get("safe_mode"),
                "condition_number": fallback_info.get("condition_number"),
                "condition_threshold": fallback_info.get("condition_threshold"),
            }
        )
    signal_warmup = res_dict.get("signal_warmup")
    if isinstance(signal_warmup, Mapping):
        collected_warnings.append(_normalise_for_json(dict(signal_warmup)))
    collected_warnings.extend(_finalize_drop_reporting(res_dict, returns=returns))
    if ignored_cost_bps:
        collected_warnings.append(
            {
                "code": SINGLE_PERIOD_IGNORED_COST_WARNING_CODE,
                "ignored": dict(ignored_cost_bps),
                "charged_monthly_cost": float(monthly_cost),
            }
        )
    # Granular logging (best-effort; keys may vary by configuration)
    try:  # pragma: no cover - observational logging
        if res_dict.get("selected_funds") is not None:
            _log_step(
                run_id,
                "selection",
                "Funds selected",
                count=_safe_len(res_dict.get("selected_funds")),
            )
            if res_dict.get("weights_user_weight") is not None:
                _log_step(
                    run_id,
                    "weighting",
                    "User weighting applied",
                    n=_safe_len(res_dict.get("weights_user_weight")),
                )
            elif res_dict.get("weights_equal_weight") is not None:
                _log_step(
                    run_id,
                    "weighting",
                    "Equal weighting applied",
                    n=_safe_len(res_dict.get("weights_equal_weight")),
                )
            else:
                # Fallback: approximate number of assets from selected funds
                sel = res_dict.get("selected_funds")
                _log_step(
                    run_id,
                    "weighting",
                    "Implicit equal weighting (no explicit weights recorded)",
                    n=_safe_len(sel),
                )
        if res_dict.get("benchmark_ir") is not None:
            _log_step(
                run_id,
                "benchmarks",
                "Benchmark IR computed",
                n=_safe_len(res_dict.get("benchmark_ir")),
            )
    except Exception:
        pass
    logger.info("run_simulation end")
    _log_step(run_id, "api_end", "run_simulation complete", fallback=bool(fallback_info))
    # Construct portfolio series for bundle export (equal-weight baseline)
    try:
        in_scaled = res_dict.get("in_sample_scaled")
        out_scaled = res_dict.get("out_sample_scaled")
        ew_weights = res_dict.get("ew_weights")
        ew_weights_map = (
            cast(Mapping[str, float], ew_weights) if isinstance(ew_weights, Mapping) else None
        )
        portfolio_series = _build_combined_portfolio_series(
            ew_weights_map,
            in_scaled,
            out_scaled,
            cash_weight=res_dict.get("cash_weight"),
            rf_in=res_dict.get("risk_free_in_sample"),
            rf_out=res_dict.get("risk_free_out_sample"),
        )
        if portfolio_series is not None:
            res_dict["portfolio_equal_weight_combined"] = portfolio_series

        fund_weights = res_dict.get("fund_weights")
        fund_weights_map = (
            cast(Mapping[str, float], fund_weights) if isinstance(fund_weights, Mapping) else None
        )
        user_series = _build_combined_portfolio_series(
            fund_weights_map,
            in_scaled,
            out_scaled,
            cash_weight=res_dict.get("cash_weight"),
            rf_in=res_dict.get("risk_free_in_sample"),
            rf_out=res_dict.get("risk_free_out_sample"),
        )
        if user_series is not None:
            res_dict["portfolio_user_weight_combined"] = user_series
    except (
        KeyError,
        AttributeError,
        TypeError,
        IndexError,
    ):  # pragma: no cover - defensive
        pass

    structured: Results | None = None
    try:
        structured = Results.from_payload(res_dict)
    except Exception as exc:  # pragma: no cover - defensive capture
        logger.debug("Failed to build structured Results payload: %s", exc)

    rr = RunResult(
        metrics=metrics_df,
        details=res_dict,
        seed=seed,
        environment=env,
        fallback_info=fallback_info,
        analysis=structured,
        diagnostic=diag,
        timings=timings,
        warnings=collected_warnings,
    )

    if structured is not None:
        try:
            rr.portfolio = structured.returns
            rr.weights = structured.weights
            rr.exposures = structured.exposures
            rr.turnover = structured.turnover
            rr.costs = dict(structured.costs)
            rr.metadata = structured.metadata
        except Exception:  # pragma: no cover - defensive attribute binding
            pass
    # Ensure details dict is JSON-friendly (no Timestamp / non-primitive keys)
    try:  # pragma: no cover - lightweight sanitation (non-destructive)
        from pandas import DataFrame as _DataFrame
        from pandas import Series as _Series

        def _stringify_key(value: Any) -> str | int | float | bool | None:
            """Return a JSON-friendly representation of ``value``."""

            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            if isinstance(value, tuple):
                parts = [_stringify_key(part) for part in value]
                return " / ".join(str(part) for part in parts)
            try:
                iso = getattr(value, "isoformat")
            except AttributeError:
                pass
            else:
                try:
                    return str(iso())
                except Exception:  # pragma: no cover - defensive
                    return str(value)
            return str(value)

        def _sanitize_keys(obj: Any) -> Any:
            if isinstance(obj, _Series):
                return {_stringify_key(i): _sanitize_keys(v) for i, v in obj.items()}
            if isinstance(obj, _DataFrame):
                sanitized: dict[str | int | float | bool | None, Any] = {}
                for col in obj.columns:
                    sanitized[_stringify_key(col)] = _sanitize_keys(obj[col])
                return sanitized
            if isinstance(obj, dict):
                new: dict[str | int | float | bool | None, Any] = {}
                for k, v in obj.items():
                    new[_stringify_key(k)] = _sanitize_keys(v)
                return new
            if isinstance(obj, (list, tuple)):
                return [_sanitize_keys(x) for x in obj]
            return obj

        # Store a parallel sanitized view for hashing/export without mutating original
        rr.details_sanitized = _sanitize_keys(rr.details)
    except Exception:  # pragma: no cover
        pass
    record_analysis_run(
        config=config,
        returns=returns,
        result=rr,
        latency_ms=timings.get("wall_ms"),
    )
    return rr
