"""Vectorised multi-period back‑testing engine.

Adds support for a threshold-hold policy with Bayesian weighting in the
multi-period run path. When ``cfg.portfolio.policy == 'threshold_hold'`` we:

1) Build in-sample score frames for each period (covering the full candidate
    universe that has complete data in both IS/OOS windows).
2) Seed holdings using a simple rank selector (top-N) on the configured
    metric for the first period.
3) For subsequent periods, update holdings via :class:`Rebalancer` triggers
    using the score-frame z-scores (keep until soft/hard exits, add on entries).
4) Apply the configured Bayesian weighting scheme to the surviving holdings.
5) Delegate to the canonical pipeline runner in manual mode with the holdings and weights
    to compute scaled returns and all summary statistics, preserving the
    existing result schema expected by exporters/tests.
"""

# mypy: ignore-errors

from __future__ import annotations

import hashlib
import inspect
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Protocol, cast

import numpy as np
import pandas as pd

from trend.config_schema import CoreConfigError
from trend.diagnostics import DiagnosticResult

from .._typing import FloatArray
from ..cash_policy import CashPolicy
from ..config_contract import (
    SUPPORTED_PORTFOLIO_WEIGHTING_NAMES,
    resolve_portfolio_weighting_name,
)
from ..config_contract import (
    resolve_pipeline_monthly_cost as _shared_resolve_pipeline_monthly_cost,
)
from ..config_contract import (
    resolve_portfolio_cost_bps as _shared_resolve_portfolio_cost_bps,
)
from ..constants import NUMERICAL_TOLERANCE_HIGH
from ..core.rank_selection import (
    ASCENDING_METRICS,
    normalize_metric_scores,
    ranking_sort_ascending,
)
from ..data import load_csv
from ..diagnostics import coerce_pipeline_result
from ..metrics.turnover import linear_turnover_cost
from ..pipeline_helpers import (
    _build_trend_spec,
    _resolve_target_vol,
    _resolve_turnover_cap_from_parsed,
    parse_regime_turnover_caps,
)
from ..pipeline_runner import _run_analysis_with_diagnostics
from ..portfolio import apply_weight_policy
from ..rebalancing import apply_rebalancing_strategies
from ..regimes import compute_regimes, normalise_settings
from ..risk import RiskWindow, periods_per_year_from_code, realised_volatility
from ..schedules import get_rebalance_dates
from ..stages.portfolio import _compute_stats
from ..stages.preprocessing import (
    WINSORISE_ATTR,
    _apply_winsorise_causal_windows,
    _resolve_winsorise_settings,
)
from ..stages.selection import _resolve_risk_free_column
from ..timefreq import MONTHLY_DATE_FREQ
from ..universe import (
    MembershipTable,
    MembershipWindow,
    apply_membership_windows,
)
from ..util.frequency import detect_frequency
from ..util.missing import apply_missing_policy
from ..util.risk_free import RISK_FREE_FALLBACK_ALIASES, resolve_risk_free_settings
from ..util.weights import normalize_weights
from ..weighting import (
    AdaptiveBayesWeighting,
    BaseWeighting,
    EqualWeight,
    ScorePropBayesian,
    ScorePropSimple,
)
from ..weights.robust_config import weight_engine_params_from_robustness
from .loaders import load_benchmarks, load_membership, load_prices
from .replacer import Rebalancer
from .scheduler import generate_periods

# Multi-period results are heterogeneous mappings assembled by this engine.
MultiPeriodPeriodResult = Dict[str, Any]


def _stable_period_seed(base_seed: int, *parts: object, modulo: int = 10000) -> int:
    period_key = "|".join(str(part) for part in parts)
    digest = hashlib.blake2b(period_key.encode("utf-8"), digest_size=8).digest()
    return abs(int(base_seed)) + (int.from_bytes(digest, "big") % modulo)


def _seed_or_default(seed: Any, default: int = 42) -> int:
    return default if seed is None else int(seed)


def _canonical_benchmark_columns(
    benchmarks: Any,
    *,
    available_columns: Iterable[Any] | None = None,
) -> tuple[str, ...]:
    """Return columns from the canonical ``label -> column`` benchmark map.

    When frame columns are available, fail closed if the key resolves to a
    column but its value does not. Reject the retired ``column -> label``
    orientation; accepting it would leave the benchmark investable.
    """

    if not isinstance(benchmarks, Mapping):
        return ()
    if available_columns is None:
        return tuple(str(value) for value in benchmarks.values())
    column_lookup = {str(column).strip().lower(): str(column) for column in available_columns}
    resolved: list[str] = []
    for label, column in benchmarks.items():
        label_key = str(label).strip().lower()
        column_key = str(column).strip().lower()
        resolved_column = column_lookup.get(column_key)
        if resolved_column is None and label_key in column_lookup:
            raise ValueError(
                "benchmarks uses the unsupported retired column-to-label mapping orientation; "
                "use benchmark label -> data column"
            )
        resolved.append(resolved_column or str(column))
    return tuple(resolved)


SHIFT_DETECTION_MAX_STEPS_DEFAULT = 10
_DEFAULT_LOAD_CSV = load_csv

logger = logging.getLogger(__name__)


def _call_pipeline_with_diag(*args: Any, **kwargs: Any) -> DiagnosticResult[dict[str, Any] | None]:
    """Execute the canonical diagnostics-aware pipeline and normalise its result."""

    payload, diag = coerce_pipeline_result(_run_analysis_with_diagnostics(*args, **kwargs))
    if payload is None:
        return DiagnosticResult(
            value=None,
            diagnostic=diag,
        )
    return DiagnosticResult(
        value=dict(payload),
        diagnostic=diag,
    )


def _coerce_previous_weights(
    weights: Mapping[str, float] | pd.Series | None,
) -> dict[str, float] | None:
    normalized = normalize_weights(weights)
    if not normalized:
        return None
    return normalized


_SCORE_WEIGHTING_NAMES = {
    "score_prop",
    "score_prop_simple",
    "score",
}
_BAYES_WEIGHTING_NAMES = {
    "score_prop_bayes",
    "bayes",
    "score_bayes",
}
_ADAPTIVE_BAYES_WEIGHTING_NAMES = {
    "adaptive_bayes",
    "adaptive",
}
_RISK_WEIGHTING_NAMES = {
    "risk_parity",
    "hrp",
    "erc",
    "robust_mv",
    "robust_mean_variance",
    "robust_risk_parity",
}
_SUPPORTED_WEIGHTING_NAMES = SUPPORTED_PORTFOLIO_WEIGHTING_NAMES


def _resolve_portfolio_weighting(
    portfolio_cfg: Mapping[str, Any],
) -> tuple[BaseWeighting, bool, Any, dict[str, Any] | None, str]:
    """Resolve portfolio weighting from the canonical nested config."""

    raw_weighting = portfolio_cfg.get("weighting")
    if raw_weighting is None:
        raw_weighting = {}
    if not isinstance(raw_weighting, Mapping):
        raise ValueError("portfolio.weighting must be a mapping")
    w_cfg = cast(Mapping[str, Any], raw_weighting)
    raw_params = w_cfg.get("params")
    if raw_params is None:
        raw_params = {}
    if not isinstance(raw_params, Mapping):
        raise ValueError("portfolio.weighting.params must be a mapping")
    w_params = cast(Mapping[str, Any], raw_params)
    weighting_name = resolve_portfolio_weighting_name(portfolio_cfg)

    w_column = cast(str, w_params.get("column", "Sharpe"))
    # ``custom`` is a non-plugin mode: the explicit ``portfolio.custom_weights``
    # mapping is passed to the pipeline separately and takes precedence there.
    if weighting_name in {"equal", "custom"}:
        return EqualWeight(), False, None, None, weighting_name
    if weighting_name in _SCORE_WEIGHTING_NAMES:
        return ScorePropSimple(column=w_column), False, None, None, weighting_name
    if weighting_name in _BAYES_WEIGHTING_NAMES:
        return (
            ScorePropBayesian(
                column=w_column,
                shrink_tau=float(w_params.get("shrink_tau", 0.25)),
            ),
            False,
            None,
            None,
            weighting_name,
        )
    if weighting_name in _ADAPTIVE_BAYES_WEIGHTING_NAMES:
        return (
            AdaptiveBayesWeighting(
                half_life=int(w_params.get("half_life", 90)),
                obs_sigma=float(w_params.get("obs_sigma", 0.25)),
                max_w=w_params.get("max_w"),
                prior_mean=w_params.get("prior_mean", "equal"),
                prior_tau=float(w_params.get("prior_tau", 1.0)),
            ),
            False,
            None,
            None,
            weighting_name,
        )

    from ..plugins import create_weight_engine, weight_engine_registry

    registered_weighting_names = set(weight_engine_registry.available())
    if weighting_name not in registered_weighting_names:
        allowed = ", ".join(sorted(_SUPPORTED_WEIGHTING_NAMES | registered_weighting_names))
        raise ValueError(
            f"Unknown portfolio weighting scheme {weighting_name!r}. "
            f"Supported values: {allowed}."
        )

    try:
        robustness_cfg = portfolio_cfg.get("robustness")
        weight_engine_params = weight_engine_params_from_robustness(
            weighting_name,
            robustness_cfg if isinstance(robustness_cfg, Mapping) else None,
        )
        weight_engine_params.update(w_params)
        return (
            EqualWeight(),
            True,
            create_weight_engine(weighting_name, **weight_engine_params),
            None,
            weighting_name,
        )
    except Exception as exc:
        fallback = {
            "engine": weighting_name,
            "error_type": exc.__class__.__name__,
            "error": str(exc) or exc.__class__.__name__,
        }
        logger.warning(
            "Risk-weighting engine %r failed to construct (%s); falling back "
            "to equal weight for this multi-period run.",
            weighting_name,
            exc,
        )
        return EqualWeight(), False, None, fallback, weighting_name


def _configured_custom_weighting(
    portfolio_cfg: Mapping[str, Any], holdings: list[str]
) -> pd.DataFrame:
    """Return configured custom weights aligned to the current holdings."""

    configured = portfolio_cfg.get("custom_weights")
    if not isinstance(configured, Mapping) or not configured:
        raise ValueError("portfolio.weighting.name 'custom' requires portfolio.custom_weights")

    values: dict[str, float] = {}
    for holding in holdings:
        try:
            value = float(configured.get(holding, 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"portfolio.custom_weights.{holding} must be numeric") from exc
        if not np.isfinite(value):
            raise ValueError(f"portfolio.custom_weights.{holding} must be finite")
        values[holding] = value

    weights = pd.Series(values, dtype=float)
    total = float(weights.sum())
    if total <= NUMERICAL_TOLERANCE_HIGH:
        raise ValueError(
            "portfolio.custom_weights must assign positive total weight to selected holdings"
        )
    return pd.DataFrame({"weight": weights / total}, index=weights.index)


def _portfolio_weighting_config(cfg: Any) -> dict[str, Any]:
    """Return weighting config while preserving the declared root robustness contract."""

    portfolio_cfg = dict(cast(Mapping[str, Any], cfg.portfolio))
    if not isinstance(portfolio_cfg.get("robustness"), Mapping):
        # Retained current contract: Config.robustness is a declared public
        # section. Keep it functional until the declaration and all external
        # callers can migrate together.
        root_robustness = getattr(cfg, "robustness", None)
        if isinstance(root_robustness, Mapping):
            portfolio_cfg["robustness"] = root_robustness
    return portfolio_cfg


def _get_missing_policy_settings(
    data_settings: Mapping[str, Any] | None,
) -> tuple[Any, Any]:
    """Return the canonical missing-data policy and limit settings."""

    if not data_settings:
        return None, None
    missing_policy_cfg = data_settings.get("missing_policy")
    missing_limit_cfg = data_settings.get("missing_limit")
    return missing_policy_cfg, missing_limit_cfg


def _mapping_or_attr_get(source: Any, key: str, default: Any = None) -> Any:
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _resolve_portfolio_cost_bps(
    portfolio_cfg: Mapping[str, Any],
) -> tuple[float, float]:
    """Resolve canonical turnover-cost inputs for the multi-period engine."""
    return _shared_resolve_portfolio_cost_bps(portfolio_cfg)


def _resolve_pipeline_monthly_cost(
    run_cfg: Mapping[str, Any],
    portfolio_cfg: Mapping[str, Any],
) -> float:
    """Return decimal per-period cost for delegated non-threshold analysis.

    Multi-period runs keep the bps-to-monthly equivalence; single-period runs
    use ``resolve_single_period_monthly_cost`` instead.
    """

    return _shared_resolve_pipeline_monthly_cost(run_cfg, portfolio_cfg, allow_bps_monthly=True)


def _period_turnover_cost(
    turnover: float,
    *,
    tc_bps: float,
    slippage_bps: float,
) -> float:
    """Return the multi-period engine's linear turnover cost."""
    return float(linear_turnover_cost(turnover, tc_bps + slippage_bps))


_resolve_risk_free_settings = resolve_risk_free_settings


@dataclass
class _PeriodSetup:
    period_ts: pd.Timestamp
    in_df: pd.DataFrame
    out_df: pd.DataFrame
    fund_cols: list[str]


@dataclass
class _ThresholdHoldPeriodInput:
    """Explicit inputs for one threshold-hold period's setup phase."""

    pt: Any
    cooldown_periods: int
    cooldown_book: dict[str, int]
    valid_universe: Callable[..., tuple[pd.DataFrame, pd.DataFrame, list[str], str | None]]
    df: pd.DataFrame
    missing_policy_diagnostic: Mapping[str, Any]


@dataclass
class _ThresholdHoldPreparedPeriod:
    """Prepared data or an alignment-preserving empty-universe result."""

    period_ts: pd.Timestamp
    in_df: pd.DataFrame
    out_df: pd.DataFrame
    fund_cols: list[str]
    placeholder: MultiPeriodPeriodResult | None = None


def _setup_period(
    pt: Any,
    *,
    cooldown_periods: int,
    cooldown_book: dict[str, int],
    valid_universe: Callable[..., tuple[pd.DataFrame, pd.DataFrame, list[str], str | None]],
    df: pd.DataFrame,
) -> _PeriodSetup:
    """Prepare per-period date, cooldown, and universe state."""

    period_ts = pd.to_datetime(pt.out_end)

    if cooldown_periods > 0 and cooldown_book:
        for key in list(cooldown_book.keys()):
            remaining = int(cooldown_book.get(key, 0)) - 1
            if remaining <= 0:
                cooldown_book.pop(key, None)
            else:
                cooldown_book[key] = remaining

    in_df, out_df, fund_cols, _rf_col = valid_universe(
        df,
        pt.in_start[:7],
        pt.in_end[:7],
        pt.out_start[:7],
        pt.out_end[:7],
        # For threshold_hold, include all funds with valid in-sample data
        # in the score frame so they can be considered for hiring. The
        # out-of-sample check is applied later when deciding actual holdings.
        require_out_sample=False,
    )
    return _PeriodSetup(
        period_ts=period_ts,
        in_df=in_df,
        out_df=out_df,
        fund_cols=fund_cols,
    )


def _prepare_threshold_hold_period(
    inputs: _ThresholdHoldPeriodInput,
) -> _ThresholdHoldPreparedPeriod:
    """Set up one period and preserve an explicit result for an empty universe."""

    period_setup = _setup_period(
        inputs.pt,
        cooldown_periods=inputs.cooldown_periods,
        cooldown_book=inputs.cooldown_book,
        valid_universe=inputs.valid_universe,
        df=inputs.df,
    )
    fund_cols = period_setup.fund_cols
    if (
        fund_cols
        and isinstance(period_setup.out_df, pd.DataFrame)
        and not period_setup.out_df.empty
    ):
        holdable_cols = [
            column
            for column in fund_cols
            if column in period_setup.out_df.columns and period_setup.out_df[column].notna().any()
        ]
        if not holdable_cols:
            fund_cols = []

    if fund_cols:
        return _ThresholdHoldPreparedPeriod(
            period_ts=period_setup.period_ts,
            in_df=period_setup.in_df,
            out_df=period_setup.out_df,
            fund_cols=fund_cols,
        )

    empty_metrics = None
    placeholder = cast(
        MultiPeriodPeriodResult,
        {
            "period": (
                inputs.pt.in_start,
                inputs.pt.in_end,
                inputs.pt.out_start,
                inputs.pt.out_end,
            ),
            "selected_funds": [],
            "in_sample_scaled": pd.DataFrame(),
            "out_sample_scaled": pd.DataFrame(),
            "in_sample_stats": {},
            "out_sample_stats": {},
            "out_sample_stats_raw": {},
            "in_ew_stats": empty_metrics,
            "out_ew_stats": empty_metrics,
            "out_ew_stats_raw": empty_metrics,
            "in_user_stats": empty_metrics,
            "out_user_stats": empty_metrics,
            "out_user_stats_raw": empty_metrics,
            "ew_weights": {},
            "fund_weights": {},
            "benchmark_stats": {},
            "benchmark_ir": {},
            "score_frame": pd.DataFrame(),
            "weight_engine_fallback": None,
            "manager_changes": [],
            "turnover": 0.0,
            "transaction_cost": 0.0,
            "missing_policy_diagnostic": dict(inputs.missing_policy_diagnostic),
        },
    )
    return _ThresholdHoldPreparedPeriod(
        period_ts=period_setup.period_ts,
        in_df=period_setup.in_df,
        out_df=period_setup.out_df,
        fund_cols=[],
        placeholder=placeholder,
    )


@dataclass
class _PeriodWeights:
    weights_df: pd.DataFrame
    raw_weight_series: pd.Series
    weight_series: pd.Series


@dataclass
class _TurnoverCostApplication:
    final_weights: pd.Series
    manual_funds: list[str]
    custom_weights: dict[str, float]


@dataclass
class _PeriodResultAssembly:
    result: dict[str, Any]
    holdings_tenure: dict[str, int]
    prev_final_weights: pd.Series
    prev_weights: pd.Series


def _weight_period(
    *,
    score_frame: pd.DataFrame,
    holdings: list[str],
    period_ts: pd.Timestamp,
    returns_window: pd.DataFrame | None,
    metric: str,
    min_weight: float,
    compute_weights: Callable[
        [pd.DataFrame, list[str], pd.Timestamp, pd.DataFrame | None],
        pd.DataFrame,
    ],
    apply_policy_to_weights_fn: Callable[[pd.DataFrame, pd.Series | None], pd.Series],
    ensure_holdings_weights_fn: Callable[..., pd.Series],
) -> _PeriodWeights:
    """Compute and policy-normalize per-period portfolio weights."""

    weights_df = compute_weights(score_frame, holdings, period_ts, returns_window)
    raw_weight_series = _as_weight_series(weights_df)
    signal_slice = score_frame.loc[holdings, metric] if metric in score_frame.columns else None
    weight_series = apply_policy_to_weights_fn(weights_df, signal_slice)
    weight_series = ensure_holdings_weights_fn(
        weight_series,
        holdings,
        min_weight=min_weight,
    )
    return _PeriodWeights(
        weights_df=weight_series.to_frame("weight"),
        raw_weight_series=raw_weight_series,
        weight_series=weight_series.astype(float),
    )


def _apply_turnover_and_cost(
    *,
    bounded_weights: pd.Series,
    prev_final_weights: pd.Series | None,
    lambda_tc: float,
    min_w_bound: float,
    max_w_bound: float,
    forced_exits: set[str],
    min_funds: int,
    holdings: list[str],
    in_df: pd.DataFrame,
    max_turnover_cfg: Any,
    regime_settings: Any,
    benchmarks_cfg: Mapping[str, Any] | None,
    regime_frequency: str,
    regime_ppy: float,
    max_active_positions: int | None,
    min_tenure_guard: set[str],
    manual_holdings: list[str],
) -> _TurnoverCostApplication:
    """Apply turnover penalty/cap controls and build manual pipeline weights."""

    target_w = bounded_weights.copy()
    if prev_final_weights is None:
        last_aligned = pd.Series(0.0, index=target_w.index)
    else:
        union_ix = prev_final_weights.index.union(target_w.index)
        last_aligned = prev_final_weights.reindex(union_ix, fill_value=0.0)
        target_w = target_w.reindex(union_ix, fill_value=0.0)

    if (
        lambda_tc > NUMERICAL_TOLERANCE_HIGH
        and prev_final_weights is not None
        and float(last_aligned.abs().sum()) > NUMERICAL_TOLERANCE_HIGH
    ):
        target_w = _apply_turnover_penalty(
            target_w, last_aligned, lambda_tc, min_w_bound, max_w_bound
        )

    # Forced exits must not be diluted by turnover-penalty shrinkage.
    # Ensure any holdings flagged for z_exit/z_exit_hard are targeted to 0.
    if forced_exits:
        for mgr in forced_exits:
            if mgr in target_w.index:
                target_w.loc[mgr] = 0.0
        target_w = _apply_weight_bounds(target_w, min_w_bound, max_w_bound)

    # Trim active positions before turnover-cap scaling so post-cap rescaling cannot
    # restore turnover above the configured ceiling.
    target_w = _apply_weight_bounds(target_w, min_w_bound, max_w_bound)
    pre_trim_w = target_w.copy()
    target_w = _enforce_max_active_positions(
        target_w, max_active_positions, protected=min_tenure_guard
    )
    # Names the max-active trim just targeted to zero. The turnover cap is allowed to
    # METER their exit across periods; the min_weight floor is not allowed to REVERSE
    # it. Without this set the post-cap bounds pass floors each one back up to
    # min_weight every period, so the trim never completes and "deferred by a period"
    # silently becomes "never". (#6003)
    trim_exits = {
        str(ix)
        for ix in target_w.index
        if abs(float(target_w.loc[ix])) <= NUMERICAL_TOLERANCE_HIGH
        and abs(float(pre_trim_w.loc[ix])) > NUMERICAL_TOLERANCE_HIGH
    }

    desired_trades = target_w - last_aligned
    desired_turnover = float(desired_trades.abs().sum())
    final_w = target_w.copy()
    mandatory_entries: set[object] = set()
    if min_funds > 0 and holdings:
        desired_holdings_set = {str(h) for h in holdings}
        mandatory_entries = {
            ix
            for ix in desired_trades.index
            if str(ix) in desired_holdings_set
            and abs(last_aligned.loc[ix]) <= NUMERICAL_TOLERANCE_HIGH
            and abs(target_w.loc[ix]) > NUMERICAL_TOLERANCE_HIGH
        }
    max_turnover_cap = _resolve_max_turnover_cap(
        in_df,
        max_turnover_cfg=max_turnover_cfg,
        regime_settings=regime_settings,
        benchmarks_cfg=benchmarks_cfg,
        regime_frequency=regime_frequency,
        regime_ppy=regime_ppy,
    )
    if desired_turnover > max_turnover_cap + NUMERICAL_TOLERANCE_HIGH:
        # Respect turnover cap, but prioritise forced exits (soft/hard z exits).
        # This prevents below-threshold holdings from lingering indefinitely
        # solely because turnover is capped.
        forced_ix = [
            ix for ix in desired_trades.index if str(ix) in forced_exits or ix in mandatory_entries
        ]
        mandatory = desired_trades.copy()
        if forced_ix:
            # Keep only forced exit trades in mandatory bucket
            mandatory.loc[[ix for ix in mandatory.index if ix not in forced_ix]] = 0.0
        else:
            mandatory[:] = 0.0

        mandatory_turnover = float(mandatory.abs().sum())
        optional = desired_trades - mandatory
        optional_turnover = float(optional.abs().sum())

        if mandatory_turnover >= max_turnover_cap - NUMERICAL_TOLERANCE_HIGH:
            # Forced exits alone consume (or exceed) the cap; execute forced exits
            # and skip all other trades.
            final_w = last_aligned + mandatory
        else:
            remaining_turnover = max_turnover_cap - mandatory_turnover
            scale = remaining_turnover / optional_turnover if optional_turnover > 0 else 0.0
            scale = max(0.0, min(1.0, scale))
            final_w = last_aligned + mandatory + optional * scale
    # Ensure bounds remain satisfied after turnover-cap scaling.
    final_w = _apply_weight_bounds(final_w, min_w_bound, max_w_bound, exiting=trim_exits)

    # Prepare custom weights mapping in percent for the canonical pipeline runner.
    # We keep the internal turnover-cap/bounds logic here, but reconcile the
    # change log against the *actual* weights returned by the pipeline.
    eps = 1e-12
    final_w = final_w[final_w.abs() > eps]
    if not final_w.empty:
        total = float(final_w.sum())
        # Preserve infeasible bound outcomes:
        # - total > 1.0: min_weight floors too large
        # - total < 1.0: max_weight caps too tight
        # Only renormalise when the weights already sum (approximately) to 1.
        if total > eps and abs(total - 1.0) <= 1e-8:
            final_w = final_w / total
    # Only pass the selected holdings (if still present after filtering).
    manual_funds = [str(h) for h in manual_holdings if h in final_w.index]
    custom = {str(k): float(v) * 100.0 for k, v in final_w.items()}

    return _TurnoverCostApplication(
        final_weights=final_w,
        manual_funds=manual_funds,
        custom_weights=custom,
    )


def _coerce_export_turnover_scalar(result: Mapping[str, Any]) -> None:
    """Preserve scalar ``turnover`` on multi-period period payloads for export."""

    turnover_payload = result.get("turnover")
    if not isinstance(turnover_payload, pd.Series):
        return
    scalar_turnover: float | None = None
    risk_diag = result.get("risk_diagnostics")
    if isinstance(risk_diag, Mapping):
        turnover_value = risk_diag.get("turnover_value")
        if isinstance(turnover_value, (int, float, np.floating)):
            candidate = float(turnover_value)
            if np.isfinite(candidate):
                scalar_turnover = candidate
    if scalar_turnover is None:
        numeric = pd.to_numeric(turnover_payload, errors="coerce").fillna(0.0)
        scalar_turnover = float(numeric.max()) if not numeric.empty else 0.0
    cast(dict[str, Any], result)["turnover"] = scalar_turnover


def _risk_exposure_from_payload(res_dict: Mapping[str, Any]) -> float:
    """Return volatility-target exposure from a pipeline period payload."""

    risk_diag = res_dict.get("risk_diagnostics")
    if not isinstance(risk_diag, Mapping):
        return 1.0
    raw = risk_diag.get("exposure", 1.0)
    if isinstance(raw, (int, float, np.floating)):
        candidate = float(raw)
        if np.isfinite(candidate):
            return float(np.clip(candidate, 0.0, 1.0))
    return 1.0


def _patch_signal_warmup_intended_weight_fallback(
    res_dict: dict[str, Any], effective_w: pd.Series, *, eps: float
) -> None:
    """Align warmup diagnostics when published weights use the MP fallback."""

    warmup = res_dict.get("signal_warmup")
    if not isinstance(warmup, Mapping):
        return
    invested = float(effective_w.abs().sum())
    if invested <= eps:
        return
    patched = dict(warmup)
    patched["all_cash"] = False
    outcome = (
        "Published weights use the intended holdings scaled for the volatility "
        "target because trend signals were not applied."
    )
    message = str(patched.get("message", ""))
    cash_outcome = "The portfolio is held entirely in cash."
    if cash_outcome in message:
        patched["message"] = message.replace(cash_outcome, outcome, 1)
    else:
        patched["message"] = f"{message.strip()} {outcome}".strip()
    res_dict["signal_warmup"] = patched


def _risk_window_spec(
    risk_window: Mapping[str, Any] | None,
    *,
    fallback_length: int = 12,
) -> RiskWindow:
    window_cfg = dict(risk_window or {})
    try:
        window_length = int(window_cfg.get("length", fallback_length))
    except (TypeError, ValueError):
        window_length = fallback_length
    if window_length <= 0:
        window_length = max(fallback_length, 1)
    decay_mode = str(window_cfg.get("decay", "simple"))
    lambda_value = window_cfg.get("lambda", window_cfg.get("ewma_lambda", 0.94))
    try:
        ewma_lambda = float(lambda_value)
    except (TypeError, ValueError):
        ewma_lambda = 0.94
    return RiskWindow(length=window_length, decay=decay_mode, ewma_lambda=ewma_lambda)


def _refresh_portfolio_volatility_diagnostic(
    res_dict: dict[str, Any],
    user_returns: pd.Series,
    *,
    risk_window: Mapping[str, Any] | None,
    periods_per_year: int,
) -> None:
    """Recompute portfolio volatility from the published user-return series."""

    risk_diag = res_dict.get("risk_diagnostics")
    if not isinstance(risk_diag, dict) or user_returns.empty:
        return
    window_spec = _risk_window_spec(risk_window, fallback_length=max(len(user_returns), 1))
    risk_diag["portfolio_volatility"] = realised_volatility(
        user_returns.to_frame("portfolio"),
        window_spec,
        periods_per_year=float(periods_per_year),
    )["portfolio"]


def _assemble_period_result(
    *,
    result: dict[str, Any],
    realised_holdings: list[str],
    period: Any,
    missing_policy_diagnostic: Mapping[str, Any],
    weight_engine_fallback: Any,
    manager_changes: list[dict[str, object]],
    period_turnover: float,
    period_cost: float,
    holdings_tenure: Mapping[str, int],
    effective_weights: pd.Series,
    periods_per_year: int,
    eps: float,
) -> _PeriodResultAssembly:
    """Attach final per-period metadata and prepare next-period state."""

    result["selected_funds"] = realised_holdings
    result["period"] = (
        period.in_start,
        period.in_end,
        period.out_start,
        period.out_end,
    )
    result["missing_policy_diagnostic"] = dict(missing_policy_diagnostic)
    result["weight_engine_fallback"] = weight_engine_fallback
    result["manager_changes"] = manager_changes
    result["turnover"] = period_turnover
    result["transaction_cost"] = float(period_cost)
    result["periods_per_year"] = int(periods_per_year)

    updated_tenure: dict[str, int] = {}
    for mgr in realised_holdings:
        mgr_str = str(mgr)
        updated_tenure[mgr_str] = int(holdings_tenure.get(mgr_str, 0)) + 1
    result["holding_tenure"] = dict(updated_tenure)

    prev_final_weights = effective_weights[effective_weights.abs() > eps].copy()
    return _PeriodResultAssembly(
        result=result,
        holdings_tenure=updated_tenure,
        prev_final_weights=prev_final_weights,
        prev_weights=prev_final_weights.copy(),
    )


class MissingPriceDataError(FileNotFoundError, ValueError):
    """Raised when CSV fallback loading fails in ``run``."""


def _prepare_returns_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a forward-filled/zero-filled float copy of returns."""

    prepared = df.astype(float, copy=True)
    prepared = prepared.ffill().fillna(0.0)
    return prepared


def _resolve_regime_proxy_column(
    proxy_value: str,
    columns: Iterable[str],
    benchmarks_cfg: Mapping[str, Any] | None,
) -> str | None:
    if proxy_value in columns:
        return proxy_value
    proxy_lower = proxy_value.lower()
    if isinstance(benchmarks_cfg, Mapping):
        for key, value in benchmarks_cfg.items():
            if proxy_lower == str(key).lower() and value in columns:
                return str(value)
            if proxy_lower == str(value).lower() and value in columns:
                return str(value)
    for col in columns:
        if proxy_lower == str(col).lower():
            return str(col)
    return None


def _resolve_regime_label_for_window(
    in_df: pd.DataFrame,
    *,
    regime_settings: Any,
    benchmarks_cfg: Mapping[str, Any] | None,
    regime_frequency: str,
    regime_ppy: float,
) -> str | None:
    if not regime_settings.enabled or not regime_settings.proxy:
        return None
    proxy_col = _resolve_regime_proxy_column(
        regime_settings.proxy,
        in_df.columns,
        benchmarks_cfg,
    )
    if proxy_col is None:
        return None
    proxy_series = pd.Series(in_df[proxy_col].to_numpy(), index=in_df.index).dropna()
    if proxy_series.empty:
        return None
    labels = compute_regimes(
        proxy_series,
        regime_settings,
        freq=regime_frequency,
        periods_per_year=regime_ppy,
    )
    if labels.empty:
        return None
    return str(labels.iloc[-1])


def _resolve_max_turnover_cap(
    in_df: pd.DataFrame,
    *,
    max_turnover_cfg: Any,
    regime_settings: Any,
    benchmarks_cfg: Mapping[str, Any] | None,
    regime_frequency: str,
    regime_ppy: float,
) -> float:
    allowed_types = "numeric scalars: int/float/numpy numeric types, or a valid regime mapping"

    def _raise_invalid_max_turnover(value: Any, *, cause: Exception | None = None) -> None:
        value_repr = repr(value)
        value_type = type(value).__name__
        message = f"max_turnover must be {allowed_types}; got {value_repr} (type {value_type})"
        if cause is None:
            raise CoreConfigError(message)
        raise CoreConfigError(message) from cause

    if max_turnover_cfg is None:
        _raise_invalid_max_turnover(max_turnover_cfg)
    if isinstance(max_turnover_cfg, str):
        _raise_invalid_max_turnover(max_turnover_cfg)
    if not isinstance(max_turnover_cfg, Mapping):
        try:
            parsed = parse_regime_turnover_caps(max_turnover_cfg, regime_settings)
        except CoreConfigError as exc:
            _raise_invalid_max_turnover(max_turnover_cfg, cause=exc)
        if parsed is None or isinstance(parsed, Mapping):
            _raise_invalid_max_turnover(max_turnover_cfg)
        return cast(float, parsed)
    regime_label = _resolve_regime_label_for_window(
        in_df,
        regime_settings=regime_settings,
        benchmarks_cfg=benchmarks_cfg,
        regime_frequency=regime_frequency,
        regime_ppy=regime_ppy,
    )
    try:
        parsed = parse_regime_turnover_caps(max_turnover_cfg, regime_settings)
        resolved = _resolve_turnover_cap_from_parsed(parsed, regime_label, regime_settings)
    except (CoreConfigError, KeyError) as exc:
        _raise_invalid_max_turnover(max_turnover_cfg, cause=exc)
    if resolved is None:
        return 1.0
    return resolved


def _membership_table_from_frame(frame: pd.DataFrame) -> MembershipTable:
    """Convert a membership ledger DataFrame into ``MembershipTable``."""

    if frame is None or frame.empty:
        return {}

    lookup = {str(col).strip().lower(): col for col in frame.columns}
    fund_col = lookup.get("fund") or lookup.get("symbol")
    eff_col = lookup.get("effective_date")
    end_col = lookup.get("end_date")
    if not fund_col or not eff_col or not end_col:
        raise ValueError("membership data must include fund, effective_date, and end_date columns")

    normalised = frame.rename(
        columns={fund_col: "fund", eff_col: "effective_date", end_col: "end_date"}
    ).copy()
    normalised["fund"] = normalised["fund"].astype(str).str.strip()
    normalised["effective_date"] = pd.to_datetime(normalised["effective_date"])
    normalised["end_date"] = pd.to_datetime(normalised["end_date"])

    table: dict[str, tuple[MembershipWindow, ...]] = {}
    grouped = normalised.sort_values(["fund", "effective_date"]).groupby("fund")
    for fund, rows in grouped:
        windows: list[MembershipWindow] = []
        for row in rows.itertuples(index=False):
            eff = pd.Timestamp(getattr(row, "effective_date"))
            end_val = getattr(row, "end_date")
            end = None if pd.isna(end_val) else pd.Timestamp(end_val)
            windows.append(MembershipWindow(eff, end))
        table[fund] = tuple(windows)
    return table


def _compute_turnover_state(
    prev_idx: FloatArray | None,
    prev_vals: FloatArray | None,
    new_series: pd.Series,
) -> tuple[float, FloatArray, FloatArray]:
    """Vectorised turnover computation used by ``run_schedule``.

    Parameters
    ----------
    prev_idx : np.ndarray | None
        Previous weight index values or ``None`` on the first iteration.
    prev_vals : np.ndarray | None
        Previous weight values aligned with ``prev_idx``.
    new_series : pd.Series
        Latest weights indexed by asset identifier.

    Returns
    -------
    tuple[float, np.ndarray, np.ndarray]
        Total turnover together with the index/value arrays to persist for the
        next iteration.
    """

    new_series = new_series.astype(float, copy=False)
    nidx = new_series.index.to_numpy()
    nvals = new_series.to_numpy(dtype=float, copy=True)

    if prev_idx is None or prev_vals is None:
        return float(np.abs(nvals).sum()), nidx, nvals

    prev_index = pd.Index(prev_idx)
    prev_series = pd.Series(prev_vals, index=prev_index, dtype=float, copy=False)
    union_index = new_series.index.union(prev_index, sort=False)

    new_aligned: FloatArray = new_series.reindex(union_index, fill_value=0.0).to_numpy(
        dtype=float, copy=False
    )
    prev_aligned: FloatArray = prev_series.reindex(union_index, fill_value=0.0).to_numpy(
        dtype=float, copy=False
    )

    turnover = float(np.abs(new_aligned - prev_aligned).sum())
    return turnover, nidx, nvals


def _as_weight_series(obj: pd.DataFrame | pd.Series | Mapping[str, float]) -> pd.Series:
    """Return a float weight series regardless of the original container."""

    if isinstance(obj, pd.DataFrame):
        if "weight" in obj.columns:
            series = obj["weight"]
        else:
            series = obj.iloc[:, 0]
    elif isinstance(obj, pd.Series):
        series = obj
    else:
        series = pd.Series(obj)
    return series.astype(float)


def _apply_weight_bounds(
    weights: pd.Series,
    min_w_bound: float,
    max_w_bound: float,
    *,
    exiting: Iterable[object] | None = None,
) -> pd.Series:
    """Clamp weights to the configured bounds while preserving normalisation.

    ``exiting`` names positions that are being wound down rather than held. They
    are exempt from the ``min_w_bound`` floor: a position the caller has already
    targeted to zero must be allowed to sit BELOW the minimum while the turnover
    cap meters its exit. Flooring it back up would reverse the exit every period,
    which turns a trim that reads as "deferred" into one that never happens.
    """

    if weights.empty:
        return weights

    bounded = weights.astype(float, copy=False)
    bounded = bounded.clip(lower=0.0)
    capped = bounded.clip(upper=max_w_bound)
    floored = capped.copy()
    # Apply the minimum weight constraint only to active positions.
    # Dropped/absent managers must be allowed to remain at 0.
    active = floored > NUMERICAL_TOLERANCE_HIGH
    # An exiting name's floor is 0.0, not ``min_w_bound``. The mask has to reach every
    # floor-direction step below -- the flooring, the donor/receiver redistribution and
    # the unconditional re-clip -- because ANY one of them left at ``min_w_bound`` puts
    # the position straight back and the exemption becomes a no-op.
    exempt = pd.Series(False, index=floored.index, dtype=bool)
    if exiting:
        exiting_set = {str(ix) for ix in exiting}
        exempt = pd.Series(
            [str(ix) in exiting_set for ix in floored.index],
            index=floored.index,
            dtype=bool,
        )
        active &= ~exempt
    lower = pd.Series(min_w_bound, index=floored.index, dtype=float)
    lower[exempt] = 0.0
    floored[active & (floored < min_w_bound)] = min_w_bound

    total = floored.sum()
    at_min = floored <= (lower + NUMERICAL_TOLERANCE_HIGH)
    at_max = floored >= (max_w_bound - NUMERICAL_TOLERANCE_HIGH)

    if total > 1.0 + NUMERICAL_TOLERANCE_HIGH:
        excess = total - 1.0
        donors = floored[~at_min]
        if not donors.empty:
            donor_floor = lower.loc[donors.index]
            avail = (donors - donor_floor).clip(lower=0.0)
            avail_sum = avail.sum()
            if avail_sum > 0:
                cut = (avail / avail_sum) * excess
                floored.loc[donors.index] = (donors - cut).clip(lower=donor_floor)
    elif total < 1.0 - NUMERICAL_TOLERANCE_HIGH:
        deficit = 1.0 - total
        # An exiting position must never absorb a top-up; that is a re-entry.
        receivers = floored[~at_max & ~exempt]
        if not receivers.empty:
            room = (max_w_bound - receivers).clip(lower=0.0)
            room_sum = room.sum()
            if room_sum > 0:
                add = (room / room_sum) * deficit
                floored.loc[receivers.index] = (receivers + add).clip(upper=max_w_bound)

    floored = floored.clip(lower=lower, upper=max_w_bound)

    total = floored.sum()
    if abs(total - 1.0) > 1e-9:
        if total > 1.0:
            excess = total - 1.0
            donors = floored[~(floored <= lower + NUMERICAL_TOLERANCE_HIGH)]
            if not donors.empty:
                donor_floor = lower.loc[donors.index]
                share = (donors - donor_floor).clip(lower=0.0)
                sh = share.sum()
                if sh > 0:
                    floored.loc[donors.index] = (donors - (share / sh) * excess).clip(
                        lower=donor_floor
                    )
        else:
            deficit = 1.0 - total
            receivers = floored[~(floored >= max_w_bound - NUMERICAL_TOLERANCE_HIGH) & ~exempt]
            if not receivers.empty:
                room = (max_w_bound - receivers).clip(lower=0.0)
                rm = room.sum()
                if rm > 0:
                    floored.loc[receivers.index] = (receivers + (room / rm) * deficit).clip(
                        upper=max_w_bound
                    )

    return floored


def _enforce_max_active_positions(
    weights: pd.Series,
    max_active_positions: int | None,
    *,
    protected: Iterable[str] | None = None,
) -> pd.Series:
    """Zero out all but the top ``max_active_positions`` weights."""

    if max_active_positions is None:
        return weights
    try:
        max_active = int(max_active_positions)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return weights
    if max_active <= 0 or weights.empty:
        return weights

    active = weights[weights.abs() > NUMERICAL_TOLERANCE_HIGH]
    if len(active) <= max_active:
        return weights

    protected_set = {str(m) for m in (protected or []) if m is not None}
    if protected_set:
        protected_active = [ix for ix in active.index if str(ix) in protected_set]
        unprotected_active = active.drop(protected_active, errors="ignore")
        slots = max(0, max_active - len(protected_active))
        keep = list(protected_active)
        if slots > 0 and not unprotected_active.empty:
            keep += list(
                unprotected_active.abs()
                .sort_values(ascending=False, kind="mergesort")
                .head(slots)
                .index
            )
    else:
        keep = active.abs().sort_values(ascending=False, kind="mergesort").head(max_active).index
    trimmed = weights.copy()
    trimmed.loc[~trimmed.index.isin(keep)] = 0.0

    target_total = float(weights.sum())
    trimmed_total = float(trimmed.sum())
    if target_total > 0 and trimmed_total > 0:
        trimmed = trimmed * (target_total / trimmed_total)

    return trimmed


def _apply_turnover_penalty(
    target_w: pd.Series,
    last_aligned: pd.Series,
    lambda_tc: float,
    min_w_bound: float,
    max_w_bound: float,
) -> pd.Series:
    """Shrink trades toward the previous allocation to damp turnover.

    A convex combination between the previous weights and the proposed target
    reduces total turnover when ``lambda_tc`` is in ``(0, 1]``. Bounds are
    re-applied to keep the adjusted weights feasible.
    """

    if lambda_tc <= NUMERICAL_TOLERANCE_HIGH:
        return _apply_weight_bounds(target_w, min_w_bound, max_w_bound)

    shrunk = last_aligned + (target_w - last_aligned) * (1.0 - lambda_tc)
    return _apply_weight_bounds(shrunk, min_w_bound, max_w_bound)


def _zscore_or_zero(series: pd.Series) -> pd.Series:
    series = series.astype(float)
    sigma = float(series.std(ddof=0))
    if sigma > 0:
        return (series - float(series.mean())) / sigma
    return pd.Series(0.0, index=series.index)


def _cooldown_reseed_skip_event(manager: str, firm: str) -> dict[str, object]:
    return {
        "action": "skipped",
        "manager": manager,
        "firm": firm,
        "reason": "cooldown",
        "detail": "reseed blocked by cooldown",
    }


@dataclass
class Portfolio:
    """Minimal container for weight, turnover and cost history."""

    history: Dict[str, pd.Series] = field(default_factory=dict)
    turnover: Dict[str, float] = field(default_factory=dict)
    costs: Dict[str, float] = field(default_factory=dict)
    total_rebalance_costs: float = 0.0

    def rebalance(
        self,
        date: str | pd.Timestamp,
        weights: pd.DataFrame | pd.Series,
        turnover: float = 0.0,
        cost: float = 0.0,
    ) -> None:
        """Store weights and trading activity for the given date."""
        # Normalise to a pandas Series of floats for storage
        if isinstance(weights, pd.DataFrame):
            if "weight" in weights.columns:
                series = weights["weight"]
            else:
                # take the first column as weights
                series = weights.iloc[:, 0]
        elif isinstance(weights, pd.Series):
            series = weights
        else:
            # Attempt to build a Series from a mapping-like object
            series = pd.Series(weights)
        key = str(pd.to_datetime(date).date())
        self.history[key] = series.astype(float)
        self.turnover[key] = float(turnover)
        self.costs[key] = float(cost)
        self.total_rebalance_costs += float(cost)


class SelectorProtocol(Protocol):
    """Minimal interface required of selectors."""

    def select(self, score_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        # Protocol method signature only; concrete selectors implement logic.
        ...


def run_schedule(
    score_frames: Mapping[str, pd.DataFrame],
    selector: SelectorProtocol,
    weighting: BaseWeighting,
    *,
    rank_column: str | None = None,
    rebalancer: "Rebalancer | None" = None,
    rebalance_strategies: List[str] | None = None,
    rebalance_params: Dict[str, Dict[str, Any]] | None = None,
    cash_policy: CashPolicy | None = None,
    weight_policy: Mapping[str, Any] | None = None,
    seed: int | None = None,
    target_n: int | None = None,
) -> Portfolio:
    """Apply selection and weighting across ``score_frames``.

    Parameters
    ----------
    score_frames : Mapping[str, pd.DataFrame]
        Score frames by date
    selector : SelectorProtocol
        Asset selection protocol
    weighting : BaseWeighting
        Weighting scheme
    rank_column : str, optional
        Column to use for ranking
    rebalancer : Rebalancer, optional
        Fund selection rebalancer (threshold-hold system)
    rebalance_strategies : list[str], optional
        List of rebalancing strategy names to apply
    rebalance_params : dict, optional
        Parameters for each rebalancing strategy
    cash_policy : CashPolicy, optional
        Policy controlling explicit cash rows and normalization for rebalancers.

    Returns
    -------
    Portfolio
        Portfolio with weight history
    """

    pf = Portfolio()
    prev_date: pd.Timestamp | None = None
    prev_weights: pd.Series | None = None
    # Fast turnover state (index array + values array)
    prev_tidx: FloatArray | None = None
    prev_tvals: FloatArray | None = None

    policy_cfg = dict(weight_policy or {})
    policy_mode = str(policy_cfg.get("mode", policy_cfg.get("policy", "drop"))).lower()
    min_assets_policy = int(policy_cfg.get("min_assets", 1) or 0)

    def _fast_turnover(
        prev_idx: FloatArray | None,
        prev_vals: FloatArray | None,
        new_series: pd.Series,
    ) -> tuple[float, FloatArray, FloatArray]:
        """Compute turnover between previous and new weights using NumPy.

            Parameters
            ----------
        prev_idx : FloatArray | None
                Previous weight index values (object dtype) or None on first call.
        prev_vals : FloatArray | None
                Previous weight values aligned with ``prev_idx``.
            new_series : pd.Series
                New weights (float) indexed by asset identifier.

            Returns
            -------
            turnover : float
                Sum of absolute weight changes.
        next_idx, next_vals : FloatArray, FloatArray
                Stored index/value arrays for next iteration (copy-safe).
        """
        # First period: turnover = sum(abs(new_w))
        nidx = new_series.index.to_numpy()
        nvals = new_series.to_numpy(dtype=float, copy=True)
        if prev_idx is None or prev_vals is None:
            return float(np.abs(nvals).sum()), nidx, nvals
        # Build unified index mapping only once per call
        # Map previous positions
        pmap = {k: i for i, k in enumerate(prev_idx.tolist())}
        # Map new positions
        # Collect union preserving new ordering first then unseen old to keep determinism
        union_list: list[Any] = []
        seen: set[Any] = set()
        for k in nidx.tolist():
            union_list.append(k)
            seen.add(k)
        for k in prev_idx.tolist():
            if k not in seen:
                union_list.append(k)
                seen.add(k)
        union_arr = np.array(union_list, dtype=object)
        # Allocate aligned arrays
        new_aligned: FloatArray = np.zeros(len(union_arr), dtype=float)
        prev_aligned: FloatArray = np.zeros(len(union_arr), dtype=float)
        # Fill new
        nmap = {k: i for i, k in enumerate(nidx.tolist())}
        for i, k in enumerate(union_arr.tolist()):
            if k in nmap:
                new_aligned[i] = nvals[nmap[k]]
            if k in pmap:
                prev_aligned[i] = prev_vals[pmap[k]]
        turnover = float(np.abs(new_aligned - prev_aligned).sum())
        return turnover, nidx, nvals

    col = rank_column or getattr(selector, "rank_column", None) or getattr(selector, "column", None)

    for date in sorted(score_frames):
        sf = score_frames[date]
        sf_for_selection = sf
        date_ts = pd.to_datetime(date)
        selected, _ = selector.select(sf_for_selection)
        target_weights = weighting.weight(selected, date_ts)
        signal_slice = sf[col] if col and col in sf.columns else None
        target_series = apply_weight_policy(
            _as_weight_series(target_weights),
            signal_slice,
            mode=policy_mode,
            min_assets=min_assets_policy,
            previous=prev_weights,
        )
        target_weights = target_series.to_frame("weight")

        # Apply the threshold-hold rebalancer if configured
        if rebalancer is not None:
            if prev_weights is None:
                prev_weights = target_weights["weight"].astype(float)
            # For random mode, seed varies per period to get different selections
            period_seed = _stable_period_seed(_seed_or_default(seed), str(date))
            prev_weights = rebalancer.apply_triggers(
                cast(pd.Series, prev_weights),
                sf,
                random_seed=period_seed,
                target_n=target_n or 10,
            )
            target_weights = prev_weights.to_frame("weight")

        # Apply rebalancing strategies if configured
        if rebalance_strategies and rebalance_params:
            current_weights = prev_weights if prev_weights is not None else pd.Series(dtype=float)
            target_weight_series = target_weights["weight"].astype(float)

            # Get scores for priority-based strategies
            scores = sf.get(col) if col and col in sf.columns else None

            final_weights, cost = apply_rebalancing_strategies(
                rebalance_strategies,
                rebalance_params,
                current_weights,
                target_weight_series,
                cash_policy=cash_policy,
                scores=scores,
            )

            # Fast turnover computation
            turnover, prev_tidx, prev_tvals = _fast_turnover(
                prev_tidx, prev_tvals, final_weights.astype(float)
            )
            weights = final_weights.to_frame("weight")
            prev_weights = final_weights
        else:
            cost = 0.0
            weights = target_weights
            tw = target_weights["weight"].astype(float)
            turnover, prev_tidx, prev_tvals = _compute_turnover_state(prev_tidx, prev_tvals, tw)
            prev_weights = tw

        pf.rebalance(date, weights, turnover, cost)

        if col and col in sf.columns:
            if prev_date is None:
                days = 0
            else:
                days = (pd.to_datetime(date) - prev_date).days
            s = sf.reindex(weights.index)[col].dropna()
            update_fn = getattr(weighting, "update", None)
            if callable(update_fn):
                try:
                    update_fn(s, days)
                except Exception:  # pragma: no cover - defensive
                    pass
        prev_date = pd.to_datetime(date)

    # Optional debug validation: recompute turnover from stored history and compare
    if os.getenv("DEBUG_TURNOVER_VALIDATE"):
        try:
            dates = sorted(pf.history)
            prev = None
            for d in dates:
                w = pf.history[d].astype(float)
                if prev is None:
                    expected = float(np.abs(w.to_numpy()).sum())
                else:
                    # align via union
                    u = prev.index.union(w.index)
                    dv = w.reindex(u, fill_value=0.0).to_numpy()
                    pv = prev.reindex(u, fill_value=0.0).to_numpy()
                    expected = float(np.abs(dv - pv).sum())
                got = pf.turnover[d]
                if not np.isclose(expected, got, rtol=0, atol=1e-12):  # pragma: no cover
                    raise AssertionError(
                        f"Turnover mismatch for {d}: expected {expected} got {got}"
                    )
                prev = w
        except Exception:  # pragma: no cover - defensive
            pass
    return pf


def _run_phase1_multi_periods(
    cfg: Any,
    df: pd.DataFrame,
    *,
    missing_policy_metadata: Mapping[str, Any],
    missing_policy_diagnostic: Mapping[str, Any],
    policy_spec: str | Mapping[str, str] | None,
    missing_limit_cfg: int | None,
    risk_free_column_cfg: str | None,
    allow_risk_free_fallback_cfg: bool,
    regime_cfg: Mapping[str, Any],
    trend_spec: Any,
    resolved_monthly_cost: float,
) -> List[MultiPeriodPeriodResult]:
    cfg_dump: dict[str, Any] = {}
    try:
        cfg_dump = cfg.model_dump()
    except Exception:  # pragma: no cover - defensive
        cfg_dump = {}

    periods = generate_periods(cfg_dump)
    if not periods:
        logger.warning("generate_periods produced no periods; skipping multi-period run")
        return []
    out_results: List[MultiPeriodPeriodResult] = []
    perf_flags = getattr(cfg, "performance", {}) or {}
    enable_cache = bool(perf_flags.get("enable_cache", True))
    incremental_cov = bool(perf_flags.get("incremental_cov", False))
    prev_cov_payload = None
    cov_cache_obj = None
    if enable_cache:
        try:  # lazy import to avoid hard dependency if module layout changes
            from ..perf.cache import CovCache

            cov_cache_obj = CovCache()
        except Exception:  # pragma: no cover - defensive
            cov_cache_obj = None
    prev_in_df = None
    prev_weights_for_pipeline = _coerce_previous_weights(cfg.portfolio.get("previous_weights"))

    for pt in periods:
        analysis_res = _call_pipeline_with_diag(
            df,
            pt.in_start[:7],
            pt.in_end[:7],
            pt.out_start[:7],
            pt.out_end[:7],
            _resolve_target_vol(getattr(cfg, "vol_adjust", {})),
            resolved_monthly_cost,
            floor_vol=cfg.vol_adjust.get("floor_vol"),
            warmup_periods=int(cfg.vol_adjust.get("warmup_periods", 0) or 0),
            selection_mode=cfg.portfolio.get("selection_mode", "all"),
            random_n=cfg.portfolio.get("random_n", 8),
            custom_weights=cfg.portfolio.get("custom_weights"),
            rank_kwargs=cfg.portfolio.get("rank"),
            manual_funds=cfg.portfolio.get("manual_list"),
            indices_list=cfg.portfolio.get("indices_list"),
            benchmarks=cfg.benchmarks,
            seed=getattr(cfg, "seed", 42),
            missing_policy=policy_spec,
            missing_limit=missing_limit_cfg,
            risk_window=cfg.vol_adjust.get("window"),
            previous_weights=prev_weights_for_pipeline,
            max_turnover=cfg.portfolio.get("max_turnover"),
            constraints=cfg.portfolio.get("constraints"),
            regime_cfg=regime_cfg,
            risk_free_column=risk_free_column_cfg,
            allow_risk_free_fallback=allow_risk_free_fallback_cfg,
            signal_spec=trend_spec,
        )
        payload = analysis_res.value
        diag = analysis_res.diagnostic
        if payload is None:
            if diag is not None:
                logger.warning(
                    "Multi-period analysis skipped period %s/%s (%s): %s",
                    pt.in_start,
                    pt.out_start,
                    diag.reason_code,
                    diag.message,
                )
            continue
        res_dict = dict(payload)
        res_dict.update(missing_policy_metadata)
        res_dict["period"] = (
            pt.in_start,
            pt.in_end,
            pt.out_start,
            pt.out_end,
        )
        res_dict["missing_policy_diagnostic"] = dict(missing_policy_diagnostic)
        risk_diag_payload = res_dict.get("risk_diagnostics")
        if isinstance(risk_diag_payload, dict):
            prev_weights_for_pipeline = _coerce_previous_weights(
                risk_diag_payload.get("final_weights")
            )
        if prev_weights_for_pipeline is None:
            fund_weights = res_dict.get("fund_weights")
            if isinstance(fund_weights, Mapping):
                prev_weights_for_pipeline = _coerce_previous_weights(fund_weights)

        if enable_cache:
            from ..perf.cache import compute_cov_payload, incremental_cov_update

            in_start = pt.in_start[:7]
            in_end = pt.in_end[:7]
            sub = df.copy()
            sub["Date"] = pd.to_datetime(sub["Date"], utc=True).dt.tz_localize(None)
            sub.sort_values("Date", inplace=True)
            sdate = pd.to_datetime(f"{in_start}-01", utc=True).tz_localize(
                None
            ) + pd.offsets.MonthEnd(0)
            edate = pd.to_datetime(f"{in_end}-01", utc=True).tz_localize(
                None
            ) + pd.offsets.MonthEnd(0)
            in_df_full = sub[(sub["Date"] >= sdate) & (sub["Date"] <= edate)].set_index("Date")
            benchmark_columns = set(
                _canonical_benchmark_columns(
                    cfg.benchmarks,
                    available_columns=in_df_full.columns,
                )
            )
            fund_cols = [c for c in in_df_full.columns if c not in benchmark_columns]
            in_df_full = in_df_full[fund_cols]
            in_df_prepared = _prepare_returns_frame(in_df_full)

            if incremental_cov and prev_cov_payload is not None and prev_in_df is not None:
                same_len = prev_in_df.shape[0] == in_df_prepared.shape[0]
                same_cols = prev_in_df.columns.tolist() == in_df_prepared.columns.tolist()
                n_rows = in_df_prepared.shape[0]
                if same_cols and n_rows >= 3:
                    k = None
                    if same_len:
                        raw_max_steps = perf_flags.get(
                            "shift_detection_max_steps",
                            SHIFT_DETECTION_MAX_STEPS_DEFAULT,
                        )
                        try:
                            max_shift_steps = int(raw_max_steps)
                        except (TypeError, ValueError):
                            max_shift_steps = SHIFT_DETECTION_MAX_STEPS_DEFAULT
                        max_shift_steps = max(1, max_shift_steps)
                        for step in range(1, min(max_shift_steps, n_rows - 1)):
                            prev_block = prev_in_df.iloc[step:].to_numpy()
                            new_block = in_df_prepared.iloc[:-step].to_numpy()
                            if np.allclose(
                                prev_block,
                                new_block,
                                rtol=0,
                                atol=1e-12,
                            ) or np.array_equal(prev_block, new_block):
                                k = step
                                break
                    if k is None:
                        prev_cov_payload = compute_cov_payload(
                            in_df_prepared, materialise_aggregates=incremental_cov
                        )
                    else:
                        try:
                            for step in range(k):
                                old_row = prev_in_df.iloc[step].to_numpy(dtype=float)
                                new_row = in_df_prepared.iloc[n_rows - k + step].to_numpy(
                                    dtype=float
                                )
                                prev_cov_payload = incremental_cov_update(
                                    prev_cov_payload, old_row, new_row
                                )
                                if cov_cache_obj is not None:
                                    cov_cache_obj.incremental_updates += 1
                        except Exception:  # pragma: no cover - fallback safety
                            prev_cov_payload = compute_cov_payload(
                                in_df_prepared,
                                materialise_aggregates=incremental_cov,
                            )
                else:
                    prev_cov_payload = compute_cov_payload(
                        in_df_prepared, materialise_aggregates=incremental_cov
                    )
            else:
                from ..perf.cache import compute_cov_payload as _ccp

                prev_cov_payload = _ccp(in_df_prepared, materialise_aggregates=incremental_cov)
            prev_in_df = in_df_prepared
            res_dict["cov_diag"] = prev_cov_payload.cov.diagonal().tolist()
            if cov_cache_obj is not None:
                res_dict.setdefault("cache_stats", cov_cache_obj.stats())
        _coerce_export_turnover_scalar(res_dict)
        out_results.append(res_dict)
    return out_results


def _build_rebalance_frame(
    cfg: Any,
    *,
    out_df: pd.DataFrame,
    df_indexed: pd.DataFrame,
    realised_holdings: list[str],
    effective_w: pd.Series,
    rf_override: float | pd.Series | None,
    periods_per_year: int,
    metric: str,
    weighting: BaseWeighting,
    weighting_scheme: str,
    use_risk_weighting: bool,
    risk_weight_engine: Any | None,
    min_w_bound: float,
    max_w_bound: float,
    max_active_positions: int | None,
    min_tenure_guard: set[str],
    score_frame_fn: Callable[..., pd.DataFrame],
    ensure_zscore_fn: Callable[[pd.DataFrame, str], pd.DataFrame],
    apply_policy_to_weights_fn: Callable[[pd.DataFrame, pd.Series | None], pd.Series],
    winsorise_settings: Mapping[str, Any] | None = None,
    fallback_exposure: float = 1.0,
) -> pd.DataFrame | None:
    try:
        rebalance_freq = str(cfg.portfolio.get("rebalance_freq", "") or "").strip()
    except Exception:  # pragma: no cover - defensive
        rebalance_freq = ""
    if not rebalance_freq or out_df.empty:
        return None

    exposure = (
        float(np.clip(fallback_exposure, 0.0, 1.0)) if np.isfinite(fallback_exposure) else 1.0
    )

    try:
        schedule = get_rebalance_dates(out_df.index, rebalance_freq)
        if len(out_df.index) and (out_df.index[0] not in schedule):
            schedule = schedule.insert(0, out_df.index[0])
        if schedule.empty:
            return None

        in_len_years = int((getattr(cfg, "multi_period", {}) or {}).get("in_sample_len", 3) or 3)
        in_months = max(1, in_len_years * 12)

        rebalance_rows: list[dict[str, float]] = []
        prev_reb_w = effective_w.copy()
        for reb_date in pd.DatetimeIndex(schedule):
            end_dt = pd.Timestamp(reb_date)
            start_dt = (end_dt - pd.DateOffset(months=in_months - 1)) + pd.offsets.MonthEnd(0)

            window = df_indexed.reindex(columns=realised_holdings).loc[
                (df_indexed.index >= start_dt) & (df_indexed.index <= end_dt)
            ]
            if window.empty:
                w_row = prev_reb_w
            else:
                try:
                    rolling_window = window
                    if winsorise_settings and winsorise_settings.get("enabled"):
                        rolling_window, _, _ = _apply_winsorise_causal_windows(
                            rolling_window,
                            rolling_window,
                            settings=winsorise_settings,
                        )
                    if weighting_scheme == "custom":
                        w_series = effective_w.reindex(realised_holdings).fillna(0.0)
                        if 0.0 < exposure < 1.0:
                            w_series = w_series / exposure
                    elif use_risk_weighting and risk_weight_engine is not None:
                        prepared = _prepare_returns_frame(rolling_window)
                        cov = prepared.cov()
                        w_series = risk_weight_engine.weight(cov)
                    else:
                        rf_aligned = rf_override
                        if isinstance(rf_override, pd.Series) and not rolling_window.empty:
                            rf_aligned = rf_override.reindex(rolling_window.index)
                        sf_roll = score_frame_fn(
                            rolling_window,
                            realised_holdings,
                            risk_free_override=rf_aligned,
                            periods_per_year=int(periods_per_year),
                        )
                        sf_roll = ensure_zscore_fn(sf_roll, metric)
                        weights_df_roll = weighting.weight(sf_roll.loc[realised_holdings], end_dt)
                        signal_slice = (
                            sf_roll.loc[realised_holdings, metric]
                            if metric in sf_roll.columns
                            else None
                        )
                        w_series = apply_policy_to_weights_fn(weights_df_roll, signal_slice)
                    bounded = _apply_weight_bounds(
                        w_series.reindex(realised_holdings).fillna(0.0),
                        min_w_bound,
                        max_w_bound,
                    )
                    bounded = _enforce_max_active_positions(
                        bounded,
                        max_active_positions,
                        protected=min_tenure_guard,
                    )
                    bounded = bounded[bounded.abs() > 1e-12]
                    total = float(bounded.sum())
                    if total > 1e-12 and abs(total - 1.0) <= 1e-8:
                        bounded = bounded / total
                    if exposure != 1.0:
                        bounded = bounded * exposure
                        bounded = bounded[bounded.abs() > 1e-12]
                    w_row = bounded
                    prev_reb_w = w_row
                except Exception:  # pragma: no cover - best-effort only
                    w_row = prev_reb_w

            rebalance_rows.append({str(k): float(v) for k, v in w_row.items()})

        rebalance_frame = pd.DataFrame(
            rebalance_rows,
            index=pd.DatetimeIndex(schedule),
        )
        rebalance_frame.index.name = "rebalance_date"
        return rebalance_frame
    except Exception:  # pragma: no cover - best-effort only
        return None


def _parse_positive_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _resolve_rank_target(
    portfolio_cfg: Mapping[str, Any],
    th_cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], str, int, bool]:
    rank_cfg = cast(dict[str, Any], portfolio_cfg.get("rank", {}) or {})
    inclusion_approach = str(rank_cfg.get("inclusion_approach", "top_n"))
    explicit_target_n = th_cfg.get("target_n")
    rank_n = _parse_positive_int(rank_cfg.get("n"))
    if explicit_target_n is not None:
        target_n_source = explicit_target_n
    elif inclusion_approach == "top_n" and rank_n is not None:
        target_n_source = rank_n
    else:
        target_n_source = portfolio_cfg.get("random_n", 8)
    return (
        rank_cfg,
        inclusion_approach,
        int(target_n_source),
        explicit_target_n is not None or inclusion_approach == "top_n",
    )


def run(
    cfg: Any,
    df: pd.DataFrame | None = None,
    price_frames: dict[str, pd.DataFrame] | None = None,
    *,
    membership: pd.DataFrame | None = None,
) -> List[MultiPeriodPeriodResult]:
    """Run the multi‑period back‑test.

    Parameters
    ----------
    cfg : Config
        Loaded configuration object. ``cfg.multi_period`` drives the
        scheduling logic.
    df : pd.DataFrame, optional
        Pre-loaded returns data. Provide this or ``price_frames``.
    price_frames : dict[str, pd.DataFrame], optional
        Pre-computed price data frames by date/period. If provided, used instead
        of ``df``. One of ``df`` or ``price_frames`` must be supplied.
    membership : pd.DataFrame, optional
        Membership ledger DataFrame containing ``fund``, ``effective_date`` and
        ``end_date`` columns. Required when the configuration specifies
        ``data.universe_membership_path``.

    Returns
    -------
    list[dict[str, object]]
        One result dictionary per generated period.  Each result is the
        full pipeline output augmented with a ``period`` key
        for reference.
    """

    user_supplied_df = df is not None

    # Validate price_frames parameter
    if price_frames is not None:
        if not isinstance(price_frames, dict):
            raise TypeError("price_frames must be a dict[str, pd.DataFrame] or None")
        for date_key, frame in price_frames.items():
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"price_frames['{date_key}'] must be a pandas DataFrame")
            required_columns = ["Date"]
            missing_columns = [col for col in required_columns if col not in frame.columns]
            if missing_columns:
                raise ValueError(
                    (
                        f"price_frames['{date_key}'] is missing required columns: "
                        f"{missing_columns}. Required columns are: {required_columns}. "
                        f"Available columns are: {list(frame.columns)}"
                    )
                )

    # If price_frames is provided, use it to build df
    if price_frames is not None:
        # Robustly combine all price frames into a single DataFrame by
        # aligning on 'Date'. Use an outer join to ensure all dates and
        # columns are included, handling missing data gracefully.
        combined_frames = [frame.copy() for frame in price_frames.values()]
        if combined_frames:
            df = pd.concat(combined_frames, axis=0, join="outer", ignore_index=True, sort=True)
            df["Date"] = pd.to_datetime(df["Date"])
            df = (
                df.sort_values("Date")
                .groupby("Date", as_index=False, sort=True)
                .last()
                .reset_index(drop=True)
            )
            user_supplied_df = True
        else:
            raise ValueError("price_frames is empty - no data to process")

    data_settings = getattr(cfg, "data", {}) or {}
    date_column_cfg = data_settings.get("date_column", "Date")
    missing_policy_cfg, missing_limit_cfg = _get_missing_policy_settings(data_settings)
    (
        risk_free_column_cfg,
        allow_risk_free_fallback_cfg,
    ) = _resolve_risk_free_settings(data_settings)
    regime_cfg = getattr(cfg, "regime", {}) or {}
    trend_spec = _build_trend_spec(cfg, getattr(cfg, "vol_adjust", {}) or {})

    if df is None:
        csv_path = data_settings.get("csv_path")
        if not csv_path:
            raise KeyError("cfg.data['csv_path'] must be provided")
        load_kwargs: dict[str, Any] = {
            "errors": "raise",
            "missing_policy": missing_policy_cfg,
            "missing_limit": missing_limit_cfg,
        }
        if _accepts_keyword(load_csv, "date_column"):
            load_kwargs["date_column"] = date_column_cfg
        try:
            df = load_csv(csv_path, **load_kwargs)
        except FileNotFoundError as exc:
            raise MissingPriceDataError(
                "multi_period.run requires either a pre-loaded DataFrame or "
                "price_frames; provide a valid 'csv_path' or in-memory frame"
            ) from exc
        if df is None:
            raise ValueError(f"Failed to load CSV data from '{csv_path}'")
        user_supplied_df = False

    if "Date" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'Date' column")

    # Normalise Date column for consistent slicing downstream
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Date"] = pd.to_datetime(df["Date"])
    # If the caller provides in-memory data (df/price_frames) and does not
    # request a missing-data policy, preserve the raw gaps (historical
    # behavior). Some selection policies intentionally treat NaNs as
    # disqualifying within specific windows.
    skip_missing_policy = (
        (price_frames is not None or user_supplied_df)
        and missing_policy_cfg is None
        and missing_limit_cfg is None
    )

    if skip_missing_policy:
        message = (
            "Missing-data policy skipped: user supplied returns/price_frames with "
            "no missing_policy or missing_limit configured; raw gaps may remain."
        )
        logger.info(message)
        policy_spec: str | Mapping[str, str] | None = None
        missing_policy_reason = "skipped_user_supplied_input"
        missing_policy_diagnostic = {
            "applied": False,
            "policy": None,
            "limit": None,
            "reason": "user_supplied_data_without_policy",
            "message": message,
        }
    else:
        policy_spec = missing_policy_cfg or "ffill"
        missing_policy_reason = "applied"
        missing_policy_diagnostic = {
            "applied": True,
            "policy": policy_spec,
            "limit": missing_limit_cfg,
            "reason": "configured",
            "message": None,
        }

    dropped_asset_details: list[dict[str, str]] = []
    if skip_missing_policy:
        # Preserve user-supplied date stamps when no missing policy was
        # configured. This matches historical behavior and keeps price_frames
        # tests stable.
        cleaned = df.set_index("Date").dropna(how="all")
        if cleaned.empty:
            raise ValueError("Missing-data policy removed all assets for analysis")
    else:
        # Canonical multi-period behavior: resample to month-end and then apply
        # the configured missing-data policy. Calling apply_missing_policy via
        # this module keeps tests able to monkeypatch for observability.
        work = df.copy()
        # Reset index if it has a name that matches a column to avoid ambiguity
        if work.index.name and work.index.name in work.columns:
            work = work.reset_index(drop=True)
        work.sort_values("Date", inplace=True)

        freq_summary = detect_frequency(work["Date"])

        value_cols = [c for c in work.columns if c != "Date"]
        if value_cols:
            numeric = work[value_cols].apply(pd.to_numeric, errors="coerce")
        else:
            numeric = work[value_cols]
        # Create index without assigning a name to avoid ambiguity
        numeric.index = pd.DatetimeIndex(work["Date"], name=None)

        if freq_summary.resampled:
            resampled = (1 + numeric).resample(MONTHLY_DATE_FREQ).prod(min_count=1) - 1
        else:
            resampled = numeric.resample(MONTHLY_DATE_FREQ).last()

        preserve_empty_periods = True
        if isinstance(policy_spec, str):
            preserve_empty_periods = policy_spec.strip().lower() != "drop"
        elif isinstance(policy_spec, Mapping):
            values = [str(v or "").lower() for v in policy_spec.values()]
            preserve_empty_periods = any(v and v != "drop" for v in values)

        if not preserve_empty_periods:
            resampled = resampled.dropna(how="all")
        resampled.index.name = "Date"

        filled, missing_result = apply_missing_policy(
            resampled,
            policy=policy_spec,
            limit=missing_limit_cfg,
            enforce_completeness=True,
        )
        dropped_asset_details.extend(
            {"name": name, "reason": "missing_data_policy"}
            for name in missing_result.get("dropped_assets", ())
        )
        cleaned = filled.dropna(how="all")

    if cleaned.empty:
        raise ValueError("Missing-data policy removed all assets for analysis")

    # ------------------------------------------------------------------
    # Inception-date masking
    #
    # Some vendor datasets encode pre-inception history as a flat line of
    # zeros instead of NaN. Even when a UI missing-policy fills NaNs with
    # zeros, we must ensure those pre-inception rows are treated as missing
    # so funds cannot enter the universe before they exist.
    #
    # Compute inception dates once per run and null-out values before the
    # inferred inception date.
    # ------------------------------------------------------------------
    inception_mask_dropped: list[str] = []
    try:
        from ..data import compute_inception_dates

        inception_raw = compute_inception_dates(cleaned)
        benchmarks_cfg_for_mask = cast(object, getattr(cfg, "benchmarks", None))
        benchmarks_cfg_mapping_for_mask: Mapping[str, Any] | None = (
            benchmarks_cfg_for_mask if isinstance(benchmarks_cfg_for_mask, Mapping) else None
        )
        inception_mask_skip_cols: set[str] = set()
        if risk_free_column_cfg:
            inception_mask_skip_cols.add(str(risk_free_column_cfg))
        elif allow_risk_free_fallback_cfg:
            # Keep named cash proxies eligible for the per-period fallback.
            inception_mask_skip_cols.update(
                str(col)
                for col in cleaned.columns
                if str(col).upper() in RISK_FREE_FALLBACK_ALIASES
            )
        if benchmarks_cfg_mapping_for_mask:
            for bench_col in _canonical_benchmark_columns(
                benchmarks_cfg_mapping_for_mask,
                available_columns=cleaned.columns,
            ):
                inception_mask_skip_cols.add(str(bench_col))
        portfolio_cfg = getattr(cfg, "portfolio", None) or {}
        if isinstance(portfolio_cfg, Mapping):
            indices_for_mask = cast(list[str] | None, portfolio_cfg.get("indices_list")) or []
            inception_mask_skip_cols |= {str(col) for col in indices_for_mask}
        # Apply: before inception -> NaN; never-active columns -> NaN
        for col, inc in inception_raw.items():
            if col not in cleaned.columns:
                continue
            if str(col) in inception_mask_skip_cols:
                # Flat risk-free / benchmark / index series are valid inputs.
                continue
            if inc is None:
                cleaned[col] = np.nan
                continue
            try:
                cleaned.loc[cleaned.index < inc, col] = np.nan
            except Exception:  # pragma: no cover - best effort
                pass

        # Drop columns that are entirely missing after masking.
        columns_before_mask = set(cleaned.columns)
        cleaned = cleaned.dropna(axis=1, how="all")
        inception_mask_dropped = sorted(columns_before_mask - set(cleaned.columns))
        # Persist for debugging/export consumers.
        cleaned.attrs = dict(cleaned.attrs)
        if inception_mask_dropped:
            cleaned.attrs["inception_mask_dropped"] = inception_mask_dropped
        cleaned.attrs["inception_dates"] = {
            k: (v.strftime("%Y-%m-%d") if v is not None else None) for k, v in inception_raw.items()
        }
    except Exception:  # pragma: no cover - defensive
        inception_mask_dropped = []

    membership_required = bool(data_settings.get("universe_membership_path"))
    membership_frame = membership if membership is not None else None
    if membership_frame is not None and membership_frame.empty:
        membership_frame = None
    membership_windows: MembershipTable | None = None
    if membership_frame is not None:
        membership_windows = _membership_table_from_frame(membership_frame)
    elif membership_required:
        raise ValueError(
            "cfg.data['universe_membership_path'] was provided; pass a membership "
            "DataFrame via the 'membership' argument or call run_from_config()."
        )

    if membership_windows:
        missing_entries = sorted(
            asset for asset in cleaned.columns if asset not in membership_windows
        )
        if missing_entries:
            preview = ", ".join(missing_entries[:5])
            raise ValueError(
                "Universe membership is missing effective_date entries for: "
                f"{preview}" + ("…" if len(missing_entries) > 5 else "")
            )
        cleaned = apply_membership_windows(cleaned, membership_windows)
        cleaned = cleaned.dropna(how="all")
        if cleaned.empty:
            raise ValueError("Universe membership removed all rows for analysis")

    # Restore Date column for downstream consumers
    df = cleaned.reset_index()
    preprocessing_cfg = getattr(cfg, "preprocessing", {}) or {}
    observed_freq: str | None = None
    if not df.empty and "Date" in df.columns:
        try:
            observed_freq = pd.infer_freq(pd.DatetimeIndex(df["Date"]))
        except Exception:  # pragma: no cover - inference best effort
            observed_freq = None
    df.attrs["calendar_settings"] = {
        "frequency": observed_freq or data_settings.get("frequency"),
        "timezone": data_settings.get("timezone", "UTC"),
        "holiday_calendar": preprocessing_cfg.get("holiday_calendar"),
    }
    df.attrs[WINSORISE_ATTR] = _resolve_winsorise_settings(preprocessing_cfg)

    # If policy is not threshold-hold, use the Phase‑1 style per-period runs.
    missing_policy_metadata = {
        "missing_policy_applied": not skip_missing_policy,
        "missing_policy_reason": missing_policy_reason,
        "missing_policy_spec": policy_spec,
        "missing_policy_message": missing_policy_diagnostic.get("message"),
    }
    dropped_asset_details.extend(
        {"name": name, "reason": "inception_mask"} for name in inception_mask_dropped
    )
    if dropped_asset_details:
        missing_policy_metadata["dropped_asset_details"] = dropped_asset_details
    tc_bps, slippage_bps = _resolve_portfolio_cost_bps(cfg.portfolio)
    resolved_monthly_cost = _resolve_pipeline_monthly_cost(
        getattr(cfg, "run", {}) or {},
        cfg.portfolio,
    )

    if str(cfg.portfolio.get("policy", "").lower()) != "threshold_hold":
        return _run_phase1_multi_periods(
            cfg,
            df,
            missing_policy_metadata=missing_policy_metadata,
            missing_policy_diagnostic=missing_policy_diagnostic,
            policy_spec=policy_spec,
            missing_limit_cfg=missing_limit_cfg,
            risk_free_column_cfg=risk_free_column_cfg,
            allow_risk_free_fallback_cfg=allow_risk_free_fallback_cfg,
            regime_cfg=regime_cfg,
            trend_spec=trend_spec,
            resolved_monthly_cost=resolved_monthly_cost,
        )

    return _run_threshold_hold_multi_periods(
        cfg,
        df,
        data_settings=data_settings,
        missing_policy_metadata=missing_policy_metadata,
        missing_policy_diagnostic=missing_policy_diagnostic,
        risk_free_column_cfg=risk_free_column_cfg,
        allow_risk_free_fallback_cfg=allow_risk_free_fallback_cfg,
        regime_cfg=regime_cfg,
        trend_spec=trend_spec,
        tc_bps=tc_bps,
        slippage_bps=slippage_bps,
    )


def _run_threshold_hold_multi_periods(
    cfg: Any,
    df: pd.DataFrame,
    *,
    data_settings: Mapping[str, Any],
    missing_policy_metadata: Mapping[str, Any],
    missing_policy_diagnostic: Mapping[str, Any],
    risk_free_column_cfg: str | None,
    allow_risk_free_fallback_cfg: bool,
    regime_cfg: Mapping[str, Any],
    trend_spec: Any,
    tc_bps: float,
    slippage_bps: float,
) -> List[MultiPeriodPeriodResult]:
    """Run the threshold-hold multi-period path."""
    # Threshold-hold path with Bayesian weighting
    periods = generate_periods(cfg.model_dump())
    winsorise_settings = (
        df.attrs.get(WINSORISE_ATTR) if isinstance(getattr(df, "attrs", None), dict) else None
    )

    # Multi-period engine normalizes data to month-end cadence.
    # Keep metric annualisation consistent with monthly returns.
    periods_per_year = 12

    # Minimum history is user-configurable (expressed in the same units as the
    # multi-period frequency). Enforce at universe build time so funds cannot be
    # scored/selected before they have sufficient return history.
    mp_cfg = cast(dict[str, Any], cfg.model_dump().get("multi_period", {}) or {})
    freq_raw = str(mp_cfg.get("frequency", "A") or "A").upper()
    if freq_raw in ("A", "YE", "ANNUAL", "ANNUALLY"):
        _months_per_period = 12
    elif freq_raw in ("Q", "QE", "QUARTERLY"):
        _months_per_period = 3
    else:
        _months_per_period = 1
    try:
        min_history_periods = int(
            mp_cfg.get("min_history_periods") or mp_cfg.get("in_sample_len") or 1
        )
    except (TypeError, ValueError):
        min_history_periods = int(mp_cfg.get("in_sample_len") or 1)
    min_history_periods = max(1, min_history_periods)
    # Never allow min-history to exceed the configured lookback.
    try:
        in_sample_len_periods = int(mp_cfg.get("in_sample_len") or min_history_periods)
    except (TypeError, ValueError):
        in_sample_len_periods = min_history_periods
    if in_sample_len_periods > 0:
        min_history_periods = min(min_history_periods, in_sample_len_periods)
    min_history_months = min_history_periods * _months_per_period

    indices_list = cast(list[str] | None, cfg.portfolio.get("indices_list")) or []
    # Benchmarks are inputs/diagnostics, not investable holdings.
    # Exclude their columns from the candidate universe even if they are
    # numeric and present in the returns frame.
    benchmarks_cfg = cast(object, getattr(cfg, "benchmarks", None))
    benchmarks_cfg_mapping: Mapping[str, Any] | None = (
        benchmarks_cfg if isinstance(benchmarks_cfg, Mapping) else None
    )
    benchmark_cols: list[str] = []
    if benchmarks_cfg_mapping:
        candidates = _canonical_benchmark_columns(
            benchmarks_cfg_mapping,
            available_columns=df.columns,
        )
        column_lookup = {str(column).strip().lower(): str(column) for column in df.columns}
        seen: set[str] = set()
        for raw in candidates:
            resolved = column_lookup.get(str(raw).strip().lower())
            if resolved is None or resolved in seen:
                continue
            seen.add(resolved)
            benchmark_cols.append(resolved)
    resolved_rf_col, _resolver_fund_cols, resolved_rf_source = _resolve_risk_free_column(
        df,
        date_col="Date",
        indices_list=indices_list,
        risk_free_column=risk_free_column_cfg,
        allow_risk_free_fallback=allow_risk_free_fallback_cfg,
    )

    # Build a stable investable universe list.
    # If the risk-free column was *configured*, it should not be treated as an
    # investable fund. If it was selected via *fallback* heuristics (e.g.,
    # lowest-vol proxy), keep it investable; the fallback column may be a
    # genuine fund return series.
    numeric_cols_all = [c for c in df.select_dtypes("number").columns if c != "Date"]
    idx_set = {str(c) for c in indices_list}
    idx_set |= {str(c) for c in benchmark_cols}
    resolved_fund_candidates = [c for c in numeric_cols_all if c not in idx_set]
    if resolved_rf_source == "configured" and resolved_rf_col:
        resolved_fund_candidates = [c for c in resolved_fund_candidates if c != resolved_rf_col]
    elif resolved_rf_source == "fallback" and resolved_rf_col:
        # Fallback RF selection can legitimately pick a true cash proxy (flat
        # zero-return series). Treat such near-constant columns as non-investable
        # so they don't enter selection/score frames.
        if resolved_rf_col in df.columns:
            try:
                vals = pd.to_numeric(df[resolved_rf_col], errors="coerce").dropna()
                if not vals.empty and float(vals.std(ddof=0)) <= 1e-12:
                    resolved_fund_candidates = [
                        c for c in resolved_fund_candidates if c != resolved_rf_col
                    ]
            except Exception:  # pragma: no cover - defensive
                pass

    # --- helpers --------------------------------------------------------
    def _parse_month(s: str) -> pd.Timestamp:
        return pd.to_datetime(f"{s}-01", utc=True).tz_localize(None) + pd.offsets.MonthEnd(0)

    regime_settings = normalise_settings(regime_cfg)
    regime_frequency = str(data_settings.get("frequency") or "M")
    regime_ppy = float(periods_per_year_from_code(regime_frequency))
    max_turnover_cfg = cfg.portfolio.get("max_turnover", 1.0)

    def _valid_universe(
        full: pd.DataFrame,
        in_start: str,
        in_end: str,
        out_start: str,
        out_end: str,
        *,
        require_out_sample: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str], str]:
        date_col = "Date"
        sub = full.copy()
        sub[date_col] = pd.to_datetime(sub[date_col], utc=True).dt.tz_localize(None)
        sub.sort_values(date_col, inplace=True)
        in_sdate, in_edate = _parse_month(in_start), _parse_month(in_end)
        out_sdate, out_edate = _parse_month(out_start), _parse_month(out_end)
        in_df = sub[(sub[date_col] >= in_sdate) & (sub[date_col] <= in_edate)].set_index(date_col)
        out_df = sub[(sub[date_col] >= out_sdate) & (sub[date_col] <= out_edate)].set_index(
            date_col
        )
        if in_df.empty or out_df.empty:
            return in_df, out_df, [], ""
        numeric_cols = [c for c in sub.select_dtypes("number").columns if c != date_col]
        idx_set = {str(c) for c in indices_list}
        idx_set |= {str(c) for c in benchmark_cols}
        fund_cols = [c for c in resolved_fund_candidates if c in numeric_cols and c not in idx_set]

        if not fund_cols:
            return in_df, out_df, [], resolved_rf_col

        # Keep only funds with sufficient in-sample history (last N months
        # present). Optionally also require complete out-of-sample data.
        # Note: risk metrics require at least 2 observations.
        required_in_months = max(2, int(min_history_months))
        required_in_months = min(required_in_months, int(len(in_df)))

        if required_in_months <= 0:
            return in_df, out_df, [], resolved_rf_col

        in_tail = in_df[fund_cols].tail(required_in_months)
        in_ok = ~in_tail.isna().any()
        if require_out_sample:
            out_ok = ~out_df[fund_cols].isna().any()
            fund_cols = [
                c for c in fund_cols if bool(in_ok.get(c, False)) and bool(out_ok.get(c, False))
            ]
        else:
            # For scoring purposes (e.g., hiring candidates), only require
            # sufficient in-sample data; out-of-sample data will be checked
            # separately when deciding which funds to actually hold.
            fund_cols = [c for c in fund_cols if bool(in_ok.get(c, False))]

        # Guardrail: exclude funds that are effectively inactive/flatlined at
        # ~0.0 (often vendor pre-inception encoding) even if they are non-missing.
        #
        # Note: Do NOT exclude all constant-return series (std == 0) because
        # downstream metrics code already sanitizes degenerate ratios; callers
        # and tests rely on constant-but-nonzero series remaining eligible.
        if fund_cols:
            try:
                in_abs_max = in_df[fund_cols].astype(float).abs().max()
                # Only use in-sample activity for the "inactive" heuristic.
                # Out-of-sample windows can legitimately contain 0.0 returns.
                active = in_abs_max > NUMERICAL_TOLERANCE_HIGH
                fund_cols = [c for c in fund_cols if bool(active.get(c, False))]
            except Exception:  # pragma: no cover - defensive
                pass
        if winsorise_settings and winsorise_settings.get("enabled"):
            in_df, out_df, _ = _apply_winsorise_causal_windows(
                in_df,
                out_df,
                settings=winsorise_settings,
            )
        return in_df, out_df, fund_cols, resolved_rf_col

    def _score_frame(
        in_df: pd.DataFrame,
        funds: list[str],
        *,
        risk_free_override: float | pd.Series | None,
        benchmark: pd.Series | None,
        periods_per_year: int,
    ) -> pd.DataFrame:
        # Compute metrics frame for the in-sample window (vectorised)
        from ..core.path_metrics import compute_metric_series as _compute_metric_series
        from ..core.rank_selection import RiskStatsConfig

        # IMPORTANT: Do not silently compute RF-sensitive metrics (Sharpe,
        # Sortino, IR) against a 0.0 risk-free unless the caller explicitly
        # enabled an override (constant RF). When no override is provided,
        # fail fast so the caller can supply a risk-free series/column.
        stats_cfg = RiskStatsConfig(
            risk_free=float("nan"),
            periods_per_year=periods_per_year,
        )
        # Canonical metrics as produced by
        # single_period_run/_compute_metric_series
        metrics = [
            "AnnualReturn",
            "Volatility",
            "Sharpe",
            "Sortino",
            "InformationRatio",
            "MaxDrawdown",
        ]
        column_names = [
            "CAGR",
            "Volatility",
            "Sharpe",
            "Sortino",
            "InformationRatio",
            "MaxDrawdown",
        ]
        if benchmark is not None:
            metrics.append("Alpha")
            column_names.append("Alpha")
        parts: list[pd.Series] = []
        for m in metrics:
            kwargs: dict[str, Any] = {}
            if risk_free_override is not None:
                kwargs["risk_free_override"] = risk_free_override
            if benchmark is not None:
                kwargs["benchmark"] = benchmark
            parts.append(
                _compute_metric_series(
                    in_df[funds],
                    m,
                    stats_cfg,
                    **kwargs,
                )
            )
        sf = pd.concat(parts, axis=1)
        sf.columns = column_names
        sf = sf.astype(float)
        # Ensure degenerate series (e.g., constant returns -> 0 volatility)
        # do not wipe the investable universe by producing NaN/Inf metrics.
        sf = sf.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return sf

    def _ensure_zscore(sf: pd.DataFrame, metric: str) -> pd.DataFrame:
        col = metric if metric in sf.columns else "Sharpe"
        s = sf[col].astype(float)
        mu, sigma = float(s.mean()), float(s.std(ddof=0))
        if not pd.notna(sigma) or sigma == 0:
            z = pd.Series(0.0, index=s.index, dtype=float)
        else:
            z = (s - mu) / sigma
        out = sf.copy()
        out["zscore"] = z
        return out

    # Build selector and weighting
    from ..selector import create_selector_by_name

    portfolio_cfg = cast(dict[str, Any], cfg.portfolio)
    th_cfg = dict(portfolio_cfg.get("threshold_hold", {}) or {})

    def _parse_optional_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    z_exit_hard = _parse_optional_float(th_cfg.get("z_exit_hard"))

    rank_cfg, inclusion_approach, target_n, target_n_is_explicit = _resolve_rank_target(
        portfolio_cfg,
        th_cfg,
    )
    seed_metric = cast(
        str,
        (cfg.portfolio.get("selector", {}) or {}).get("params", {}).get("rank_column", "Sharpe"),
    )
    selector = create_selector_by_name("rank", top_n=target_n, rank_column=seed_metric)

    rank_pct = float(rank_cfg.get("pct", 0.10))  # For top_pct mode
    rank_threshold = float(rank_cfg.get("threshold", 1.0))  # For threshold mode
    rank_score_by = str(rank_cfg.get("score_by", "blended"))
    rank_blended_weights = rank_cfg.get("blended_weights")
    # Transform: zscore for threshold mode, raw for ranking modes
    rank_transform = str(rank_cfg.get("transform", "raw"))
    try:
        bottom_k = int(rank_cfg.get("bottom_k") or 0)
    except (TypeError, ValueError):
        bottom_k = 0
    bottom_k = max(0, bottom_k)

    # Portfolio constraints
    constraints = cast(dict[str, Any], cfg.portfolio.get("constraints", {}))
    mp_cfg = cast(dict[str, Any], cfg.model_dump().get("multi_period", {}) or {})
    max_funds_raw = constraints.get("max_funds")
    if max_funds_raw is None:
        max_funds_raw = mp_cfg.get("max_funds")
    max_funds = int(max_funds_raw) if max_funds_raw is not None else 10
    min_funds_raw = constraints.get("min_funds")
    if min_funds_raw is None:
        min_funds_raw = mp_cfg.get("min_funds")
    try:
        min_funds = int(min_funds_raw) if min_funds_raw is not None else 0
    except (TypeError, ValueError):
        min_funds = 0
    min_funds = max(0, min_funds)
    if max_funds > 0:
        min_funds = min(min_funds, max_funds)

    cooldown_periods_raw = portfolio_cfg.get("cooldown_periods")
    try:
        cooldown_periods = int(cooldown_periods_raw) if cooldown_periods_raw is not None else 0
    except (TypeError, ValueError):
        cooldown_periods = 0
    cooldown_periods = max(0, cooldown_periods)
    sticky_add_raw = portfolio_cfg.get("sticky_add_x")
    sticky_drop_raw = portfolio_cfg.get("sticky_drop_y")
    try:
        sticky_add_periods = max(1, int(sticky_add_raw or 1))
    except (TypeError, ValueError):
        sticky_add_periods = 1
    try:
        sticky_drop_periods = max(1, int(sticky_drop_raw or 1))
    except (TypeError, ValueError):
        sticky_drop_periods = 1
    min_w_bound = float(constraints.get("min_weight", 0.05))  # decimal
    max_w_bound = float(constraints.get("max_weight", 0.18))  # decimal
    raw_max_active = constraints.get("max_active_positions")
    try:
        max_active_positions = int(raw_max_active) if raw_max_active is not None else None
    except (TypeError, ValueError):
        max_active_positions = None
    if max_active_positions is not None and max_active_positions <= 0:
        max_active_positions = None
    min_weight_strikes_raw = constraints.get("min_weight_strikes")
    # Low-weight replacement triggers after N consecutive periods where the
    # natural (pre-bounds) weight falls below min_weight. Default to 2 for
    # conservative default, but respect explicit configuration.
    low_min_strikes_req = 2
    if min_weight_strikes_raw is not None:
        try:
            low_min_strikes_req = max(1, int(min_weight_strikes_raw))
        except (TypeError, ValueError):
            low_min_strikes_req = 2

    portfolio_for_weighting = _portfolio_weighting_config(cfg)

    (
        weighting,
        use_risk_weighting,
        risk_weight_engine,
        weight_engine_fallback,
        weighting_scheme,
    ) = _resolve_portfolio_weighting(portfolio_for_weighting)

    policy_cfg = cast(dict[str, Any], cfg.portfolio.get("weight_policy") or {})
    policy_mode = str(policy_cfg.get("mode", policy_cfg.get("policy", "drop"))).lower()
    min_assets_policy = int(policy_cfg.get("min_assets", 1) or 0)

    # Check if random selection mode - if so, disable z-score based entry/exit
    selection_mode = cfg.portfolio.get("selection_mode", "rank")
    is_random_mode = selection_mode == "random"

    # Buy-and-hold mode: hold initial selection, only replace when funds disappear
    is_buy_and_hold = selection_mode == "buy_and_hold"
    buy_hold_cfg = cast(dict[str, Any], portfolio_cfg.get("buy_and_hold", {}) or {})
    buy_hold_initial = str(buy_hold_cfg.get("initial_method", "top_n"))
    buy_hold_n = int(buy_hold_cfg.get("n", target_n))
    buy_hold_pct = float(buy_hold_cfg.get("pct", rank_pct))
    buy_hold_threshold = float(buy_hold_cfg.get("threshold", rank_threshold))

    rebalancer = Rebalancer(cfg.model_dump())

    # --- main loop ------------------------------------------------------
    # Pre-index returns once for intra-period rebalance snapshots.
    df_indexed = df.copy()
    df_indexed["Date"] = pd.to_datetime(df_indexed["Date"], utc=True).dt.tz_localize(None)
    df_indexed.sort_values("Date", inplace=True)
    df_indexed = df_indexed.set_index("Date")

    results: List[MultiPeriodPeriodResult] = []
    prev_weights: pd.Series | None = None
    prev_final_weights: pd.Series | None = None
    # Transaction cost and turnover-cap controls (Issue #429, #5393)
    lambda_tc = float(cfg.portfolio.get("lambda_tc", 0.0) or 0.0)
    low_weight_strikes: dict[str, int] = {}
    cooldown_book: dict[str, int] = {}
    add_streaks: dict[str, int] = {}
    drop_streaks: dict[str, int] = {}
    min_tenure_raw = cfg.portfolio.get("min_tenure_n")
    try:
        min_tenure_n = int(min_tenure_raw) if min_tenure_raw is not None else 0
    except (TypeError, ValueError):
        min_tenure_n = 0
    if min_tenure_n < 0:
        min_tenure_n = 0
    holdings_tenure: dict[str, int] = {}

    def _firm(name: str) -> str:
        return str(name).split()[0] if isinstance(name, str) and name else str(name)

    def _eligible_sticky_add(manager: str) -> bool:
        if sticky_add_periods <= 1:
            return True
        return int(add_streaks.get(manager, 0)) >= sticky_add_periods

    def _min_tenure_protected(holdings: Iterable[str], score_frame: pd.DataFrame) -> set[str]:
        if min_tenure_n <= 0:
            return set()
        protected: set[str] = set()
        for mgr in holdings:
            mgr_str = str(mgr)
            if int(holdings_tenure.get(mgr_str, 0)) < min_tenure_n:
                protected.add(mgr_str)
        return protected

    def _min_tenure_guard(holdings: Iterable[str]) -> set[str]:
        if min_tenure_n <= 0:
            return set()
        protected: set[str] = set()
        for mgr in holdings:
            mgr_str = str(mgr)
            if int(holdings_tenure.get(mgr_str, 0)) < min_tenure_n:
                protected.add(mgr_str)
        return protected

    def _reapply_min_tenure_guard(
        holdings: list[str],
        *,
        before_reb: set[str],
        score_frame: pd.DataFrame,
        blocked: set[str],
        events: list[dict[str, object]],
        logged: set[str],
        stage: str,
    ) -> list[str]:
        if min_tenure_n <= 0 or not blocked:
            return holdings
        existing = {str(h) for h in holdings}
        for mgr in sorted(blocked):
            if mgr in existing or mgr not in before_reb:
                continue
            if mgr not in score_frame.index:
                continue
            holdings.append(mgr)
            existing.add(mgr)
            if mgr in logged:
                continue
            events.append(
                {
                    "action": "skipped",
                    "manager": mgr,
                    "firm": _firm(mgr),
                    "reason": "min_tenure",
                    "detail": (
                        f"tenure={int(holdings_tenure.get(mgr, 0))}/"
                        f"{min_tenure_n}; stage={stage}"
                    ),
                }
            )
            logged.add(mgr)
        return holdings

    def _start_cooldown(exited: Iterable[str]) -> None:
        if cooldown_periods <= 0:
            return
        for mgr in exited:
            mgr_str = str(mgr)
            if not mgr_str:
                continue
            cooldown_book[mgr_str] = max(
                int(cooldown_book.get(mgr_str, 0)),
                int(cooldown_periods) + 1,
            )

    def _dedupe_one_per_firm(sf: pd.DataFrame, holdings: list[str], metric: str) -> list[str]:
        if not holdings:
            return holdings
        col = metric if metric in sf.columns else "Sharpe"
        ascending = col in ASCENDING_METRICS
        # sort candidates by metric (and zscore as tiebreaker) best-first
        tmp = sf.loc[
            [h for h in holdings if h in sf.index],
            [col, "zscore" if "zscore" in sf.columns else col],
        ].copy()
        if "zscore" not in tmp.columns:
            tmp["zscore"] = 0.0
        tmp["_firm"] = [_firm(ix) for ix in tmp.index]
        tmp.sort_values([col, "zscore"], ascending=[ascending, False], inplace=True)
        seen: set[str] = set()
        deduped: list[str] = []
        for fund in tmp.index:
            f = _firm(fund)
            if f in seen:
                continue
            seen.add(f)
            deduped.append(fund)
        return deduped

    def _dedupe_one_per_firm_with_events(
        sf: pd.DataFrame,
        holdings: list[str],
        metric: str,
        events: list[dict[str, object]],
        protected: set[str] | None = None,
    ) -> list[str]:
        before = [str(h) for h in holdings]
        if protected:
            protected_set = {str(h) for h in protected}
            protected_firms = {_firm(h) for h in protected_set}
            col = metric if metric in sf.columns else "Sharpe"
            ascending = col in ASCENDING_METRICS
            tmp = sf.loc[
                [h for h in before if h in sf.index],
                [col, "zscore" if "zscore" in sf.columns else col],
            ].copy()
            if "zscore" not in tmp.columns:
                tmp["zscore"] = 0.0
            tmp["_firm"] = [_firm(ix) for ix in tmp.index]
            tmp.sort_values([col, "zscore"], ascending=[ascending, False], inplace=True)
            seen: set[str] = set()
            after: list[str] = []
            for fund in tmp.index:
                firm = _firm(fund)
                if fund in protected_set:
                    after.append(fund)
                    continue
                if firm in seen or firm in protected_firms:
                    continue
                seen.add(firm)
                after.append(fund)
        else:
            after = _dedupe_one_per_firm(sf, before, metric)
        removed = sorted(set(before) - set(after))
        for mgr in removed:
            events.append(
                {
                    "action": "dropped",
                    "manager": mgr,
                    "firm": _firm(mgr),
                    "reason": "one_per_firm",
                    "detail": "removed duplicate firm holding",
                }
            )
        return after

    def _rank_scores_for_bottom_k(
        score_frame: pd.DataFrame,
    ) -> tuple[pd.Series, bool]:
        if score_frame.empty:
            return pd.Series(dtype=float), False
        use_seed_metric = inclusion_approach == "top_n" and not is_buy_and_hold
        score_by = seed_metric if use_seed_metric else rank_score_by
        blended_weights = None if use_seed_metric else rank_blended_weights
        transform = "raw" if use_seed_metric else rank_transform

        if score_by == "blended" and blended_weights:
            total_w = sum(blended_weights.values())
            if total_w > 0:
                norm_w = {k: v / total_w for k, v in blended_weights.items()}
            else:
                norm_w = {"Sharpe": 1.0}
            combo = pd.Series(0.0, index=score_frame.index, dtype=float)
            for m, w in norm_w.items():
                if m in score_frame.columns:
                    col_series = normalize_metric_scores(score_frame[m], m)
                    mu = float(col_series.mean())
                    sigma = float(col_series.std(ddof=0))
                    z = (
                        (col_series - mu) / sigma
                        if sigma > 0
                        else pd.Series(0.0, index=col_series.index)
                    )
                    if m in ASCENDING_METRICS:
                        z = -z
                    combo += w * z
            scores = combo
        else:
            score_col = score_by if score_by in score_frame.columns else "Sharpe"
            if score_col not in score_frame.columns:
                if score_frame.columns.empty:
                    return pd.Series(dtype=float), False
                score_col = str(score_frame.columns[0])
            scores = normalize_metric_scores(score_frame[score_col], score_by)

        if transform == "rank":
            scores = scores.rank(
                ascending=ranking_sort_ascending(score_by),
                pct=False,
            )
        elif transform == "zscore":
            mu, sigma = scores.mean(), scores.std(ddof=0)
            if sigma > 0:
                scores = (scores - mu) / sigma
            else:
                scores = pd.Series(0.0, index=scores.index)

        ascending = ranking_sort_ascending(score_by, transform=transform)

        return scores, ascending

    def _filter_entry_frame(score_frame: pd.DataFrame) -> pd.DataFrame:
        filtered = score_frame
        if bottom_k <= 0 or filtered.empty:
            return filtered
        scores, ascending = _rank_scores_for_bottom_k(filtered)
        if scores.empty:
            return filtered
        ordered = scores.sort_values(ascending=ascending).index
        if bottom_k >= len(ordered):
            return filtered.iloc[0:0]
        keep = ordered[:-bottom_k]
        return filtered.loc[keep]

    def _threshold_ranked_funds(score_frame: pd.DataFrame) -> list[str]:
        if inclusion_approach != "threshold":
            return [str(ix) for ix in score_frame.index]
        eligible_frame = _filter_entry_frame(score_frame)
        scores, ascending = _rank_scores_for_bottom_k(eligible_frame)
        if scores.empty:
            return []
        mask = scores <= rank_threshold if ascending else scores >= rank_threshold
        return [str(ix) for ix in scores[mask].sort_values(ascending=ascending).index]

    def _threshold_eligible_funds(score_frame: pd.DataFrame) -> set[str]:
        return set(_threshold_ranked_funds(score_frame))

    def _filter_entry_candidates(candidates: list[str], score_frame: pd.DataFrame) -> list[str]:
        if not candidates:
            return candidates
        eligible_frame = _filter_entry_frame(score_frame)
        if eligible_frame.empty:
            return []
        eligible = {str(ix) for ix in eligible_frame.index}
        eligible &= _threshold_eligible_funds(score_frame)
        return [str(ix) for ix in candidates if str(ix) in eligible]

    def _threshold_selection_shortfall(
        score_frame: pd.DataFrame,
        *,
        selected_count: int,
        seed_period: bool,
    ) -> dict[str, object] | None:
        if inclusion_approach != "threshold":
            return None
        target_funds: int | None = None
        if seed_period and target_n_is_explicit:
            target_funds = target_n if max_funds <= 0 else min(target_n, max_funds)
        requested_funds = max(min_funds, target_funds or 0)
        if requested_funds <= selected_count:
            return None
        return {
            "reason": "threshold_hard_gate",
            "threshold": rank_threshold,
            "eligible_funds": len(_threshold_eligible_funds(score_frame)),
            "selected_funds": selected_count,
            "target_funds": target_funds,
            "min_funds": min_funds,
        }

    def _hard_exit_forced(holdings: Iterable[str], score_frame: pd.DataFrame) -> set[str]:
        if z_exit_hard is None or "zscore" not in score_frame.columns:
            return set()
        z = pd.to_numeric(score_frame["zscore"], errors="coerce")
        forced: set[str] = set()
        for mgr in holdings:
            mgr_str = str(mgr)
            if mgr_str not in z.index:
                continue
            val = z.get(mgr_str)
            if pd.notna(val) and float(val) <= z_exit_hard + NUMERICAL_TOLERANCE_HIGH:
                forced.add(mgr_str)
        return forced

    def _apply_policy_to_weights(
        weights_obj: pd.DataFrame | pd.Series | Mapping[str, float],
        signals: pd.Series | None,
    ) -> pd.Series:
        cleaned = apply_weight_policy(
            _as_weight_series(weights_obj),
            signals,
            mode=policy_mode,
            min_assets=min_assets_policy,
            previous=prev_weights,
        )
        if not cleaned.empty:
            return cleaned
        base = _as_weight_series(weights_obj)
        base = base.replace([np.inf, -np.inf], np.nan).dropna()
        if base.empty:
            return cleaned
        logger.warning(
            "Weight policy removed all holdings; falling back to equal weights for %d assets.",
            len(base),
        )
        return pd.Series(1.0 / len(base), index=base.index, dtype=float)

    def _ensure_holdings_weights(
        weights: pd.Series,
        holdings: list[str],
        *,
        min_weight: float,
    ) -> pd.Series:
        if not holdings:
            return weights
        holdings_index = [str(h) for h in holdings]
        expanded = weights.reindex(holdings_index).fillna(0.0)
        missing = expanded.abs() <= NUMERICAL_TOLERANCE_HIGH
        if missing.any():
            floor = max(float(min_weight), float(NUMERICAL_TOLERANCE_HIGH))
            expanded.loc[missing] = floor
        return expanded

    def _enforce_min_funds(
        sf: pd.DataFrame,
        holdings: list[str],
        *,
        before_reb: set[str] | None,
        cooldowns: Mapping[str, int] | None,
        desired_min: int,
        events: list[dict[str, object]],
    ) -> list[str]:
        if desired_min <= 0:
            return holdings
        if len(holdings) >= desired_min:
            return holdings
        seen_firms = {_firm(str(h)) for h in holdings}
        # Prefer fresh additions (exclude managers previously held this period
        # to avoid silently undoing intended drops).
        excluded = set(before_reb or set())
        in_cooldown = set(cooldowns or {})
        candidates = [
            str(c)
            for c in sf.index
            if str(c) not in holdings
            and str(c) not in excluded
            and str(c) not in in_cooldown
            and _eligible_sticky_add(str(c))
        ]
        candidates = _filter_entry_candidates(candidates, sf)
        if not candidates:
            candidates = [
                str(c)
                for c in sf.index
                if str(c) not in holdings
                and str(c) not in in_cooldown
                and _eligible_sticky_add(str(c))
            ]
            candidates = _filter_entry_candidates(candidates, sf)
        if not candidates:
            return holdings
        # In random mode, shuffle candidates randomly instead of ranking by zscore.
        # Use a period-specific seed so different periods get different shuffles.
        if is_random_mode:
            period_seed_base = _seed_or_default(getattr(cfg, "seed", None))
            period_seed = _stable_period_seed(period_seed_base, str(pt))
            rng = np.random.default_rng(period_seed)
            rng.shuffle(candidates)
            ranked = candidates
        else:
            ranked = sf.loc[candidates].sort_values("zscore", ascending=False).index
        for c in ranked:
            if len(holdings) >= desired_min:
                break
            mgr = str(c)
            firm = _firm(mgr)
            if firm in seen_firms:
                continue
            holdings.append(mgr)
            seen_firms.add(firm)
            events.append(
                {
                    "action": "added",
                    "manager": mgr,
                    "firm": firm,
                    "reason": "min_funds",
                    "detail": f"enforced minimum holdings={desired_min}",
                }
            )
        return holdings

    def _compute_weights(
        sf: pd.DataFrame,
        holdings: list[str],
        date: pd.Timestamp,
        returns_window: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute portfolio weights using risk or score weighting.

        When ``use_risk_weighting`` is True and ``risk_weight_engine`` is set,
        compute weights using the risk-based engine (risk_parity, hrp, etc.).
        Otherwise use the configured score-weighting object.
        """
        if weighting_scheme == "custom":
            return _configured_custom_weighting(portfolio_for_weighting, holdings)
        if use_risk_weighting and risk_weight_engine is not None:
            # Risk-based weighting requires returns data
            try:
                if returns_window is not None and not returns_window.empty:
                    subset = returns_window.reindex(columns=holdings).dropna(axis=1, how="all")
                else:
                    # Fall back to score frame data if no returns window provided
                    subset = sf.loc[holdings]
                if subset.empty or len(subset.columns) < 2:
                    # Not enough data for covariance - fall back to equal weights
                    return weighting.weight(sf.loc[holdings], date)
                cov = subset.cov()
                if cov.isnull().all().all() or cov.empty:
                    return weighting.weight(sf.loc[holdings], date)
                w_series = risk_weight_engine.weight(cov)
                # Ensure all holdings have weights (fill missing with zero)
                # Note: holdings not in returns_window will get 0 weight here
                w_series = w_series.reindex(holdings).fillna(0.0)
                total = w_series.sum()
                if total > 1e-9:
                    w_series = w_series / total
                return pd.DataFrame({"weight": w_series}, index=w_series.index)
            except Exception:  # pragma: no cover - best-effort fallback
                return weighting.weight(sf.loc[holdings], date)
        else:
            return weighting.weight(sf.loc[holdings], date)

    for pt in periods:
        seed_period = prev_weights is None or prev_weights.empty
        prepared_period = _prepare_threshold_hold_period(
            _ThresholdHoldPeriodInput(
                pt=pt,
                cooldown_periods=cooldown_periods,
                cooldown_book=cooldown_book,
                valid_universe=_valid_universe,
                df=df,
                missing_policy_diagnostic=missing_policy_diagnostic,
            )
        )
        period_ts = prepared_period.period_ts
        in_df = prepared_period.in_df
        out_df = prepared_period.out_df
        fund_cols = prepared_period.fund_cols
        if prepared_period.placeholder is not None:
            results.append(prepared_period.placeholder)
            continue
        metrics_cfg = cast(dict[str, Any], getattr(cfg, "metrics", {}) or {})
        rf_override_enabled = bool(metrics_cfg.get("rf_override_enabled", False))
        rf_rate_annual = float(metrics_cfg.get("rf_rate_annual", 0.0) or 0.0)
        # Convert annualised RF to a per-period return.
        # Use geometric conversion so 2% annual becomes ~0.165% monthly.
        rf_rate_periodic = (1.0 + rf_rate_annual) ** (1.0 / float(periods_per_year)) - 1.0

        # UI semantics:
        # - override disabled: use the selected risk-free column series (if available)
        # - override enabled: ignore the RF column and use a constant RF rate
        rf_override: float | pd.Series | None
        if rf_override_enabled:
            rf_override = float(rf_rate_periodic)
        elif resolved_rf_col and resolved_rf_col in in_df.columns:
            rf_override = in_df[resolved_rf_col]
        else:
            rf_override = None

        if (not rf_override_enabled) and rf_override is None:
            raise ValueError(
                "Risk-free override is disabled but no risk-free series is available. "
                "Select a risk-free column (data.risk_free_column) or enable metrics.rf_override_enabled."
            )

        sf = _score_frame(
            in_df,
            fund_cols,
            risk_free_override=rf_override,
            benchmark=(
                in_df[benchmark_cols[0]] if benchmark_cols and benchmark_cols[0] in in_df else None
            ),
            periods_per_year=int(periods_per_year),
        )
        metric = cast(str, th_cfg.get("metric", "Sharpe"))

        if metric == "blended" and "blended" not in sf.columns:
            from ..core.rank_selection import RiskStatsConfig, blended_score

            blended_weights = cast(
                dict[str, float] | None,
                th_cfg.get("blended_weights")
                or (cfg.portfolio.get("rank", {}) or {}).get("blended_weights"),
            )
            if blended_weights:
                stats_cfg = RiskStatsConfig(
                    risk_free=0.0,
                    periods_per_year=int(periods_per_year),
                )
                sf["blended"] = blended_score(
                    in_df[fund_cols],
                    blended_weights,
                    stats_cfg,
                    risk_free_override=rf_override,
                ).astype(float)
            else:
                # Fall back safely if weights are missing.
                sf["blended"] = sf["Sharpe"].astype(float)
        sf = _ensure_zscore(sf, metric)

        # Determine holdings
        # Track manager changes with reasons for this period
        events: list[dict[str, object]] = []
        forced_exits: set[str] = set()
        min_tenure_blocked: set[str] = set()
        min_tenure_logged: set[str] = set()

        if prev_weights is None:
            # For random mode, do fresh random selection from available universe
            # rather than using the z-score based selector
            if is_random_mode:
                eligible_sf = _filter_entry_frame(sf)
                available: list[str] = [str(value) for value in eligible_sf.index]
                if not available:
                    # No funds available - skip to placeholder logic below
                    holdings = []
                else:
                    # Seed varies per period to get different selections
                    period_seed = _stable_period_seed(
                        _seed_or_default(getattr(cfg, "seed", None)), str(pt)
                    )
                    rng = np.random.default_rng(period_seed)
                    n_select = max(1, min(target_n, len(available)))
                    holdings = list(rng.choice(available, size=n_select, replace=False))
                    # Enforce one-per-firm constraint
                    holdings = _dedupe_one_per_firm_with_events(sf, holdings, metric, events)
                    # If dedupe reduced us, refill with random selection
                    if len(holdings) < n_select:
                        random_refill: list[str] = [
                            candidate for candidate in available if candidate not in holdings
                        ]
                        if random_refill:
                            rng = np.random.default_rng(period_seed + 1)
                            rng.shuffle(random_refill)
                            seen_firms = {_firm(h) for h in holdings}
                            for c in random_refill:
                                if len(holdings) >= n_select:
                                    break
                                firm = _firm(str(c))
                                if firm in seen_firms:
                                    continue
                                holdings.append(str(c))
                                seen_firms.add(firm)
            elif is_buy_and_hold:
                # Buy-and-hold mode: select initial holdings using configured method
                # Holdings will be held until data disappears (fund ceases to exist)
                eligible_sf = _filter_entry_frame(sf)
                available = [str(value) for value in eligible_sf.index]
                if not available:
                    holdings = []
                elif buy_hold_initial == "random":
                    # Random initial selection
                    period_seed = _stable_period_seed(
                        _seed_or_default(getattr(cfg, "seed", None)), str(pt)
                    )
                    rng = np.random.default_rng(period_seed)
                    n_select = max(1, min(buy_hold_n, len(available)))
                    holdings = list(rng.choice(available, size=n_select, replace=False))
                    holdings = _dedupe_one_per_firm_with_events(sf, holdings, metric, events)
                    # Refill if dedupe reduced holdings
                    if len(holdings) < n_select:
                        buy_hold_refill = [c for c in available if c not in holdings]
                        if buy_hold_refill:
                            rng = np.random.default_rng(period_seed + 1)
                            rng.shuffle(buy_hold_refill)
                            seen_firms = {_firm(h) for h in holdings}
                            for c in buy_hold_refill:
                                if len(holdings) >= n_select:
                                    break
                                firm = _firm(str(c))
                                if firm in seen_firms:
                                    continue
                                holdings.append(str(c))
                                seen_firms.add(firm)
                else:
                    # Rank-based initial selection (top_n, top_pct, threshold)
                    # Compute scores for ranking
                    eligible_sf = _filter_entry_frame(sf)
                    if rank_score_by == "blended" and rank_blended_weights:
                        total_w = sum(rank_blended_weights.values())
                        if total_w > 0:
                            norm_w = {k: v / total_w for k, v in rank_blended_weights.items()}
                        else:
                            norm_w = {"Sharpe": 1.0}
                        combo = pd.Series(0.0, index=eligible_sf.index, dtype=float)
                        for m, w in norm_w.items():
                            if m in eligible_sf.columns:
                                col_series = eligible_sf[m].astype(float)
                                mu = float(col_series.mean())
                                sigma = float(col_series.std(ddof=0))
                                z = (
                                    (col_series - mu) / sigma
                                    if sigma > 0
                                    else pd.Series(0.0, index=col_series.index)
                                )
                                if m in ASCENDING_METRICS:
                                    z = -z
                                combo += w * z
                        scores = combo
                    else:
                        score_col = (
                            rank_score_by if rank_score_by in eligible_sf.columns else "Sharpe"
                        )
                        scores = eligible_sf[score_col].astype(float)

                    # Apply zscore transform if threshold mode
                    if buy_hold_initial == "threshold":
                        mu, sigma = scores.mean(), scores.std(ddof=0)
                        if sigma > 0:
                            scores = (scores - mu) / sigma
                        else:
                            scores = pd.Series(0.0, index=scores.index)

                    ascending = False
                    if rank_score_by in ASCENDING_METRICS and buy_hold_initial != "threshold":
                        ascending = True

                    sorted_scores = scores.sort_values(ascending=ascending)
                    all_candidates = list(sorted_scores.index)

                    if buy_hold_initial == "top_n":
                        holdings = all_candidates[:buy_hold_n]
                    elif buy_hold_initial == "top_pct":
                        k = max(1, int(round(len(all_candidates) * buy_hold_pct)))
                        holdings = all_candidates[:k]
                    elif buy_hold_initial == "threshold":
                        mask = (
                            sorted_scores >= buy_hold_threshold
                            if not ascending
                            else sorted_scores <= buy_hold_threshold
                        )
                        holdings = list(sorted_scores[mask].index)
                        # Cap at target size
                        if len(holdings) > buy_hold_n:
                            holdings = holdings[:buy_hold_n]
                    else:
                        holdings = all_candidates[:buy_hold_n]

                    # Enforce one-per-firm constraint
                    holdings = _dedupe_one_per_firm_with_events(sf, holdings, metric, events)
                    # Historical weighting call
                    if holdings:
                        try:
                            weighting.weight(sf.loc[holdings], period_ts)
                        except Exception:  # pragma: no cover
                            pass
            else:
                # Seed via ranking - supports top_n, top_pct, threshold
                # The canonical top_n path uses the selector; percentile and
                # threshold modes compute directly from the score frame.
                if inclusion_approach == "top_n":
                    sf_for_selection = _filter_entry_frame(sf)
                    selected, _ = selector.select(sf_for_selection)
                    # Historical behavior: weight() is invoked during seeding even though
                    # holdings may be refined by constraints afterwards. Some weighting
                    # engines (and unit tests) model state across calls.
                    try:
                        weighting.weight(selected, period_ts)
                    except Exception:  # pragma: no cover - best-effort only
                        pass

                    rank_col = getattr(selector, "rank_column", None)
                    if (
                        isinstance(rank_col, str)
                        and rank_col
                        and isinstance(selected, pd.DataFrame)
                        and rank_col in selected.columns
                    ):
                        ascending = rank_col in ASCENDING_METRICS
                        ordered = selected.sort_values(rank_col, ascending=ascending).index
                        holdings = [str(x) for x in ordered.tolist()]
                    else:
                        holdings = [str(x) for x in selected.index.tolist()]
                else:
                    # For top_pct and threshold modes, compute directly from score frame
                    def _score_and_select_holdings(
                        score_frame: pd.DataFrame,
                        rank_score_by: str,
                        rank_blended_weights: Mapping[str, float] | None,
                        rank_transform: str,
                        inclusion_approach: str,
                        rank_pct: float,
                        target_n: int,
                    ) -> list[str]:
                        if inclusion_approach == "threshold":
                            return _threshold_ranked_funds(score_frame)
                        # Compute blended score if configured, else use single metric
                        if rank_score_by == "blended" and rank_blended_weights:
                            # Normalize weights
                            total_w = sum(rank_blended_weights.values())
                            if total_w > 0:
                                norm_w = {k: v / total_w for k, v in rank_blended_weights.items()}
                            else:
                                norm_w = {"Sharpe": 1.0}
                            # Compute blended score from the score frame
                            combo = pd.Series(0.0, index=score_frame.index, dtype=float)
                            for m, w in norm_w.items():
                                if m in score_frame.columns:
                                    metric_scores = normalize_metric_scores(score_frame[m], m)
                                    z = _zscore_or_zero(metric_scores)
                                    # Invert for ascending metrics (smaller is better)
                                    combo += w * (-z if m in ASCENDING_METRICS else z)
                            scores = combo
                        else:
                            # Single metric
                            score_col = (
                                rank_score_by if rank_score_by in score_frame.columns else "Sharpe"
                            )
                            scores = normalize_metric_scores(score_frame[score_col], rank_score_by)

                        # Apply transform if zscore
                        if rank_transform == "rank":
                            scores = scores.rank(
                                ascending=ranking_sort_ascending(rank_score_by),
                                pct=False,
                            )
                        elif rank_transform == "zscore":
                            mu, sigma = scores.mean(), scores.std(ddof=0)
                            if sigma > 0:
                                scores = (scores - mu) / sigma
                            else:
                                scores = pd.Series(0.0, index=scores.index)

                        ascending = ranking_sort_ascending(rank_score_by, transform=rank_transform)

                        # Sort scores
                        sorted_scores = scores.sort_values(ascending=ascending)
                        all_candidates = list(sorted_scores.index)

                        # Apply inclusion approach
                        if inclusion_approach == "top_pct":
                            # Select top X% of funds
                            k = max(1, int(round(len(all_candidates) * rank_pct)))
                            holdings = all_candidates[:k]
                        else:
                            # Fallback to taking target_n funds
                            holdings = all_candidates[:target_n]

                        return holdings

                    sf_for_selection = (
                        sf if inclusion_approach == "threshold" else _filter_entry_frame(sf)
                    )
                    holdings = _score_and_select_holdings(
                        sf_for_selection,
                        rank_score_by=rank_score_by,
                        rank_blended_weights=rank_blended_weights,
                        rank_transform=rank_transform,
                        inclusion_approach=inclusion_approach,
                        rank_pct=rank_pct,
                        target_n=target_n,
                    )
                    # Historical behavior: weight() is invoked during seeding
                    if holdings:
                        try:
                            weighting.weight(sf.loc[holdings], period_ts)
                        except Exception:  # pragma: no cover - best-effort only
                            pass

                # Cap to the requested target size before applying other constraints.
                # ``portfolio.rank.n`` is only a target for top_n mode; serialized
                # top_pct/threshold configs may carry an inert ``n`` field.
                if target_n_is_explicit and len(holdings) > target_n:
                    holdings = holdings[:target_n]
                # Enforce one-per-firm on seed
                holdings = _dedupe_one_per_firm_with_events(sf, holdings, metric, events)
                desired_target = target_n if target_n_is_explicit else max_funds
                desired_seed = min(max_funds, desired_target)
                # If we're still above the desired size, trim by zscore (best-first).
                if len(holdings) > desired_seed:
                    zsorted = sf.loc[holdings].sort_values("zscore", ascending=False).index
                    holdings = list(zsorted[:desired_seed])

                # If dedupe reduced us below the target size, fill from the remaining
                # score-frame candidates, best-first by zscore.
                # Note: For top_pct mode, we respect the percentage selection and don't
                # automatically fill up to target_n, as the intent is to select exactly
                # that percentage of the universe.
                if len(holdings) < desired_seed and inclusion_approach != "top_pct":
                    seed_refill: list[str] = [str(c) for c in sf.index if c not in holdings]
                    seed_refill = _filter_entry_candidates(seed_refill, sf)
                    add_from = sf.loc[seed_refill].sort_values("zscore", ascending=False).index
                    seen_firms = {_firm(h) for h in holdings}
                    for f in add_from:
                        if len(holdings) >= desired_seed:
                            break
                        firm = _firm(str(f))
                        if firm in seen_firms:
                            continue
                        holdings.append(str(f))
                        seen_firms.add(firm)

                # If the risk-free column was inferred via fallback, prefer not to
                # seed it as an investable holding when we can swap it out without
                # reducing the portfolio below the desired size.
                if (
                    resolved_rf_source == "fallback"
                    and resolved_rf_col
                    and resolved_rf_col in holdings
                ):
                    rf_replacement_candidates: list[str] = [
                        str(c) for c in sf.index if c not in holdings
                    ]
                    rf_replacement_candidates = _filter_entry_candidates(
                        rf_replacement_candidates, sf
                    )
                    add_from = (
                        sf.loc[rf_replacement_candidates]
                        .sort_values("zscore", ascending=False)
                        .index
                        if rf_replacement_candidates
                        else []
                    )
                    seen_firms = {_firm(h) for h in holdings if h != resolved_rf_col}
                    replacement: str | None = None
                    for f in add_from:
                        firm = _firm(str(f))
                        if firm in seen_firms:
                            continue
                        replacement = str(f)
                        break
                    if replacement is not None:
                        holdings = [h for h in holdings if h != resolved_rf_col]
                        holdings.append(replacement)

            period_weights = _weight_period(
                score_frame=sf,
                holdings=holdings,
                period_ts=period_ts,
                returns_window=in_df.reindex(columns=fund_cols),
                metric=metric,
                min_weight=min_w_bound,
                compute_weights=_compute_weights,
                apply_policy_to_weights_fn=_apply_policy_to_weights,
                ensure_holdings_weights_fn=_ensure_holdings_weights,
            )
            raw_weight_series = period_weights.raw_weight_series
            prev_weights = period_weights.weight_series
            # Log seed additions
            for f in holdings:
                events.append(
                    {
                        "action": "added",
                        "manager": f,
                        "firm": _firm(f),
                        "reason": "seed",
                        "detail": "initial portfolio seed",
                    }
                )
        else:
            # Use rebalancer to update holdings; then apply Bayesian weights.
            # IMPORTANT: cap holdings to the configured portfolio size so the
            # trigger logic cannot accumulate an unbounded number of positions.
            before_reb = set(prev_weights.index)
            hard_exit_forced = _hard_exit_forced(before_reb, sf)
            min_tenure_protected = _min_tenure_protected(before_reb, sf)
            protected_holdings = set(min_tenure_protected or set())

            # Buy-and-hold mode: keep existing holdings, only replace disappeared funds
            if is_buy_and_hold:
                # Check raw out-of-sample data, not the filtered score frame.
                # A fund should only exit when its data actually disappears,
                # not when it fails the completeness filter for new selections.
                current_holdings = []
                exited_funds_set: set[str] = set()
                for h in prev_weights.index:
                    h_str = str(h)
                    # Fund still has data if it has ANY non-null values in out-of-sample
                    if h_str in out_df.columns and out_df[h_str].notna().any():
                        current_holdings.append(h_str)
                    else:
                        exited_funds_set.add(h_str)
                exited_funds = exited_funds_set

                # Log forced exits (data disappeared)
                for mgr in exited_funds:
                    events.append(
                        {
                            "action": "dropped",
                            "manager": mgr,
                            "firm": _firm(mgr),
                            "reason": "data_ceased",
                            "detail": "fund data no longer available",
                        }
                    )
                    forced_exits.add(mgr)
                _start_cooldown(exited_funds)

                # Replace exited funds using the same initial selection method
                n_needed = buy_hold_n - len(current_holdings)
                if n_needed > 0:
                    available = [str(c) for c in sf.index if str(c) not in current_holdings]
                    # Only consider funds that still have out-of-sample data;
                    # prevents re-adding funds whose data has disappeared.
                    if isinstance(out_df, pd.DataFrame) and not out_df.empty:
                        available = [
                            c for c in available if c in out_df.columns and out_df[c].notna().any()
                        ]
                    if cooldown_periods > 0 and cooldown_book:
                        available = [c for c in available if c not in cooldown_book]
                    available = _filter_entry_candidates(available, sf)
                    seen_firms = {_firm(h) for h in current_holdings}

                    if buy_hold_initial == "random":
                        # Random replacement
                        period_seed = _stable_period_seed(
                            _seed_or_default(getattr(cfg, "seed", None)), str(pt)
                        )
                        rng = np.random.default_rng(period_seed)
                        rng.shuffle(available)
                        replacements: list[str] = []
                        for c in available:
                            if len(replacements) >= n_needed:
                                break
                            firm = _firm(c)
                            if firm in seen_firms:
                                continue
                            replacements.append(c)
                            seen_firms.add(firm)
                    else:
                        # Rank-based replacement (top_n, top_pct, threshold)
                        if rank_score_by == "blended" and rank_blended_weights:
                            total_w = sum(rank_blended_weights.values())
                            if total_w > 0:
                                norm_w = {k: v / total_w for k, v in rank_blended_weights.items()}
                            else:
                                norm_w = {"Sharpe": 1.0}
                            combo = pd.Series(0.0, index=sf.index, dtype=float)
                            for m, w in norm_w.items():
                                if m in sf.columns:
                                    z = _zscore_or_zero(sf[m])
                                    combo += w * (-z if m in ASCENDING_METRICS else z)
                            scores = combo
                        else:
                            score_col = rank_score_by if rank_score_by in sf.columns else "Sharpe"
                            scores = sf[score_col].astype(float)

                        # Apply zscore transform if threshold mode
                        if buy_hold_initial == "threshold":
                            mu, sigma = scores.mean(), scores.std(ddof=0)
                            if sigma > 0:
                                scores = (scores - mu) / sigma
                            else:
                                scores = pd.Series(0.0, index=scores.index)

                        ascending = False
                        if rank_score_by in ASCENDING_METRICS and buy_hold_initial != "threshold":
                            ascending = True

                        # Sort scores and filter to available candidates
                        sorted_scores = scores.loc[available].sort_values(ascending=ascending)

                        # Select replacements respecting threshold if applicable
                        if buy_hold_initial == "threshold":
                            mask = (
                                sorted_scores >= buy_hold_threshold
                                if not ascending
                                else sorted_scores <= buy_hold_threshold
                            )
                            candidate_list = list(sorted_scores[mask].index)
                        else:
                            candidate_list = list(sorted_scores.index)

                        replacements = []
                        for c in candidate_list:
                            if len(replacements) >= n_needed:
                                break
                            firm = _firm(str(c))
                            if firm in seen_firms:
                                continue
                            replacements.append(str(c))
                            seen_firms.add(firm)

                    # Log replacements
                    for mgr in replacements:
                        events.append(
                            {
                                "action": "added",
                                "manager": mgr,
                                "firm": _firm(mgr),
                                "reason": "replacement",
                                "detail": f"replaced ceased fund via {buy_hold_initial}",
                            }
                        )
                    current_holdings.extend(replacements)

                # Set proposed holdings (skip normal rebalancer)
                proposed_holdings = current_holdings
            else:
                # For random mode, seed varies per period to get different selections
                # each period. This is essential to avoid survivorship bias - we select
                # from the available universe at each point in time, not funds we know
                # will survive.
                period_seed = _stable_period_seed(
                    _seed_or_default(getattr(cfg, "seed", None)), str(pt)
                )
                rebased = rebalancer.apply_triggers(
                    prev_weights.astype(float),
                    sf,
                    random_seed=period_seed,
                    target_n=target_n,
                )

                # Restrict to funds available in this period's score-frame
                # AND that have out-of-sample data (so we can compute returns).
                proposed_holdings = [
                    str(h)
                    for h in list(rebased.index)
                    if h in sf.index and h in out_df.columns and out_df[h].notna().any()
                ]

                if inclusion_approach == "threshold":
                    threshold_eligible = _threshold_eligible_funds(sf)
                    proposed_holdings = [
                        manager
                        for manager in proposed_holdings
                        if manager in before_reb or manager in threshold_eligible
                    ]

            if hard_exit_forced:
                proposed_holdings = [m for m in proposed_holdings if m not in hard_exit_forced]

            raw_proposed_holdings = [str(h) for h in proposed_holdings]

            # Enforce cooldown: funds recently removed cannot be re-added.
            # Existing holdings are not blocked (cooldown only applies to re-entry).
            if cooldown_periods > 0 and cooldown_book:
                filtered: list[str] = []
                for mgr in proposed_holdings:
                    if mgr in before_reb:
                        filtered.append(mgr)
                        continue
                    if mgr in cooldown_book:
                        events.append(
                            {
                                "action": "skipped",
                                "manager": mgr,
                                "firm": _firm(mgr),
                                "reason": "cooldown",
                                "detail": f"remaining={int(cooldown_book[mgr])}",
                            }
                        )
                        continue
                    filtered.append(mgr)
                proposed_holdings = filtered

            if sticky_add_periods > 1 or sticky_drop_periods > 1:
                before_list = [str(h) for h in before_reb]
                before_set = set(before_list)
                proposed_list = [str(h) for h in proposed_holdings]
                raw_proposed_set = set(raw_proposed_holdings)
                proposed_set = set(proposed_list)
                sf_set = {str(h) for h in sf.index}
                forced_drop = {h for h in before_set if h not in sf_set}

                for mgr in list(add_streaks.keys()):
                    if mgr not in sf_set:
                        add_streaks.pop(mgr, None)
                for mgr in list(drop_streaks.keys()):
                    if mgr not in before_set:
                        drop_streaks.pop(mgr, None)

                for h in sf_set:
                    if h in before_set:
                        add_streaks[h] = 0
                    elif h in raw_proposed_set:
                        add_streaks[h] = int(add_streaks.get(h, 0)) + 1
                    else:
                        add_streaks[h] = 0

                for h in before_set:
                    if h in forced_drop:
                        drop_streaks.pop(h, None)
                        continue
                    if h not in raw_proposed_set:
                        drop_streaks[h] = int(drop_streaks.get(h, 0)) + 1
                    else:
                        drop_streaks[h] = 0

                if sticky_add_periods > 1:
                    blocked_adds: list[str] = []
                    for h in sorted(proposed_set - before_set):
                        if add_streaks.get(h, 0) < sticky_add_periods:
                            proposed_set.discard(h)
                            blocked_adds.append(h)
                    for mgr in blocked_adds:
                        events.append(
                            {
                                "action": "skipped",
                                "manager": mgr,
                                "firm": _firm(mgr),
                                "reason": "sticky_add",
                                "detail": (
                                    f"streak={add_streaks.get(mgr, 0)}/" f"{sticky_add_periods}"
                                ),
                            }
                        )

                if sticky_drop_periods > 1:
                    blocked_drops: list[str] = []
                    for h in sorted(before_set - proposed_set):
                        if h in forced_drop:
                            continue
                        if drop_streaks.get(h, 0) < sticky_drop_periods:
                            proposed_set.add(h)
                            blocked_drops.append(h)
                    for mgr in blocked_drops:
                        events.append(
                            {
                                "action": "skipped",
                                "manager": mgr,
                                "firm": _firm(mgr),
                                "reason": "sticky_drop",
                                "detail": (
                                    f"streak={drop_streaks.get(mgr, 0)}/" f"{sticky_drop_periods}"
                                ),
                            }
                        )

                final_holdings: list[str] = []
                for h in proposed_list:
                    if h in proposed_set and h in sf_set and h not in final_holdings:
                        final_holdings.append(h)
                for h in before_list:
                    if h in proposed_set and h in sf_set and h not in final_holdings:
                        final_holdings.append(h)
                proposed_holdings = final_holdings

            if min_tenure_protected:
                min_tenure_blocked = set(min_tenure_protected)
                blocked_drops = [
                    mgr
                    for mgr in [str(h) for h in before_reb]
                    if mgr not in proposed_holdings
                    and mgr in min_tenure_protected
                    and mgr not in hard_exit_forced
                ]
                for mgr in blocked_drops:
                    if mgr in proposed_holdings:
                        continue
                    proposed_holdings.append(mgr)
                    events.append(
                        {
                            "action": "skipped",
                            "manager": mgr,
                            "firm": _firm(mgr),
                            "reason": "min_tenure",
                            "detail": (
                                f"tenure={int(holdings_tenure.get(mgr, 0))}/" f"{min_tenure_n}"
                            ),
                        }
                    )
                    min_tenure_logged.add(mgr)

            # Log attempted adds prior to firm/cap constraints. This preserves
            # the user's intent signal (e.g., a z_entry candidate) even if the
            # candidate is later blocked by one-per-firm.
            z_entry_soft = float(th_cfg.get("z_entry_soft", 1.0))
            attempted_adds = sorted(set(proposed_holdings) - set(before_reb))
            for mgr in attempted_adds:
                val = pd.to_numeric(sf.loc[mgr, "zscore"], errors="coerce")
                z = float(val) if pd.notna(val) else float("nan")
                reason = (
                    "z_entry"
                    if (pd.notna(z) and z > z_entry_soft - NUMERICAL_TOLERANCE_HIGH)
                    else "rebalance"
                )
                events.append(
                    {
                        "action": "added",
                        "manager": mgr,
                        "firm": _firm(mgr),
                        "reason": reason,
                        "detail": f"zscore={z:.3f}",
                    }
                )

            # Preserve the rebalancer's natural intent for portfolio size.
            # After the initial seed, the design is to allow the portfolio to
            # drift within [min_funds, max_funds] based on entry/exit triggers,
            # rather than forcibly refilling to ``target_n`` every period.
            desired_size_natural = len(proposed_holdings)

            # Enforce one-per-firm.
            proposed_holdings = _dedupe_one_per_firm_with_events(
                sf, proposed_holdings, metric, events, protected=protected_holdings
            )

            # If one-per-firm removed holdings, try to refill back to the
            # rebalancer's intended portfolio size (capped by max_funds), using
            # the highest-zscore *new* candidates. Exclude managers already held
            # before the rebalance so we don't silently undo an intended drop.
            # In random mode, use random selection instead of zscore ranking.
            desired_size = desired_size_natural
            if max_funds > 0:
                desired_size = min(desired_size, max_funds)
            if desired_size > 0 and len(proposed_holdings) < desired_size:
                seen_firms = {_firm(str(h)) for h in proposed_holdings}
                rebalancer_refill: list[str] = [
                    str(c)
                    for c in sf.index
                    if str(c) not in proposed_holdings
                    and str(c) not in before_reb
                    and str(c) not in cooldown_book
                    and _eligible_sticky_add(str(c))
                ]
                rebalancer_refill = _filter_entry_candidates(rebalancer_refill, sf)
                if rebalancer_refill:
                    if is_random_mode:
                        period_seed = _stable_period_seed(
                            _seed_or_default(getattr(cfg, "seed", None)), str(pt)
                        )
                        rng = np.random.default_rng(period_seed)
                        rng.shuffle(rebalancer_refill)
                        ranked = rebalancer_refill
                    else:
                        ranked = (
                            sf.loc[rebalancer_refill].sort_values("zscore", ascending=False).index
                        )
                    for c in ranked:
                        if len(proposed_holdings) >= desired_size:
                            break
                        mgr = str(c)
                        firm = _firm(mgr)
                        if firm in seen_firms:
                            continue
                        proposed_holdings.append(mgr)
                        seen_firms.add(firm)

            # Enforce max holdings size (cap by max_funds only; do not force
            # back to target_n after seeding).
            desired_size = desired_size_natural
            if max_funds > 0:
                desired_size = min(desired_size, max_funds)
            pruned_existing: set[str] = set()
            if desired_size > 0:
                current_set = {str(x) for x in before_reb}
                kept_existing = [str(h) for h in proposed_holdings if str(h) in current_set]
                new_candidates = [str(h) for h in proposed_holdings if str(h) not in current_set]

                def _zscore(mgr: str) -> float:
                    val = pd.to_numeric(sf.loc[mgr, "zscore"], errors="coerce")
                    return float(val) if pd.notna(val) else float("nan")

                def _random_key(mgr: str) -> float:
                    # For random mode: use a seeded random value for stable ordering
                    base_seed = _seed_or_default(getattr(cfg, "seed", None))
                    safe_seed = _stable_period_seed(base_seed, str(pt), mgr, modulo=2**32 - 1)
                    rng = np.random.default_rng(safe_seed)
                    return rng.random()

                # Safety: if current holdings already exceed desired_size (should
                # not happen), prune incumbents by weakest zscore.
                # In random mode, prune randomly instead.
                if len(kept_existing) > desired_size:
                    protected_existing = [mgr for mgr in kept_existing if mgr in protected_holdings]
                    unprotected_existing = [
                        mgr for mgr in kept_existing if mgr not in protected_holdings
                    ]
                    if is_random_mode:
                        unprotected_sorted = sorted(unprotected_existing, key=_random_key)
                    else:
                        unprotected_sorted = sorted(unprotected_existing, key=_zscore, reverse=True)
                    if protected_existing:
                        slots = max(0, desired_size - len(protected_existing))
                        if slots > 0:
                            keep = protected_existing + unprotected_sorted[:slots]
                        else:
                            keep = protected_existing
                    else:
                        keep = unprotected_sorted[:desired_size]
                    pruned_existing = set(kept_existing) - set(keep)
                    kept_existing = keep
                    for mgr in sorted(pruned_existing):
                        events.append(
                            {
                                "action": "dropped",
                                "manager": mgr,
                                "firm": _firm(mgr),
                                "reason": "cap_max_funds",
                                "detail": f"pruned to {desired_size} holdings",
                            }
                        )

                slots = max(0, desired_size - len(kept_existing))
                admitted: list[str] = []
                if slots > 0 and new_candidates:
                    firms = {_firm(m) for m in kept_existing}
                    if is_random_mode:
                        ranked_new = sorted(new_candidates, key=_random_key)
                    else:
                        ranked_new = sorted(new_candidates, key=_zscore, reverse=True)
                    for mgr in ranked_new:
                        if len(admitted) >= slots:
                            break
                        if _firm(mgr) in firms:
                            continue
                        admitted.append(mgr)
                        firms.add(_firm(mgr))

                rejected = sorted(set(new_candidates) - set(admitted))
                for mgr in rejected:
                    events.append(
                        {
                            "action": "skipped",
                            "manager": mgr,
                            "firm": _firm(mgr),
                            "reason": "cap_max_funds",
                            "detail": f"candidate pruned to {desired_size} holdings",
                        }
                    )

                proposed_holdings = kept_existing + admitted

            if len(proposed_holdings) == 0:  # guard: reseed if empty
                if inclusion_approach == "threshold":
                    proposed_holdings = _threshold_ranked_funds(sf)
                    if target_n_is_explicit:
                        proposed_holdings = proposed_holdings[:target_n]
                else:
                    selected, _ = selector.select(_filter_entry_frame(sf))
                    proposed_holdings = [str(x) for x in selected.index.tolist()]
                if cooldown_periods > 0 and cooldown_book:
                    filtered = [mgr for mgr in proposed_holdings if mgr not in cooldown_book]
                    if filtered:
                        for mgr in proposed_holdings:
                            if mgr in cooldown_book:
                                events.append(_cooldown_reseed_skip_event(mgr, _firm(mgr)))
                        proposed_holdings = filtered
                proposed_holdings = _dedupe_one_per_firm_with_events(
                    sf, proposed_holdings, metric, events
                )
                for f in proposed_holdings:
                    events.append(
                        {
                            "action": "added",
                            "manager": f,
                            "firm": _firm(f),
                            "reason": "reseat",
                            "detail": "reseeding empty portfolio",
                        }
                    )

            # Enforce transaction budget (max add+drop changes per period).
            # This applies to manager add/drop events, not intra-period
            # reweight-only operations.
            max_changes_raw = cfg.portfolio.get("turnover_budget_max_changes")
            try:
                max_changes = int(max_changes_raw) if max_changes_raw is not None else 0
            except (TypeError, ValueError):
                max_changes = 0

            desired_holdings = [str(h) for h in proposed_holdings]
            if max_changes > 0:
                desired_set = set(desired_holdings)
                current_set = set(before_reb)
                desired_add = sorted(desired_set - current_set)
                desired_drop = sorted(current_set - desired_set)
                desired_total = len(desired_add) + len(desired_drop)

                if desired_total > max_changes:

                    def _zscore(mgr: str) -> float:
                        val = pd.to_numeric(sf.loc[mgr, "zscore"], errors="coerce")
                        return float(val) if pd.notna(val) else float("nan")

                    # Exits/drops are always honoured; turnover budget limits
                    # *additions* (replacements) rather than keeping a fund
                    # that triggered an exit.
                    remaining_set = set(current_set) - set(desired_drop)

                    remaining_budget = max(0, max_changes - len(desired_drop))
                    if len(desired_drop) > max_changes:
                        events.append(
                            {
                                "action": "note",
                                "manager": "",
                                "firm": "",
                                "reason": "turnover_budget",
                                "detail": (
                                    f"drops={len(desired_drop)} exceed max_changes={max_changes}; "
                                    "honouring exits"
                                ),
                            }
                        )

                    add_ranked = sorted(desired_add, key=_zscore, reverse=True)
                    remaining_firms = {_firm(m) for m in remaining_set}
                    selected_adds: list[str] = []
                    for mgr in add_ranked:
                        if len(selected_adds) >= remaining_budget:
                            break
                        if mgr in cooldown_book:
                            continue
                        if _firm(mgr) in remaining_firms:
                            continue
                        selected_adds.append(mgr)
                        remaining_firms.add(_firm(mgr))

                    skipped_adds = sorted(set(desired_add) - set(selected_adds))
                    for mgr in skipped_adds:
                        events.append(
                            {
                                "action": "skipped",
                                "manager": mgr,
                                "firm": _firm(mgr),
                                "reason": "turnover_budget",
                                "detail": f"max_changes={max_changes}",
                            }
                        )

                    desired_holdings = sorted(remaining_set | set(selected_adds))

            holdings = desired_holdings
            after_reb = set(holdings)

            # Enforce minimum holdings after transaction-budget enforcement.
            # This is allowed to exceed the add/drop budget by policy.
            if min_funds > 0 and len(holdings) < min_funds:
                holdings = _enforce_min_funds(
                    sf,
                    holdings,
                    before_reb=before_reb,
                    cooldowns=cooldown_book,
                    desired_min=min_funds,
                    events=events,
                )
                after_reb = set(holdings)

            if min_tenure_blocked:
                holdings = _reapply_min_tenure_guard(
                    holdings,
                    before_reb=before_reb,
                    score_frame=sf,
                    blocked=min_tenure_blocked,
                    events=events,
                    logged=min_tenure_logged,
                    stage="post_budget",
                )
                after_reb = set(holdings)

            # Log drops/adds due to rebalancer z-triggers (post-cap holdings).
            z_exit_soft = float(th_cfg.get("z_exit_soft", -1.0))
            z_entry_soft = float(th_cfg.get("z_entry_soft", 1.0))
            dropped_reb = before_reb - after_reb
            _start_cooldown(dropped_reb)
            for f in sorted(dropped_reb):
                if str(f) in pruned_existing:
                    continue
                val = (
                    pd.to_numeric(sf.loc[f, "zscore"], errors="coerce") if f in sf.index else pd.NA
                )
                z = float(val) if pd.notna(val) else float("nan")
                if pd.notna(z) and z_exit_hard is not None and z <= z_exit_hard:
                    reason = "z_exit_hard"
                    forced_exits.add(str(f))
                elif pd.notna(z) and z < z_exit_soft:
                    reason = "z_exit"
                    forced_exits.add(str(f))
                else:
                    reason = "rebalance"
                events.append(
                    {
                        "action": "dropped",
                        "manager": f,
                        "firm": _firm(f),
                        "reason": reason,
                        "detail": f"zscore={z:.3f}",
                    }
                )
            added_reb = after_reb - before_reb
            already_added = {
                str(ev.get("manager"))
                for ev in events
                if ev.get("action") == "added" and ev.get("manager") is not None
            }
            for f in sorted(added_reb):
                if str(f) in already_added:
                    continue
                val = (
                    pd.to_numeric(sf.loc[f, "zscore"], errors="coerce") if f in sf.index else pd.NA
                )
                z = float(val) if pd.notna(val) else float("nan")
                reason = (
                    "z_entry"
                    if (pd.notna(z) and z > z_entry_soft - NUMERICAL_TOLERANCE_HIGH)
                    else "rebalance"
                )
                events.append(
                    {
                        "action": "added",
                        "manager": f,
                        "firm": _firm(f),
                        "reason": reason,
                        "detail": f"zscore={z:.3f}",
                    }
                )

            period_weights = _weight_period(
                score_frame=sf,
                holdings=holdings,
                period_ts=period_ts,
                returns_window=in_df.reindex(columns=fund_cols),
                metric=metric,
                min_weight=min_w_bound,
                compute_weights=_compute_weights,
                apply_policy_to_weights_fn=_apply_policy_to_weights,
                ensure_holdings_weights_fn=_ensure_holdings_weights,
            )
            raw_weight_series = period_weights.raw_weight_series
            prev_weights = period_weights.weight_series

        # Natural weights (pre-bounds) for strikes on min threshold
        nat_w = raw_weight_series.reindex(prev_weights.index).fillna(0.0)

        # Low-weight replacement rule: track consecutive periods where a fund's
        # natural (pre-bounds) weight falls below min_weight, but only enforce
        # replacements starting from the second period (i.e., once a realised
        # prior allocation exists).
        min_tenure_blocked_low_weight = (
            _min_tenure_protected(prev_weights.index, sf) if min_tenure_n > 0 else set()
        )
        to_remove: list[str] = []
        for f, wv in nat_w.items():
            f_str = str(f)
            if float(wv) < min_w_bound:
                low_weight_strikes[f_str] = int(low_weight_strikes.get(f_str, 0)) + 1
            else:
                low_weight_strikes[f_str] = 0
            if (
                prev_final_weights is not None
                and int(low_weight_strikes.get(f_str, 0)) >= low_min_strikes_req
            ):
                if f_str in min_tenure_blocked_low_weight:
                    continue
                to_remove.append(f_str)
        if to_remove:
            size_before_low_weight = len(holdings)
            _start_cooldown(to_remove)
            # drop and try to refill from high zscore sidelined funds
            holdings = [h for h in holdings if h not in to_remove]
            for f in to_remove:
                # Log low-weight drop
                events.append(
                    {
                        "action": "dropped",
                        "manager": f,
                        "firm": _firm(f),
                        "reason": "low_weight_strikes",
                        "detail": (
                            f"below min {min_w_bound:.2%} for " f"{low_min_strikes_req} periods"
                        ),
                    }
                )
                low_weight_strikes.pop(f, None)
            # Replace removed holdings up to the prior portfolio size (capped by
            # max_funds). Do not force-fill to target_n.
            desired_after_low_weight = size_before_low_weight
            if max_funds > 0:
                desired_after_low_weight = min(desired_after_low_weight, max_funds)
            need = max(0, desired_after_low_weight - len(holdings))
            if need > 0:
                low_weight_refill: list[str] = [
                    str(c)
                    for c in sf.index
                    if str(c) not in {str(h) for h in holdings} and _eligible_sticky_add(str(c))
                ]
                if cooldown_periods > 0 and cooldown_book:
                    low_weight_refill = [
                        c for c in low_weight_refill if str(c) not in cooldown_book
                    ]
                low_weight_refill = _filter_entry_candidates(low_weight_refill, sf)
                add_from = (
                    sf.loc[low_weight_refill].sort_values("zscore", ascending=False).index.tolist()
                )
                for f in add_from:
                    if len(holdings) >= desired_after_low_weight:
                        break
                    if _firm(f) in {_firm(x) for x in holdings}:
                        continue
                    holdings.append(f)
                    events.append(
                        {
                            "action": "added",
                            "manager": f,
                            "firm": _firm(f),
                            "reason": "replacement",
                            "detail": "filled from highest zscore sidelined",
                        }
                    )
            if holdings:
                period_weights = _weight_period(
                    score_frame=sf,
                    holdings=holdings,
                    period_ts=period_ts,
                    returns_window=in_df.reindex(columns=fund_cols),
                    metric=metric,
                    min_weight=min_w_bound,
                    compute_weights=_compute_weights,
                    apply_policy_to_weights_fn=_apply_policy_to_weights,
                    ensure_holdings_weights_fn=_ensure_holdings_weights,
                )
                raw_weight_series = period_weights.raw_weight_series
                prev_weights = period_weights.weight_series
                nat_w = raw_weight_series.reindex(prev_weights.index).fillna(0.0)

        # Enforce minimum holdings after low-weight removals/replacements.
        if min_funds > 0 and len(holdings) < min_funds:
            holdings = _enforce_min_funds(
                sf,
                holdings,
                before_reb=(set(prev_weights.index) if prev_weights is not None else None),
                cooldowns=cooldown_book,
                desired_min=min_funds,
                events=events,
            )
            if holdings and prev_weights is not None:
                period_weights = _weight_period(
                    score_frame=sf,
                    holdings=holdings,
                    period_ts=period_ts,
                    returns_window=in_df.reindex(columns=fund_cols),
                    metric=metric,
                    min_weight=min_w_bound,
                    compute_weights=_compute_weights,
                    apply_policy_to_weights_fn=_apply_policy_to_weights,
                    ensure_holdings_weights_fn=_ensure_holdings_weights,
                )
                raw_weight_series = period_weights.raw_weight_series
                prev_weights = period_weights.weight_series
                nat_w = raw_weight_series.reindex(prev_weights.index).fillna(0.0)

        # Apply weight bounds and renormalise
        bounded_w = _apply_weight_bounds(prev_weights, min_w_bound, max_w_bound)
        min_tenure_guard = _min_tenure_guard(bounded_w.index)

        # Preserve the intended holdings for manual pipeline selection.
        # Use the holdings list so newly hired funds are included even if
        # their weights were altered by turnover/bounds logic.
        manual_holdings = [str(x) for x in holdings]

        turnover_cost = _apply_turnover_and_cost(
            bounded_weights=bounded_w,
            prev_final_weights=prev_final_weights,
            lambda_tc=lambda_tc,
            min_w_bound=min_w_bound,
            max_w_bound=max_w_bound,
            forced_exits=forced_exits,
            min_funds=min_funds,
            holdings=holdings,
            in_df=in_df,
            max_turnover_cfg=max_turnover_cfg,
            regime_settings=regime_settings,
            benchmarks_cfg=benchmarks_cfg_mapping,
            regime_frequency=regime_frequency,
            regime_ppy=regime_ppy,
            max_active_positions=max_active_positions,
            min_tenure_guard=min_tenure_guard,
            manual_holdings=manual_holdings,
        )
        final_w = turnover_cost.final_weights
        manual_funds = turnover_cost.manual_funds
        custom = turnover_cost.custom_weights
        eps = 1e-12

        if inclusion_approach == "threshold" and not holdings:
            threshold_shortfall = _threshold_selection_shortfall(
                sf,
                selected_count=0,
                seed_period=seed_period,
            )
            if threshold_shortfall is not None:
                logger.warning(
                    "Threshold hard gate left period %s/%s below the requested size: %s",
                    pt.in_start,
                    pt.out_start,
                    threshold_shortfall,
                )
            if prev_final_weights is None:
                period_turnover = 0.0
            else:
                period_turnover = float(prev_final_weights.abs().sum())
            period_cost = _period_turnover_cost(
                period_turnover,
                tc_bps=tc_bps,
                slippage_bps=slippage_bps,
            )
            empty_result: dict[str, Any] = {
                "selected_funds": [],
                "in_sample_scaled": pd.DataFrame(),
                "out_sample_scaled": pd.DataFrame(),
                "in_sample_stats": {},
                "out_sample_stats": {},
                "out_sample_stats_raw": {},
                "in_ew_stats": None,
                "out_ew_stats": None,
                "out_ew_stats_raw": None,
                "in_user_stats": None,
                "out_user_stats": None,
                "out_user_stats_raw": None,
                "ew_weights": {},
                "fund_weights": {},
                "benchmark_stats": {},
                "benchmark_ir": {},
                "score_frame": sf.copy(),
                "selection_score_frame": sf.copy(),
                "selection_metric": metric,
                "weight_engine_fallback": weight_engine_fallback,
            }
            if threshold_shortfall is not None:
                empty_result["selection_shortfall"] = threshold_shortfall
            period_result = _assemble_period_result(
                result=empty_result,
                realised_holdings=[],
                period=pt,
                missing_policy_diagnostic=missing_policy_diagnostic,
                weight_engine_fallback=weight_engine_fallback,
                manager_changes=events,
                period_turnover=period_turnover,
                period_cost=period_cost,
                holdings_tenure=holdings_tenure,
                effective_weights=pd.Series(dtype=float),
                periods_per_year=periods_per_year,
                eps=eps,
            )
            holdings_tenure = period_result.holdings_tenure
            prev_final_weights = period_result.prev_final_weights
            prev_weights = period_result.prev_weights
            results.append(period_result.result)
            continue

        res = _call_pipeline_with_diag(
            df,
            pt.in_start[:7],
            pt.in_end[:7],
            pt.out_start[:7],
            pt.out_end[:7],
            _resolve_target_vol(getattr(cfg, "vol_adjust", {})),
            getattr(cfg, "run", {}).get("monthly_cost", 0.0),
            floor_vol=cfg.vol_adjust.get("floor_vol"),
            warmup_periods=int(cfg.vol_adjust.get("warmup_periods", 0) or 0),
            selection_mode="manual",
            random_n=cfg.portfolio.get("random_n", 8),
            custom_weights=custom,
            rank_kwargs=None,
            manual_funds=manual_funds,
            indices_list=cfg.portfolio.get("indices_list"),
            benchmarks=cfg.benchmarks,
            seed=getattr(cfg, "seed", 42),
            risk_window=cfg.vol_adjust.get("window"),
            constraints=cfg.portfolio.get("constraints"),
            regime_cfg=regime_cfg,
            risk_free_column=risk_free_column_cfg,
            allow_risk_free_fallback=allow_risk_free_fallback_cfg,
            # Manual multi-period selection already enforces turnover/budgets.
            # Avoid pipeline-level turnover enforcement so new hires are not
            # zeroed out by a second pass.
            previous_weights=None,
            max_turnover=None,
            lambda_tc=None,
            signal_spec=trend_spec,
        )
        payload = res.value
        diag = res.diagnostic
        if payload is None:
            if diag is not None:
                logger.warning(
                    "Manual selection period skipped %s/%s (%s): %s",
                    pt.in_start,
                    pt.out_start,
                    diag.reason_code,
                    diag.message,
                )
            continue
        res_dict = dict(payload)
        res_dict.update(missing_policy_metadata)
        # Persist z-scores into the standard score_frame so downstream
        # consumers can audit soft-entry/soft-exit decisions without
        # recomputation.
        score_frame_payload = res_dict.get("score_frame")
        if isinstance(score_frame_payload, pd.DataFrame) and not score_frame_payload.empty:
            score_frame_out = score_frame_payload.copy()
            if "zscore" in sf.columns and "zscore" not in score_frame_out.columns:
                score_frame_out = score_frame_out.join(sf[["zscore"]], how="left")
            if (
                metric == "blended"
                and "blended" in sf.columns
                and "blended" not in score_frame_out.columns
            ):
                score_frame_out = score_frame_out.join(sf[["blended"]], how="left")
            res_dict["score_frame"] = score_frame_out
        else:
            res_dict["score_frame"] = sf.copy()

        # Keep a direct copy of the selection frame as well (useful for
        # debugging selection/triggering differences from pipeline metrics).
        res_dict["selection_score_frame"] = sf.copy()
        res_dict["selection_metric"] = metric

        # Determine the realised weights/holdings as used by the pipeline.
        # This is the contract for downstream reporting/export.  In particular,
        # missing-data filters or other pipeline constraints may alter the final
        # investable set.  Manager changes must match these realised holdings.
        pipeline_weights_raw = res_dict.get("fund_weights")
        effective_w: pd.Series
        used_pipeline_weights = False
        if isinstance(pipeline_weights_raw, dict) and pipeline_weights_raw:
            try:
                effective_w = pd.Series(pipeline_weights_raw, dtype=float)
                used_pipeline_weights = True
            except Exception:
                effective_w = final_w.copy()
        else:
            effective_w = final_w.copy()

        effective_w = effective_w[effective_w.abs() > eps]

        # The pipeline may emit weights for non-fund columns (e.g., risk-free,
        # index, or benchmark series). These must not be treated as holdings.
        drop_cols: set[str] = set(str(x) for x in indices_list)
        drop_cols |= {str(x) for x in benchmark_cols}
        if resolved_rf_source == "configured" and resolved_rf_col:
            drop_cols.add(str(resolved_rf_col))
        if drop_cols:
            effective_w = effective_w.drop(labels=list(drop_cols), errors="ignore")

        # Turnover alignment can introduce additional indices (e.g., prior
        # holdings carried at zero then floored by bounds). These should not
        # become realised holdings unless they are part of the manual fund list
        # passed to the pipeline. If we are using pipeline weights directly,
        # respect the pipeline's realised holdings instead of filtering them out.
        if manual_holdings and not used_pipeline_weights:
            manual_set = {str(x) for x in manual_holdings}
            effective_w = effective_w.drop(
                labels=[c for c in effective_w.index if str(c) not in manual_set],
                errors="ignore",
            )

        # Some pipeline fallbacks can yield a populated-but-zero weight mapping.
        # Treat that as unusable and fall back to the intended weights.
        used_intended_weight_fallback = used_pipeline_weights and effective_w.empty
        fallback_exposure = 1.0
        if used_intended_weight_fallback:
            fallback_exposure = _risk_exposure_from_payload(res_dict)
            effective_w = final_w.copy() * fallback_exposure
            effective_w = effective_w[effective_w.abs() > eps]
            if drop_cols:
                effective_w = effective_w.drop(labels=list(drop_cols), errors="ignore")
            if manual_holdings:
                manual_set = {str(x) for x in manual_holdings}
                effective_w = effective_w.drop(
                    labels=[c for c in effective_w.index if str(c) not in manual_set],
                    errors="ignore",
                )
            _patch_signal_warmup_intended_weight_fallback(res_dict, effective_w, eps=eps)

        # Enforce max_funds contract on realised holdings.
        # This guards against any upstream components returning extra positions.
        if max_funds > 0 and len(effective_w.index) > max_funds:
            keep = effective_w.abs().sort_values(ascending=False).head(max_funds).index
            effective_w = effective_w.reindex(keep)

        # The fallback weights are already decimal and must retain their exposure.
        if not used_intended_weight_fallback and not effective_w.empty:
            total = float(effective_w.sum())
            if total > eps:
                # Pipeline weights are often expressed in percent (sum≈100).
                # Convert to decimal. Otherwise, preserve non-unit totals that
                # arise from infeasible bounds (sum<1 or sum>1).
                if abs(total - 100.0) <= 1e-6:
                    effective_w = effective_w / 100.0
                elif abs(total - 1.0) <= 1e-8:
                    effective_w = effective_w / total

        # Compute turnover/cost from the realised weights, not the intended ones.
        # Convention: report one-sided turnover (sum of buys or sells). For
        # fully-invested portfolios this is 0.5 * sum(|Δw|). The first rebalance
        # (from cash) is purely buys, so no halving is applied.
        if prev_final_weights is None:
            last_effective = pd.Series(0.0, index=effective_w.index)
            abs_diff = float((effective_w - last_effective).abs().sum())
            period_turnover = abs_diff
        else:
            union_ix = prev_final_weights.index.union(effective_w.index)
            last_effective = prev_final_weights.reindex(union_ix, fill_value=0.0)
            effective_w = effective_w.reindex(union_ix, fill_value=0.0)
            abs_diff = float((effective_w - last_effective).abs().sum())
            period_turnover = 0.5 * abs_diff

        period_cost = _period_turnover_cost(
            period_turnover,
            tc_bps=tc_bps,
            slippage_bps=slippage_bps,
        )

        # Reconcile manager change log to the realised holdings delta.
        actual_before = set(last_effective[last_effective.abs() > eps].index)
        actual_after = set(effective_w[effective_w.abs() > eps].index)

        by_key: dict[tuple[str, str], dict[str, object]] = {}
        for ev in events:
            try:
                action = str(ev.get("action", ""))
                manager = str(ev.get("manager", ""))
            except Exception:
                continue
            if action in {"added", "dropped"} and manager:
                by_key[(manager, action)] = dict(ev)
        delta_added = actual_after - actual_before
        delta_dropped = actual_before - actual_after
        raw_added = {m for (m, a) in by_key if a == "added"}
        raw_dropped = {m for (m, a) in by_key if a == "dropped"}

        # Preserve the original event log (it may contain intra-period churn
        # such as drop+re-add) but ensure we also reflect the realised holdings
        # delta for downstream consumers.
        missing_added = sorted(delta_added - raw_added)
        missing_dropped = sorted(delta_dropped - raw_dropped)
        for manager in missing_added:
            events.append(
                {
                    "action": "added",
                    "manager": manager,
                    "firm": _firm(manager),
                    "reason": "rebalance",
                    "detail": "realised holdings delta",
                }
            )
        for manager in missing_dropped:
            events.append(
                {
                    "action": "dropped",
                    "manager": manager,
                    "firm": _firm(manager),
                    "reason": "rebalance",
                    "detail": "realised holdings delta",
                }
            )

        effective_nonzero = effective_w[effective_w.abs() > eps].copy()
        realised_holdings = [str(x) for x in effective_nonzero.index]
        threshold_shortfall = _threshold_selection_shortfall(
            sf,
            selected_count=len(realised_holdings),
            seed_period=seed_period,
        )
        if threshold_shortfall is not None:
            res_dict["selection_shortfall"] = threshold_shortfall
            logger.warning(
                "Threshold hard gate left period %s/%s below the requested size: %s",
                pt.in_start,
                pt.out_start,
                threshold_shortfall,
            )
        # Do not emit zero-weight positions: they are not real holdings and
        # confuse downstream audits (e.g., a dropped fund showing up with 0.0).
        res_dict["fund_weights"] = {str(k): float(v) for k, v in effective_nonzero.items()}

        # Record cooldowns for any managers that exited based on realised holdings.
        if cooldown_periods > 0 and prev_final_weights is not None:
            entered = {str(x) for x in prev_final_weights.index}
            current = set(realised_holdings)
            exited = entered - current
            for mgr in exited:
                cooldown_book[mgr] = int(cooldown_periods) + 1
            # Defensive: if something re-appears in holdings, clear cooldown.
            for mgr in list(cooldown_book.keys()):
                if mgr in current:
                    cooldown_book.pop(mgr, None)

        # Expose intra-period rebalance weight snapshots for UI diagnostics.
        #
        # The threshold-hold engine currently updates holdings at the
        # multi-period cadence (e.g. annually) but users can still configure a
        # rebalance schedule (e.g. quarterly) via ``portfolio.rebalance_freq``.
        # Emit a per-period weights frame keyed by those rebalance dates so the
        # Streamlit UI can render weights by rebalance date.
        rebalance_frame = _build_rebalance_frame(
            cfg,
            out_df=out_df,
            df_indexed=df_indexed,
            realised_holdings=realised_holdings,
            effective_w=effective_w,
            rf_override=rf_override,
            periods_per_year=int(periods_per_year),
            metric=metric,
            weighting=weighting,
            weighting_scheme=weighting_scheme,
            use_risk_weighting=use_risk_weighting,
            risk_weight_engine=risk_weight_engine,
            min_w_bound=min_w_bound,
            max_w_bound=max_w_bound,
            max_active_positions=max_active_positions,
            min_tenure_guard=min_tenure_guard,
            score_frame_fn=_score_frame,
            ensure_zscore_fn=_ensure_zscore,
            apply_policy_to_weights_fn=_apply_policy_to_weights,
            winsorise_settings=winsorise_settings,
            fallback_exposure=fallback_exposure,
        )
        if rebalance_frame is not None:
            res_dict["rebalance_weights"] = rebalance_frame

        weights_for_returns = rebalance_frame
        if weights_for_returns is None or weights_for_returns.empty:
            out_probe = res_dict.get("out_sample_scaled")
            if (
                isinstance(out_probe, pd.DataFrame)
                and not out_probe.empty
                and not effective_w.empty
            ):
                static_row = effective_w.reindex(out_probe.columns, fill_value=0.0)
                weights_for_returns = pd.DataFrame(
                    [static_row.to_dict()],
                    index=pd.DatetimeIndex([out_probe.index[0]]),
                )
                weights_for_returns.index.name = "rebalance_date"

        if weights_for_returns is not None and not weights_for_returns.empty:
            out_scaled = res_dict.get("out_sample_scaled")
            if isinstance(out_scaled, pd.DataFrame) and not out_scaled.empty:
                weights_by_date = weights_for_returns.reindex(out_scaled.index).ffill().fillna(0.0)
                weights_by_date = weights_by_date.reindex(
                    columns=out_scaled.columns, fill_value=0.0
                )
                if rf_override_enabled:
                    rf_out = pd.Series(float(rf_rate_periodic), index=out_scaled.index)
                elif resolved_rf_col and resolved_rf_col in out_df.columns:
                    rf_out = out_df[resolved_rf_col].reindex(out_scaled.index)
                else:
                    rf_out = pd.Series(0.0, index=out_scaled.index)

                cash_weight_series = 1.0 - weights_by_date.sum(axis=1)
                cash_weight_series = cash_weight_series.where(cash_weight_series > 1e-10, 0.0)
                res_dict["cash_weight_series"] = cash_weight_series

                rebalance_returns = (out_scaled * weights_by_date).sum(axis=1)
                rebalance_returns = rebalance_returns + (
                    rf_out.reindex(out_scaled.index).fillna(0.0) * cash_weight_series
                )
                res_dict["portfolio_user_weight"] = rebalance_returns
                res_dict["weights_user_weight"] = weights_for_returns

                res_dict["out_user_stats"] = _compute_stats(
                    pd.DataFrame({"user": rebalance_returns}),
                    rf_out,
                    periods_per_year=periods_per_year,
                )["user"]
                _refresh_portfolio_volatility_diagnostic(
                    res_dict,
                    rebalance_returns,
                    risk_window=cfg.vol_adjust.get("window"),
                    periods_per_year=periods_per_year,
                )

                out_raw = out_df.reindex(columns=out_scaled.columns)
                if isinstance(out_raw, pd.DataFrame) and not out_raw.empty:
                    weights_raw = weights_for_returns.reindex(out_raw.index).ffill().fillna(0.0)
                    weights_raw = weights_raw.reindex(columns=out_raw.columns, fill_value=0.0)
                    rebalance_raw = (out_raw * weights_raw).sum(axis=1)
                    rf_raw = rf_out.reindex(out_raw.index).fillna(0.0)
                    cash_raw = cash_weight_series.reindex(out_raw.index).ffill().fillna(0.0)
                    rebalance_raw = rebalance_raw + (rf_raw * cash_raw)
                    res_dict["portfolio_user_weight_raw"] = rebalance_raw
                    res_dict["out_user_stats_raw"] = _compute_stats(
                        pd.DataFrame({"user": rebalance_raw}),
                        rf_raw,
                        periods_per_year=periods_per_year,
                    )["user"]

        period_result = _assemble_period_result(
            result=res_dict,
            realised_holdings=realised_holdings,
            period=pt,
            missing_policy_diagnostic=missing_policy_diagnostic,
            weight_engine_fallback=weight_engine_fallback,
            manager_changes=events,
            period_turnover=period_turnover,
            period_cost=period_cost,
            holdings_tenure=holdings_tenure,
            effective_weights=effective_w,
            periods_per_year=periods_per_year,
            eps=eps,
        )
        res_dict = period_result.result
        holdings_tenure = period_result.holdings_tenure
        prev_final_weights = period_result.prev_final_weights
        prev_weights = period_result.prev_weights
        # Append this period's result (was incorrectly outside loop causing only last period kept)
        results.append(res_dict)
    # Update complete for this period; next loop will use prev_weights

    return results


def run_from_config(cfg: Any) -> List[MultiPeriodPeriodResult]:
    """Load all inputs declared in ``cfg`` and execute :func:`run`."""

    prices = load_prices(cfg)
    membership_df = load_membership(cfg)
    benchmarks = load_benchmarks(cfg, prices)
    if not benchmarks.empty:
        inputs_meta = prices.attrs.setdefault("inputs", {})
        inputs_meta["benchmarks"] = benchmarks
    membership_arg = membership_df if not membership_df.empty else None
    return run(cfg, df=prices, membership=membership_arg)


def _accepts_keyword(func: Any, keyword: str) -> bool:
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return keyword in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
