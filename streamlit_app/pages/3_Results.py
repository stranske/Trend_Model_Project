"""Results page for the Streamlit application."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import streamlit as st

from streamlit_app import demo_profile
from streamlit_app import state as app_state
from streamlit_app.components import (
    analysis_runner,
    charts,
    comparison,
    comparison_llm,
    explain_results,
)
from streamlit_app.components.universe_membership_input import (
    UNIVERSE_MEMBERSHIP_SUMMARY_KEY,
    membership_cache_fingerprint,
)
from streamlit_app.theme import apply_density_compact, apply_ds_theme
from trend_analysis.diagnostics import PipelineReasonCode
from trend_analysis.reporting.portfolio_series import (
    portfolio_selection_payload,
    select_primary_portfolio_series,
)
from trend_analysis.util.weights import normalize_weights

apply_ds_theme()
apply_density_compact()
demo_profile.initialize_profile(st)

# =============================================================================
# Formatting Helpers
# =============================================================================


def _fmt_pct(x: float, decimals: int = 1) -> str:
    """Format as percentage with specified decimals."""
    if pd.isna(x) or not np.isfinite(x):
        return "—"
    return f"{x * 100:.{decimals}f}%"


def _fmt_ratio(x: float) -> str:
    """Format ratios (Sharpe, Sortino) to 2 decimal places."""
    if pd.isna(x) or not np.isfinite(x):
        return "—"
    return f"{x:.2f}"


# =============================================================================
# Utility Functions
# =============================================================================


def _should_auto_render() -> bool:
    """Return True when running inside an active Streamlit session."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except Exception:
        return False
    return get_script_run_ctx() is not None


def _analysis_error_messages(error: Exception) -> tuple[str, str | None]:
    """Return a user-friendly summary and optional detail for analysis failures."""
    detail = str(error).strip() or None
    if isinstance(error, ValueError):
        summary = (
            "We couldn't run the analysis with the current data or settings. "
            "Please review the configuration and try again."
        )
    else:
        summary = (
            "We ran into an unexpected problem while generating the report. "
            "Please try again or adjust your configuration."
        )
    return summary, detail


def _diagnostic_message(result: Any) -> tuple[str | None, str | None]:
    """Extract a human-readable failure message from a RunResult-like object."""
    raw_details = getattr(result, "details", None)
    details = raw_details if isinstance(raw_details, dict) else {}
    diag = getattr(result, "diagnostic", None)

    if isinstance(details, dict) and details.get("error"):
        return "Analysis failed to produce results.", str(details.get("error"))

    if diag is not None:
        message = getattr(diag, "message", None)
        code = getattr(diag, "reason_code", None)
        if message:
            detail = str(message)
            if code == PipelineReasonCode.NO_FUNDS_SELECTED.value:
                detail = f"{detail} Try another preset, or adjust Customize Demo Settings."
            return "Analysis did not produce results.", detail

    return None, None


def _completed_state_line(result: Any, fund_count: int) -> str:
    """Summarize a cached result before rendering detailed tabs."""
    prefix = "Demo results loaded" if st.session_state.get("demo_preset") else "Results loaded"
    parts = [prefix]
    if fund_count > 0:
        parts.append(f"{fund_count} funds")

    sharpe = _completed_state_sharpe(result)
    if sharpe is not None:
        parts.append(f"Sharpe {_fmt_ratio(sharpe)}")

    return " — ".join(parts) + "."


def _completed_state_sharpe(result: Any) -> float | None:
    """Return portfolio-level Sharpe for the completed-state banner."""
    raw_details = getattr(result, "details", None)
    details = raw_details if isinstance(raw_details, dict) else {}
    return _stats_value(details.get("out_user_stats"), "sharpe")


def _stats_value(stats: Any, name: str) -> float | None:
    """Extract a finite numeric stat from dict/object/Series-like containers."""
    raw: Any = None
    if isinstance(stats, dict):
        for key in (name, name.title(), name.upper()):
            if key in stats:
                raw = stats[key]
                break
    elif isinstance(stats, pd.Series):
        for key in (name, name.title(), name.upper()):
            if key in stats:
                raw = stats[key]
                break
    elif stats is not None:
        raw = getattr(stats, name, None)
        if raw is None:
            raw = getattr(stats, name.title(), None)
        if raw is None:
            raw = getattr(stats, name.upper(), None)
    if raw is None:
        return None
    value = pd.to_numeric(pd.Series([raw]), errors="coerce").dropna()
    if value.empty:
        return None
    parsed = float(value.iloc[0])
    return parsed if np.isfinite(parsed) else None


def _coerce_weight_mapping(raw: Any) -> dict[str, float]:
    return normalize_weights(raw)


def _compute_weighted_portfolio_returns(
    out_df: pd.DataFrame, weights: dict[str, float]
) -> pd.Series:
    if out_df.empty or not weights:
        return pd.Series(dtype=float)
    cols = [str(c) for c in out_df.columns]
    w = np.array([weights.get(c, 0.0) for c in cols], dtype=float)
    # If the portfolio weights don't sum to 1 (due to rounding/constraints),
    # renormalise so the portfolio return is interpretable.
    w_sum = float(np.sum(np.abs(w)))
    if w_sum > 0 and abs(w_sum - 1.0) > 1e-6:
        w = w / w_sum
    port = out_df.mul(w, axis=1).sum(axis=1)
    port.name = "Portfolio"
    return port


def _portfolio_series_from_details(details: Mapping[str, Any]) -> pd.Series:
    """Best-effort portfolio series builder for UI rendering.

    Uses out-of-sample returns and the weights actually applied per period.
    """

    period_results = details.get("period_results")
    if isinstance(period_results, list) and period_results:
        parts: list[pd.Series] = []
        for res in period_results:
            if not isinstance(res, dict):
                continue
            out_df = res.get("out_sample_scaled")
            if not isinstance(out_df, pd.DataFrame) or out_df.empty:
                continue
            weights_raw = res.get("fund_weights") or res.get("ew_weights")
            weights = _coerce_weight_mapping(weights_raw)
            series = _compute_weighted_portfolio_returns(out_df, weights)
            if not series.empty:
                parts.append(series)
        if parts:
            combined = pd.concat(parts).sort_index()
            combined = combined[~combined.index.duplicated(keep="first")]
            return combined

    out_df = details.get("out_sample_scaled")
    if isinstance(out_df, pd.DataFrame) and not out_df.empty:
        weights_raw = details.get("fund_weights") or details.get("ew_weights")
        weights = _coerce_weight_mapping(weights_raw)
        return _compute_weighted_portfolio_returns(out_df, weights)

    return pd.Series(dtype=float)


def _result_period_count(result: Any, details: dict[str, Any]) -> int:
    """Return the best available count of analyzed periods."""
    raw_count = getattr(result, "period_count", None)
    if raw_count is None:
        raw_count = details.get("period_count", 0)

    try:
        period_count = int(raw_count or 0)
    except (TypeError, ValueError):
        period_count = 0

    period_results = details.get("period_results")
    if isinstance(period_results, list):
        period_count = max(period_count, len(period_results))

    return period_count


def _current_run_key(model_state: dict[str, Any], benchmark: str | None) -> str:
    fingerprint = st.session_state.get("data_fingerprint", "unknown")
    model_blob = json.dumps(model_state, sort_keys=True, default=str)
    bench = benchmark or "__none__"
    selected_rf = st.session_state.get("selected_risk_free")
    selected_rf_key = selected_rf or "__none__"
    applied_funds = st.session_state.get("analysis_fund_columns")
    if not isinstance(applied_funds, list):
        applied_funds = st.session_state.get("fund_columns")
    if not isinstance(applied_funds, list):
        applied_funds = []

    info_ratio_benchmark = (
        model_state.get("info_ratio_benchmark") if isinstance(model_state, dict) else None
    )
    prohibited = {selected_rf, benchmark, info_ratio_benchmark} - {None}
    sanitized_funds = [c for c in applied_funds if c not in prohibited]

    funds_blob = json.dumps(list(sanitized_funds), sort_keys=False, default=str)
    funds_hash = hashlib.sha256(funds_blob.encode("utf-8")).hexdigest()[:12]
    membership_hash = hashlib.sha256(membership_cache_fingerprint().encode("utf-8")).hexdigest()[
        :12
    ]
    return (
        f"{fingerprint}:{bench}:{selected_rf_key}:{funds_hash}:" f"{membership_hash}:{model_blob}"
    )


def _data_hash_for_analysis(df: pd.DataFrame) -> str:
    base_hash = st.session_state.get("data_fingerprint")
    cols_hash = hashlib.sha256(
        json.dumps(list(df.columns), default=str).encode("utf-8")
    ).hexdigest()[:12]
    return f"{base_hash}:{cols_hash}" if base_hash else cols_hash


def _comparison_cache() -> dict[str, Any]:
    cache = st.session_state.get("comparison_results_cache")
    if not isinstance(cache, dict):
        cache = {}
        st.session_state["comparison_results_cache"] = cache
    return cache


def _run_comparison_analysis(
    *,
    config_name: str,
    model_state: dict[str, Any],
    df_for_analysis: pd.DataFrame,
    benchmark: str | None,
    data_hash: str,
    funds: list[str],
    selected_rf: str | None,
) -> tuple[Any, str]:
    """Run (or fetch cached) analysis for comparison."""

    effective_model_state = dict(model_state)
    effective_model_state["risk_free_column"] = selected_rf

    run_key = comparison.comparison_run_key(
        effective_model_state,
        benchmark=benchmark,
        funds=funds,
        data_fingerprint=st.session_state.get("data_fingerprint"),
        info_ratio_benchmark=effective_model_state.get("info_ratio_benchmark"),
        risk_free=selected_rf,
    )

    cache = _comparison_cache()
    cached = cache.get(run_key)
    if cached is None:
        result = analysis_runner.run_analysis(
            df_for_analysis, effective_model_state, benchmark, data_hash=data_hash
        )
        cache[run_key] = {"result": result, "config_name": config_name}
    else:
        result = cached["result"]

    return result, run_key


def _render_comparison_results(
    config_a_name: str,
    config_b_name: str,
    result_a: Any,
    result_b: Any,
    model_state_a: dict[str, Any],
    model_state_b: dict[str, Any],
    *,
    data_hash: str,
) -> None:
    """Render side-by-side comparison outputs."""
    st.caption(
        "Runs are cached by dataset fingerprint, selected funds, benchmark, and configuration."
    )

    diffs = app_state.diff_model_states(model_state_a, model_state_b)
    diff_text = app_state.format_model_state_diff(
        diffs, label_a=config_a_name, label_b=config_b_name
    )
    run_payload = json.dumps(
        {
            "a": model_state_a,
            "b": model_state_b,
            "labels": [config_a_name, config_b_name],
            "data_hash": data_hash,
        },
        sort_keys=True,
        default=str,
    )
    llm_run_key = hashlib.sha256(run_payload.encode("utf-8")).hexdigest()[:16]

    # The LLM Analysis tab is only shown when the active demo profile enables
    # LLM/LangChain surfaces (``public_llm_demo``). In ``presentation_safe`` the
    # comparison view stays on the deterministic Overview only.
    _llm_tab_enabled = demo_profile.llm_enabled()
    tab_labels = ["Overview", "LLM Analysis"] if _llm_tab_enabled else ["Overview"]
    tabs = st.tabs(tab_labels)
    with tabs[0]:
        metrics = comparison.metric_delta_frame(
            result_a, result_b, label_a=config_a_name, label_b=config_b_name
        )
        st.subheader("Top-level metrics")
        if metrics.empty:
            st.caption("No comparable metrics available.")
        else:
            st.dataframe(metrics, use_container_width=True, hide_index=True)

        period_delta = comparison.period_delta(
            result_a, result_b, label_a=config_a_name, label_b=config_b_name
        )
        st.subheader("Multi-period summary")
        if period_delta.empty:
            st.caption("No period-level results available to compare.")
        else:
            st.dataframe(period_delta, use_container_width=True, hide_index=True)

        mgr_delta = comparison.manager_change_delta(
            result_a, result_b, label_a=config_a_name, label_b=config_b_name
        )
        st.subheader("Manager change counts by reason")
        if mgr_delta.empty:
            st.caption("No manager changes recorded in either run.")
        else:
            st.dataframe(mgr_delta, use_container_width=True, hide_index=True)

        bundle = comparison.build_comparison_bundle(
            config_a=model_state_a,
            config_b=model_state_b,
            diff_text=diff_text,
            metrics=metrics,
            periods=period_delta,
            manager_changes=mgr_delta,
        )
        st.download_button(
            "⬇️ Export comparison bundle",
            data=bundle,
            file_name="comparison_bundle.zip",
            mime="application/zip",
        )
        st.caption(
            "Bundle includes configs A/B, config diff text, and comparison CSVs for metrics, periods, and manager changes."
        )

    if _llm_tab_enabled:
        with tabs[1]:
            comparison_llm.render_comparison_llm(
                result_a=result_a,
                result_b=result_b,
                label_a=config_a_name,
                label_b=config_b_name,
                config_diff=diff_text,
                run_key=llm_run_key,
            )


def _prepare_equity_series(returns: pd.Series) -> pd.Series:
    filled = returns.fillna(0.0)
    equity = (1.0 + filled).cumprod()
    equity.name = "Cumulative Return"
    return equity


def _prepare_drawdown(equity: pd.Series) -> pd.Series:
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    drawdown.name = "Drawdown"
    return drawdown


def _rolling_sharpe(returns: pd.Series, window: int = 12) -> pd.Series:
    if returns.empty:
        return pd.Series(dtype=float)
    rolling_mean = returns.rolling(window=window).mean()
    rolling_std = returns.rolling(window=window).std(ddof=0)
    sharpe = rolling_mean / rolling_std.replace(0.0, np.nan)
    sharpe = sharpe * np.sqrt(12)
    return sharpe.dropna()


def _get_simulation_date_range(result) -> tuple[str | None, str | None]:
    """Extract the simulation start and end dates from multi-period results."""
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    if not period_results:
        return None, None

    # Get first period's out-sample start and last period's out-sample end
    first_period = period_results[0].get("period", ("", "", "", ""))
    last_period = period_results[-1].get("period", ("", "", "", ""))

    sim_start = first_period[2] if len(first_period) > 2 else None
    sim_end = last_period[3] if len(last_period) > 3 else None

    return sim_start, sim_end


def _get_portfolio_funds_by_period(result) -> dict[str, set[str]]:
    """Get the set of funds in portfolio at each period."""
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    portfolio_by_period: dict[str, set[str]] = {}

    eps = 1e-12

    for res in period_results:
        period = res.get("period", ("", "", "", ""))
        out_start = period[2] if len(period) > 2 else ""

        # Prefer realised positive weights (actual portfolio) over selected_funds.
        weights = res.get("fund_weights") or res.get("ew_weights") or {}
        holdings: set[str] = set()
        if isinstance(weights, dict) and weights:
            for name, value in weights.items():
                try:
                    if float(value or 0.0) > eps and str(name).strip():
                        holdings.add(str(name))
                except Exception:
                    continue

        if not holdings:
            selected = res.get("selected_funds", [])
            if isinstance(selected, (list, tuple)) and selected:
                holdings = {str(x) for x in selected if str(x).strip()}

        portfolio_by_period[out_start] = holdings

    return portfolio_by_period


def _get_final_portfolio(result) -> set[str]:
    """Get the funds in the final portfolio."""
    portfolio_by_period = _get_portfolio_funds_by_period(result)
    if not portfolio_by_period:
        return set()
    last_date = max(portfolio_by_period.keys())
    return portfolio_by_period[last_date]


# =============================================================================
# Trailing Period Stats (1, 3, 5, 10, LOF)
# =============================================================================


def _compute_trailing_stats(returns: pd.Series) -> pd.DataFrame:
    """Compute trailing period statistics for 1, 3, 5, 10 years and life-of-fund."""
    if returns.empty:
        return pd.DataFrame()

    periods = {
        "1Y": 12,
        "3Y": 36,
        "5Y": 60,
        "10Y": 120,
        "LOF": len(returns),
    }

    stats_data = []
    for label, months in periods.items():
        if months > len(returns):
            if label != "LOF":
                continue
            months = len(returns)

        subset = returns.iloc[-months:]
        if subset.empty:
            continue

        total_return = (1 + subset).prod() - 1
        years = months / 12
        cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
        vol = subset.std() * np.sqrt(12)
        sharpe = (cagr / vol) if vol > 0 else 0

        downside = subset[subset < 0]
        downside_std = downside.std() * np.sqrt(12) if len(downside) > 0 else 0
        sortino = (cagr / downside_std) if downside_std > 0 else 0

        equity = (1 + subset).cumprod()
        rolling_max = equity.cummax()
        drawdown = equity / rolling_max - 1
        max_dd = drawdown.min()

        stats_data.append(
            {
                "Period": label,
                "CAGR": cagr,
                "Volatility": vol,
                "Sharpe": sharpe,
                "Sortino": sortino,
                "Max DD": max_dd,
            }
        )

    if not stats_data:
        return pd.DataFrame()

    return pd.DataFrame(stats_data).set_index("Period")


def _render_trailing_stats(returns: pd.Series) -> None:
    """Render trailing period statistics table."""
    stats_df = _compute_trailing_stats(returns)
    if stats_df.empty:
        st.caption("Insufficient data for trailing statistics.")
        return

    formatted = stats_df.copy()
    for col in ["CAGR", "Volatility", "Max DD"]:
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(lambda x: _fmt_pct(x, 1))
    for col in ["Sharpe", "Sortino"]:
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(_fmt_ratio)

    st.dataframe(formatted, use_container_width=True)


# =============================================================================
# Manager Changes / Hiring & Firing Decisions
# =============================================================================


def _extract_manager_changes(result) -> pd.DataFrame:
    """Extract manager changes that occurred during simulation period.

    Includes seed entries as 'Initial Portfolio' for the first period.
    """
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    if not period_results:
        return pd.DataFrame()

    # Compute net hires/terminations per period from the *actual* holdings.
    # We prefer `selected_funds` / non-zero weights because the engine event log
    # can be incomplete or contain intermediate actions that do not reflect the
    # final portfolio for the period.
    all_changes: list[dict[str, str]] = []
    prev_holdings: set[str] | None = None

    def _last_event_for(
        events: list[dict[str, Any]], manager: str, action: str
    ) -> dict[str, Any] | None:
        for ev in reversed(events):
            if ev.get("manager") == manager and ev.get("action") == action:
                return ev
        return None

    eps = 1e-12

    for res in period_results:
        period = res.get("period", ("", "", "", ""))
        out_start = period[2] if len(period) > 2 else ""
        raw_changes = res.get("manager_changes", [])
        changes = [
            c
            for c in (raw_changes or [])
            if isinstance(c, dict) and str(c.get("manager", "")).strip()
        ]

        # Prefer realised positive weights (actual portfolio) over selected_funds.
        weights = res.get("fund_weights") or res.get("ew_weights") or {}
        holdings: set[str] = set()
        if isinstance(weights, dict) and weights:
            for name, value in weights.items():
                try:
                    if float(value or 0.0) > eps and str(name).strip():
                        holdings.add(str(name))
                except Exception:
                    continue

        if not holdings:
            selected = res.get("selected_funds", [])
            if isinstance(selected, (list, tuple)) and selected:
                holdings = {str(x) for x in selected if str(x).strip()}

        if prev_holdings is None:
            for manager in sorted(holdings):
                all_changes.append(
                    {
                        "Date": out_start,
                        "Action": "Initial",
                        "Manager": manager,
                        "Reason": "Initial portfolio selection",
                    }
                )
            prev_holdings = holdings
            continue

        hired = sorted(holdings - prev_holdings)
        terminated = sorted(prev_holdings - holdings)

        for manager in hired:
            ev = _last_event_for(changes, manager, "added")
            reason = str((ev or {}).get("reason", ""))
            detail = str((ev or {}).get("detail", ""))
            all_changes.append(
                {
                    "Date": out_start,
                    "Action": "Hired",
                    "Manager": manager,
                    "Reason": _format_change_reason(reason, detail, "added"),
                }
            )

        for manager in terminated:
            ev = _last_event_for(changes, manager, "dropped")
            reason = str((ev or {}).get("reason", ""))
            detail = str((ev or {}).get("detail", ""))
            all_changes.append(
                {
                    "Date": out_start,
                    "Action": "Terminated",
                    "Manager": manager,
                    "Reason": _format_change_reason(reason, detail, "dropped"),
                }
            )

        prev_holdings = holdings

    return pd.DataFrame(all_changes) if all_changes else pd.DataFrame()


def _format_change_reason(reason: str, detail: str, action: str) -> str:
    """Format the reason into a readable explanation."""
    reason_map = {
        "z_exit": "Performance below threshold",
        "z_entry": "Performance above threshold",
        "rebalance": "Portfolio rebalance",
        "one_per_firm": "Firm concentration limit",
        "low_weight_strikes": "Persistent underweight",
        "replacement": "Replaced underperformer",
        "reseat": "Portfolio reconstruction",
        "min_funds": "Minimum holdings enforced",
        "cap_max_funds": "Maximum holdings cap",
        "min_tenure": "Minimum tenure guard",
        "cooldown": "Cooldown guard",
        "data_ceased": "Data coverage ended",
        "sticky_add": "Sticky add rule",
        "sticky_drop": "Sticky drop rule",
        "turnover_budget": "Turnover budget",
        "seed": "Initial seed",
    }

    base_reason = reason_map.get(reason, reason.replace("_", " ").title())

    # Extract z-score if available
    if "zscore=" in detail:
        try:
            z_val = float(detail.split("zscore=")[1].split()[0])
            if action == "dropped":
                return f"{base_reason} (z={z_val:.2f})"
            else:
                return f"{base_reason} (z={z_val:.2f})"
        except (ValueError, IndexError):
            pass

    return base_reason


def _extract_manager_decisions(result) -> pd.DataFrame:
    """Extract detailed manager decision events for reporting."""
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    if not period_results:
        return pd.DataFrame()

    rows: list[dict[str, str]] = []

    for res in period_results:
        period = res.get("period", ("", "", "", ""))
        out_start = period[2] if len(period) > 2 else ""
        raw_changes = res.get("manager_changes", [])
        changes = [
            c
            for c in (raw_changes or [])
            if isinstance(c, dict) and str(c.get("manager", "")).strip()
        ]
        for ev in changes:
            action = str(ev.get("action", "")).strip()
            if action not in {"added", "dropped", "skipped"}:
                continue
            manager = str(ev.get("manager", "")).strip()
            reason = str(ev.get("reason", ""))
            detail = str(ev.get("detail", ""))
            firm = str(ev.get("firm", ""))
            action_label = {
                "added": "Hired",
                "dropped": "Terminated",
                "skipped": "Skipped",
            }.get(action, action.title())
            rows.append(
                {
                    "Date": out_start,
                    "Action": action_label,
                    "Manager": manager,
                    "Firm": firm,
                    "Reason": _format_change_reason(reason, detail, action),
                    "Detail": detail,
                }
            )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def _render_manager_changes(result) -> None:
    """Render manager hiring/firing decisions table."""
    changes_df = _extract_manager_changes(result)
    decisions_df = _extract_manager_decisions(result)

    if changes_df.empty and decisions_df.empty:
        st.caption(
            "Manager change history is not included in this sample run; use a custom "
            "multi-period analysis to review hiring and termination decisions."
        )
        return

    initial = len(changes_df[changes_df["Action"] == "Initial"]) if not changes_df.empty else 0
    hired = len(changes_df[changes_df["Action"] == "Hired"]) if not changes_df.empty else 0
    terminated = (
        len(changes_df[changes_df["Action"] == "Terminated"]) if not changes_df.empty else 0
    )
    skipped = (
        len(decisions_df[decisions_df["Action"] == "Skipped"]) if not decisions_df.empty else 0
    )

    # Compute expected final count for sanity check
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])
    final_count = 0
    if period_results:
        last_res = period_results[-1]
        weights = last_res.get("fund_weights") or last_res.get("ew_weights") or {}
        if isinstance(weights, dict):
            final_count = sum(1 for v in weights.values() if float(v or 0) > 1e-12)
        if final_count == 0:
            selected = last_res.get("selected_funds", [])
            final_count = len(selected) if selected else 0

    expected_final = initial + hired - terminated

    summary_parts = []
    if initial > 0:
        summary_parts.append(f"{initial} initial")
    if hired > 0:
        summary_parts.append(f"{hired} hired")
    if terminated > 0:
        summary_parts.append(f"{terminated} terminated")
    if skipped > 0:
        summary_parts.append(f"{skipped} skipped")

    total_rows = len(changes_df) if not changes_df.empty else 0
    st.caption(f"Total: {total_rows} ({', '.join(summary_parts)})")

    # Sanity check: Initial + Hired - Terminated should equal final holdings
    if final_count > 0 and expected_final != final_count:
        st.warning(
            f"⚠️ Data consistency check: Initial ({initial}) + Hired ({hired}) - "
            f"Terminated ({terminated}) = {expected_final}, but final portfolio has "
            f"{final_count} managers. This may indicate a data extraction issue."
        )

    def highlight_action(row):
        if row["Action"] == "Initial":
            return ["background-color: #cce5ff"] * len(row)  # Blue for initial
        elif row["Action"] == "Hired":
            return ["background-color: #d4edda"] * len(row)  # Green for hired
        elif row["Action"] == "Terminated":
            return ["background-color: #f8d7da"] * len(row)  # Red for terminated
        return [""] * len(row)

    if changes_df.empty:
        st.caption("No net hires or terminations recorded.")
    else:
        st.subheader("Net changes")
        styled = changes_df.style.apply(highlight_action, axis=1)
        st.dataframe(styled, use_container_width=True, height=300)

    with st.expander("Decision log (adds, drops, and skips)", expanded=True):
        if decisions_df.empty:
            st.caption("No decision log entries recorded.")
        else:
            st.caption(
                "Includes eligible-but-skipped candidates and policy-driven holds. "
                "Skipped entries indicate candidates that met criteria but were blocked by caps/guards."
            )

            def highlight_decision(row):
                if row["Action"] == "Hired":
                    return ["background-color: #d4edda"] * len(row)
                if row["Action"] == "Terminated":
                    return ["background-color: #f8d7da"] * len(row)
                if row["Action"] == "Skipped":
                    return ["background-color: #fff3cd"] * len(row)
                return [""] * len(row)

            decision_styled = decisions_df.style.apply(highlight_decision, axis=1)
            st.dataframe(decision_styled, use_container_width=True, height=350)

    # Debug expander for period-by-period breakdown
    with st.expander("📊 Period-by-Period Diagnostic", expanded=False):
        if changes_df.empty:
            st.caption("No changes to break down by period.")
        else:
            # Show period breakdown
            period_stats = changes_df.groupby("Date")["Action"].value_counts().unstack(fill_value=0)
            st.caption("Changes by period:")
            st.dataframe(period_stats, use_container_width=True)

            # Show unique manager counts
            unique_initial = changes_df[changes_df["Action"] == "Initial"]["Manager"].nunique()
            unique_hired = changes_df[changes_df["Action"] == "Hired"]["Manager"].nunique()
            unique_terminated = changes_df[changes_df["Action"] == "Terminated"][
                "Manager"
            ].nunique()

            st.caption(
                f"Unique managers: {unique_initial} initial, {unique_hired} ever hired, "
                f"{unique_terminated} ever terminated"
            )

            # Check for managers hired multiple times
            hire_counts = changes_df[changes_df["Action"] == "Hired"]["Manager"].value_counts()
            multi_hired = hire_counts[hire_counts > 1]
            if not multi_hired.empty:
                st.caption(f"Managers hired multiple times: {len(multi_hired)}")
                st.write(multi_hired.head(10).to_dict())


# =============================================================================
# Fund Holding Periods with Risk Stats
# =============================================================================


def _compute_fund_stats(returns: pd.Series) -> dict[str, float]:
    """Compute risk statistics for a fund's return series."""
    if returns.empty or len(returns) < 2:
        return {}

    # Annualized return
    total_return = (1 + returns).prod() - 1
    years = len(returns) / 12
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    # Volatility
    vol = returns.std() * np.sqrt(12)

    # Sharpe
    sharpe = (cagr / vol) if vol > 0 else 0

    # Sortino
    downside = returns[returns < 0]
    downside_std = downside.std() * np.sqrt(12) if len(downside) > 0 else 0
    sortino = (cagr / downside_std) if downside_std > 0 else 0

    # Information Ratio (using mean excess return / tracking error)
    # Without a benchmark, IR is similar to Sharpe
    mean_return = returns.mean() * 12  # annualized
    tracking_error = returns.std() * np.sqrt(12)
    ir = (mean_return / tracking_error) if tracking_error > 0 else 0

    # Max drawdown
    equity = (1 + returns).cumprod()
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1
    max_dd = drawdown.min()

    return {
        "CAGR": cagr,
        "Vol": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "IR": ir,
        "Max DD": max_dd,
    }


def _compute_fund_holding_periods(result) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute holding periods and stats for each fund.

    Returns:
        tuple: (summary_df, risk_stats_df)
    """
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    if not period_results:
        return pd.DataFrame(), pd.DataFrame()

    # Get frequency to properly calculate years
    # Default to annual (A) if not specified
    model_state = st.session_state.get("model_state", {})
    frequency = model_state.get("multi_period_frequency", "A") or "A"

    # Determine months per period based on frequency
    freq_to_months = {
        "A": 12,  # Annual = 12 months
        "S": 6,  # Semi-annual = 6 months
        "Q": 3,  # Quarterly = 3 months
        "M": 1,  # Monthly = 1 month
    }
    months_per_period = freq_to_months.get(frequency, 12)

    # Get simulation start date for seed funds
    sim_start, _ = _get_simulation_date_range(result)

    # Track fund entry/exit and accumulate returns
    fund_tenures: dict[str, dict] = {}
    fund_returns: dict[str, list[float]] = {}

    for res in period_results:
        period = res.get("period", ("", "", "", ""))
        out_start = period[2] if len(period) > 2 else ""
        changes = res.get("manager_changes", [])
        out_df = res.get("out_sample_scaled")

        for change in changes:
            manager = change.get("manager", "")
            action = change.get("action", "")
            reason = change.get("reason", "")

            if action == "added":
                if manager not in fund_tenures:
                    # Use simulation start for seed funds, out_start for others
                    entry_date = sim_start if reason == "seed" else out_start
                    fund_tenures[manager] = {
                        "Manager": manager,
                        "Entry Date": entry_date,
                        "Exit Date": None,
                        "periods_held": 0,
                        "is_seed": reason == "seed",
                    }
                    fund_returns[manager] = []
            elif action == "dropped":
                if manager in fund_tenures and fund_tenures[manager]["Exit Date"] is None:
                    fund_tenures[manager]["Exit Date"] = out_start

        # Accumulate returns for funds held this period
        for manager in fund_tenures:
            tenure = fund_tenures[manager]
            if tenure["Exit Date"] is None or tenure["Exit Date"] >= out_start:
                tenure["periods_held"] += 1
                if isinstance(out_df, pd.DataFrame) and manager in out_df.columns:
                    fund_returns[manager].extend(out_df[manager].dropna().tolist())

    # Build summary and risk stats DataFrames
    summary_rows = []
    risk_rows = []

    for manager, tenure in fund_tenures.items():
        periods = tenure["periods_held"]
        # Calculate years based on frequency (periods * months_per_period / 12)
        years_held = (periods * months_per_period) / 12

        summary_rows.append(
            {
                "Manager": manager,
                "Years Held": years_held,
                "Entry": tenure["Entry Date"] or "",
                "Exit": tenure["Exit Date"] or "Current",
            }
        )

        # Compute risk stats if we have returns
        if manager in fund_returns and fund_returns[manager]:
            returns_series = pd.Series(fund_returns[manager])
            stats = _compute_fund_stats(returns_series)
            risk_rows.append({"Manager": manager, "Years": years_held, **stats})

    summary_df = pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame()
    risk_df = pd.DataFrame(risk_rows) if risk_rows else pd.DataFrame()

    if not summary_df.empty:
        summary_df = summary_df.sort_values("Entry")
    if not risk_df.empty:
        risk_df = risk_df.sort_values("Years", ascending=False)

    return summary_df, risk_df


def _render_fund_holdings(result) -> None:
    """Render fund holding periods and risk statistics."""
    summary_df, risk_df = _compute_fund_holding_periods(result)

    if summary_df.empty:
        st.caption(
            "Holding-period detail is not included in this sample run; use a custom "
            "multi-period analysis to inspect manager tenure and holdings."
        )
        return

    # Format summary
    display_summary = summary_df.copy()
    display_summary["Years Held"] = display_summary["Years Held"].apply(lambda x: f"{x:.1f}")

    def highlight_current(row):
        if row["Exit"] == "Current":
            return ["background-color: #cce5ff"] * len(row)
        return [""] * len(row)

    st.markdown("**Holding Summary**")
    styled = display_summary.style.apply(highlight_current, axis=1)
    st.dataframe(styled, use_container_width=True, height=200)

    # Risk stats section
    if not risk_df.empty:
        st.markdown("**Out-of-Sample Risk Statistics**")
        display_risk = risk_df.copy()
        display_risk["Years"] = display_risk["Years"].apply(lambda x: f"{x:.1f}")
        for col in ["CAGR", "Vol", "Max DD"]:
            if col in display_risk.columns:
                display_risk[col] = display_risk[col].apply(lambda x: _fmt_pct(x, 1))
        for col in ["Sharpe", "Sortino"]:
            if col in display_risk.columns:
                display_risk[col] = display_risk[col].apply(_fmt_ratio)

        st.dataframe(display_risk, use_container_width=True, height=200)


# =============================================================================
# Period-by-Period Reproducibility Section
# =============================================================================


def _get_selection_config(result) -> dict[str, Any]:
    """Extract selection configuration parameters for display."""
    # Try to get from model_state in session
    model_state = st.session_state.get("model_state", {})

    # Portfolio sizing source of truth (multi-period runs): mp_min_funds/mp_max_funds.
    # Avoid legacy/duplicate sizing knobs here.
    max_funds = int(model_state.get("mp_max_funds") or model_state.get("selection_count") or 10)
    min_funds = int(model_state.get("mp_min_funds") or 0)

    config = {
        "target_n": int(model_state.get("selection_count") or 8),
        "z_entry_soft": model_state.get("z_entry_soft", 1.0),
        "z_exit_soft": model_state.get("z_exit_soft", -1.0),
        "min_weight": model_state.get("min_weight", 0.05),
        "max_weight": model_state.get("max_weight", 0.2),
        "min_funds": min_funds,
        "max_funds": max_funds,
        "selection_metric": model_state.get("selection_metric", "Sharpe"),
        "weighting_name": model_state.get("weighting_name", "equal"),
        "lookback_periods": model_state.get("lookback_periods", 3),
        "evaluation_periods": model_state.get("evaluation_periods", 1),
        # In the app, the user-facing "rebalance frequency" is the portfolio
        # rebalance frequency (e.g., quarterly) rather than the multi-period
        # scheduling cadence.
        "frequency": model_state.get("rebalance_freq")
        or model_state.get("multi_period_frequency", "A"),
    }

    return config


def _render_selection_criteria(result) -> None:
    """Render the selection criteria used in the simulation."""
    config = _get_selection_config(result)

    freq_labels = {"A": "Annual", "S": "Semi-Annual", "Q": "Quarterly", "M": "Monthly"}
    freq = freq_labels.get(config["frequency"], config["frequency"])

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Selection Parameters**")
        st.markdown(f"- Target portfolio size: **{config['target_n']}** funds")
        if config.get("min_funds"):
            st.markdown(f"- Min funds allowed: **{config['min_funds']}**")
        st.markdown(f"- Max funds allowed: **{config['max_funds']}**")
        st.markdown(f"- Selection metric: **{config['selection_metric']}**")
        st.markdown(f"- Weighting: **{config['weighting_name']}**")

    with col2:
        st.markdown("**Z-Score Thresholds**")
        st.markdown(f"- Entry threshold: **z ≥ {config['z_entry_soft']:.2f}**")
        st.markdown(f"- Exit threshold: **z ≤ {config['z_exit_soft']:.2f}**")
        st.markdown("*(Higher z-score = better relative performance)*")

    with col3:
        st.markdown("**Time Parameters**")
        st.markdown(f"- Rebalance frequency: **{freq}**")
        st.markdown(f"- In-sample (lookback): **{config['lookback_periods']}** periods")
        st.markdown(f"- Out-of-sample (eval): **{config['evaluation_periods']}** period(s)")


def _build_period_detail(res: dict[str, Any], period_num: int) -> dict[str, Any]:
    """Build detailed data for a single period."""
    period = res.get("period", ("", "", "", ""))
    in_start = period[0] if len(period) > 0 else ""
    in_end = period[1] if len(period) > 1 else ""
    out_start = period[2] if len(period) > 2 else ""
    out_end = period[3] if len(period) > 3 else ""

    # Score frame contains in-sample metrics for all candidates
    score_frame = res.get("score_frame")
    if score_frame is None:
        score_frame = pd.DataFrame()

    # Selected funds for this period
    selected_funds = res.get("selected_funds", [])

    # Weights applied
    fund_weights = res.get("fund_weights", {})
    ew_weights = res.get("ew_weights", {})

    # In-sample and out-sample stats
    in_sample_stats = res.get("in_sample_stats", {})
    out_sample_stats = res.get("out_sample_stats", {})

    # Manager changes
    changes = res.get("manager_changes", [])

    # Out-of-sample returns
    out_sample_scaled = res.get("out_sample_scaled")
    if out_sample_scaled is None:
        out_sample_scaled = pd.DataFrame()

    # Portfolio stats for this period
    out_user_stats = res.get("out_user_stats")
    out_ew_stats = res.get("out_ew_stats")

    return {
        "period_num": period_num,
        "in_start": in_start,
        "in_end": in_end,
        "out_start": out_start,
        "out_end": out_end,
        "score_frame": score_frame,
        "selected_funds": selected_funds,
        "fund_weights": fund_weights,
        "ew_weights": ew_weights,
        "in_sample_stats": in_sample_stats,
        "out_sample_stats": out_sample_stats,
        "changes": changes,
        "out_sample_scaled": out_sample_scaled,
        "out_user_stats": out_user_stats,
        "out_ew_stats": out_ew_stats,
    }


def _render_single_period(period_data: dict[str, Any]) -> None:
    """Render detailed view for a single period."""
    pn = period_data["period_num"]

    st.markdown(f"### Period {pn}: {period_data['out_start']} to {period_data['out_end']}")
    st.caption(f"In-sample window: {period_data['in_start']} to {period_data['in_end']}")

    tabs = st.tabs(["📊 In-Sample Metrics", "✅ Selection", "📈 Out-of-Sample", "💰 Period Return"])

    with tabs[0]:
        # In-sample metrics (score frame)
        score_frame = period_data["score_frame"]
        if isinstance(score_frame, pd.DataFrame) and not score_frame.empty:
            # Sort by primary metric (usually Sharpe) descending
            display_cols = [c for c in score_frame.columns if c not in ["zscore"]]
            if "zscore" in score_frame.columns:
                display_cols.append("zscore")

            sf_display = score_frame[display_cols].copy()

            # Highlight selected funds
            selected = set(period_data["selected_funds"])

            def highlight_selected(row):
                if row.name in selected:
                    return ["background-color: #d4edda"] * len(row)
                return [""] * len(row)

            # Sort by zscore if available, else by first column
            sort_col = "zscore" if "zscore" in sf_display.columns else sf_display.columns[0]
            sf_sorted = sf_display.sort_values(sort_col, ascending=False)

            # Format numeric columns
            for col in sf_sorted.columns:
                if col == "zscore":
                    sf_sorted[col] = sf_sorted[col].apply(
                        lambda x: f"{x:.2f}" if pd.notna(x) else "—"
                    )
                elif col in ["Sharpe", "Sortino", "InformationRatio"]:
                    sf_sorted[col] = sf_sorted[col].apply(
                        lambda x: f"{x:.2f}" if pd.notna(x) else "—"
                    )
                elif col in [
                    "AnnualReturn",
                    "Volatility",
                    "MaxDrawdown",
                    "CAGR",
                    "Vol",
                ]:
                    sf_sorted[col] = sf_sorted[col].apply(
                        lambda x: _fmt_pct(x, 1) if pd.notna(x) else "—"
                    )

            st.markdown("**All candidates ranked by in-sample metrics** (green = selected)")
            styled = sf_sorted.style.apply(highlight_selected, axis=1)
            st.dataframe(styled, use_container_width=True, height=300)
        else:
            st.caption("No in-sample metrics available for this period.")

    with tabs[1]:
        # Selection decisions
        changes = period_data["changes"]
        if changes:
            st.markdown("**Selection Decisions for This Period**")

            added = [c for c in changes if c.get("action") == "added"]
            dropped = [c for c in changes if c.get("action") == "dropped"]

            if added:
                st.markdown("**Added:**")
                for c in added:
                    reason = c.get("reason", "")
                    detail = c.get("detail", "")
                    st.markdown(
                        f"- ✅ **{c.get('manager', '')}** — {_format_change_reason(reason, detail, 'added')}"
                    )

            if dropped:
                st.markdown("**Dropped:**")
                for c in dropped:
                    reason = c.get("reason", "")
                    detail = c.get("detail", "")
                    st.markdown(
                        f"- ❌ **{c.get('manager', '')}** — {_format_change_reason(reason, detail, 'dropped')}"
                    )
        else:
            st.caption("No changes this period (portfolio unchanged).")

        # Show final portfolio weights
        weights = period_data["fund_weights"]
        if weights:
            st.markdown("**Portfolio Weights Applied:**")
            eps = 1e-12
            w_df = pd.DataFrame(
                [
                    {"Fund": k, "Weight": f"{v * 100:.1f}%"}
                    for k, v in sorted(weights.items(), key=lambda x: -x[1])
                    if float(v or 0.0) > eps
                ]
            )
            st.dataframe(w_df, use_container_width=True, hide_index=True, height=200)

    with tabs[2]:
        # Out-of-sample returns
        out_df = period_data["out_sample_scaled"]
        selected = period_data["selected_funds"]

        if isinstance(out_df, pd.DataFrame) and not out_df.empty and selected:
            cols_to_show = [c for c in selected if c in out_df.columns]
            if cols_to_show:
                st.markdown("**Out-of-Sample Monthly Returns (Volatility-Adjusted)**")

                try:
                    out_start = str(period_data.get("out_start") or "")[:7]
                    out_end = str(period_data.get("out_end") or "")[:7]
                    if out_start and out_end:
                        expected = pd.period_range(out_start, out_end, freq="M")
                        expected_labels = [str(p) for p in expected]
                        actual_labels = sorted(
                            {str(p) for p in pd.to_datetime(out_df.index).to_period("M").tolist()}
                        )
                        missing = [m for m in expected_labels if m not in set(actual_labels)]
                        if missing:
                            st.warning(
                                "Missing months inside this out-of-sample window: "
                                + ", ".join(missing)
                            )
                except Exception:
                    pass

                # Show summary stats
                out_stats_map = period_data.get("out_sample_stats")
                if not isinstance(out_stats_map, dict):
                    out_stats_map = {}

                oos_summary = []
                for col in cols_to_show:
                    returns = out_df[col].dropna()
                    if len(returns) > 0:
                        total_ret = (1 + returns).prod() - 1

                        fallback_stats = _compute_fund_stats(returns)

                        stats_obj = out_stats_map.get(col)
                        stats_map = (
                            stats_obj
                            if isinstance(stats_obj, dict)
                            else (vars(stats_obj) if stats_obj is not None else {})
                        )

                        vol = (
                            stats_map.get("vol")
                            if stats_map.get("vol") is not None
                            else fallback_stats.get("Vol")
                        )
                        cagr = (
                            stats_map.get("cagr")
                            if stats_map.get("cagr") is not None
                            else fallback_stats.get("CAGR")
                        )
                        sharpe = (
                            stats_map.get("sharpe")
                            if stats_map.get("sharpe") is not None
                            else fallback_stats.get("Sharpe")
                        )
                        sortino = (
                            stats_map.get("sortino")
                            if stats_map.get("sortino") is not None
                            else fallback_stats.get("Sortino")
                        )
                        info_ratio = stats_map.get("information_ratio")
                        max_dd = (
                            stats_map.get("max_drawdown")
                            if stats_map.get("max_drawdown") is not None
                            else fallback_stats.get("Max DD")
                        )

                        oos_summary.append(
                            {
                                "Fund": col,
                                "Total Return": _fmt_pct(total_ret, 1),
                                "Ann. Vol": _fmt_pct(vol, 1),
                                "Months": len(returns),
                                "CAGR": _fmt_pct(cagr, 1),
                                "Sharpe": _fmt_ratio(sharpe),
                                "Sortino": _fmt_ratio(sortino),
                                "Info Ratio": _fmt_ratio(info_ratio),
                                "Max DD": _fmt_pct(max_dd, 1),
                            }
                        )

                if oos_summary:
                    st.dataframe(
                        pd.DataFrame(oos_summary),
                        use_container_width=True,
                        hide_index=True,
                    )

                # Show raw returns in expander
                with st.expander("View monthly returns detail"):
                    display_oos = out_df[cols_to_show].copy()
                    display_oos.index = pd.to_datetime(display_oos.index).strftime("%Y-%m")
                    for col in display_oos.columns:
                        display_oos[col] = display_oos[col].apply(
                            lambda x: _fmt_pct(x, 2) if pd.notna(x) else "—"
                        )
                    st.dataframe(display_oos, use_container_width=True)
        else:
            st.caption("No out-of-sample returns available.")

    with tabs[3]:
        # Period portfolio return
        out_user = period_data["out_user_stats"]
        out_ew = period_data["out_ew_stats"]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Weighted Portfolio (This Period)**")
            if out_user:
                stats = out_user if isinstance(out_user, dict) else vars(out_user)
                metrics_to_show = ["cagr", "vol", "sharpe", "sortino", "max_dd"]
                for m in metrics_to_show:
                    if m == "max_dd":
                        val = next(
                            (
                                stats[key]
                                for key in ("max_drawdown", "max_dd", "maxdd")
                                if stats.get(key) is not None
                            ),
                            None,
                        )
                    else:
                        val = stats.get(m) or stats.get(m.replace("_", ""))
                    if val is not None:
                        if m in ["cagr", "vol", "max_dd"]:
                            st.metric(m.upper().replace("_", " "), _fmt_pct(val, 1))
                        else:
                            st.metric(m.title().replace("_", " "), _fmt_ratio(val))
            else:
                st.caption("No weighted portfolio stats available.")

        with col2:
            st.markdown("**Equal-Weight Portfolio (This Period)**")
            if out_ew:
                stats = out_ew if isinstance(out_ew, dict) else vars(out_ew)
                metrics_to_show = ["cagr", "vol", "sharpe", "sortino", "max_dd"]
                for m in metrics_to_show:
                    if m == "max_dd":
                        val = next(
                            (
                                stats[key]
                                for key in ("max_drawdown", "max_dd", "maxdd")
                                if stats.get(key) is not None
                            ),
                            None,
                        )
                    else:
                        val = stats.get(m) or stats.get(m.replace("_", ""))
                    if val is not None:
                        if m in ["cagr", "vol", "max_dd"]:
                            st.metric(m.upper().replace("_", " "), _fmt_pct(val, 1))
                        else:
                            st.metric(m.title().replace("_", " "), _fmt_ratio(val))
            else:
                st.caption("No equal-weight portfolio stats available.")


def _render_period_breakdown(result) -> None:
    """Render period-by-period breakdown with full reproducibility data."""
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    if not period_results:
        st.caption("No period-by-period data available.")
        return

    # Build period data
    periods_data = [_build_period_detail(res, i + 1) for i, res in enumerate(period_results)]

    # Show weights across all rebalance dates (sub-period visibility)
    try:
        weights_df = _build_period_weights_df(result)
        if not weights_df.empty:
            with st.expander("View portfolio weights by rebalance date"):
                pivot = weights_df.pivot_table(
                    index="Period Start",
                    columns="Fund",
                    values="Weight",
                    aggfunc="first",
                    fill_value=0.0,
                ).sort_index()
                pivot_fmt = _format_weights_pivot(pivot)
                st.dataframe(pivot_fmt, use_container_width=True)
    except Exception:
        # Defensive: weights visibility should not break the results page.
        pass

    # Period selector
    period_options = [
        f"Period {p['period_num']}: {p['out_start']} to {p['out_end']}" for p in periods_data
    ]

    selected_period = st.selectbox(
        "Select period to examine:",
        options=range(len(period_options)),
        format_func=lambda x: period_options[x],
    )

    if selected_period is not None:
        _render_single_period(periods_data[selected_period])


# =============================================================================
# Portfolio by Period (Download) - Fixed to only include portfolio funds
# =============================================================================


def _build_period_weights_df(result) -> pd.DataFrame:
    """Build DataFrame of weights by period for download - only portfolio funds."""
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    if not period_results:
        return pd.DataFrame()

    portfolio_by_period = _get_portfolio_funds_by_period(result)

    rows = []
    for res in period_results:
        period = res.get("period", ("", "", "", ""))
        out_start = period[2] if len(period) > 2 else ""
        rebalance_weights = res.get("rebalance_weights")
        ew_weights = res.get("ew_weights", {})
        fund_weights = res.get("fund_weights", {})

        # Prefer intra-period rebalance weights when available.
        if isinstance(rebalance_weights, pd.DataFrame) and not rebalance_weights.empty:
            for reb_date, w_row in rebalance_weights.iterrows():
                stamp = pd.to_datetime(reb_date).date().isoformat()
                for fund, weight in w_row.items():
                    try:
                        w = float(weight)
                    except Exception:
                        continue
                    if abs(w) <= 1e-12:
                        continue
                    rows.append(
                        {
                            "Period Start": stamp,
                            "Period End": period[3] if len(period) > 3 else "",
                            "Fund": str(fund),
                            "Weight": w,
                        }
                    )
            continue

        # Get funds actually in portfolio this period
        portfolio_funds = portfolio_by_period.get(out_start, set())
        weights = fund_weights or ew_weights or {}

        for fund in portfolio_funds:
            weight = weights.get(fund, 0.0)
            rows.append(
                {
                    "Period Start": out_start,
                    "Period End": period[3] if len(period) > 3 else "",
                    "Fund": fund,
                    "Weight": weight,
                }
            )

    df = pd.DataFrame(rows)
    return df


def _format_weights_pivot(pivot: pd.DataFrame) -> pd.DataFrame:
    return pivot.map(lambda x: _fmt_pct(float(x), 1))


def _build_period_returns_df(result) -> pd.DataFrame:
    """Build DataFrame of returns by period for download - only portfolio funds."""
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    if not period_results:
        return pd.DataFrame()

    portfolio_by_period = _get_portfolio_funds_by_period(result)

    all_dfs = []
    for res in period_results:
        period = res.get("period", ("", "", "", ""))
        out_start = period[2] if len(period) > 2 else ""
        out_df = res.get("out_sample_scaled")

        # Get funds actually in portfolio this period
        portfolio_funds = portfolio_by_period.get(out_start, set())

        if isinstance(out_df, pd.DataFrame) and not out_df.empty:
            # Filter to only portfolio funds
            cols = [c for c in out_df.columns if c in portfolio_funds]
            if cols:
                oos = out_df[cols].copy()
                oos["Period Start"] = out_start
                oos["Period End"] = period[3] if len(period) > 3 else ""
                all_dfs.append(oos.reset_index())

    if not all_dfs:
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)


def _format_weights_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Format weights DataFrame for CSV export matching Excel style."""
    if df.empty:
        return df
    out = df.copy()
    # Format weights as percentage strings (e.g., "25.0%")
    if "Weight" in out.columns:
        out["Weight"] = out["Weight"].apply(
            lambda x: f"{x * 100:.1f}%" if pd.notna(x) and np.isfinite(x) else ""
        )
    return out


def _format_returns_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Format returns DataFrame for CSV export matching Excel style."""
    if df.empty:
        return df
    out = df.copy()
    # Format fund return columns as percentage strings (e.g., "1.25%")
    exclude_cols = {"Period Start", "Period End", "index", "Date"}
    for col in out.columns:
        if col not in exclude_cols:
            out[col] = out[col].apply(
                lambda x: f"{x * 100:.2f}%" if pd.notna(x) and np.isfinite(x) else ""
            )
    return out


def _format_holdings_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Format holdings/risk DataFrame for CSV export matching Excel style."""
    if df.empty:
        return df
    out = df.copy()
    # Format percentage columns (values are decimals like 0.125 for 12.5%)
    pct_cols = ["CAGR", "Vol", "Max DD"]
    for col in pct_cols:
        if col in out.columns:
            out[col] = out[col].apply(
                lambda x: f"{x * 100:.1f}%" if pd.notna(x) and np.isfinite(x) else ""
            )
    # Format ratio columns (Sharpe, Sortino, IR)
    ratio_cols = ["Sharpe", "Sortino", "IR"]
    for col in ratio_cols:
        if col in out.columns:
            out[col] = out[col].apply(
                lambda x: f"{x:.2f}" if pd.notna(x) and np.isfinite(x) else ""
            )
    # Format years to tenths place
    if "Years Held" in out.columns:
        out["Years Held"] = out["Years Held"].apply(
            lambda x: f"{x:.1f}" if pd.notna(x) and np.isfinite(x) else ""
        )
    if "Years" in out.columns:
        out["Years"] = out["Years"].apply(
            lambda x: f"{x:.1f}" if pd.notna(x) and np.isfinite(x) else ""
        )
    return out


def _render_download_section(result, *, include_narrative: bool = True) -> None:
    """Render download buttons for portfolio data."""
    weights_df = _build_period_weights_df(result)
    returns_df = _build_period_returns_df(result)
    changes_df = _extract_manager_changes(result)
    summary_df, risk_df = _compute_fund_holding_periods(result)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if not weights_df.empty:
            formatted = _format_weights_for_csv(weights_df)
            csv = formatted.to_csv(index=False)
            st.download_button(
                "📊 Weights",
                csv,
                "portfolio_weights.csv",
                "text/csv",
            )
        else:
            st.caption("No weights")

    with col2:
        if not returns_df.empty:
            formatted = _format_returns_for_csv(returns_df)
            csv = formatted.to_csv(index=False)
            st.download_button(
                "📈 Returns",
                csv,
                "portfolio_returns.csv",
                "text/csv",
            )
        else:
            st.caption("No returns")

    with col3:
        if not changes_df.empty:
            csv = changes_df.to_csv(index=False)
            st.download_button(
                "🔄 Changes",
                csv,
                "manager_changes.csv",
                "text/csv",
            )
        else:
            st.caption("No changes")

    with col4:
        if not summary_df.empty:
            # Combine summary and risk stats
            if not risk_df.empty:
                combined = summary_df.merge(risk_df, on="Manager", how="left")
            else:
                combined = summary_df
            formatted = _format_holdings_for_csv(combined)
            csv = formatted.to_csv(index=False)
            st.download_button(
                "📋 Holdings",
                csv,
                "fund_holdings.csv",
                "text/csv",
            )
        else:
            st.caption("No holdings")

    st.divider()
    st.subheader("📎 Excel Workbook")
    st.caption(
        "Downloads a Phase-1 style workbook including summary + per-period sheets, "
        "with out-of-sample return/risk metrics and the requested number formats."
    )
    if include_narrative:
        st.caption("Auto-generated narrative summary is enabled for exports.")
    else:
        st.caption("Auto-generated narrative summary is disabled for exports.")

    def _build_xlsx_bytes() -> bytes:
        import tempfile

        from trend_analysis.export import export_phase1_workbook

        details = getattr(result, "details", {}) or {}
        period_results = details.get("period_results", [])
        if not isinstance(period_results, list) or not period_results:
            return b""

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            export_phase1_workbook(period_results, tmp_path)
            return Path(tmp_path).read_bytes()
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

    xlsx_bytes = _build_xlsx_bytes()
    if xlsx_bytes:
        st.download_button(
            "⬇️ Download Phase-1 Workbook (XLSX)",
            data=xlsx_bytes,
            file_name="trend_phase1_workbook.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        st.caption("Run a multi-period analysis from the Model page to enable workbook export.")

    # CSV equivalent of the Excel workbook
    st.divider()
    st.subheader("📄 CSV Export (Phase-1 Style)")
    st.caption(
        "Downloads CSV files with the same content as the Excel workbook: "
        "summary metrics, per-period data, execution metrics, and manager changes."
    )

    def _format_phase1_frame(name: str, df: pd.DataFrame) -> pd.DataFrame:
        """Format Phase-1 export frame to match Excel number formatting.

        Note: In summary/periods frames, CAGR/Vol/MaxDD/Total Return/Weight are already
        multiplied by 100 (so 12.5 means 12.5%).
        In manager_contrib, Contribution Share is raw decimal.
        In execution_metrics, Turnover/Transaction Cost are raw decimals.
        """
        if df.empty:
            return df
        out = df.copy()

        # Columns where value is ALREADY multiplied by 100 (display as "12.5%")
        # These are in summary and periods frames
        already_pct_cols = [
            "OS Total Return",
            "OS CAGR",
            "OS Vol",
            "OS MaxDD",
            "IS Total Return",
            "IS CAGR",
            "IS Vol",
            "IS MaxDD",
            "Weight",  # Weight is already multiplied by 100 in summary_frame_from_result
        ]
        # Patterns for already-multiplied percentage columns
        already_pct_patterns = []
        if name in ("summary", "periods"):
            already_pct_patterns = ["CAGR", "Vol", "MaxDD", "Total Return"]

        # Columns where value is a raw decimal (0.25 for 25%) - need to multiply by 100
        raw_pct_cols = [
            "Contribution Share",
            "Turnover",
            "OOS CAGR",
            "Transaction Cost",
        ]

        # Ratio columns (displayed as "1.25")
        ratio_cols = [
            "OS Sharpe",
            "OS Sortino",
            "OS IR",
            "IS Sharpe",
            "IS Sortino",
            "IS IR",
        ]
        ratio_patterns = ["Sharpe", "Sortino"]
        # IR patterns - but not "OS IR xyz" benchmark columns which are ratios
        ir_pattern = " IR"

        # Decimal columns to tenths place
        decimal_1_cols = ["Years"]

        # Decimal columns to hundredths place (z-scores)
        decimal_2_cols = ["z_score", "z-score", "zscore", "blended"]
        decimal_2_patterns = ["z_", "z-", "_z", "blended", "score"]

        # Integer columns
        int_cols = ["OS Months", "IS Months"]
        int_patterns = ["Months"]

        for col in out.columns:
            col_lower = col.lower()

            # Check column type
            is_already_pct = col in already_pct_cols or any(p in col for p in already_pct_patterns)
            is_raw_pct = col in raw_pct_cols
            is_ratio = (
                col in ratio_cols or any(p in col for p in ratio_patterns) or ir_pattern in col
            )
            is_decimal_1 = col in decimal_1_cols
            is_decimal_2 = col in decimal_2_cols or any(p in col_lower for p in decimal_2_patterns)
            is_int = col in int_cols or any(p in col for p in int_patterns)

            if is_already_pct and not is_ratio:
                # Value is already like 12.5 for 12.5%, just add % symbol
                out[col] = out[col].apply(
                    lambda x: (
                        f"{float(x):.1f}%"
                        if pd.notna(x) and isinstance(x, (int, float)) and np.isfinite(x)
                        else ""
                    )
                )
            elif is_raw_pct and not is_ratio:
                # Value is raw decimal like 0.125 for 12.5%, multiply by 100
                out[col] = out[col].apply(
                    lambda x: (
                        f"{float(x) * 100:.1f}%"
                        if pd.notna(x) and isinstance(x, (int, float)) and np.isfinite(x)
                        else ""
                    )
                )
            elif is_ratio:
                out[col] = out[col].apply(
                    lambda x: (
                        f"{float(x):.2f}"
                        if pd.notna(x) and isinstance(x, (int, float)) and np.isfinite(x)
                        else ""
                    )
                )
            elif is_decimal_1:
                out[col] = out[col].apply(
                    lambda x: (
                        f"{float(x):.1f}"
                        if pd.notna(x) and isinstance(x, (int, float)) and np.isfinite(x)
                        else ""
                    )
                )
            elif is_decimal_2:
                out[col] = out[col].apply(
                    lambda x: (
                        f"{float(x):.2f}"
                        if pd.notna(x) and isinstance(x, (int, float)) and np.isfinite(x)
                        else ""
                    )
                )
            elif is_int:
                out[col] = out[col].apply(
                    lambda x: (
                        f"{int(x)}"
                        if pd.notna(x) and isinstance(x, (int, float)) and np.isfinite(x)
                        else ""
                    )
                )
        return out

    def _build_csv_zip_bytes() -> bytes:
        import io
        import zipfile

        from trend_analysis.export import flat_frames_from_results

        details = getattr(result, "details", {}) or {}
        period_results = details.get("period_results", [])
        if not isinstance(period_results, list) or not period_results:
            return b""

        frames = flat_frames_from_results(period_results)
        if not frames:
            return b""

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, df in frames.items():
                if isinstance(df, pd.DataFrame) and not df.empty:
                    formatted = _format_phase1_frame(name, df)
                    csv_content = formatted.to_csv(index=False)
                    zf.writestr(f"trend_phase1_{name}.csv", csv_content)
        zip_buffer.seek(0)
        return zip_buffer.getvalue()

    csv_zip_bytes = _build_csv_zip_bytes()
    if csv_zip_bytes:
        st.download_button(
            "⬇️ Download Phase-1 CSV Bundle (ZIP)",
            data=csv_zip_bytes,
            file_name="trend_phase1_csv_bundle.zip",
            mime="application/zip",
        )
    else:
        st.caption("Run a multi-period analysis from the Model page to enable CSV export.")


# =============================================================================
# Current Exposures - Fixed to get from last period
# =============================================================================


def _get_current_exposures(result) -> pd.Series | None:
    """Get current portfolio exposures from the last period."""
    details = getattr(result, "details", {}) or {}
    period_results = details.get("period_results", [])

    if not period_results:
        # Try other sources
        analysis = getattr(result, "analysis", None)
        if analysis is not None:
            return analysis.exposures
        risk_diag = details.get("risk_diagnostics")
        if isinstance(risk_diag, dict):
            return risk_diag.get("final_weights")
        return None

    # Get weights from last period
    last_period = period_results[-1]
    fund_weights = last_period.get("fund_weights") or last_period.get("ew_weights")

    if fund_weights:
        return pd.Series(fund_weights, name="Weight").sort_values(ascending=False)

    return None


# =============================================================================
# Charts
# =============================================================================


def _resolve_result_returns(result: Any) -> pd.Series | None:
    """Resolve the evaluated portfolio return series for summary and charts."""
    analysis = getattr(result, "analysis", None)
    details = getattr(result, "details", None)
    details_map = details if isinstance(details, Mapping) else {}
    returns = None

    if analysis is not None:
        returns = analysis.returns
    if returns is None or (isinstance(returns, pd.Series) and returns.empty):
        candidate = getattr(result, "portfolio", None)
        if candidate is not None:
            returns = candidate
    if returns is None or not isinstance(returns, pd.Series) or returns.empty:
        selected = select_primary_portfolio_series(portfolio_selection_payload(result, details_map))
        if selected is not None and not selected.empty:
            returns = selected
    if returns is None or not isinstance(returns, pd.Series) or returns.empty:
        if isinstance(details, Mapping):
            returns = _portfolio_series_from_details(details)
    return returns


def _render_charts(result) -> None:
    """Render portfolio charts."""
    analysis = getattr(result, "analysis", None)
    details = result.details if hasattr(result, "details") else {}
    returns = _resolve_result_returns(result)

    if not isinstance(returns, pd.Series) or returns.empty:
        st.info("Run the analysis to see portfolio charts.")
        return

    equity = _prepare_equity_series(returns)
    drawdown = _prepare_drawdown(equity)
    rolling = _rolling_sharpe(returns)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Cumulative Portfolio Returns")
        st.altair_chart(charts.equity_chart(equity), use_container_width=True)
    with c2:
        st.subheader("Drawdown")
        st.altair_chart(charts.drawdown_chart(drawdown), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Rolling Sharpe (12m)")
        st.altair_chart(charts.rolling_sharpe_chart(rolling), use_container_width=True)
    with c4:
        turnover = getattr(result, "turnover", None)
        if turnover is None and analysis is not None:
            turnover = analysis.turnover
        if turnover is None:
            diag_obj = details.get("risk_diagnostics")
            if isinstance(diag_obj, dict):
                turnover = diag_obj.get("turnover")
        st.subheader("Turnover")
        if isinstance(turnover, pd.Series) and not turnover.empty:
            st.altair_chart(charts.turnover_chart(turnover), use_container_width=True)
        else:
            st.caption("Turnover data unavailable.")

    # Current Exposures - use fixed function
    exposures = _get_current_exposures(result)
    st.subheader("Current Exposures")
    if exposures is not None and not exposures.empty:
        st.altair_chart(charts.exposure_chart(exposures), use_container_width=True)
    else:
        st.caption("Exposure breakdown unavailable.")


# =============================================================================
# Summary Metrics
# =============================================================================


def _render_summary(result, returns: pd.Series | None) -> None:
    """Render summary metrics section."""
    metrics = result.metrics

    st.subheader("📊 Portfolio Performance Summary")
    if returns is not None and isinstance(returns, pd.Series) and not returns.empty:
        _render_trailing_stats(returns)
    elif metrics is not None and not metrics.empty:
        st.dataframe(metrics)
    else:
        st.caption("No summary metrics available.")


# =============================================================================
# Main Render Function
# =============================================================================


def render_results_page() -> None:
    """Main render function for the Results page."""
    app_state.initialize_session_state()
    st.title("Results")

    df, _ = app_state.get_uploaded_data()
    if df is None:
        st.error("Load data on the Data page before viewing results.")
        return

    model_state = st.session_state.get("model_state")
    if not isinstance(model_state, dict):
        st.error("Configure the model before generating results.")
        return

    benchmark = st.session_state.get("selected_benchmark")

    # Apply fund selection (if present) so analysis uses the intended subset.
    applied_funds = st.session_state.get("analysis_fund_columns")
    if not isinstance(applied_funds, list):
        applied_funds = st.session_state.get("fund_columns")
    if not isinstance(applied_funds, list):
        applied_funds = []

    selected_rf = st.session_state.get("selected_risk_free")
    info_ratio_benchmark = model_state.get("info_ratio_benchmark")
    regime_proxy = None
    if bool(model_state.get("regime_enabled", False)):
        regime_proxy = model_state.get("regime_proxy")
    prohibited = {selected_rf, benchmark, info_ratio_benchmark, regime_proxy} - {None}

    # Policy: benchmark/index columns (including Info Ratio benchmark) and RF
    # are never investable funds.
    sanitized_funds = [c for c in applied_funds if c in df.columns and c not in prohibited]
    removed = [c for c in applied_funds if c in df.columns and c in prohibited]
    keep_cols = list(sanitized_funds)
    for extra in (selected_rf, benchmark, regime_proxy):
        if extra and extra in df.columns and extra not in keep_cols:
            keep_cols.append(extra)

    if keep_cols:
        df_for_analysis = df[keep_cols]
        st.caption(f"Using {len(sanitized_funds)} selected funds for analysis")
        if removed:
            st.warning(
                "Removed non-investable columns from fund selection: "
                + ", ".join(sorted(set(removed)))
            )
    else:
        df_for_analysis = df
        st.caption("Using all columns for analysis")

    run_key = _current_run_key(model_state, benchmark)
    cached_key = st.session_state.get("analysis_result_key")
    result = st.session_state.get("analysis_result") if cached_key == run_key else None

    data_hash = _data_hash_for_analysis(df_for_analysis)
    diagnostic_summary, diagnostic_detail = (
        _diagnostic_message(result) if result is not None else (None, None)
    )

    if result is None:
        st.markdown("Run the analysis to generate performance and risk diagnostics.")
        run_clicked = st.button("Run analysis", type="primary")
    elif diagnostic_summary is not None:
        run_clicked = st.button("Run analysis")
    else:
        st.success(_completed_state_line(result, len(sanitized_funds)))
        summary = st.session_state.get(UNIVERSE_MEMBERSHIP_SUMMARY_KEY)
        if isinstance(summary, dict) and summary.get("fund_count"):
            st.caption(
                "Universe membership applied: "
                f"{summary['fund_count']} fund(s) tracked; "
                f"{summary.get('exited_fund_count', 0)} with exit windows."
            )
        run_clicked = st.button("Re-run with custom settings")

    if run_clicked or result is None:
        with st.spinner("Running analysis…"):
            try:
                # Pass risk-free column explicitly into the config used by the
                # backend (without mutating the session model_state).
                effective_model_state = dict(model_state)
                effective_model_state["risk_free_column"] = selected_rf

                result = analysis_runner.run_analysis(
                    df_for_analysis,
                    effective_model_state,
                    benchmark,
                    data_hash=data_hash,
                )
            except Exception as exc:
                summary, detail = _analysis_error_messages(exc)
                st.error(summary)
                if detail:
                    st.caption(detail)
                st.session_state["analysis_result"] = None
                st.session_state["analysis_result_key"] = None
                st.session_state["analysis_error"] = {
                    "message": summary,
                    "detail": detail,
                }
                return
        st.session_state["analysis_result"] = result
        st.session_state["analysis_result_key"] = run_key
        st.session_state.pop("analysis_error", None)
        diagnostic_summary, diagnostic_detail = _diagnostic_message(result)

    if result is None:
        st.info("Click Run Analysis to generate a report.")
        return

    if diagnostic_summary is not None:
        st.error(diagnostic_summary)
        if diagnostic_detail is not None:
            st.caption(diagnostic_detail)
        return

    fallback = getattr(result, "fallback_info", None)
    if isinstance(fallback, dict):
        st.warning(
            "Weight engine fallback: using equal weights because "
            f"{fallback.get('engine', 'unknown engine')} failed."
        )

    # Get returns for stats
    details = getattr(result, "details", {}) or {}
    returns = _resolve_result_returns(result)

    # Multi-period info
    period_count = _result_period_count(result, details)
    sim_start, sim_end = _get_simulation_date_range(result)

    # ==========================================================================
    # REORGANIZED LAYOUT FOR REPRODUCIBILITY
    # ==========================================================================

    # Header with simulation info
    if period_count > 0:
        st.success(
            f"✅ Simulation complete: **{period_count} periods** from {sim_start} to {sim_end}"
        )

    period_results = details.get("period_results")
    single_period_result = (
        period_count == 1 and isinstance(period_results, list) and len(period_results) == 1
    )
    tab_labels = [
        "📊 Summary",
        "🔬 Period Analysis",
        "📈 Visualizations",
        "📋 Fund Details",
        "💾 Export",
        "🆚 Compare",
    ]
    if single_period_result:
        st.info(
            "Single-period demo results include Summary and Visualizations. "
            "Run a multi-period analysis to enable Period Analysis, Fund Details, Export, "
            "and Compare."
        )
        tab_labels = [
            "📊 Summary",
            "🔬 Period Analysis — multi-period only",
            "📈 Visualizations",
            "📋 Fund Details — multi-period/custom only",
            "💾 Export — multi-period only",
            "🆚 Compare — needs saved configs",
        ]

    # Create main tabs for organized navigation
    main_tabs = st.tabs(tab_labels)

    # ==========================================================================
    # TAB 1: SUMMARY - Total portfolio performance
    # ==========================================================================
    with main_tabs[0]:
        st.header("Total Portfolio Performance")
        st.caption("Aggregated statistics computed from all out-of-sample returns")

        # The narrative explainer is LLM-backed, so only render it when the
        # active profile enables LLM surfaces (``public_llm_demo``).
        if demo_profile.llm_enabled():
            explain_results.render_explain_results(result, run_key=run_key)
            st.divider()

        # Selection criteria used
        st.subheader("🎯 Selection Criteria Used")
        with st.expander("View selection parameters", expanded=True):
            _render_selection_criteria(result)

        st.divider()

        # Overall performance metrics
        st.subheader("📊 Cumulative Out-of-Sample Performance")
        if returns is not None and isinstance(returns, pd.Series) and not returns.empty:
            _render_trailing_stats(returns)

            # Key metrics in prominent display
            if len(returns) >= 12:
                total_ret = (1 + returns).prod() - 1
                years = len(returns) / 12
                cagr = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
                vol = returns.std() * np.sqrt(12)
                sharpe = cagr / vol if vol > 0 else 0

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Return", _fmt_pct(total_ret, 1))
                col2.metric("CAGR", _fmt_pct(cagr, 1))
                col3.metric("Ann. Volatility", _fmt_pct(vol, 1))
                col4.metric("Sharpe Ratio", _fmt_ratio(sharpe))
        else:
            st.caption("Run analysis to see performance metrics.")

    # ==========================================================================
    # TAB 2: PERIOD ANALYSIS - Period-by-period reproducibility
    # ==========================================================================
    with main_tabs[1]:
        st.header("Period-by-Period Analysis")
        st.caption(
            "Examine the data chain: In-sample metrics → Selection decisions → "
            "Out-of-sample returns → Period performance"
        )

        if single_period_result:
            st.info(
                "Period Analysis requires a multi-period run. Use the Model page to run "
                "more than one analysis period."
            )
            if details:
                score_frame = details.get("score_frame")
                if isinstance(score_frame, pd.DataFrame) and not score_frame.empty:
                    st.subheader("In-Sample Metrics (All Candidates)")
                    st.dataframe(score_frame, use_container_width=True)
        elif period_count > 0:
            _render_period_breakdown(result)
        else:
            st.info(
                "Set Lookback/periods above 1 on the Model page for a period-by-period "
                "breakdown."
            )
            # Show single period data if available
            if details:
                score_frame = details.get("score_frame")
                if isinstance(score_frame, pd.DataFrame) and not score_frame.empty:
                    st.subheader("In-Sample Metrics (All Candidates)")
                    st.dataframe(score_frame, use_container_width=True)

    # ==========================================================================
    # TAB 3: VISUALIZATIONS - Charts
    # ==========================================================================
    with main_tabs[2]:
        st.header("Portfolio Visualizations")
        _render_charts(result)

    # ==========================================================================
    # TAB 4: FUND DETAILS - Holdings and changes
    # ==========================================================================
    with main_tabs[3]:
        st.header("Fund Details")

        if single_period_result:
            st.info(
                "Fund Details require a multi-period or custom analysis run with fund "
                "holding history."
            )
        else:
            # Manager changes
            st.subheader("🔄 Manager Hiring & Termination Timeline")
            _render_manager_changes(result)

            st.divider()

            # Fund holding periods with risk stats
            st.subheader("📋 Fund Holdings & Out-of-Sample Performance")
            _render_fund_holdings(result)

    # ==========================================================================
    # TAB 5: EXPORT - Download data
    # ==========================================================================
    with main_tabs[4]:
        st.header("Export Data")
        st.caption("Download detailed data for external analysis and verification")

        if single_period_result:
            st.info("Export requires a multi-period analysis with period-level result data.")
        else:
            include_narrative = st.checkbox(
                "Generate Summary",
                value=st.session_state.get("export_generate_summary", True),
                key="export_generate_summary",
                help="Include auto-generated narrative summaries in Excel and text exports.",
            )
            _render_download_section(result, include_narrative=include_narrative)

            # Additional: Full period data export
            st.divider()
            st.subheader("📄 Complete Period Data")

            if period_count > 0:
                period_results = details.get("period_results", [])

                # Build comprehensive export
                all_period_data = []
                for i, res in enumerate(period_results):
                    period = res.get("period", ("", "", "", ""))
                    score_frame = res.get("score_frame")
                    selected = res.get("selected_funds", [])
                    weights = res.get("fund_weights", {})

                    if isinstance(score_frame, pd.DataFrame) and not score_frame.empty:
                        for fund in score_frame.index:
                            weight_value = float(weights.get(fund, 0.0) or 0.0)
                            row = {
                                "Period": i + 1,
                                "In-Sample Start": period[0] if len(period) > 0 else "",
                                "In-Sample End": period[1] if len(period) > 1 else "",
                                "Out-Sample Start": period[2] if len(period) > 2 else "",
                                "Out-Sample End": period[3] if len(period) > 3 else "",
                                "Fund": fund,
                                "Selected": "Yes" if fund in selected else "No",
                                # Keep numeric weights for exports; format at display time.
                                "Weight": weight_value,
                            }
                            # Add all score columns
                            for col in score_frame.columns:
                                row[f"InSample_{col}"] = score_frame.loc[fund, col]
                            all_period_data.append(row)

                if all_period_data:
                    full_df = pd.DataFrame(all_period_data)
                    base_cols = [
                        "Period",
                        "In-Sample Start",
                        "In-Sample End",
                        "Out-Sample Start",
                        "Out-Sample End",
                        "Fund",
                        "Selected",
                        "Weight",
                    ]
                    metric_cols = [c for c in full_df.columns if c.startswith("InSample_")]
                    ordered_cols = [c for c in base_cols if c in full_df.columns] + metric_cols
                    full_df = full_df.loc[:, ordered_cols]

                    # Format the DataFrame to match Excel styling
                    export_df = full_df.copy()
                    # Format Weight as percentage
                    if "Weight" in export_df.columns:
                        export_df["Weight"] = export_df["Weight"].apply(
                            lambda x: (f"{x * 100:.1f}%" if pd.notna(x) and np.isfinite(x) else "")
                        )
                    # Format metric columns based on their names
                    for col in metric_cols:
                        col_lower = col.lower()
                        if any(p in col_lower for p in ["cagr", "vol", "maxdd", "max_dd"]):
                            # Percentage format
                            export_df[col] = export_df[col].apply(
                                lambda x: (
                                    f"{float(x) * 100:.1f}%"
                                    if pd.notna(x)
                                    and isinstance(x, (int, float))
                                    and np.isfinite(x)
                                    else ""
                                )
                            )
                        elif any(p in col_lower for p in ["sharpe", "sortino", "ir"]):
                            # Ratio format
                            export_df[col] = export_df[col].apply(
                                lambda x: (
                                    f"{float(x):.2f}"
                                    if pd.notna(x)
                                    and isinstance(x, (int, float))
                                    and np.isfinite(x)
                                    else ""
                                )
                            )

                    csv = export_df.to_csv(index=False)
                    st.download_button(
                        "📊 Download Complete Period Analysis (CSV)",
                        csv,
                        "complete_period_analysis.csv",
                        "text/csv",
                    )
                    st.caption(
                        "Contains in-sample metrics for all candidates in all periods, "
                        "with selection status and weights."
                    )

    # ==========================================================================
    # TAB 6: A/B COMPARISON - Compare saved configurations
    # ==========================================================================
    with main_tabs[5]:
        st.header("A/B Comparison (Saved Configurations)")
        if single_period_result:
            st.info(
                "Compare requires saved multi-period configurations. Save at least two "
                "Model page configurations after running a multi-period analysis."
            )
            return

        saved_states = app_state.get_saved_model_states()
        saved_names = sorted(saved_states)

        if len(saved_names) < 2:
            st.info("Save at least two configurations on the Model page to enable A/B comparison.")
        else:
            col_a, col_b = st.columns(2)
            with col_a:
                config_a_name = st.selectbox(
                    "Configuration A", saved_names, index=0, key="compare_config_a_tab"
                )
            with col_b:
                default_b = 1 if len(saved_names) > 1 else 0
                config_b_name = st.selectbox(
                    "Configuration B",
                    saved_names,
                    index=default_b,
                    key="compare_config_b_tab",
                )

            if config_a_name == config_b_name:
                st.warning("Select two different configurations to compare.")
            else:
                run_compare = st.button("Run A/B comparison", type="primary")
                cache = _comparison_cache()
                latest = st.session_state.get("compare_latest") or {}
                should_render = run_compare
                if (
                    not run_compare
                    and latest.get("configs") == (config_a_name, config_b_name)
                    and latest.get("a_key") in cache
                    and latest.get("b_key") in cache
                ):
                    should_render = True

                if should_render:
                    try:
                        result_a, key_a = _run_comparison_analysis(
                            config_name=config_a_name,
                            model_state=saved_states[config_a_name],
                            df_for_analysis=df_for_analysis,
                            benchmark=benchmark,
                            data_hash=data_hash,
                            funds=sanitized_funds,
                            selected_rf=selected_rf,
                        )
                        result_b, key_b = _run_comparison_analysis(
                            config_name=config_b_name,
                            model_state=saved_states[config_b_name],
                            df_for_analysis=df_for_analysis,
                            benchmark=benchmark,
                            data_hash=data_hash,
                            funds=sanitized_funds,
                            selected_rf=selected_rf,
                        )
                        st.session_state["compare_latest"] = {
                            "configs": (config_a_name, config_b_name),
                            "a_key": key_a,
                            "b_key": key_b,
                        }
                    except Exception as exc:
                        st.error(
                            "Comparison run failed. Please verify your configurations and try again."
                        )
                        st.caption(str(exc))
                    else:
                        _render_comparison_results(
                            config_a_name,
                            config_b_name,
                            result_a,
                            result_b,
                            saved_states[config_a_name],
                            saved_states[config_b_name],
                            data_hash=data_hash,
                        )


if _should_auto_render():
    render_results_page()
