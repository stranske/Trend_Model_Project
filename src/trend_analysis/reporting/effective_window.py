"""Shared helpers for resolving effective in-sample and out-of-sample windows."""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pandas as pd


@dataclass(frozen=True, slots=True)
class EffectiveWindow:
    """Effective in-sample and out-of-sample window bounds for reporting."""

    in_start: str = ""
    in_end: str = ""
    out_start: str = ""
    out_end: str = ""
    period_count: int | None = None
    is_multi_period: bool = False


def _get_field(source: Any, key: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _parse_window_bound(value: Any) -> tuple[pd.Timestamp | None, str]:
    text = _clean_text(value)
    if not text:
        return None, ""
    if isinstance(value, pd.Period):
        timestamp = value.to_timestamp()
        return timestamp, timestamp.strftime("%Y-%m")
    if isinstance(value, (bool, numbers.Real)):
        return None, text
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None, text
    timestamp = pd.Timestamp(parsed)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp, timestamp.strftime("%Y-%m")


def _extract_period_tuple(entry: Any) -> tuple[Any, Any, Any, Any] | None:
    if entry is None:
        return None
    period = entry.get("period") if isinstance(entry, Mapping) else getattr(entry, "period", None)
    if isinstance(period, Sequence) and not isinstance(period, (str, bytes, bytearray)):
        if len(period) >= 4:
            return (period[0], period[1], period[2], period[3])
    if isinstance(period, Mapping):
        if all(key in period for key in ("in_start", "in_end", "out_start", "out_end")):
            return (
                period["in_start"],
                period["in_end"],
                period["out_start"],
                period["out_end"],
            )
    if period is not None and all(
        hasattr(period, key) for key in ("in_start", "in_end", "out_start", "out_end")
    ):
        return (
            getattr(period, "in_start"),
            getattr(period, "in_end"),
            getattr(period, "out_start"),
            getattr(period, "out_end"),
        )
    if isinstance(entry, Mapping) and all(
        key in entry for key in ("in_start", "in_end", "out_start", "out_end")
    ):
        return (
            entry["in_start"],
            entry["in_end"],
            entry["out_start"],
            entry["out_end"],
        )
    return None


def _select_bound(
    candidates: Sequence[tuple[pd.Timestamp | None, str]],
    *,
    pick_max: bool,
) -> str:
    non_empty = [item for item in candidates if item[1]]
    if not non_empty:
        return ""
    dated: list[tuple[pd.Timestamp, str]] = [
        (ts, label) for ts, label in non_empty if ts is not None
    ]
    if dated:
        chosen = (
            max(dated, key=lambda item: item[0])
            if pick_max
            else min(dated, key=lambda item: item[0])
        )
        return chosen[1]
    texts = [item[1] for item in non_empty]
    return max(texts) if pick_max else min(texts)


def _extract_period_results(
    details: Mapping[str, Any] | None = None,
    result: Any | None = None,
) -> Sequence[Any] | None:
    candidates: list[Any] = []
    if isinstance(details, Mapping):
        candidates.append(details.get("period_results"))
    if result is not None:
        candidates.append(getattr(result, "period_results", None))
        result_details = getattr(result, "details", None)
        if isinstance(result_details, Mapping) and result_details is not details:
            candidates.append(result_details.get("period_results"))
    for candidate in candidates:
        if (
            isinstance(candidate, Sequence)
            and not isinstance(candidate, (str, bytes, bytearray))
            and len(candidate) > 0
        ):
            return candidate
    return None


def effective_window_from_period_results(
    period_results: Sequence[Any] | None,
) -> EffectiveWindow | None:
    """Compute the spanning in-sample and out-of-sample window from ``period_results``."""

    if (
        not isinstance(period_results, Sequence)
        or isinstance(period_results, (str, bytes, bytearray))
        or not period_results
    ):
        return None

    in_starts: list[tuple[pd.Timestamp | None, str]] = []
    in_ends: list[tuple[pd.Timestamp | None, str]] = []
    out_starts: list[tuple[pd.Timestamp | None, str]] = []
    out_ends: list[tuple[pd.Timestamp | None, str]] = []
    valid_periods = 0

    for entry in period_results:
        bounds = _extract_period_tuple(entry)
        if bounds is None:
            continue
        valid_periods += 1
        in_starts.append(_parse_window_bound(bounds[0]))
        in_ends.append(_parse_window_bound(bounds[1]))
        out_starts.append(_parse_window_bound(bounds[2]))
        out_ends.append(_parse_window_bound(bounds[3]))

    if valid_periods == 0:
        return None

    in_start = _select_bound(in_starts, pick_max=False)
    in_end = _select_bound(in_ends, pick_max=True)
    out_start = _select_bound(out_starts, pick_max=False)
    out_end = _select_bound(out_ends, pick_max=True)
    if not any((in_start, in_end, out_start, out_end)):
        return None

    return EffectiveWindow(
        in_start=in_start,
        in_end=in_end,
        out_start=out_start,
        out_end=out_end,
        period_count=valid_periods,
        is_multi_period=True,
    )


def _has_multi_period_config(config: Any | None) -> bool:
    if config is None:
        return False
    mp = _get_field(config, "multi_period")
    return isinstance(mp, Mapping) and bool(mp)


def resolve_effective_window(
    details: Mapping[str, Any] | None = None,
    *,
    config: Any | None = None,
    in_start: str | None = None,
    in_end: str | None = None,
    out_start: str | None = None,
    out_end: str | None = None,
    result: Any | None = None,
) -> EffectiveWindow:
    """Resolve the evaluated in-sample and out-of-sample window for a run.

    When ``details["period_results"]`` (or ``result.period_results``) is present,
    the spanning window across evaluated walk-forward periods always takes
    precedence over ``sample_split`` or fallback window arguments. For
    single-period runs without ``period_results``, explicit fallback arguments
    are preserved, or ``config.sample_split`` is read when no explicit fallback
    arguments are supplied.
    """

    period_results = _extract_period_results(details, result)
    from_periods = effective_window_from_period_results(period_results)
    if from_periods is not None:
        return from_periods

    if any(value is not None for value in (in_start, in_end, out_start, out_end)):
        return EffectiveWindow(
            in_start=_clean_text(in_start),
            in_end=_clean_text(in_end),
            out_start=_clean_text(out_start),
            out_end=_clean_text(out_end),
        )

    if _has_multi_period_config(config):
        # Blank header bounds are intentional when period_results are missing or unusable:
        # avoid printing stale sample_split (test_unified_report.py::test_effective_window_helper_edge_cases).
        return EffectiveWindow(is_multi_period=True)

    sample = _get_field(config, "sample_split")
    if sample is not None:
        return EffectiveWindow(
            in_start=_clean_text(_get_field(sample, "in_start")),
            in_end=_clean_text(_get_field(sample, "in_end")),
            out_start=_clean_text(_get_field(sample, "out_start")),
            out_end=_clean_text(_get_field(sample, "out_end")),
        )

    return EffectiveWindow()


__all__ = [
    "EffectiveWindow",
    "effective_window_from_period_results",
    "resolve_effective_window",
]
