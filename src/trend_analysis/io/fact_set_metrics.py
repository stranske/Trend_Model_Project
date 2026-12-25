"""CLI module to compute annual return and volatility from a ``fact-set/v1`` file."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

from trend_analysis.io.fact_set_returns import (
    FACT_SET_SCHEMA_VERSION,
    RETURN_ONTOLOGY_KEY,
    load_fact_set_returns_with_frequency,
    periods_per_year,
)
from trend_analysis.metrics import annual_return, volatility

METRICS_SCHEMA_VERSION = "trend-fact-set-metrics/v1"
_DATE_COLUMN = "Date"
_VAR_ID_RE = re.compile(r"^var:\S+$")
_TRAILING_YEARS = (1, 3, 5, 10)
_MISSING = object()
_RETURN_BASIS_VALUES = frozenset({"net", "gross"})
_CURRENCY_RE = re.compile(r"[A-Z]{3}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m trend_analysis.io.fact_set_metrics",
        description="Compute annual return and volatility from a fact-set/v1 JSON file.",
    )
    parser.add_argument("facts", help="Path to a fact-set/v1 JSON file.")
    parser.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="Output directory where metrics.json will be written.",
    )
    return parser


def _as_optional_float(value: float | pd.Series) -> float | None:
    if isinstance(value, pd.Series):  # pragma: no cover - Series input returns a scalar float
        raise TypeError("expected scalar float metric for Series input")
    result = float(value)
    return result if math.isfinite(result) else None


def _format_metric(value: float | None) -> str:
    return "null" if value is None else f"{value:.10f}"


def max_drawdown_from_start(values: Iterable[float]) -> float:
    """Return maximum drawdown with a baseline wealth of one before any returns."""
    ratio = 1.0
    drawdown = 0.0
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"non-finite return value: {value}")
        ratio = ratio * (1 + value)
        if ratio > 1.0:
            ratio = 1.0
        drawdown = max(drawdown, 1.0 - ratio)
    return drawdown


def window_start_for(first_period_end: date, frequency: str) -> date:
    """Return the first calendar day of the return window for ``first_period_end``."""
    if frequency == "M":
        return date(first_period_end.year, first_period_end.month, 1)
    if frequency == "W":
        return first_period_end - timedelta(days=6)
    if frequency == "D":
        return first_period_end
    ts = pd.Timestamp(first_period_end)
    if frequency == "Q":
        prev_month_end = (ts - pd.DateOffset(months=3)) + pd.offsets.MonthEnd(0)
        next_day = prev_month_end + pd.Timedelta(days=1)
        return date(next_day.year, next_day.month, next_day.day)
    if frequency == "A":
        prev_month_end = (ts - pd.DateOffset(months=12)) + pd.offsets.MonthEnd(0)
        next_day = prev_month_end + pd.Timedelta(days=1)
        return date(next_day.year, next_day.month, next_day.day)
    raise ValueError(f"unsupported frequency: {frequency!r}")


def _window_end_for_start(window_start: date, years: int) -> date:
    end_ts = pd.Timestamp(window_start) + pd.DateOffset(years=years) - pd.Timedelta(days=1)
    return date(end_ts.year, end_ts.month, end_ts.day)


def _window_bounds(
    period_end_labels: list[str],
    start_idx: int,
    end_idx: int,
    frequency: str,
) -> tuple[date, date]:
    first_period_end = date.fromisoformat(period_end_labels[start_idx])
    last_period_end = date.fromisoformat(period_end_labels[end_idx])
    return window_start_for(first_period_end, frequency), last_period_end


def _has_contiguous_periods(
    period_end_labels: list[str],
    start_idx: int,
    end_idx: int,
    frequency: str,
) -> bool:
    if frequency not in {"M", "Q"}:
        return True
    months_per_period = 1 if frequency == "M" else 3
    dates = map(date.fromisoformat, period_end_labels[start_idx : end_idx + 1])
    month_numbers = [period_end.year * 12 + period_end.month for period_end in dates]
    return all(
        current == previous + months_per_period
        for previous, current in zip(month_numbers, month_numbers[1:])
    )


def _is_non_contiguous_trailing_span(
    period_end_labels: list[str],
    frequency: str,
    periods_per_year_value: int,
    full_bounds: tuple[date, date],
) -> bool:
    count = len(period_end_labels)
    full_start, full_end = full_bounds
    return any(
        count >= years * periods_per_year_value
        and _window_end_for_start(full_start, years) == full_end
        for years in _TRAILING_YEARS
    ) and not _has_contiguous_periods(period_end_labels, 0, count - 1, frequency)


def _entity_windows(
    period_end_labels: list[str],
    frequency: str,
    periods_per_year_value: int,
) -> list[tuple[int, int]]:
    """Return inclusive index ranges ``(start, end)`` for each emitted facts window."""
    count = len(period_end_labels)
    windows: list[tuple[int, int]] = []
    seen_bounds: set[tuple[date, date]] = set()
    for years in _TRAILING_YEARS:
        need = years * periods_per_year_value
        if count < need:
            continue
        start_idx = count - need
        end_idx = count - 1
        bounds = _window_bounds(period_end_labels, start_idx, end_idx, frequency)
        window_start, last_period_end = bounds
        if _window_end_for_start(window_start, years) != last_period_end:
            continue
        if not _has_contiguous_periods(period_end_labels, start_idx, end_idx, frequency):
            continue
        if bounds not in seen_bounds:
            seen_bounds.add(bounds)
            windows.append((start_idx, end_idx))
    full_series = (0, count - 1)
    full_bounds = _window_bounds(period_end_labels, 0, count - 1, frequency)
    if full_bounds not in seen_bounds and not _is_non_contiguous_trailing_span(
        period_end_labels, frequency, periods_per_year_value, full_bounds
    ):
        windows.append(full_series)
    return windows


def main(argv: list[str] | None = None) -> int:
    """Load return facts, write metrics and facts JSON, and print per-entity summaries."""
    args = _build_parser().parse_args(argv)
    input_path = Path(args.facts)
    out_dir = Path(args.out)
    metrics_path = out_dir / "metrics.json"
    facts_path = out_dir / "facts.json"

    entity_return_basis: dict[str, str] = {}
    entity_currency: dict[str, str] = {}

    try:
        if any(path.exists() and path.samefile(input_path) for path in (metrics_path, facts_path)):
            raise ValueError("choose an output directory that does not overwrite the input facts")
        input_bytes = input_path.read_bytes()
        # Use the same bytes for calculation and provenance even if the input is replaced.
        with TemporaryDirectory() as temp_dir:
            snapshot = Path(temp_dir) / "facts.json"
            snapshot.write_bytes(input_bytes)
            frame, frequency = load_fact_set_returns_with_frequency(snapshot)
        ppy = periods_per_year(frequency)
        input_sha256 = sha256(input_bytes).hexdigest()
        return_facts = sorted(
            (
                fact
                for fact in json.loads(input_bytes.decode("utf-8"))["facts"]
                if isinstance(fact, dict) and fact.get("ontology_key") == RETURN_ONTOLOGY_KEY
            ),
            key=lambda fact: fact["period_end"],
        )
        refs_by_entity: dict[str, list[str]] = defaultdict(list)
        seen_refs_by_entity: dict[str, set[str]] = defaultdict(set)
        period_ref_by_entity: dict[str, dict[str, str]] = defaultdict(dict)
        return_basis_values: dict[str, set[Any]] = defaultdict(set)
        currency_values: dict[str, set[Any]] = defaultdict(set)
        for fact in return_facts:
            variable_id = fact.get("variable_id")
            if not isinstance(variable_id, str) or not variable_id.strip():
                raise ValueError(f"{RETURN_ONTOLOGY_KEY} fact needs a variable_id for citation")
            if not _VAR_ID_RE.fullmatch(variable_id):
                raise ValueError(
                    f"{RETURN_ONTOLOGY_KEY} fact variable_id {variable_id!r} must match ^var:\\S+$"
                )
            entity_ref = fact["entity_ref"]
            if variable_id in seen_refs_by_entity[entity_ref]:
                raise ValueError(
                    f"duplicate {RETURN_ONTOLOGY_KEY} variable_id {variable_id!r} for "
                    f"{entity_ref!r}"
                )
            seen_refs_by_entity[entity_ref].add(variable_id)
            refs_by_entity[entity_ref].append(variable_id)
            period_ref_by_entity[entity_ref][fact["period_end"]] = variable_id
            return_basis = fact.get("return_basis")
            currency = fact.get("currency")
            return_basis_values[entity_ref].add(
                return_basis
                if isinstance(return_basis, str) and return_basis in _RETURN_BASIS_VALUES
                else _MISSING
            )
            currency_values[entity_ref].add(
                currency
                if isinstance(currency, str) and _CURRENCY_RE.fullmatch(currency)
                else _MISSING
            )
        for entity_ref in refs_by_entity:
            bases = return_basis_values[entity_ref]
            if _MISSING in bases or len(bases) != 1:
                found = sorted(value for value in bases if value is not _MISSING)
                raise ValueError(
                    f"{entity_ref} perf.period_return facts have inconsistent or missing "
                    f"return_basis (found: {found})"
                )
            currencies = currency_values[entity_ref]
            if _MISSING in currencies or len(currencies) != 1:
                found = sorted(value for value in currencies if value is not _MISSING)
                raise ValueError(
                    f"{entity_ref} perf.period_return facts have inconsistent or missing "
                    f"currency (found: {found})"
                )
            entity_return_basis[entity_ref] = next(
                value for value in bases if value is not _MISSING
            )
            entity_currency[entity_ref] = next(
                value for value in currencies if value is not _MISSING
            )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    entity_columns = sorted(col for col in frame.columns if col != _DATE_COLUMN)
    entities: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    # Iterate per entity because each entity may have a distinct non-null date mask.
    for entity_ref in entity_columns:
        valid_mask = frame[entity_ref].notna()
        series = frame.loc[valid_mask, entity_ref]
        valid_dates = frame.loc[valid_mask, _DATE_COLUMN]
        period_end_labels = valid_dates.dt.strftime("%Y-%m-%d").tolist()

        ann_ret = _as_optional_float(annual_return(series, periods_per_year=ppy))
        vol = _as_optional_float(volatility(series, periods_per_year=ppy))
        first_period_end = period_end_labels[0]
        last_period_end = period_end_labels[-1]

        entities.append(
            {
                "entity_ref": entity_ref,
                "periods": int(len(series)),
                "first_period_end": first_period_end,
                "last_period_end": last_period_end,
                "annual_return": ann_ret,
                "volatility": vol,
            }
        )

        return_basis = entity_return_basis[entity_ref]
        currency = entity_currency[entity_ref]
        entity_period_refs = period_ref_by_entity[entity_ref]

        for start_idx, end_idx in _entity_windows(period_end_labels, frequency, ppy):
            window_series = series.iloc[start_idx : end_idx + 1]
            window_period_ends = period_end_labels[start_idx : end_idx + 1]
            first_pe = date.fromisoformat(window_period_ends[0])
            window_start_date = window_start_for(first_pe, frequency)
            window_start = window_start_date.strftime("%Y-%m-%d")
            window_end = window_period_ends[-1]
            window_end_date = date.fromisoformat(window_end)
            fact_refs = [entity_period_refs[period_end] for period_end in window_period_ends]
            emit_annual = len(window_series) >= ppy and window_end_date >= _window_end_for_start(
                window_start_date, 1
            )

            metric_specs: list[tuple[str, float | None, str]] = []
            if emit_annual:
                metric_specs.extend(
                    [
                        (
                            "perf.annual_return",
                            _as_optional_float(annual_return(window_series, periods_per_year=ppy)),
                            "ratio_per_year",
                        ),
                        (
                            "perf.annual_volatility",
                            _as_optional_float(volatility(window_series, periods_per_year=ppy)),
                            "ratio_per_year",
                        ),
                    ]
                )
            metric_specs.append(
                (
                    "perf.max_drawdown",
                    _as_optional_float(max_drawdown_from_start(window_series.tolist())),
                    "ratio",
                )
            )

            for ontology_key, value, unit in metric_specs:
                key = f"{entity_ref}|{ontology_key}|{window_start}|{window_end}|{input_sha256}"
                variable_id = "var:" + sha256(key.encode("utf-8")).hexdigest()
                evidence_hash = sha256(variable_id.encode("utf-8")).hexdigest()
                facts.append(
                    {
                        "schema_version": "tracked-variable/v1",
                        "variable_id": variable_id,
                        "ontology_key": ontology_key,
                        "entity_ref": entity_ref,
                        "document_id": f"document:{input_sha256}",
                        "value": value,
                        "unit": unit,
                        "window_start": window_start,
                        "window_end": window_end,
                        "frequency": frequency,
                        "return_basis": return_basis,
                        "currency": currency,
                        "status": "asserted",
                        "evidence": {
                            "schema_version": "evidence-object/v1",
                            "evidence_id": f"evidence:sha256:{evidence_hash}",
                            "fact_ref": variable_id,
                            "source_id": input_sha256,
                            "method": "computed",
                            "excerpt": (
                                f"{ontology_key} computed by trend_analysis.io.fact_set_metrics "
                                f"from {len(fact_refs)} {RETURN_ONTOLOGY_KEY} facts"
                            ),
                            "locator": {"fact_refs": fact_refs},
                        },
                        "provenance": {"document": {"source_id": input_sha256}, "mirror": {}},
                    }
                )

    payload = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "frequency": frequency,
        "periods_per_year": ppy,
        "entities": entities,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    fact_set = {
        "schema_version": FACT_SET_SCHEMA_VERSION,
        "producer": "stranske/Trend_Model_Project",
        "dictionary_version": "1",
        "facts": facts,
    }
    facts_path.write_text(
        json.dumps(fact_set, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    for item in entities:
        print(
            f"{item['entity_ref']} periods={item['periods']} frequency={frequency} "
            f"annual_return={_format_metric(item['annual_return'])} "
            f"volatility={_format_metric(item['volatility'])}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
