"""Load periodic return facts from a ``fact-set/v1`` JSON file into a Trend frame."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, TypeGuard

import pandas as pd

FACT_SET_SCHEMA_VERSION = "fact-set/v1"
RETURN_ONTOLOGY_KEY = "perf.period_return"
RETURN_UNIT = "ratio_per_period"
_ALLOWED_FREQUENCIES = ("D", "W", "M", "Q", "A")
_RETURN_BASIS_VALUES = frozenset({"net", "gross"})
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
_DATE_COLUMN = "Date"
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


def periods_per_year(frequency: str) -> int:
    """Map a fact frequency code to periods per year (interop standards rule A7)."""
    mapping = {"M": 12, "Q": 4, "A": 1}
    if frequency not in mapping:
        raise ValueError(f"unsupported frequency {frequency!r}; expected one of {sorted(mapping)}")
    return mapping[frequency]


def load_fact_set_returns(path: str | Path, *, entity_ref: str | None = None) -> pd.DataFrame:
    """Read ``perf.period_return`` facts from a fact-set file into a returns frame."""
    frame, _frequency = load_fact_set_returns_with_frequency(path, entity_ref=entity_ref)
    return frame


def load_fact_set_returns_with_frequency(
    path: str | Path, *, entity_ref: str | None = None
) -> tuple[pd.DataFrame, str]:
    """Load return facts and return the frame plus the single shared ``frequency`` code."""
    payload = _read_json(path)
    facts = _return_facts(payload)

    frequency: str | None = None
    rows: list[tuple[date, str, float]] = []
    seen_keys: set[tuple[str, str]] = set()
    return_basis_by_entity: dict[str, set[str]] = defaultdict(set)
    currency_by_entity: dict[str, set[str]] = defaultdict(set)

    for index, fact in enumerate(facts):
        prefix = f"facts[{index}] "
        unit = fact.get("unit")
        if unit != RETURN_UNIT:
            raise ValueError(
                f"{prefix}perf.period_return fact unit must be {RETURN_UNIT!r}, got {unit!r}"
            )

        period_end = _calendar_period_end(fact.get("period_end"), prefix)

        fact_entity = fact.get("entity_ref")
        if not isinstance(fact_entity, str) or not fact_entity.strip():
            raise ValueError(f"{prefix}entity_ref must be a non-empty string")
        if fact_entity == _DATE_COLUMN:
            raise ValueError(
                f"{prefix}entity_ref cannot be {_DATE_COLUMN!r}, "
                "which is reserved for the date column"
            )

        if entity_ref is not None and fact_entity != entity_ref:
            continue

        if "return_basis" not in fact:
            raise ValueError(f"{prefix}missing required return_basis")
        raw_return_basis = fact["return_basis"]
        allowed_bases = ", ".join(sorted(_RETURN_BASIS_VALUES))
        if not isinstance(raw_return_basis, str) or raw_return_basis not in _RETURN_BASIS_VALUES:
            raise ValueError(
                f"{prefix}return_basis must be one of {allowed_bases}, got {raw_return_basis!r}"
            )
        return_basis_by_entity[fact_entity].add(raw_return_basis)

        if "currency" not in fact:
            raise ValueError(f"{prefix}missing required currency")
        raw_currency = fact["currency"]
        if not isinstance(raw_currency, str) or not _CURRENCY_RE.fullmatch(raw_currency):
            raise ValueError(
                f"{prefix}currency must be a 3-letter uppercase ISO code, got {raw_currency!r}"
            )
        currency_by_entity[fact_entity].add(raw_currency)

        fact_frequency = fact.get("frequency")
        if not isinstance(fact_frequency, str) or fact_frequency not in _ALLOWED_FREQUENCIES:
            allowed = ", ".join(_ALLOWED_FREQUENCIES)
            raise ValueError(f"{prefix}frequency must be one of {allowed}, got {fact_frequency!r}")
        if frequency is None:
            frequency = fact_frequency
        elif fact_frequency != frequency:
            raise ValueError(
                "mixed frequency values in perf.period_return facts: "
                f"{frequency!r} and {fact_frequency!r}"
            )

        raw_value = fact.get("value")
        if raw_value is None or not _is_finite_number(raw_value):
            raise ValueError(f"{prefix}value must be a finite number")
        value = float(raw_value)

        period_key = period_end.isoformat()
        dedupe_key = (fact_entity, period_key)
        if dedupe_key in seen_keys:
            raise ValueError(
                "duplicate perf.period_return for "
                f"entity_ref {fact_entity!r} and period_end {period_key!r}"
            )
        seen_keys.add(dedupe_key)
        rows.append((period_end, fact_entity, value))

    if frequency is None:
        raise ValueError("no perf.period_return facts found")

    if entity_ref is not None and not rows:
        raise ValueError(f"no perf.period_return facts found for entity_ref {entity_ref!r}")

    for fact_entity in sorted(return_basis_by_entity):
        bases = return_basis_by_entity[fact_entity]
        if len(bases) != 1:
            raise ValueError(
                f"{fact_entity} perf.period_return facts have inconsistent return_basis "
                f"(found: {sorted(bases)})"
            )
        currencies = currency_by_entity[fact_entity]
        if len(currencies) != 1:
            raise ValueError(
                f"{fact_entity} perf.period_return facts have inconsistent currency "
                f"(found: {sorted(currencies)})"
            )

    rows.sort(key=lambda item: (item[0], item[1]))
    frame = _rows_to_frame(rows)
    return frame, frequency


def _read_json(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    payload = json.loads(text)
    if isinstance(payload, list):
        raise ValueError("expected fact-set/v1 container object, got a bare JSON array")
    if not isinstance(payload, dict):
        raise ValueError("expected fact-set/v1 container object")
    schema_version = payload.get("schema_version")
    if schema_version != FACT_SET_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {schema_version!r}; expected {FACT_SET_SCHEMA_VERSION!r}"
        )
    facts = payload.get("facts")
    if not isinstance(facts, list):
        raise ValueError("fact-set/v1 container must include a facts array")
    return payload


def _return_facts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    facts = payload["facts"]
    return [
        fact
        for fact in facts
        if isinstance(fact, dict) and fact.get("ontology_key") == RETURN_ONTOLOGY_KEY
    ]


def _calendar_period_end(raw: Any, prefix: str) -> date:
    if not isinstance(raw, str) or not _ISO_DATE_RE.fullmatch(raw):
        raise ValueError(f"{prefix}period_end must be a calendar date (YYYY-MM-DD)")
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{prefix}period_end {raw!r} is not a valid calendar date") from exc
    if parsed.isoformat() != raw:
        raise ValueError(f"{prefix}period_end {raw!r} is not a valid calendar date")
    return parsed


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _rows_to_frame(rows: list[tuple[date, str, float]]) -> pd.DataFrame:
    if not rows:
        raise ValueError("no perf.period_return facts found")

    entities = sorted({entity for _dt, entity, _val in rows})
    by_entity: dict[str, dict[date, float]] = {entity: {} for entity in entities}
    dates: list[date] = []
    for period_end, entity, value in rows:
        if period_end not in dates:
            dates.append(period_end)
        by_entity[entity][period_end] = value

    frame = pd.DataFrame({_DATE_COLUMN: pd.to_datetime(dates)})
    for entity in entities:
        frame[entity] = [by_entity[entity].get(dt, float("nan")) for dt in dates]
    return frame
