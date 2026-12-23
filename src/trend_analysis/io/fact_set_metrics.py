"""CLI module to compute annual return and volatility from a ``fact-set/v1`` file."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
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


def main(argv: list[str] | None = None) -> int:
    """Load return facts, write metrics and facts JSON, and print per-entity summaries."""
    args = _build_parser().parse_args(argv)
    input_path = Path(args.facts)
    out_dir = Path(args.out)
    metrics_path = out_dir / "metrics.json"
    facts_path = out_dir / "facts.json"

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

        ann_ret = _as_optional_float(annual_return(series, periods_per_year=ppy))
        vol = _as_optional_float(volatility(series, periods_per_year=ppy))
        window_start = valid_dates.iloc[0].strftime("%Y-%m-%d")
        window_end = valid_dates.iloc[-1].strftime("%Y-%m-%d")

        entities.append(
            {
                "entity_ref": entity_ref,
                "periods": int(len(series)),
                "first_period_end": window_start,
                "last_period_end": window_end,
                "annual_return": ann_ret,
                "volatility": vol,
            }
        )

        fact_refs = refs_by_entity[entity_ref]
        for ontology_key, value, unit in (
            ("perf.annual_return", ann_ret, "ratio_per_year"),
            ("perf.annual_volatility", vol, "ratio_per_year"),
            ("perf.max_drawdown", _as_optional_float(max_drawdown_from_start(series)), "ratio"),
        ):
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
