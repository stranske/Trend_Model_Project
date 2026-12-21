"""CLI module to compute annual return and volatility from a ``fact-set/v1`` file."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from trend_analysis.io.fact_set_returns import (
    load_fact_set_returns_with_frequency,
    periods_per_year,
)
from trend_analysis.metrics import annual_return, volatility

METRICS_SCHEMA_VERSION = "trend-fact-set-metrics/v1"
_DATE_COLUMN = "Date"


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


def main(argv: list[str] | None = None) -> int:
    """Load return facts, write ``DIR/metrics.json``, and print one summary line per entity."""
    args = _build_parser().parse_args(argv)

    try:
        frame, frequency = load_fact_set_returns_with_frequency(args.facts)
        ppy = periods_per_year(frequency)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    entity_columns = sorted(col for col in frame.columns if col != _DATE_COLUMN)
    entities: list[dict[str, Any]] = []
    # Iterate per entity because each entity may have a distinct non-null date mask.
    for entity_ref in entity_columns:
        valid_mask = frame[entity_ref].notna()
        series = frame.loc[valid_mask, entity_ref]
        valid_dates = frame.loc[valid_mask, _DATE_COLUMN]

        ann_ret = _as_optional_float(annual_return(series, periods_per_year=ppy))
        vol = _as_optional_float(volatility(series, periods_per_year=ppy))

        entities.append(
            {
                "entity_ref": entity_ref,
                "periods": int(len(series)),
                "first_period_end": valid_dates.iloc[0].strftime("%Y-%m-%d"),
                "last_period_end": valid_dates.iloc[-1].strftime("%Y-%m-%d"),
                "annual_return": ann_ret,
                "volatility": vol,
            }
        )

    payload = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "frequency": frequency,
        "periods_per_year": ppy,
        "entities": entities,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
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
