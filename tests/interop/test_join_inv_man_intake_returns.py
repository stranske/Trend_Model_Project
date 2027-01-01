"""Returns-path join tests against pinned Inv-Man-Intake reference output."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

import pandas as pd
import pytest

from trend_analysis.io.fact_set_returns import (
    load_fact_set_returns_with_frequency,
    periods_per_year,
)
from trend_analysis.metrics import annual_return, volatility

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "upstream"
RUN_DIR = FIXTURES / "inv-man-intake-returns-reference"
FACTS = RUN_DIR / "facts.json"
PINS = FIXTURES / "PINS.json"
ENTITY = "fund:summit_arc_special_situations"


def _period_return_facts_from_json(path: Path) -> tuple[list[str], list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    facts = payload.get("facts")
    if not isinstance(facts, list):
        raise AssertionError(f"{path}: facts must be a list")
    values_by_period: dict[str, float] = {}
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        if fact.get("ontology_key") != "perf.period_return":
            continue
        if fact.get("entity_ref") != ENTITY:
            continue
        period_end = fact.get("period_end")
        if not isinstance(period_end, str):
            raise AssertionError(f"{path}: period_end must be a string on return facts")
        values_by_period[period_end] = float(fact["value"])
    if len(values_by_period) != 24:
        raise AssertionError(
            f"{path}: expected 24 perf.period_return facts, got {len(values_by_period)}"
        )
    periods = sorted(values_by_period)
    return periods, [values_by_period[key] for key in periods]


def test_reference_run_returns_give_same_annual_return_and_volatility() -> None:
    frame, frequency = load_fact_set_returns_with_frequency(FACTS)
    assert frequency == "M"
    assert frame.shape == (24, 2)
    assert list(frame.columns) == ["Date", ENTITY]
    assert set(frame.columns) - {"Date"} == {ENTITY}
    entity_columns = [column for column in frame.columns if column != "Date"]
    assert entity_columns == [ENTITY]
    assert frame["Date"].min() == pd.Timestamp("2024-01-31")
    assert frame["Date"].max() == pd.Timestamp("2025-12-31")

    period_ends, values = _period_return_facts_from_json(FACTS)
    assert period_ends[0] == "2024-01-31"
    assert period_ends[-1] == "2025-12-31"
    assert frame["Date"].dt.strftime("%Y-%m-%d").tolist() == period_ends
    assert frame[ENTITY].tolist() == values

    ppy = periods_per_year("M")
    expected_return = math.prod(1 + r for r in values) ** (12 / 24) - 1
    expected_vol = statistics.stdev(values) * math.sqrt(12)

    assert annual_return(frame[ENTITY], periods_per_year=ppy) == pytest.approx(
        expected_return, abs=1e-12
    )
    assert volatility(frame[ENTITY], periods_per_year=ppy) == pytest.approx(expected_vol, abs=1e-12)


def test_interop_joins_declares_r1_returns_path() -> None:
    joins_path = ROOT / "interop" / "joins.json"
    payload = json.loads(joins_path.read_text(encoding="utf-8"))
    joins = payload.get("joins")
    assert isinstance(joins, list)
    assert joins == [
        {
            "id": "R1",
            "stage": "fixtures",
            "upstream": "stranske/Inv-Man-Intake",
            "test": (
                "tests/interop/test_join_inv_man_intake_returns.py::"
                "test_reference_run_returns_give_same_annual_return_and_volatility"
            ),
        },
        {
            "id": "R1R",
            "stage": "real_documents",
            "upstream": "stranske/Inv-Man-Intake",
            "test": (
                "tests/interop/test_join_inv_man_intake_real_documents.py::"
                "test_real_documents_give_published_c_fund_returns_and_metrics"
            ),
        },
        {
            "id": "R2R",
            "stage": "real_documents",
            "upstream": "stranske/Inv-Man-Intake",
            "test": (
                "tests/interop/test_join_inv_man_intake_real_documents.py::"
                "test_trailing_one_year_matches_the_reports_stated_figure"
            ),
        },
        {
            "id": "R3R",
            "stage": "real_documents",
            "upstream": "stranske/Inv-Man-Intake",
            "test": (
                "tests/interop/test_join_inv_man_intake_real_documents.py::"
                "test_trailing_three_years_match_the_reports_stated_figure"
            ),
        },
    ]


def test_pinned_upstream_files_match_pins() -> None:
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    pin = next(
        entry for entry in pins["pins"] if entry["name"] == "inv-man-intake-returns-reference"
    )
    assert pin["producer"] == "stranske/Inv-Man-Intake"
    assert pin["commit"] == "d823084d4984a182332ae20c99d49a156f489f13"
    assert pin["command"] == "bash scripts/emit_returns_reference_run.sh <dir>"

    file_hashes = pin["files"]
    assert isinstance(file_hashes, dict)
    for relative_path, expected_sha in file_hashes.items():
        target = RUN_DIR / relative_path
        assert target.is_file(), f"missing pinned file: {target}"
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == expected_sha, relative_path
