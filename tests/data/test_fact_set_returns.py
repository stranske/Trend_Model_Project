"""Tests for fact-set return ingestion."""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

import pandas as pd
import pytest

from trend_analysis.data import validate_dataframe
from trend_analysis.io.fact_set_returns import (
    load_fact_set_returns,
    load_fact_set_returns_with_frequency,
    periods_per_year,
)
from trend_analysis.metrics import annual_return, volatility

FIXTURE = (
    Path(__file__).resolve().parents[1] / "fixtures" / "fact_set" / "monthly_returns_facts.json"
)
ENTITY = "fund:summit_arc_special_situations"

MONTHLY_RETURN_VALUES: list[tuple[str, float]] = [
    ("2024-01-31", 0.0123),
    ("2024-02-29", -0.0045),
    ("2024-03-31", 0.0210),
    ("2024-04-30", 0.0087),
    ("2024-05-31", -0.0132),
    ("2024-06-30", 0.0156),
    ("2024-07-31", 0.0034),
    ("2024-08-31", -0.0078),
    ("2024-09-30", 0.0191),
    ("2024-10-31", 0.0062),
    ("2024-11-30", -0.0021),
    ("2024-12-31", 0.0144),
    ("2025-01-31", 0.0098),
    ("2025-02-28", -0.0167),
    ("2025-03-31", 0.0075),
    ("2025-04-30", 0.0119),
    ("2025-05-31", 0.0043),
    ("2025-06-30", -0.0059),
    ("2025-07-31", 0.0182),
    ("2025-08-31", 0.0027),
    ("2025-09-30", -0.0094),
    ("2025-10-31", 0.0136),
    ("2025-11-30", 0.0051),
    ("2025-12-31", 0.0108),
]


def _base_fact_set(facts: list[dict]) -> dict:
    return {
        "schema_version": "fact-set/v1",
        "producer": "test",
        "dictionary_version": "1",
        "facts": facts,
    }


def _return_fact(**overrides) -> dict:
    fact = {
        "schema_version": "tracked-variable/v1",
        "variable_id": "var:" + "1" * 64,
        "ontology_key": "perf.period_return",
        "entity_ref": ENTITY,
        "document_id": "document:" + "a" * 64,
        "status": "asserted",
        "value": 0.01,
        "unit": "ratio_per_period",
        "period_end": "2024-01-31",
        "frequency": "M",
        "return_basis": "net",
        "currency": "USD",
        "evidence": {
            "schema_version": "evidence-object/v1",
            "fact_ref": "var:" + "1" * 64,
            "source_id": "a" * 64,
            "locator": {"sheet": "returns", "row": 2},
        },
        "provenance": {"document": {"source_id": "a" * 64}, "mirror": {}},
    }
    fact.update(overrides)
    return fact


def _write_fact_set(path: Path, facts: list[dict]) -> None:
    path.write_text(json.dumps(_base_fact_set(facts), indent=2), encoding="utf-8")


def test_reads_monthly_return_facts_into_a_validated_frame() -> None:
    frame, frequency = load_fact_set_returns_with_frequency(FIXTURE)
    assert frequency == "M"
    assert len(frame) == 24
    assert list(frame.columns) == ["Date", ENTITY]
    assert frame["Date"].is_monotonic_increasing
    assert frame["Date"].min() == pd.Timestamp("2024-01-31")
    assert frame["Date"].max() == pd.Timestamp("2025-12-31")
    expected = [value for _date, value in MONTHLY_RETURN_VALUES]
    assert frame[ENTITY].tolist() == expected

    validated = validate_dataframe(frame, errors="raise")
    assert validated is not None
    assert len(validated) == 24


def test_annualised_return_and_volatility_match_an_independent_calculation() -> None:
    frame, _frequency = load_fact_set_returns_with_frequency(FIXTURE)
    values = frame[ENTITY].tolist()
    ppy = periods_per_year("M")

    expected_return = math.prod(1 + r for r in values) ** (12 / 24) - 1
    expected_vol = statistics.stdev(values) * math.sqrt(12)

    assert annual_return(frame[ENTITY], periods_per_year=ppy) == pytest.approx(
        expected_return, abs=1e-12
    )
    assert volatility(frame[ENTITY], periods_per_year=ppy) == pytest.approx(expected_vol, abs=1e-12)


def test_rejects_bad_return_facts(tmp_path: Path) -> None:
    cases = [
        (
            "bare JSON list",
            lambda: json.dumps([{"schema_version": "fact-set/v1"}]),
        ),
        (
            "wrong schema_version",
            lambda: json.dumps(_base_fact_set([_return_fact()])).replace(
                "fact-set/v1", "fact-set/v2"
            ),
        ),
        (
            "wrong unit",
            lambda: json.dumps(_base_fact_set([_return_fact(unit="percent")])),
        ),
        (
            "missing period_end",
            lambda: json.dumps(
                _base_fact_set([{k: v for k, v in _return_fact().items() if k != "period_end"}])
            ),
        ),
        (
            "non-calendar period_end",
            lambda: json.dumps(_base_fact_set([_return_fact(period_end="2024-02-30")])),
        ),
        (
            "mixed frequency",
            lambda: json.dumps(
                _base_fact_set(
                    [
                        _return_fact(period_end="2024-01-31", frequency="M"),
                        _return_fact(
                            variable_id="var:" + "2" * 64,
                            period_end="2024-02-29",
                            frequency="Q",
                        ),
                    ]
                )
            ),
        ),
        (
            "duplicate entity_ref and period_end",
            lambda: json.dumps(
                _base_fact_set(
                    [
                        _return_fact(period_end="2024-01-31"),
                        _return_fact(
                            variable_id="var:" + "2" * 64,
                            period_end="2024-01-31",
                        ),
                    ]
                )
            ),
        ),
        (
            "non-finite value",
            lambda: json.dumps(_base_fact_set([_return_fact(value=float("nan"))])),
        ),
        (
            "infinite value",
            lambda: json.dumps(_base_fact_set([_return_fact(value=float("inf"))])),
        ),
        (
            "no perf.period_return facts",
            lambda: json.dumps(
                _base_fact_set(
                    [
                        {
                            "schema_version": "tracked-variable/v1",
                            "ontology_key": "fees.management_fee_rate",
                            "entity_ref": ENTITY,
                            "value": 0.01,
                            "unit": "ratio_per_year",
                            "as_of": "2024-01-01",
                        }
                    ]
                )
            ),
        ),
        (
            "invalid frequency",
            lambda: json.dumps(_base_fact_set([_return_fact(frequency="garbage")])),
        ),
        (
            "whitespace frequency",
            lambda: json.dumps(_base_fact_set([_return_fact(frequency=" ")])),
        ),
        (
            "Date entity_ref",
            lambda: json.dumps(_base_fact_set([_return_fact(entity_ref="Date")])),
        ),
    ]

    for label, builder in cases:
        path = tmp_path / f"{label.replace(' ', '_')}.json"
        path.write_text(builder(), encoding="utf-8")
        with pytest.raises(ValueError, match=".") as exc_info:
            load_fact_set_returns(path)
        if label in {"invalid frequency", "whitespace frequency"}:
            message = str(exc_info.value)
            for code in ("D", "W", "M", "Q", "A"):
                assert re.search(rf"\b{code}\b", message) is not None
        elif label == "Date entity_ref":
            message = str(exc_info.value)
            assert "entity_ref" in message
            assert "Date" in message

    path = tmp_path / "blank_entity_ref.json"
    for entity_ref in ("", " \t\n"):
        path.write_text(
            json.dumps(_base_fact_set([_return_fact(entity_ref=entity_ref)])),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"^facts\[0\] entity_ref must be a non-empty string$"):
            load_fact_set_returns_with_frequency(path)


def test_periods_per_year_maps_monthly_and_quarterly() -> None:
    assert periods_per_year("M") == 12
    assert periods_per_year("Q") == 4
    with pytest.raises(ValueError):
        periods_per_year("D")


def test_periods_per_year_annual_is_one() -> None:
    assert periods_per_year("A") == 1
    with pytest.raises(ValueError):
        periods_per_year("W")


def test_entity_ref_filter(tmp_path: Path) -> None:
    other = "fund:other_entity"
    _write_fact_set(
        tmp_path / "facts.json",
        [
            _return_fact(entity_ref=ENTITY, period_end="2024-01-31"),
            _return_fact(
                variable_id="var:" + "2" * 64,
                entity_ref=other,
                period_end="2024-01-31",
                value=0.02,
            ),
        ],
    )
    frame = load_fact_set_returns(tmp_path / "facts.json", entity_ref=ENTITY)
    assert list(frame.columns) == ["Date", ENTITY]
    assert frame[ENTITY].iloc[0] == 0.01


def test_unfiltered_two_entity_quarterly_facts_sort_by_date(tmp_path: Path) -> None:
    expected_dates = ["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31"]
    expected: dict[str, dict[str, float]] = {
        "fund:a": {
            "2024-03-31": 0.015,
            "2024-06-30": -0.008,
            "2024-09-30": 0.024,
            "2024-12-31": 0.011,
        },
        "fund:b": {
            "2024-03-31": -0.005,
            "2024-06-30": 0.019,
            "2024-09-30": 0.007,
            "2024-12-31": -0.012,
        },
    }
    shuffled_entries = [
        ("fund:b", "2024-09-30"),
        ("fund:a", "2024-12-31"),
        ("fund:b", "2024-03-31"),
        ("fund:a", "2024-06-30"),
        ("fund:a", "2024-03-31"),
        ("fund:b", "2024-12-31"),
        ("fund:b", "2024-06-30"),
        ("fund:a", "2024-09-30"),
    ]
    facts = [
        _return_fact(
            variable_id=f"var:{idx:064d}",
            entity_ref=entity,
            period_end=period_end,
            frequency="Q",
            value=expected[entity][period_end],
        )
        for idx, (entity, period_end) in enumerate(shuffled_entries, start=1)
    ]

    path = tmp_path / "quarterly_two_entities.json"
    _write_fact_set(path, facts)

    frame, frequency = load_fact_set_returns_with_frequency(path)
    assert frequency == "Q"
    assert list(frame.columns) == ["Date", "fund:a", "fund:b"]

    dates = frame["Date"].tolist()
    assert dates == [pd.Timestamp(dt) for dt in expected_dates]
    assert all(earlier < later for earlier, later in zip(dates, dates[1:]))

    for entity, expected_by_date in expected.items():
        actual = {
            dt.strftime("%Y-%m-%d"): val
            for dt, val in zip(frame["Date"], frame[entity], strict=True)
        }
        assert actual == expected_by_date


def test_mixed_currency_or_fee_basis_in_fund_monthly_returns(tmp_path: Path) -> None:
    """Mixed currency or fee basis within a single fund's monthly returns must be rejected."""
    base_payload = json.loads(FIXTURE.read_text(encoding="utf-8"))

    # Case 1: change one fixture month from net USD to gross EUR.
    both_mixed = json.loads(json.dumps(base_payload))
    both_mixed["facts"][0]["return_basis"] = "gross"
    both_mixed["facts"][0]["currency"] = "EUR"
    both_path = tmp_path / "mixed_basis_and_currency.json"
    both_path.write_text(json.dumps(both_mixed), encoding="utf-8")
    with pytest.raises(ValueError, match=r"return_basis|currency"):
        load_fact_set_returns_with_frequency(both_path)
    with pytest.raises(ValueError, match=r"return_basis|currency"):
        load_fact_set_returns(both_path)

    # Case 2: change only fee basis (net -> gross) on one month.
    basis_mixed = json.loads(json.dumps(base_payload))
    basis_mixed["facts"][0]["return_basis"] = "gross"
    basis_path = tmp_path / "mixed_basis.json"
    basis_path.write_text(json.dumps(basis_mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="return_basis"):
        load_fact_set_returns_with_frequency(basis_path)

    # Case 3: change only currency (USD -> EUR) on one month.
    currency_mixed = json.loads(json.dumps(base_payload))
    currency_mixed["facts"][0]["currency"] = "EUR"
    currency_path = tmp_path / "mixed_currency.json"
    currency_path.write_text(json.dumps(currency_mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="currency"):
        load_fact_set_returns_with_frequency(currency_path)

    # Case 4: missing or invalid return_basis / currency on one month.
    missing_basis = json.loads(json.dumps(base_payload))
    del missing_basis["facts"][0]["return_basis"]
    missing_basis_path = tmp_path / "missing_basis.json"
    missing_basis_path.write_text(json.dumps(missing_basis), encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        load_fact_set_returns_with_frequency(missing_basis_path)
    assert "facts[0]" in str(exc_info.value)
    assert "missing required return_basis" in str(exc_info.value)

    missing_currency = json.loads(json.dumps(base_payload))
    del missing_currency["facts"][0]["currency"]
    missing_currency_path = tmp_path / "missing_currency.json"
    missing_currency_path.write_text(json.dumps(missing_currency), encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        load_fact_set_returns_with_frequency(missing_currency_path)
    assert "facts[0]" in str(exc_info.value)
    assert "missing required currency" in str(exc_info.value)

    # Case 5: invalid casing/values on return_basis or currency are rejected.
    invalid_basis = json.loads(json.dumps(base_payload))
    invalid_basis["facts"][0]["return_basis"] = "NET"
    invalid_basis_path = tmp_path / "invalid_basis.json"
    invalid_basis_path.write_text(json.dumps(invalid_basis), encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        load_fact_set_returns_with_frequency(invalid_basis_path)
    err_basis = str(exc_info.value)
    assert "facts[0]" in err_basis
    assert "'NET'" in err_basis
    assert "missing" not in err_basis
    assert "inconsistent" not in err_basis

    invalid_currency = json.loads(json.dumps(base_payload))
    invalid_currency["facts"][0]["currency"] = "usd"
    invalid_currency_path = tmp_path / "invalid_currency.json"
    invalid_currency_path.write_text(json.dumps(invalid_currency), encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        load_fact_set_returns_with_frequency(invalid_currency_path)
    err_currency = str(exc_info.value)
    assert "facts[0]" in err_currency
    assert "'usd'" in err_currency
    assert "missing" not in err_currency
    assert "inconsistent" not in err_currency

    all_invalid_basis = json.loads(json.dumps(base_payload))
    for fact in all_invalid_basis["facts"]:
        fact["return_basis"] = "NET"
    all_invalid_basis_path = tmp_path / "all_invalid_basis.json"
    all_invalid_basis_path.write_text(json.dumps(all_invalid_basis), encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        load_fact_set_returns_with_frequency(all_invalid_basis_path)
    err_all_basis = str(exc_info.value)
    assert "facts[0]" in err_all_basis
    assert "'NET'" in err_all_basis
    assert "found: []" not in err_all_basis
    assert "inconsistent" not in err_all_basis

    all_invalid_currency = json.loads(json.dumps(base_payload))
    for fact in all_invalid_currency["facts"]:
        fact["currency"] = "usd"
    all_invalid_currency_path = tmp_path / "all_invalid_currency.json"
    all_invalid_currency_path.write_text(json.dumps(all_invalid_currency), encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        load_fact_set_returns_with_frequency(all_invalid_currency_path)
    err_all_currency = str(exc_info.value)
    assert "facts[0]" in err_all_currency
    assert "'usd'" in err_all_currency
    assert "found: []" not in err_all_currency
    assert "inconsistent" not in err_all_currency

    # Case 6: non-string / unhashable return_basis or currency values are rejected with ValueError.
    for field, bad_value in (
        ("return_basis", None),
        ("return_basis", 123),
        ("return_basis", ["net"]),
        ("currency", None),
        ("currency", 840),
        ("currency", ["USD"]),
    ):
        non_string = json.loads(json.dumps(base_payload))
        non_string["facts"][0][field] = bad_value
        non_string_path = tmp_path / f"non_string_{field}_{type(bad_value).__name__}.json"
        non_string_path.write_text(json.dumps(non_string), encoding="utf-8")
        with pytest.raises(ValueError) as exc_info:
            load_fact_set_returns_with_frequency(non_string_path)
        err = str(exc_info.value)
        assert "facts[0]" in err
        assert repr(bad_value) in err
        assert "inconsistent" not in err
        if bad_value is not None:
            assert "missing required" not in err

    # Case 7: entity_ref filtering still rejects mixed metadata on the requested entity,
    # while ignoring an unrelated entity whose metadata is mixed.
    filtered_path = tmp_path / "filtered_mixed_entity.json"
    _write_fact_set(
        filtered_path,
        [
            _return_fact(
                variable_id="var:" + "1" * 64,
                entity_ref="fund:clean",
                period_end="2024-01-31",
                return_basis="net",
                currency="USD",
                value=0.01,
            ),
            _return_fact(
                variable_id="var:" + "2" * 64,
                entity_ref="fund:mixed",
                period_end="2024-01-31",
                return_basis="net",
                currency="USD",
                value=0.02,
            ),
            _return_fact(
                variable_id="var:" + "3" * 64,
                entity_ref="fund:mixed",
                period_end="2024-02-29",
                return_basis="gross",
                currency="EUR",
                value=0.03,
            ),
        ],
    )
    clean_frame, clean_frequency = load_fact_set_returns_with_frequency(
        filtered_path, entity_ref="fund:clean"
    )
    assert clean_frequency == "M"
    assert list(clean_frame.columns) == ["Date", "fund:clean"]
    assert clean_frame["fund:clean"].tolist() == [0.01]
    with pytest.raises(ValueError, match=r"return_basis|currency"):
        load_fact_set_returns_with_frequency(filtered_path, entity_ref="fund:mixed")


def test_distinct_entities_may_have_distinct_currency_and_fee_basis(tmp_path: Path) -> None:
    path = tmp_path / "distinct_entities.json"
    _write_fact_set(
        path,
        [
            _return_fact(
                variable_id="var:" + "1" * 64,
                entity_ref="fund:usd_net",
                period_end="2024-01-31",
                return_basis="net",
                currency="USD",
                value=0.01,
            ),
            _return_fact(
                variable_id="var:" + "2" * 64,
                entity_ref="fund:eur_gross",
                period_end="2024-01-31",
                return_basis="gross",
                currency="EUR",
                value=0.02,
            ),
        ],
    )
    frame, frequency = load_fact_set_returns_with_frequency(path)
    assert frequency == "M"
    assert list(frame.columns) == ["Date", "fund:eur_gross", "fund:usd_net"]
    assert frame["fund:usd_net"].iloc[0] == 0.01
    assert frame["fund:eur_gross"].iloc[0] == 0.02


def test_io_package_exports_fact_set_returns_helpers() -> None:
    from trend_analysis.io import load_fact_set_returns as load_returns
    from trend_analysis.io import periods_per_year as ppy

    frame = load_returns(FIXTURE)
    assert len(frame) == 24
    assert ppy("M") == 12
    assert ppy("Q") == 4
