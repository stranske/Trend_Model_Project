"""Verify the computed fact set emitted by the metrics CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from trend_analysis.io.fact_set_metrics import (
    main,
    max_drawdown_from_start,
    window_start_for,
)
from trend_analysis.metrics import annual_return, volatility

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPO_ROOT / "tests/fixtures/upstream/inv-man-intake-returns-reference/facts.json"


@pytest.fixture
def output_facts(tmp_path: Path) -> Path:
    out_dir = tmp_path / "metrics"
    assert main([str(FIXTURE), "--out", str(out_dir)]) == 0
    return out_dir / "facts.json"


def test_facts_validate_against_the_synced_contract(output_facts: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/validate_run_contract.py"),
            "--fact-set",
            str(output_facts),
            "--dictionary",
            str(REPO_ROOT / "docs/contracts/dictionary/terms.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_facts_cite_every_input_return(output_facts: Path) -> None:
    input_bytes = FIXTURE.read_bytes()
    input_sha256 = sha256(input_bytes).hexdigest()
    input_facts = sorted(
        (
            fact
            for fact in json.loads(input_bytes)["facts"]
            if fact["ontology_key"] == "perf.period_return"
        ),
        key=lambda fact: fact["period_end"],
    )
    assert len(input_facts) == 24
    entity_ref = input_facts[0]["entity_ref"]
    assert {fact["entity_ref"] for fact in input_facts} == {entity_ref}
    all_refs = [fact["variable_id"] for fact in input_facts]
    trailing_refs = all_refs[-12:]
    return_values = [fact["value"] for fact in input_facts]
    trailing_values = return_values[-12:]

    metrics_payload = json.loads((output_facts.parent / "metrics.json").read_text(encoding="utf-8"))
    entity_metrics = metrics_payload["entities"][0]
    window_specs = [
        {
            "window_start": window_start_for(date.fromisoformat("2025-01-31"), "M").isoformat(),
            "window_end": "2025-12-31",
            "fact_refs": trailing_refs,
            "ref_count": 12,
            "expected_values": {
                "perf.annual_return": annual_return(
                    pd.Series(trailing_values), periods_per_year=12
                ),
                "perf.annual_volatility": volatility(
                    pd.Series(trailing_values), periods_per_year=12
                ),
                "perf.max_drawdown": max_drawdown_from_start(trailing_values),
            },
        },
        {
            "window_start": window_start_for(date.fromisoformat("2024-01-31"), "M").isoformat(),
            "window_end": "2025-12-31",
            "fact_refs": all_refs,
            "ref_count": 24,
            "expected_values": {
                "perf.annual_return": entity_metrics["annual_return"],
                "perf.annual_volatility": entity_metrics["volatility"],
                "perf.max_drawdown": max_drawdown_from_start(return_values),
            },
        },
    ]

    payload = json.loads(output_facts.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "fact-set/v1"
    assert payload["producer"] == "stranske/Trend_Model_Project"
    assert payload["dictionary_version"] == "1"

    facts = payload["facts"]
    assert len(facts) == 6
    expected_units = {
        "perf.annual_return": "ratio_per_year",
        "perf.annual_volatility": "ratio_per_year",
        "perf.max_drawdown": "ratio",
    }
    for window_spec in window_specs:
        window_start = window_spec["window_start"]
        window_end = window_spec["window_end"]
        window_facts = [
            fact
            for fact in facts
            if fact["window_start"] == window_start and fact["window_end"] == window_end
        ]
        assert [fact["ontology_key"] for fact in window_facts] == [
            "perf.annual_return",
            "perf.annual_volatility",
            "perf.max_drawdown",
        ]
        for fact in window_facts:
            ontology_key = fact["ontology_key"]
            expected_var_id = (
                "var:"
                + sha256(
                    f"{entity_ref}|{ontology_key}|{window_start}|{window_end}|{input_sha256}".encode()
                ).hexdigest()
            )
            expected_ev_id = "evidence:sha256:" + sha256(expected_var_id.encode()).hexdigest()
            assert fact["schema_version"] == "tracked-variable/v1"
            assert fact["variable_id"] == expected_var_id
            assert fact["document_id"] == f"document:{input_sha256}"
            assert fact["unit"] == expected_units[ontology_key]
            assert fact["value"] == pytest.approx(
                window_spec["expected_values"][ontology_key], abs=1e-12
            )
            assert fact["window_start"] == window_start
            assert fact["window_end"] == window_end
            assert fact["frequency"] == "M"
            assert fact["return_basis"] == "net"
            assert fact["currency"] == "USD"
            assert fact["status"] == "asserted"
            assert fact["evidence"] == {
                "schema_version": "evidence-object/v1",
                "evidence_id": expected_ev_id,
                "fact_ref": expected_var_id,
                "source_id": input_sha256,
                "method": "computed",
                "excerpt": (
                    f"{ontology_key} computed by trend_analysis.io.fact_set_metrics "
                    f"from {window_spec['ref_count']} perf.period_return facts"
                ),
                "locator": {"fact_refs": window_spec["fact_refs"]},
            }
            assert fact["provenance"] == {
                "document": {"source_id": input_sha256},
                "mirror": {},
            }


def test_facts_multi_entity_sorted_order_and_contract(tmp_path: Path) -> None:
    input_facts = tmp_path / "multi_facts.json"
    facts_content = {
        "schema_version": "fact-set/v1",
        "facts": [
            {
                "ontology_key": "perf.period_return",
                "variable_id": "var:z_feb",
                "entity_ref": "fund:zeta",
                "period_end": "2025-02-28",
                "value": 0.05,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            },
            {
                "ontology_key": "perf.period_return",
                "variable_id": "var:a_mar",
                "entity_ref": "fund:alpha",
                "period_end": "2025-03-31",
                "value": -0.05,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            },
            {
                "ontology_key": "perf.period_return",
                "variable_id": "var:z_jan",
                "entity_ref": "fund:zeta",
                "period_end": "2025-01-31",
                "value": -0.10,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            },
            {
                "ontology_key": "perf.period_return",
                "variable_id": "var:a_feb",
                "entity_ref": "fund:alpha",
                "period_end": "2025-02-28",
                "value": 0.10,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            },
        ],
    }
    input_facts.write_text(json.dumps(facts_content) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    assert main([str(input_facts), "--out", str(out_dir)]) == 0
    facts_path = out_dir / "facts.json"
    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]

    assert [(fact["entity_ref"], fact["ontology_key"]) for fact in facts] == [
        ("fund:alpha", "perf.max_drawdown"),
        ("fund:zeta", "perf.max_drawdown"),
    ]
    alpha_dd = facts[0]
    zeta_dd = facts[1]
    assert alpha_dd["window_start"] == "2025-02-01"
    assert alpha_dd["window_end"] == "2025-03-31"
    assert alpha_dd["evidence"]["locator"]["fact_refs"] == ["var:a_feb", "var:a_mar"]
    assert alpha_dd["value"] == pytest.approx(0.05, abs=1e-12)

    assert zeta_dd["window_start"] == "2025-01-01"
    assert zeta_dd["window_end"] == "2025-02-28"
    assert zeta_dd["evidence"]["locator"]["fact_refs"] == ["var:z_jan", "var:z_feb"]
    assert zeta_dd["value"] == pytest.approx(0.10, abs=1e-12)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/validate_run_contract.py"),
            "--fact-set",
            str(facts_path),
            "--dictionary",
            str(REPO_ROOT / "docs/contracts/dictionary/terms.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_max_drawdown_starts_wealth_at_one() -> None:
    assert max_drawdown_from_start([-0.10, 0.05]) == pytest.approx(0.10, abs=1e-12)
    assert max_drawdown_from_start([0.10, -0.05, -0.05]) == pytest.approx(
        1 - 0.95 * 0.95, abs=1e-12
    )


@pytest.mark.parametrize(
    ("first_period_end", "frequency", "expected"),
    [
        (date(2025, 1, 31), "M", date(2025, 1, 1)),
        (date(2024, 6, 30), "A", date(2023, 7, 1)),
        (date(2025, 3, 31), "Q", date(2025, 1, 1)),
        (date(2025, 2, 7), "W", date(2025, 2, 1)),
        (date(2025, 2, 15), "D", date(2025, 2, 15)),
    ],
)
def test_window_start_for_aligns_with_frequency(
    first_period_end: date, frequency: str, expected: date
) -> None:
    assert window_start_for(first_period_end, frequency) == expected


def test_window_start_for_rejects_unknown_frequency() -> None:
    with pytest.raises(ValueError, match="unsupported frequency"):
        window_start_for(date(2025, 1, 31), "X")


def test_max_drawdown_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="non-finite return value"):
        max_drawdown_from_start([float("nan")])
    with pytest.raises(ValueError, match="non-finite return value"):
        max_drawdown_from_start([float("inf")])
    with pytest.raises(ValueError, match="non-finite return value"):
        max_drawdown_from_start([float("-inf")])


def test_max_drawdown_large_finite_returns() -> None:
    assert max_drawdown_from_start([1e308, 1.0, -0.5]) == pytest.approx(0.5, abs=1e-12)


def test_main_emits_null_max_drawdown_for_extreme_finite_returns(
    tmp_path: Path,
) -> None:
    input_facts = tmp_path / "facts.json"
    input_facts.write_text(
        json.dumps(
            {
                "schema_version": "fact-set/v1",
                "facts": [
                    {
                        "ontology_key": "perf.period_return",
                        "variable_id": "var:extreme_a",
                        "entity_ref": "fund:extreme",
                        "period_end": "2025-01-31",
                        "value": -1e308,
                        "unit": "ratio_per_period",
                        "frequency": "M",
                        "return_basis": "net",
                        "currency": "USD",
                    },
                    {
                        "ontology_key": "perf.period_return",
                        "variable_id": "var:extreme_b",
                        "entity_ref": "fund:extreme",
                        "period_end": "2025-02-28",
                        "value": 1.0,
                        "unit": "ratio_per_period",
                        "frequency": "M",
                        "return_basis": "net",
                        "currency": "USD",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    assert main([str(input_facts), "--out", str(out_dir)]) == 0

    metrics_path = out_dir / "metrics.json"
    facts_path = out_dir / "facts.json"
    assert metrics_path.is_file()
    assert facts_path.is_file()

    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]
    dd_fact = next(fact for fact in facts if fact["ontology_key"] == "perf.max_drawdown")
    assert dd_fact["value"] is None

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/validate_run_contract.py"),
            "--fact-set",
            str(facts_path),
            "--dictionary",
            str(REPO_ROOT / "docs/contracts/dictionary/terms.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_main_rejects_output_overwriting_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_facts = tmp_path / "facts.json"
    input_content = b'{"schema_version": "fact-set/v1", "facts": []}\n'
    input_facts.write_bytes(input_content)

    result = main([str(input_facts), "--out", str(tmp_path)])
    assert result == 2
    err = capsys.readouterr().err
    assert "does not overwrite the input facts" in err
    assert input_facts.read_bytes() == input_content
    assert not (tmp_path / "metrics.json").exists()

    metrics_dir = tmp_path / "metrics_only"
    metrics_dir.mkdir()
    input_metrics = metrics_dir / "metrics.json"
    metrics_content = b'{"schema_version": "trend-fact-set-metrics/v1", "entities": []}\n'
    input_metrics.write_bytes(metrics_content)
    result = main([str(input_metrics), "--out", str(metrics_dir)])
    assert result == 2
    err = capsys.readouterr().err
    assert "does not overwrite the input facts" in err
    assert input_metrics.read_bytes() == metrics_content
    assert not (metrics_dir / "facts.json").exists()


def test_main_rejects_missing_variable_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_facts = tmp_path / "facts.json"
    facts_content = {
        "schema_version": "fact-set/v1",
        "facts": [
            {
                "ontology_key": "perf.period_return",
                "entity_ref": "fund:test",
                "period_end": "2026-01-01",
                "value": 0.01,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            }
        ],
    }
    input_facts.write_text(json.dumps(facts_content) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    result = main([str(input_facts), "--out", str(out_dir)])

    assert result == 2
    assert "perf.period_return fact needs a variable_id" in capsys.readouterr().err
    assert not (out_dir / "metrics.json").exists()
    assert not (out_dir / "facts.json").exists()


def test_main_rejects_blank_variable_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    input_facts = tmp_path / "facts.json"
    facts_content = {
        "schema_version": "fact-set/v1",
        "facts": [
            {
                "ontology_key": "perf.period_return",
                "variable_id": "",
                "entity_ref": "fund:test",
                "period_end": "2026-01-01",
                "value": 0.01,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            }
        ],
    }
    input_facts.write_text(json.dumps(facts_content) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    result = main([str(input_facts), "--out", str(out_dir)])

    assert result == 2
    assert "perf.period_return fact needs a variable_id" in capsys.readouterr().err
    assert not (out_dir / "metrics.json").exists()
    assert not (out_dir / "facts.json").exists()


def test_main_rejects_non_string_variable_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_facts = tmp_path / "facts.json"
    facts_content = {
        "schema_version": "fact-set/v1",
        "facts": [
            {
                "ontology_key": "perf.period_return",
                "variable_id": 123,
                "entity_ref": "fund:test",
                "period_end": "2026-01-01",
                "value": 0.01,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            }
        ],
    }
    input_facts.write_text(json.dumps(facts_content) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    result = main([str(input_facts), "--out", str(out_dir)])

    assert result == 2
    assert "perf.period_return fact needs a variable_id" in capsys.readouterr().err
    assert not (out_dir / "metrics.json").exists()
    assert not (out_dir / "facts.json").exists()


def test_main_rejects_invalid_and_duplicate_variable_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_prefix = tmp_path / "bad_prefix.json"
    bad_prefix.write_text(
        json.dumps(
            {
                "schema_version": "fact-set/v1",
                "facts": [
                    {
                        "ontology_key": "perf.period_return",
                        "variable_id": "not-a-var-id",
                        "entity_ref": "fund:test",
                        "period_end": "2026-01-31",
                        "value": 0.01,
                        "unit": "ratio_per_period",
                        "frequency": "M",
                        "return_basis": "net",
                        "currency": "USD",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_bad_prefix"
    assert main([str(bad_prefix), "--out", str(out_dir)]) == 2
    assert "must match ^var:\\S+$" in capsys.readouterr().err
    assert not (out_dir / "facts.json").exists()

    dup_ids = tmp_path / "dup_ids.json"
    dup_ids.write_text(
        json.dumps(
            {
                "schema_version": "fact-set/v1",
                "facts": [
                    {
                        "ontology_key": "perf.period_return",
                        "variable_id": "var:dup",
                        "entity_ref": "fund:test",
                        "period_end": "2026-01-31",
                        "value": 0.01,
                        "unit": "ratio_per_period",
                        "frequency": "M",
                        "return_basis": "net",
                        "currency": "USD",
                    },
                    {
                        "ontology_key": "perf.period_return",
                        "variable_id": "var:dup",
                        "entity_ref": "fund:test",
                        "period_end": "2026-02-28",
                        "value": 0.02,
                        "unit": "ratio_per_period",
                        "frequency": "M",
                        "return_basis": "net",
                        "currency": "USD",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir_dup = tmp_path / "out_dup"
    assert main([str(dup_ids), "--out", str(out_dir_dup)]) == 2
    assert "duplicate perf.period_return variable_id" in capsys.readouterr().err
    assert not (out_dir_dup / "facts.json").exists()


def test_no_annual_figures_for_a_window_under_one_year(tmp_path: Path) -> None:
    period_ends = [
        "2025-01-31",
        "2025-02-28",
        "2025-03-31",
        "2025-04-30",
        "2025-05-31",
        "2025-06-30",
    ]
    facts_content = {
        "schema_version": "fact-set/v1",
        "facts": [
            {
                "ontology_key": "perf.period_return",
                "variable_id": f"var:m{i}",
                "entity_ref": "fund:short",
                "period_end": period_end,
                "value": 0.01 * i,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            }
            for i, period_end in enumerate(period_ends, start=1)
        ],
    }
    input_facts = tmp_path / "six_months.json"
    input_facts.write_text(json.dumps(facts_content) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    assert main([str(input_facts), "--out", str(out_dir)]) == 0
    facts = json.loads((out_dir / "facts.json").read_text(encoding="utf-8"))["facts"]
    assert len(facts) == 1
    assert facts[0]["ontology_key"] == "perf.max_drawdown"
    assert facts[0]["window_start"] == "2025-01-01"
    assert facts[0]["window_end"] == "2025-06-30"
    assert facts[0]["return_basis"] == "net"
    assert facts[0]["currency"] == "USD"
    ontology_keys = {fact["ontology_key"] for fact in facts}
    assert "perf.annual_return" not in ontology_keys
    assert "perf.annual_volatility" not in ontology_keys


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("return_basis", None),
        ("currency", None),
        ("return_basis", ""),
        ("return_basis", " "),
        ("return_basis", "NET"),
        ("currency", ""),
        ("currency", " "),
        ("currency", "usd"),
    ],
)
def test_missing_or_invalid_metadata_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], field: str, value: str | None
) -> None:
    fact = next(
        fact
        for fact in json.loads(FIXTURE.read_text(encoding="utf-8"))["facts"]
        if fact["ontology_key"] == "perf.period_return"
    )
    if value is None:
        del fact[field]
    else:
        fact[field] = value

    input_facts = tmp_path / "invalid_metadata.json"
    input_facts.write_text(
        json.dumps({"schema_version": "fact-set/v1", "facts": [fact]}), encoding="utf-8"
    )
    out_dir = tmp_path / "out"
    assert main([str(input_facts), "--out", str(out_dir)]) == 2
    err = capsys.readouterr().err
    assert "facts[0]" in err
    if value is None:
        assert f"missing required {field}" in err
    elif field == "return_basis":
        assert f"return_basis must be one of gross, net, got {value!r}" in err
    else:
        assert f"currency must be a 3-letter uppercase ISO code, got {value!r}" in err
    assert "found: []" not in err
    assert not (out_dir / "facts.json").exists()
    assert not (out_dir / "metrics.json").exists()


def test_entities_retain_distinct_return_metadata(tmp_path: Path) -> None:
    fact = next(
        fact
        for fact in json.loads(FIXTURE.read_text(encoding="utf-8"))["facts"]
        if fact["ontology_key"] == "perf.period_return"
    )
    input_facts = tmp_path / "distinct_metadata.json"
    input_facts.write_text(
        json.dumps(
            {
                "schema_version": "fact-set/v1",
                "facts": [
                    dict(
                        fact,
                        variable_id="var:net",
                        entity_ref="fund:net",
                        return_basis="net",
                        currency="USD",
                    ),
                    dict(
                        fact,
                        variable_id="var:gross",
                        entity_ref="fund:gross",
                        return_basis="gross",
                        currency="EUR",
                    ),
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    assert main([str(input_facts), "--out", str(out_dir)]) == 0
    facts = json.loads((out_dir / "facts.json").read_text(encoding="utf-8"))["facts"]
    assert [(fact["entity_ref"], fact["return_basis"], fact["currency"]) for fact in facts] == [
        ("fund:gross", "gross", "EUR"),
        ("fund:net", "net", "USD"),
    ]


def test_mixed_return_basis_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    facts_content = {
        "schema_version": "fact-set/v1",
        "facts": [
            {
                "ontology_key": "perf.period_return",
                "variable_id": "var:net_one",
                "entity_ref": "fund:mixed",
                "period_end": "2025-01-31",
                "value": 0.01,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            },
            {
                "ontology_key": "perf.period_return",
                "variable_id": "var:gross_one",
                "entity_ref": "fund:mixed",
                "period_end": "2025-02-28",
                "value": 0.02,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "gross",
                "currency": "USD",
            },
        ],
    }
    input_facts = tmp_path / "mixed_basis.json"
    input_facts.write_text(json.dumps(facts_content) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    assert main([str(input_facts), "--out", str(out_dir)]) == 2
    err = capsys.readouterr().err
    assert "inconsistent return_basis (found: ['gross', 'net'])" in err
    assert not (out_dir / "facts.json").exists()


def test_mixed_currency_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    facts_content = {
        "schema_version": "fact-set/v1",
        "facts": [
            {
                "ontology_key": "perf.period_return",
                "variable_id": "var:usd",
                "entity_ref": "fund:mixed_ccy",
                "period_end": "2025-01-31",
                "value": 0.01,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "USD",
            },
            {
                "ontology_key": "perf.period_return",
                "variable_id": "var:eur",
                "entity_ref": "fund:mixed_ccy",
                "period_end": "2025-02-28",
                "value": 0.02,
                "unit": "ratio_per_period",
                "frequency": "M",
                "return_basis": "net",
                "currency": "EUR",
            },
        ],
    }
    input_facts = tmp_path / "mixed_currency.json"
    input_facts.write_text(json.dumps(facts_content) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    assert main([str(input_facts), "--out", str(out_dir)]) == 2
    assert "currency" in capsys.readouterr().err
    assert not (out_dir / "facts.json").exists()


@pytest.mark.parametrize(
    ("frequency", "period_ends", "expected_counts"),
    [
        (
            "M",
            pd.date_range("2014-12-31", periods=121, freq=pd.offsets.MonthEnd()),
            [12, 36, 60, 120, 121],
        ),
        ("M", pd.date_range("2025-01-31", periods=13, freq=pd.offsets.MonthEnd()).delete(5), [12]),
        (
            "M",
            [
                *pd.date_range("2025-01-31", periods=10, freq=pd.offsets.MonthEnd()),
                "2025-12-15",
                "2025-12-31",
            ],
            [],
        ),
        (
            "M",
            [
                *pd.date_range("2024-12-31", periods=11, freq=pd.offsets.MonthEnd()),
                "2025-12-15",
                "2025-12-31",
            ],
            [13],
        ),
        ("Q", ["2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"], [4, 5]),
        ("Q", ["2024-12-31", "2025-03-31", "2025-06-30", "2025-12-15", "2025-12-31"], [5]),
    ],
    ids=[
        "long-history",
        "13-month-span",
        "12-month-span",
        "interior-month",
        "quarters",
        "interior-quarter",
    ],
)
def test_trailing_windows_and_full_series(
    tmp_path: Path, frequency: str, period_ends: list[str], expected_counts: list[int]
) -> None:
    input_path = tmp_path / "returns.json"
    input_path.write_text(
        json.dumps(
            {
                "schema_version": "fact-set/v1",
                "facts": [
                    {
                        "ontology_key": "perf.period_return",
                        "variable_id": f"var:p{i}",
                        "entity_ref": "fund:test",
                        "period_end": pd.Timestamp(period_end).date().isoformat(),
                        "value": 0.01,
                        "unit": "ratio_per_period",
                        "frequency": frequency,
                        "return_basis": "net",
                        "currency": "USD",
                    }
                    for i, period_end in enumerate(period_ends)
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    assert main([str(input_path), "--out", str(out_dir)]) == 0
    facts = json.loads((out_dir / "facts.json").read_text(encoding="utf-8"))["facts"]
    assert [
        fact["evidence"]["locator"]["fact_refs"]
        for fact in facts
        if fact["ontology_key"] == "perf.annual_return"
    ] == [
        [f"var:p{i}" for i in range(len(period_ends) - count, len(period_ends))]
        for count in expected_counts
    ]


def _write_contract_valid_return_fact_set(
    path: Path,
    *,
    frequency: str,
    period_ends: list[str],
    values: list[float] | None = None,
) -> None:
    doc_hash = "a" * 64
    series_values = (
        values if values is not None else [0.01 + 0.002 * (i % 3) for i in range(len(period_ends))]
    )
    payload = {
        "schema_version": "fact-set/v1",
        "producer": "stranske/Inv-Man-Intake",
        "dictionary_version": "1",
        "facts": [
            {
                "schema_version": "tracked-variable/v1",
                "variable_id": f"var:p{i}",
                "ontology_key": "perf.period_return",
                "entity_ref": "fund:test",
                "document_id": f"document:{doc_hash}",
                "value": value,
                "unit": "ratio_per_period",
                "period_end": period_end,
                "frequency": frequency,
                "return_basis": "net",
                "currency": "USD",
                "status": "asserted",
                "evidence": {
                    "schema_version": "evidence-object/v1",
                    "evidence_id": f"evidence:sha256:{i:064x}",
                    "fact_ref": f"var:p{i}",
                    "source_id": doc_hash,
                    "method": "table",
                    "excerpt": f"period return {i}",
                    "locator": {"page": 0},
                },
                "provenance": {"document": {"source_id": doc_hash}, "mirror": {}},
            }
            for i, (period_end, value) in enumerate(zip(period_ends, series_values, strict=True))
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _validate_fact_set_contract(facts_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/validate_run_contract.py"),
            "--fact-set",
            str(facts_path),
            "--dictionary",
            str(REPO_ROOT / "docs/contracts/dictionary/terms.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("frequency", "period_ends", "expected_trailing_refs"),
    [
        (
            "M",
            [
                "2025-01-15",
                "2025-01-31",
                "2025-02-28",
                "2025-03-31",
                "2025-04-30",
                "2025-05-31",
                "2025-06-30",
                "2025-07-31",
                "2025-08-31",
                "2025-09-30",
                "2025-10-31",
                "2025-11-30",
                "2025-12-31",
            ],
            [f"var:p{i}" for i in range(1, 13)],
        ),
        (
            "Q",
            ["2025-03-15", "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"],
            [f"var:p{i}" for i in range(1, 5)],
        ),
    ],
    ids=["13-monthly-duplicate-first-month", "5-quarterly-duplicate-first-quarter"],
)
def test_duplicate_first_period_dates_deduplicate_by_resolved_window_bounds(
    tmp_path: Path,
    frequency: str,
    period_ends: list[str],
    expected_trailing_refs: list[str],
) -> None:
    input_path = tmp_path / "returns.json"
    _write_contract_valid_return_fact_set(input_path, frequency=frequency, period_ends=period_ends)
    _validate_fact_set_contract(input_path)

    out_dir = tmp_path / "out"
    assert main([str(input_path), "--out", str(out_dir)]) == 0
    facts_path = out_dir / "facts.json"
    _validate_fact_set_contract(facts_path)

    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]
    assert [(fact["ontology_key"], fact["window_start"], fact["window_end"]) for fact in facts] == [
        ("perf.annual_return", "2025-01-01", "2025-12-31"),
        ("perf.annual_volatility", "2025-01-01", "2025-12-31"),
        ("perf.max_drawdown", "2025-01-01", "2025-12-31"),
    ]
    assert len({fact["variable_id"] for fact in facts}) == 3
    for fact in facts:
        assert fact["evidence"]["locator"]["fact_refs"] == expected_trailing_refs


@pytest.mark.parametrize(
    ("frequency", "period_ends"),
    [
        (
            "M",
            [
                "2025-01-31",
                "2025-02-28",
                "2025-03-31",
                "2025-04-30",
                "2025-05-31",
                "2025-06-30",
                "2025-07-31",
                "2025-08-31",
                "2025-09-30",
                "2025-10-31",
                "2025-12-15",
                "2025-12-31",
            ],
        ),
        (
            "Q",
            ["2025-03-31", "2025-06-30", "2025-12-15", "2025-12-31"],
        ),
        (
            "M",
            [
                "2025-01-15",
                "2025-01-31",
                "2025-02-28",
                "2025-03-31",
                "2025-04-30",
                "2025-05-31",
                "2025-06-30",
                "2025-07-31",
                "2025-08-31",
                "2025-09-30",
                "2025-10-31",
                "2025-12-15",
                "2025-12-31",
            ],
        ),
        (
            "Q",
            ["2025-03-31", "2025-04-30", "2025-07-31", "2025-12-31"],
        ),
        (
            "M",
            [
                "2025-01-31",
                "2025-02-28",
                "2025-03-31",
                "2025-04-30",
                "2025-05-31",
                "2025-06-30",
                "2025-07-31",
                "2025-08-31",
                "2025-09-30",
                "2025-10-31",
                "2025-12-01",
                "2025-12-15",
                "2025-12-31",
            ],
        ),
        (
            "M",
            [
                "2025-01-31",
                "2025-02-15",
                "2025-02-28",
                "2025-03-31",
                "2025-04-30",
                "2025-05-31",
                "2025-06-30",
                "2025-07-31",
                "2025-08-31",
                "2025-09-30",
                "2025-10-31",
                "2025-11-30",
                "2025-12-31",
            ],
        ),
        (
            "Q",
            ["2025-03-31", "2025-06-30", "2025-12-01", "2025-12-15", "2025-12-31"],
        ),
    ],
    ids=[
        "gapped-12-monthly-1y-dates",
        "gapped-4-quarterly-1y-dates",
        "dup-first-period-and-gapped-12-monthly-1y-dates",
        "irregular-4-quarterly-month-spacing",
        "dup-last-period-and-gapped-13-monthly-1y-dates",
        "dup-interior-month-13-monthly-1y-dates",
        "dup-last-period-and-gapped-5-quarterly-1y-dates",
    ],
)
def test_rejected_gapped_trailing_window_is_not_re_emitted_by_full_series_fallback(
    tmp_path: Path, frequency: str, period_ends: list[str]
) -> None:
    input_path = tmp_path / "gapped.json"
    _write_contract_valid_return_fact_set(input_path, frequency=frequency, period_ends=period_ends)
    _validate_fact_set_contract(input_path)

    out_dir = tmp_path / "out"
    assert main([str(input_path), "--out", str(out_dir)]) == 0
    facts_path = out_dir / "facts.json"
    _validate_fact_set_contract(facts_path)

    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]
    assert facts == []


@pytest.mark.parametrize(
    ("frequency", "period_ends", "expected_start", "expected_end"),
    [
        (
            "M",
            [
                "2025-01-15",
                "2025-01-31",
                "2025-02-15",
                "2025-02-28",
                "2025-03-15",
                "2025-03-31",
                "2025-04-15",
                "2025-04-30",
                "2025-05-15",
                "2025-05-31",
                "2025-06-15",
                "2025-06-30",
            ],
            "2025-01-01",
            "2025-06-30",
        ),
        (
            "Q",
            ["2025-01-15", "2025-03-31", "2025-05-15", "2025-06-30"],
            "2024-11-01",
            "2025-06-30",
        ),
        (
            "M",
            [
                "2025-01-15",
                "2025-01-31",
                "2025-02-28",
                "2025-03-31",
                "2025-04-30",
                "2025-05-31",
                "2025-06-30",
                "2025-07-31",
                "2025-08-31",
                "2025-09-30",
                "2025-10-31",
                "2025-11-30",
                "2025-12-15",
            ],
            "2025-01-01",
            "2025-12-15",
        ),
        (
            "M",
            [
                "2023-03-31",
                "2023-04-30",
                "2023-05-31",
                "2023-06-30",
                "2023-07-31",
                "2023-08-31",
                "2023-09-30",
                "2023-10-31",
                "2023-11-30",
                "2023-12-31",
                "2024-01-31",
                "2024-02-28",
            ],
            "2023-03-01",
            "2024-02-28",
        ),
    ],
    ids=[
        "12-monthly-facts-across-6-months",
        "4-quarterly-facts-across-6-months",
        "13-monthly-facts-ending-mid-december",
        "12-monthly-facts-one-day-short-of-leap-year",
    ],
)
def test_sub_year_calendar_window_with_full_year_observation_count_is_never_annualised(
    tmp_path: Path,
    frequency: str,
    period_ends: list[str],
    expected_start: str,
    expected_end: str,
) -> None:
    input_path = tmp_path / "sub_year.json"
    _write_contract_valid_return_fact_set(input_path, frequency=frequency, period_ends=period_ends)
    _validate_fact_set_contract(input_path)

    out_dir = tmp_path / "out"
    assert main([str(input_path), "--out", str(out_dir)]) == 0
    facts_path = out_dir / "facts.json"
    _validate_fact_set_contract(facts_path)

    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]
    assert [(fact["ontology_key"], fact["window_start"], fact["window_end"]) for fact in facts] == [
        ("perf.max_drawdown", expected_start, expected_end)
    ]
    assert "perf.annual_return" not in {fact["ontology_key"] for fact in facts}
    assert "perf.annual_volatility" not in {fact["ontology_key"] for fact in facts}


def test_duplicate_first_period_dates_deduplicate_against_multi_year_trailing_window(
    tmp_path: Path,
) -> None:
    period_ends = [
        "2023-01-15",
        *[
            ts.date().isoformat()
            for ts in pd.date_range("2023-01-31", periods=36, freq=pd.offsets.MonthEnd())
        ],
    ]
    input_path = tmp_path / "returns_3y_dup.json"
    _write_contract_valid_return_fact_set(input_path, frequency="M", period_ends=period_ends)
    _validate_fact_set_contract(input_path)

    out_dir = tmp_path / "out"
    assert main([str(input_path), "--out", str(out_dir)]) == 0
    facts_path = out_dir / "facts.json"
    _validate_fact_set_contract(facts_path)

    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]
    assert [(fact["ontology_key"], fact["window_start"], fact["window_end"]) for fact in facts] == [
        ("perf.annual_return", "2025-01-01", "2025-12-31"),
        ("perf.annual_volatility", "2025-01-01", "2025-12-31"),
        ("perf.max_drawdown", "2025-01-01", "2025-12-31"),
        ("perf.annual_return", "2023-01-01", "2025-12-31"),
        ("perf.annual_volatility", "2023-01-01", "2025-12-31"),
        ("perf.max_drawdown", "2023-01-01", "2025-12-31"),
    ]
    assert len({fact["variable_id"] for fact in facts}) == 6
    three_year_facts = [fact for fact in facts if fact["window_start"] == "2023-01-01"]
    for fact in three_year_facts:
        assert fact["evidence"]["locator"]["fact_refs"] == [f"var:p{i}" for i in range(1, 37)]


def test_leap_year_full_calendar_window_emits_annualised_metrics(tmp_path: Path) -> None:
    period_ends = [
        "2023-03-31",
        "2023-04-30",
        "2023-05-31",
        "2023-06-30",
        "2023-07-31",
        "2023-08-31",
        "2023-09-30",
        "2023-10-31",
        "2023-11-30",
        "2023-12-31",
        "2024-01-31",
        "2024-02-29",
    ]
    input_path = tmp_path / "leap_year.json"
    _write_contract_valid_return_fact_set(input_path, frequency="M", period_ends=period_ends)
    _validate_fact_set_contract(input_path)

    out_dir = tmp_path / "out"
    assert main([str(input_path), "--out", str(out_dir)]) == 0
    facts_path = out_dir / "facts.json"
    _validate_fact_set_contract(facts_path)

    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]
    assert [(fact["ontology_key"], fact["window_start"], fact["window_end"]) for fact in facts] == [
        ("perf.annual_return", "2023-03-01", "2024-02-29"),
        ("perf.annual_volatility", "2023-03-01", "2024-02-29"),
        ("perf.max_drawdown", "2023-03-01", "2024-02-29"),
    ]


def test_multi_entity_window_dedup_gapped_and_sub_year_pass_contract(tmp_path: Path) -> None:
    doc_hash = "b" * 64
    entity_series = {
        "fund:dup_first": [
            "2025-01-15",
            "2025-01-31",
            "2025-02-28",
            "2025-03-31",
            "2025-04-30",
            "2025-05-31",
            "2025-06-30",
            "2025-07-31",
            "2025-08-31",
            "2025-09-30",
            "2025-10-31",
            "2025-11-30",
            "2025-12-31",
        ],
        "fund:gapped": [
            "2025-01-31",
            "2025-02-28",
            "2025-03-31",
            "2025-04-30",
            "2025-05-31",
            "2025-06-30",
            "2025-07-31",
            "2025-08-31",
            "2025-09-30",
            "2025-10-31",
            "2025-12-15",
            "2025-12-31",
        ],
        "fund:sub_year": [
            "2025-01-15",
            "2025-01-31",
            "2025-02-15",
            "2025-02-28",
            "2025-03-15",
            "2025-03-31",
            "2025-04-15",
            "2025-04-30",
            "2025-05-15",
            "2025-05-31",
            "2025-06-15",
            "2025-06-30",
        ],
    }
    input_facts: list[dict[str, object]] = []
    idx = 0
    for entity_ref, period_ends in entity_series.items():
        for i, period_end in enumerate(period_ends):
            var_id = f"var:me_{idx}"
            input_facts.append(
                {
                    "schema_version": "tracked-variable/v1",
                    "variable_id": var_id,
                    "ontology_key": "perf.period_return",
                    "entity_ref": entity_ref,
                    "document_id": f"document:{doc_hash}",
                    "value": 0.01 + 0.002 * (i % 3),
                    "unit": "ratio_per_period",
                    "period_end": period_end,
                    "frequency": "M",
                    "return_basis": "net",
                    "currency": "USD",
                    "status": "asserted",
                    "evidence": {
                        "schema_version": "evidence-object/v1",
                        "evidence_id": f"evidence:sha256:{idx:064x}",
                        "fact_ref": var_id,
                        "source_id": doc_hash,
                        "method": "table",
                        "excerpt": f"period return {idx}",
                        "locator": {"page": 0},
                    },
                    "provenance": {"document": {"source_id": doc_hash}, "mirror": {}},
                }
            )
            idx += 1

    input_path = tmp_path / "multi_entity_regression.json"
    input_path.write_text(
        json.dumps(
            {
                "schema_version": "fact-set/v1",
                "producer": "stranske/Inv-Man-Intake",
                "dictionary_version": "1",
                "facts": input_facts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _validate_fact_set_contract(input_path)

    out_dir = tmp_path / "out"
    assert main([str(input_path), "--out", str(out_dir)]) == 0
    facts_path = out_dir / "facts.json"
    _validate_fact_set_contract(facts_path)

    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]
    assert [
        (fact["entity_ref"], fact["ontology_key"], fact["window_start"], fact["window_end"])
        for fact in facts
    ] == [
        ("fund:dup_first", "perf.annual_return", "2025-01-01", "2025-12-31"),
        ("fund:dup_first", "perf.annual_volatility", "2025-01-01", "2025-12-31"),
        ("fund:dup_first", "perf.max_drawdown", "2025-01-01", "2025-12-31"),
        ("fund:sub_year", "perf.max_drawdown", "2025-01-01", "2025-06-30"),
    ]
    assert len({fact["variable_id"] for fact in facts}) == 4
