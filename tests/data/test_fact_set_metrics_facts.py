"""Verify the computed fact set emitted by the metrics CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from trend_analysis.io.fact_set_metrics import main, max_drawdown_from_start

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
    input_facts = sorted(
        (
            fact
            for fact in json.loads(input_bytes)["facts"]
            if fact["ontology_key"] == "perf.period_return"
        ),
        key=lambda fact: fact["period_end"],
    )
    expected_refs = [fact["variable_id"] for fact in input_facts]
    assert len(expected_refs) == 24
    entity_ref = input_facts[0]["entity_ref"]
    assert {fact["entity_ref"] for fact in input_facts} == {entity_ref}

    facts = json.loads(output_facts.read_text(encoding="utf-8"))["facts"]
    assert [(fact["entity_ref"], fact["ontology_key"]) for fact in facts] == [
        (entity_ref, "perf.annual_return"),
        (entity_ref, "perf.annual_volatility"),
        (entity_ref, "perf.max_drawdown"),
    ]
    for fact in facts:
        assert fact["document_id"] == f"document:{sha256(input_bytes).hexdigest()}"
        assert fact["evidence"]["locator"]["fact_refs"] == expected_refs


def test_max_drawdown_starts_wealth_at_one() -> None:
    assert max_drawdown_from_start([-0.10, 0.05]) == pytest.approx(0.10, abs=1e-12)
    assert max_drawdown_from_start([0.10, -0.05, -0.05]) == pytest.approx(
        1 - 0.95 * 0.95, abs=1e-12
    )


def test_max_drawdown_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="non-finite return value"):
        max_drawdown_from_start([float("nan")])
    with pytest.raises(ValueError, match="non-finite return value"):
        max_drawdown_from_start([float("inf")])


def test_max_drawdown_large_finite_returns() -> None:
    assert max_drawdown_from_start([1e308, 1.0, -0.5]) == pytest.approx(0.5, abs=1e-12)


def test_main_rejects_output_overwriting_input(tmp_path: Path) -> None:
    input_facts = tmp_path / "facts.json"
    input_facts.write_text('{"schema_version": "fact-set/v1", "facts": []}\n')

    # Running with output facts path being the same as input should fail
    result = main([str(input_facts), "--out", str(tmp_path)])
    assert result == 2
    # Input should be preserved
    assert input_facts.exists()
    assert input_facts.read_bytes() == b'{"schema_version": "fact-set/v1", "facts": []}\n'


def test_main_rejects_missing_variable_id(tmp_path: Path) -> None:
    import io
    import contextlib

    # Create a facts file with a perf.period_return fact missing variable_id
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
            }
        ],
    }
    input_facts.write_text(json.dumps(facts_content) + "\n")

    out_dir = tmp_path / "out"

    # Capture stderr
    stderr_capture = io.StringIO()
    with contextlib.redirect_stderr(stderr_capture):
        result = main([str(input_facts), "--out", str(out_dir)])

    assert result == 2
    stderr_output = stderr_capture.getvalue()
    assert "perf.period_return fact needs a variable_id" in stderr_output
    # No output files should be created
    assert not (out_dir / "metrics.json").exists()
    assert not (out_dir / "facts.json").exists()


def test_main_rejects_blank_variable_id(tmp_path: Path) -> None:
    import io
    import contextlib

    # Create a facts file with a perf.period_return fact with blank variable_id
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
            }
        ],
    }
    input_facts.write_text(json.dumps(facts_content) + "\n")

    out_dir = tmp_path / "out"

    # Capture stderr
    stderr_capture = io.StringIO()
    with contextlib.redirect_stderr(stderr_capture):
        result = main([str(input_facts), "--out", str(out_dir)])

    assert result == 2
    stderr_output = stderr_capture.getvalue()
    assert "perf.period_return fact needs a variable_id" in stderr_output
    # No output files should be created
    assert not (out_dir / "metrics.json").exists()
    assert not (out_dir / "facts.json").exists()


def test_main_rejects_non_string_variable_id(tmp_path: Path) -> None:
    import io
    import contextlib

    # Create a facts file with a perf.period_return fact with non-string variable_id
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
            }
        ],
    }
    input_facts.write_text(json.dumps(facts_content) + "\n")

    out_dir = tmp_path / "out"

    # Capture stderr
    stderr_capture = io.StringIO()
    with contextlib.redirect_stderr(stderr_capture):
        result = main([str(input_facts), "--out", str(out_dir)])

    assert result == 2
    stderr_output = stderr_capture.getvalue()
    assert "perf.period_return fact needs a variable_id" in stderr_output
    # No output files should be created
    assert not (out_dir / "metrics.json").exists()
    assert not (out_dir / "facts.json").exists()
