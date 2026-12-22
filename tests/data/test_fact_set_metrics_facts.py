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
