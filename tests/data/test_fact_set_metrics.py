"""Tests for the ``trend_analysis.io.fact_set_metrics`` CLI module."""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

from trend_analysis.io.fact_set_metrics import main

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "upstream"
    / "inv-man-intake-returns-reference"
    / "facts.json"
)
ENTITY = "fund:summit_arc_special_situations"


def test_metrics_on_reference_run_match_plain_calculation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "metrics_out"
    rc = main([str(FIXTURE), "--out", str(out_dir)])
    assert rc == 0

    raw_fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return_facts = [
        fact for fact in raw_fixture["facts"] if fact.get("ontology_key") == "perf.period_return"
    ]
    assert len(return_facts) == 24
    values = [fact["value"] for fact in return_facts]
    expected_annual_return = math.prod(1 + r for r in values) ** (12 / 24) - 1
    expected_volatility = statistics.stdev(values) * math.sqrt(12)

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.is_file()
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "trend-fact-set-metrics/v1"
    assert payload["frequency"] == "M"
    assert payload["periods_per_year"] == 12
    assert len(payload["entities"]) == 1

    entity = payload["entities"][0]
    assert entity["entity_ref"] == ENTITY
    assert entity["periods"] == 24
    assert entity["first_period_end"] == "2024-01-31"
    assert entity["last_period_end"] == "2025-12-31"
    assert entity["annual_return"] == pytest.approx(expected_annual_return, abs=1e-12)
    assert entity["volatility"] == pytest.approx(expected_volatility, abs=1e-12)

    captured = capsys.readouterr()
    assert f"{ENTITY} periods=24 frequency=M annual_return=" in captured.out


def test_module_runs_with_python_dash_m(tmp_path: Path) -> None:
    out_dir = tmp_path / "subprocess_out"
    src_dir = str(REPO_ROOT / "src")
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else src_dir
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "trend_analysis.io.fact_set_metrics",
            str(FIXTURE),
            "--out",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (out_dir / "metrics.json").is_file()


def test_wrong_unit_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw_fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    mutated = False
    for fact in raw_fixture["facts"]:
        if fact.get("ontology_key") == "perf.period_return":
            fact["unit"] = "percent_per_period"
            mutated = True
            break
    assert mutated

    bad_facts = tmp_path / "bad_facts.json"
    bad_facts.write_text(json.dumps(raw_fixture), encoding="utf-8")
    out_dir = tmp_path / "should_not_exist"

    rc = main([str(bad_facts), "--out", str(out_dir)])
    assert rc == 2
    assert not (out_dir / "metrics.json").exists()

    captured = capsys.readouterr()
    assert "percent_per_period" in captured.err


def test_single_observation_entity_writes_null_volatility(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    first_return = next(
        fact for fact in raw_fixture["facts"] if fact.get("ontology_key") == "perf.period_return"
    )
    single_payload = {**raw_fixture, "facts": [first_return]}
    single_facts = tmp_path / "single_fact.json"
    single_facts.write_text(json.dumps(single_payload), encoding="utf-8")
    out_dir = tmp_path / "single_out"

    rc = main([str(single_facts), "--out", str(out_dir)])
    assert rc == 0

    metrics_text = (out_dir / "metrics.json").read_text(encoding="utf-8")

    def _reject_non_standard_constant(token: str) -> None:
        raise AssertionError(f"non-standard JSON constant emitted: {token}")

    payload = json.loads(metrics_text, parse_constant=_reject_non_standard_constant)
    assert len(payload["entities"]) == 1
    entity = payload["entities"][0]
    expected_annual_return = (1 + first_return["value"]) ** 12 - 1
    assert entity["entity_ref"] == ENTITY
    assert entity["periods"] == 1
    assert entity["first_period_end"] == first_return["period_end"]
    assert entity["last_period_end"] == first_return["period_end"]
    assert entity["annual_return"] == pytest.approx(expected_annual_return, abs=1e-12)
    assert entity["volatility"] is None

    captured = capsys.readouterr()
    assert f"{ENTITY} periods=1 frequency=M annual_return=" in captured.out
    assert "volatility=null" in captured.out
