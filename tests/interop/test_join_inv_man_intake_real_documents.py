"""Returns-path join tests against pinned Inv-Man-Intake real-document output."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from trend_analysis.io.fact_set_metrics import main
from trend_analysis.io.fact_set_returns import (
    load_fact_set_returns_with_frequency,
    periods_per_year,
)
from trend_analysis.metrics import annual_return, volatility

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "upstream"
RUN_DIR = FIXTURES / "inv-man-intake-real-documents-returns"
FACTS = RUN_DIR / "facts.json"
ANNUAL_RUN_DIR = FIXTURES / "inv-man-intake-real-documents-annual-returns"
ANNUAL_FACTS = ANNUAL_RUN_DIR / "facts.json"
PINS = FIXTURES / "PINS.json"
JOINS = ROOT / "interop" / "joins.json"
VALIDATOR = ROOT / "scripts" / "validate_run_contract.py"
DICTIONARY = ROOT / "docs" / "contracts" / "dictionary" / "terms.json"
ENTITY = "fund:tsp_c_fund"
EXPECTED_PERIOD_ENDS = [
    "2025-05-31",
    "2025-06-30",
    "2025-07-31",
    "2025-08-31",
    "2025-09-30",
    "2025-10-31",
    "2025-11-30",
    "2025-12-31",
    "2026-01-31",
    "2026-02-28",
    "2026-03-31",
    "2026-04-30",
]


def test_real_documents_give_published_c_fund_returns_and_metrics() -> None:
    frame, frequency = load_fact_set_returns_with_frequency(FACTS)
    assert frequency == "M"
    assert frame.shape == (12, 2)
    assert list(frame.columns) == ["Date", ENTITY]
    entity_columns = [column for column in frame.columns if column != "Date"]
    assert entity_columns == [ENTITY]
    assert frame["Date"].min() == pd.Timestamp("2025-05-31")
    assert frame["Date"].max() == pd.Timestamp("2026-04-30")
    assert frame["Date"].dt.strftime("%Y-%m-%d").tolist() == EXPECTED_PERIOD_ENDS

    published_percentages = [
        6.29,
        5.08,
        2.24,
        2.03,
        3.65,
        2.34,
        0.24,
        0.06,
        1.45,
        -0.76,
        -4.98,
        10.49,
    ]
    values = [pct / 100.0 for pct in published_percentages]
    assert frame[ENTITY].tolist() == pytest.approx(values, abs=1e-12)

    ppy = periods_per_year("M")
    expected_return = math.prod(1 + r for r in values) ** (12 / 12) - 1
    expected_vol = statistics.stdev(values) * math.sqrt(12)

    actual_return = annual_return(frame[ENTITY], periods_per_year=ppy)
    actual_vol = volatility(frame[ENTITY], periods_per_year=ppy)

    assert actual_return == pytest.approx(expected_return, abs=1e-12)
    assert actual_vol == pytest.approx(expected_vol, abs=1e-12)
    assert actual_return == pytest.approx(0.3102503394, abs=1e-9)
    assert actual_vol == pytest.approx(0.1341427293, abs=1e-9)


def test_real_document_facts_match_pins() -> None:
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    pin = next(
        entry for entry in pins["pins"] if entry["name"] == "inv-man-intake-real-documents-returns"
    )
    assert pin["producer"] == "stranske/Inv-Man-Intake"
    assert pin["commit"] == "ec9b4399149f994c24f34e41b12689ba3e53bbf0"
    assert pin["command"] == "bash scripts/emit_real_document_returns_run.sh <dir>"

    file_hashes = pin["files"]
    assert isinstance(file_hashes, dict)
    assert set(file_hashes) == {"facts.json"}
    assert sorted(path.name for path in RUN_DIR.iterdir()) == ["facts.json"]
    for relative_path, expected_sha in file_hashes.items():
        target = RUN_DIR / relative_path
        assert target.is_file(), f"missing pinned file: {target}"
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == expected_sha, relative_path

    sources = pin["sources"]
    assert isinstance(sources, dict)
    assert len(sources) == 12

    payload = json.loads(FACTS.read_text(encoding="utf-8"))
    assert payload["producer"] == pin["producer"]
    facts = payload["facts"]
    assert isinstance(facts, list)
    assert len(facts) == 12

    seen_sources: set[str] = set()
    for fact in facts:
        blob_path = fact["provenance"]["mirror"]["blob_path"]
        source_file = Path(blob_path).name
        assert source_file in sources, f"unpinned source file: {blob_path}"
        assert fact["evidence"]["source_id"] == sources[source_file], source_file
        seen_sources.add(source_file)

    assert seen_sources == set(sources)


def test_real_document_annual_facts_match_pins() -> None:
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    pin = next(
        entry
        for entry in pins["pins"]
        if entry["name"] == "inv-man-intake-real-documents-annual-returns"
    )
    assert pin["producer"] == "stranske/Inv-Man-Intake"
    assert pin["commit"] == "5c40133ed65489c6188527272d6249b9180fc1ad"
    assert pin["command"] == "bash scripts/emit_real_document_annual_returns_run.sh <dir>"

    file_hashes = pin["files"]
    assert isinstance(file_hashes, dict)
    assert set(file_hashes) == {"facts.json"}
    assert sorted(path.name for path in ANNUAL_RUN_DIR.iterdir()) == ["facts.json"]
    for relative_path, expected_sha in file_hashes.items():
        target = ANNUAL_RUN_DIR / relative_path
        assert target.is_file(), f"missing pinned file: {target}"
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == expected_sha, relative_path

    sources = pin["sources"]
    assert isinstance(sources, dict)
    assert len(sources) == 3

    payload = json.loads(ANNUAL_FACTS.read_text(encoding="utf-8"))
    assert payload["producer"] == pin["producer"]
    facts = payload["facts"]
    assert isinstance(facts, list)
    assert len(facts) == 3

    seen_sources: set[str] = set()
    for fact in facts:
        blob_path = fact["provenance"]["mirror"]["blob_path"]
        source_file = Path(blob_path).name
        assert source_file in sources, f"unpinned source file: {blob_path}"
        assert fact["evidence"]["source_id"] == sources[source_file], source_file
        seen_sources.add(source_file)

    assert seen_sources == set(sources)


def _trailing_one_year_annual_fact(out_dir: Path) -> dict:
    facts = json.loads((out_dir / "facts.json").read_text(encoding="utf-8"))["facts"]
    annual_facts = [
        fact
        for fact in facts
        if fact["ontology_key"] == "perf.annual_return"
        and fact["entity_ref"] == ENTITY
        and fact["window_end"] == "2026-04-30"
    ]
    assert len(annual_facts) == 1
    return annual_facts[0]


def _assert_trailing_one_year_report_match(fact: dict) -> None:
    assert fact["window_start"] == "2025-05-01"
    assert fact["return_basis"] == "net"
    assert fact["currency"] == "USD"
    assert fact["value"] == pytest.approx(0.3103, abs=0.00005)


def test_trailing_one_year_matches_the_reports_stated_figure(tmp_path: Path) -> None:
    out_dir = tmp_path / "metrics"
    assert main([str(FACTS), "--out", str(out_dir)]) == 0
    _assert_trailing_one_year_report_match(_trailing_one_year_annual_fact(out_dir))


def test_trailing_one_year_deliberate_break_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance deliberate-break: strip return_basis or revert window_start, then restore."""
    import trend_analysis.io.fact_set_metrics as fsm

    real_main = fsm.main
    real_window_start_for = fsm.window_start_for

    def main_without_return_basis(argv: list[str]) -> int:
        code = real_main(argv)
        if code != 0:
            return code
        out_index = argv.index("--out")
        facts_path = Path(argv[out_index + 1]) / "facts.json"
        payload = json.loads(facts_path.read_text(encoding="utf-8"))
        for fact in payload["facts"]:
            fact.pop("return_basis", None)
        facts_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        return 0

    out_dir = tmp_path / "metrics-no-basis"
    monkeypatch.setattr(fsm, "main", main_without_return_basis)
    assert fsm.main([str(FACTS), "--out", str(out_dir)]) == 0
    with pytest.raises(KeyError, match="return_basis"):
        _assert_trailing_one_year_report_match(_trailing_one_year_annual_fact(out_dir))

    out_dir_bad_start = tmp_path / "metrics-bad-start"
    monkeypatch.setattr(fsm, "main", real_main)
    monkeypatch.setattr(
        fsm, "window_start_for", lambda first_period_end, _frequency: first_period_end
    )
    assert real_main([str(FACTS), "--out", str(out_dir_bad_start)]) == 0
    with pytest.raises(AssertionError):
        _assert_trailing_one_year_report_match(_trailing_one_year_annual_fact(out_dir_bad_start))
    bad_start_facts = json.loads((out_dir_bad_start / "facts.json").read_text(encoding="utf-8"))[
        "facts"
    ]
    assert [(fact["ontology_key"], fact["window_start"]) for fact in bad_start_facts] == [
        ("perf.max_drawdown", "2025-05-31")
    ]

    monkeypatch.setattr(fsm, "window_start_for", real_window_start_for)
    out_dir_restored = tmp_path / "metrics-restored"
    assert real_main([str(FACTS), "--out", str(out_dir_restored)]) == 0
    _assert_trailing_one_year_report_match(_trailing_one_year_annual_fact(out_dir_restored))


def test_trailing_three_years_match_the_reports_stated_figure(tmp_path: Path) -> None:
    out_dir = tmp_path / "metrics_annual"
    assert main([str(ANNUAL_FACTS), "--out", str(out_dir)]) == 0

    facts_path = out_dir / "facts.json"
    facts = json.loads(facts_path.read_text(encoding="utf-8"))["facts"]
    annual_return_facts = {
        fact["window_start"]: fact
        for fact in facts
        if fact["ontology_key"] == "perf.annual_return"
        and fact["entity_ref"] == ENTITY
        and fact["window_end"] == "2025-12-31"
    }
    assert set(annual_return_facts) == {"2023-01-01", "2025-01-01"}

    three_year = annual_return_facts["2023-01-01"]
    assert three_year["window_start"] == "2023-01-01"
    assert three_year["frequency"] == "A"
    assert three_year["return_basis"] == "net"
    assert three_year["currency"] == "USD"
    assert three_year["value"] == pytest.approx(0.2296, abs=0.0001)

    one_year = annual_return_facts["2025-01-01"]
    assert one_year["window_start"] == "2025-01-01"
    assert one_year["frequency"] == "A"
    assert one_year["return_basis"] == "net"
    assert one_year["currency"] == "USD"
    assert one_year["value"] == pytest.approx(0.1785, abs=0.00005)

    validation = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--fact-set",
            str(facts_path),
            "--dictionary",
            str(DICTIONARY),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert validation.returncode == 0, validation.stdout + validation.stderr


def test_joins_declare_r1_and_r1r() -> None:
    payload = json.loads(JOINS.read_text(encoding="utf-8"))
    joins = payload.get("joins")
    assert isinstance(joins, list)
    assert [entry["id"] for entry in joins] == ["R1", "R1R", "R2R", "R3R"]

    r1r = joins[1]
    assert r1r["stage"] == "real_documents"
    assert r1r["upstream"] == "stranske/Inv-Man-Intake"
    assert r1r["test"] == (
        "tests/interop/test_join_inv_man_intake_real_documents.py::"
        "test_real_documents_give_published_c_fund_returns_and_metrics"
    )

    r2r = joins[2]
    assert r2r["stage"] == "real_documents"
    assert r2r["upstream"] == "stranske/Inv-Man-Intake"
    assert r2r["test"] == (
        "tests/interop/test_join_inv_man_intake_real_documents.py::"
        "test_trailing_one_year_matches_the_reports_stated_figure"
    )

    r3r = joins[3]
    assert r3r["stage"] == "real_documents"
    assert r3r["upstream"] == "stranske/Inv-Man-Intake"
    assert r3r["test"] == (
        "tests/interop/test_join_inv_man_intake_real_documents.py::"
        "test_trailing_three_years_match_the_reports_stated_figure"
    )
