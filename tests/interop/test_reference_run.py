"""Interop self-check grading of this repository's declared reference run."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRODUCER = ROOT / "interop" / "producer.json"
ENVELOPE_FILES = {"run.json", "manifest.json"}
# Sections the Workflows backplane registry requires of this producer under strict conformance.
REGISTRY_REQUIRED_SECTIONS = ("cost", "latency", "warnings", "identity_refs")


def _load_envelope_writer():
    path = ROOT / "scripts" / "write_reference_envelope.py"
    spec = importlib.util.spec_from_file_location("write_reference_envelope", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _env() -> dict[str, str]:
    # The reference command runs ``$PYTHON -m ...``; pin it to the interpreter under test.
    return {**os.environ, "PYTHON": sys.executable}


def _emit(out: Path) -> None:
    command = json.loads(PRODUCER.read_text(encoding="utf-8"))["reference_run"]["command"]
    argv = [part.replace("{output}", out.as_posix()) for part in command]
    subprocess.run(argv, cwd=ROOT, env=_env(), check=True, capture_output=True, text=True)


def _files(run_dir: Path) -> dict[str, bytes]:
    return {
        path.relative_to(run_dir).as_posix(): path.read_bytes()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    }


def test_reference_run_grades_level_2() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/interop_self_check.py",
            "--producer",
            "interop/producer.json",
            "--json",
        ],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["level"] == "2", (report.get("next"), report.get("levels"))


def test_reference_run_is_byte_stable(tmp_path: Path) -> None:
    first, second = tmp_path / "run-1", tmp_path / "run-2"
    _emit(first)
    _emit(second)

    files1, files2 = _files(first), _files(second)
    assert ENVELOPE_FILES <= set(files1)
    assert {"facts.json", "metrics.json", "inputs/returns-facts.json"} <= set(files1)
    stable1 = {rel: data for rel, data in files1.items() if rel not in ENVELOPE_FILES}
    stable2 = {rel: data for rel, data in files2.items() if rel not in ENVELOPE_FILES}
    assert sorted(stable1) == sorted(stable2)
    for rel, data in stable1.items():
        assert data == stable2[rel], rel


def test_reference_run_carries_registry_required_sections(tmp_path: Path) -> None:
    out = tmp_path / "run"
    _emit(out)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))

    missing = [section for section in REGISTRY_REQUIRED_SECTIONS if section not in run]
    assert missing == []
    assert run["cost"] == {"usd": None, "input_tokens": 0, "output_tokens": 0}
    assert run["latency"]["wall_ms"] >= 0
    assert [w["code"] for w in run["warnings"]] == []


def test_missing_package_metadata_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    _emit(out)
    writer = _load_envelope_writer()

    def _not_found(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(writer.metadata, "version", _not_found)
    assert writer.main([str(out), "--wall-ms", "5"]) == 0

    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["provenance"]["tool_version"] == "0.0.0"
    assert [w["code"] for w in run["warnings"]] == ["tool-version-unknown"]
    assert "tool_version recorded as 0.0.0" in capsys.readouterr().err


def test_omitted_wall_ms_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    _emit(out)
    writer = _load_envelope_writer()
    monkeypatch.setattr(writer.metadata, "version", lambda name: "1.2.3")
    assert writer.main([str(out)]) == 0

    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["latency"]["wall_ms"] == 0
    assert [w["code"] for w in run["warnings"]] == ["latency-unmeasured"]
    assert "--wall-ms not given" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-1"])
def test_invalid_wall_ms_is_rejected(tmp_path: Path, value: str) -> None:
    out = tmp_path / "run"
    _emit(out)
    for name in ENVELOPE_FILES:
        (out / name).unlink()
    writer = _load_envelope_writer()
    with pytest.raises(SystemExit) as excinfo:
        writer.main([str(out), f"--wall-ms={value}"])
    assert excinfo.value.code == 2
    assert not any((out / name).exists() for name in ENVELOPE_FILES)


def test_zero_wall_ms_is_accepted(tmp_path: Path) -> None:
    out = tmp_path / "run"
    _emit(out)
    writer = _load_envelope_writer()
    assert writer.main([str(out), "--wall-ms", "0"]) == 0
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["latency"]["wall_ms"] == 0
