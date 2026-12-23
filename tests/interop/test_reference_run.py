"""Interop self-check grading of this repository's declared reference run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCER = ROOT / "interop" / "producer.json"
ENVELOPE_FILES = {"run.json", "manifest.json"}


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
