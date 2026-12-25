"""Tests for scripts/check_upstream_pins.py."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_upstream_pins as cup


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_local_producer_repo(
    repo_dir: Path,
    script_body: str,
    *,
    script_name: str = "emit.sh",
    extra_files: dict[str, str] | None = None,
) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, text=True)
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test Author")

    script_path = repo_dir / script_name
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script_body, encoding="utf-8")

    for rel, content in (extra_files or {}).items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial producer commit")
    return _git(repo_dir, "rev-parse", "HEAD")


def _write_pins(pins_path: Path, pins: list[dict[str, object]]) -> Path:
    pins_path.write_text(json.dumps({"pins": pins}, indent=2) + "\n", encoding="utf-8")
    return pins_path


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_matching_producer_output_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    expected_facts = b'{"facts": [1, 2, 3]}\n'
    expected_extra = b"hello-source\n"
    repo = tmp_path / "producer"
    commit = _create_local_producer_repo(
        repo,
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'out_dir="$1"\n'
        'mkdir -p "${out_dir}/source"\n'
        "printf '%s\\n' '{\"facts\": [1, 2, 3]}' > \"${out_dir}/facts.json\"\n"
        "printf '%s\\n' 'hello-source' > \"${out_dir}/source/data.txt\"\n",
    )
    pins_path = _write_pins(
        tmp_path / "PINS.json",
        [
            {
                "name": "local-matching-pin",
                "producer": str(repo),
                "commit": commit,
                "command": "bash emit.sh <dir>",
                "files": {
                    "facts.json": _sha256_bytes(expected_facts),
                    "source/data.txt": _sha256_bytes(expected_extra),
                },
            }
        ],
    )

    rc = cup.main(["--pins", str(pins_path)])
    captured = capsys.readouterr()

    assert rc == 0
    assert "MATCH: local-matching-pin" in captured.out
    assert captured.err == ""


def test_changed_producer_output_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "producer"
    commit = _create_local_producer_repo(
        repo,
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'out_dir="$1"\n'
        'mkdir -p "${out_dir}"\n'
        'printf \'%s\\n\' \'{"facts": ["drifted"]}\' > "${out_dir}/facts.json"\n',
    )
    pins_path = _write_pins(
        tmp_path / "PINS.json",
        [
            {
                "name": "local-drifted-pin",
                "producer": str(repo),
                "commit": commit,
                "command": "bash emit.sh <dir>",
                "files": {
                    "facts.json": _sha256_bytes(b'{"facts": ["original"]}\n'),
                },
            }
        ],
    )

    rc = cup.main(["--pins", str(pins_path)])
    captured = capsys.readouterr()
    combined = captured.out + captured.err

    assert rc == 1
    assert "local-drifted-pin" in combined
    assert "facts.json" in combined


def test_missing_pinned_file_fails_with_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "producer"
    commit = _create_local_producer_repo(
        repo,
        '#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p "$1"\n',
    )
    pins_path = _write_pins(
        tmp_path / "PINS.json",
        [
            {
                "name": "local-missing-file-pin",
                "producer": str(repo),
                "commit": commit,
                "command": "bash emit.sh <dir>",
                "files": {
                    "source/expected.xlsx": _sha256_bytes(b"placeholder"),
                },
            }
        ],
    )

    rc = cup.main(["--pins", str(pins_path)])
    captured = capsys.readouterr()
    combined = captured.out + captured.err

    assert rc == 1
    assert "local-missing-file-pin" in combined
    assert "source/expected.xlsx" in combined
    assert "MISSING" in combined


def test_failing_producer_is_not_reported_as_a_difference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "producer"
    commit = _create_local_producer_repo(
        repo,
        "#!/usr/bin/env bash\n" "set -euo pipefail\n" 'echo "producer boom" >&2\n' "exit 17\n",
    )
    pins_path = _write_pins(
        tmp_path / "PINS.json",
        [
            {
                "name": "local-failing-pin",
                "producer": str(repo),
                "commit": commit,
                "command": "bash emit.sh <dir>",
                "files": {
                    "facts.json": _sha256_bytes(b"expected"),
                },
            }
        ],
    )

    rc = cup.main(["--pins", str(pins_path)])
    captured = capsys.readouterr()
    combined = captured.out + captured.err

    assert rc == 2
    assert "local-failing-pin" in combined
    assert "bash emit.sh <dir>" in combined
    assert "producer boom" in combined
    assert "DIFF:" not in combined
    assert "mismatch" not in combined.lower()
    assert "difference" not in combined.lower()


def test_unfetchable_commit_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "producer"
    _create_local_producer_repo(
        repo,
        "#!/usr/bin/env bash\nset -euo pipefail\n",
    )
    pins_path = _write_pins(
        tmp_path / "PINS.json",
        [
            {
                "name": "local-bad-commit-pin",
                "producer": str(repo),
                "commit": "0" * 40,
                "command": "bash emit.sh <dir>",
                "files": {
                    "facts.json": _sha256_bytes(b"expected"),
                },
            }
        ],
    )

    rc = cup.main(["--pins", str(pins_path)])
    captured = capsys.readouterr()
    combined = captured.out + captured.err

    assert rc == 2
    assert "local-bad-commit-pin" in combined
    assert "git" in combined
    assert "DIFF:" not in combined


def test_checks_out_pinned_historical_commit_not_head(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "producer"
    pinned_commit = _create_local_producer_repo(
        repo,
        "#!/usr/bin/env bash\n" "set -euo pipefail\n" 'printf "v1\\n" > "$1/facts.json"\n',
    )
    # Advance HEAD to write different bytes; checking out pinned_commit must still emit v1.
    (repo / "emit.sh").write_text(
        "#!/usr/bin/env bash\n" "set -euo pipefail\n" 'printf "v2\\n" > "$1/facts.json"\n',
        encoding="utf-8",
    )
    _git(repo, "add", "emit.sh")
    _git(repo, "commit", "-m", "change output on main")

    pins_path = _write_pins(
        tmp_path / "PINS.json",
        [
            {
                "name": "historical-pin",
                "producer": str(repo),
                "commit": pinned_commit,
                "command": "bash emit.sh <dir>",
                "files": {
                    "facts.json": _sha256_bytes(b"v1\n"),
                },
            }
        ],
    )

    rc = cup.main(["--pins", str(pins_path)])
    captured = capsys.readouterr()

    assert rc == 0
    assert "MATCH: historical-pin" in captured.out


def test_install_producer_env_uses_extra_and_isolated_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout_dir = tmp_path / "checkout"
    checkout_dir.mkdir()
    (checkout_dir / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    venv_dir = tmp_path / "venv"

    recorded: list[tuple[list[str], Path | None, dict[str, str] | None]] = []

    def fake_run_step(
        pin_name: str,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        display_command: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        recorded.append((list(argv), cwd, dict(env) if env is not None else None))
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    monkeypatch.setattr(cup, "_run_step", fake_run_step)
    monkeypatch.setenv("PYTHONPATH", "/should/not/leak")

    pin = cup.PinEntry(
        name="demo-pin",
        producer="stranske/Inv-Man-Intake",
        commit="deadbeef",
        command="bash emit.sh <dir>",
        files={"facts.json": "00"},
    )
    extras = cup.parse_extras(["stranske/Inv-Man-Intake=extraction-doc-lineage"])
    result_venv = cup.install_producer_env(
        pin,
        checkout_dir,
        venv_dir,
        base_python=sys.executable,
        extras_by_key=extras,
    )

    assert result_venv == venv_dir
    assert len(recorded) == 2
    assert recorded[0][0] == [sys.executable, "-m", "venv", str(venv_dir)]
    install_argv, install_cwd, install_env = recorded[1]
    assert install_argv[-2:] == ["-e", ".[extraction-doc-lineage]"]
    assert install_cwd == checkout_dir
    assert install_env is not None
    assert install_env["VIRTUAL_ENV"] == str(venv_dir)
    assert install_env["PATH"].split(os.pathsep)[0] == str(cup._venv_bin_dir(venv_dir))
    assert "PYTHONPATH" not in install_env


def test_resolve_producer_source_and_cli_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    url, is_local = cup.resolve_producer_source("stranske/Inv-Man-Intake")
    assert url == "https://github.com/stranske/Inv-Man-Intake.git"
    assert is_local is False

    explicit_url, is_local_url = cup.resolve_producer_source("https://example.com/org/repo.git")
    assert explicit_url == "https://example.com/org/repo.git"
    assert is_local_url is False

    local_dir = tmp_path / "local-repo"
    local_dir.mkdir()
    resolved, is_local_dir = cup.resolve_producer_source(str(local_dir))
    assert resolved == str(local_dir.resolve())
    assert is_local_dir is True

    bad_pins = tmp_path / "bad.json"
    bad_pins.write_text('{"pins": []}\n', encoding="utf-8")
    assert cup.main(["--pins", str(bad_pins)]) == 2
    assert "ERROR:" in capsys.readouterr().err

    valid_pins = _write_pins(
        tmp_path / "valid.json",
        [
            {
                "name": "only-pin",
                "producer": str(local_dir),
                "commit": "abc",
                "command": "true",
                "files": {"facts.json": "00"},
            }
        ],
    )
    assert cup.main(["--pins", str(valid_pins), "--pin", "nonexistent"]) == 2
    assert "nonexistent" in capsys.readouterr().err
