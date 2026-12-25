#!/usr/bin/env python3
"""Verify upstream interop producer pins by running each pinned command.

For each entry in ``tests/fixtures/upstream/PINS.json``, this script fetches the
producer repository at the pinned commit into a temporary directory, optionally
installs the producer into an isolated virtual environment, runs the pinned
command, and compares the SHA-256 digest of every file listed under ``files``.

Exit codes:
  0: All checked pins matched every pinned file hash.
  1: One or more produced files differed from (or were missing relative to) the
     pinned SHA-256 digests.
  2: Configuration error, or a producer could not be fetched, installed, or run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PINS_PATH = REPO_ROOT / "tests" / "fixtures" / "upstream" / "PINS.json"

EXIT_OK = 0
EXIT_DIFF = 1
EXIT_EXEC_ERROR = 2

_REMOTE_PREFIXES = ("http://", "https://", "ssh://", "git@", "file://")


@dataclass(frozen=True)
class PinEntry:
    """One upstream producer pin from ``PINS.json``."""

    name: str
    producer: str
    commit: str
    command: str
    files: dict[str, str]


@dataclass(frozen=True)
class FileDiff:
    """A single file whose produced output differed from the pinned hash."""

    pin_name: str
    relative_path: str
    expected_sha256: str
    actual_sha256: str | None


class PinConfigError(RuntimeError):
    """Raised when ``PINS.json`` or CLI arguments are invalid."""


class ProducerCommandError(RuntimeError):
    """Raised when fetching, installing, or executing a producer fails."""

    def __init__(
        self,
        pin_name: str,
        command: str,
        returncode: int | None,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self.pin_name = pin_name
        self.command = command
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(f"{pin_name}: command failed ({command}) with exit code {returncode}")


def load_pins(pins_path: Path) -> list[PinEntry]:
    """Load and validate pin entries from ``pins_path``."""
    try:
        raw = json.loads(pins_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PinConfigError(f"failed to read pins file {pins_path}: {exc}") from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("pins"), list) or not raw["pins"]:
        raise PinConfigError(f"{pins_path}: expected non-empty 'pins' list")

    entries: list[PinEntry] = []
    for index, item in enumerate(raw["pins"]):
        if not isinstance(item, dict):
            raise PinConfigError(f"{pins_path}: pins[{index}] must be an object")
        for field in ("name", "producer", "commit", "command"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                raise PinConfigError(
                    f"{pins_path}: pins[{index}].{field} must be a non-empty string"
                )
        files = item.get("files")
        if not isinstance(files, dict) or not files:
            raise PinConfigError(f"{pins_path}: pins[{index}].files must be a non-empty object")
        normalized_files: dict[str, str] = {}
        for rel_path, digest in files.items():
            if not isinstance(rel_path, str) or not rel_path.strip():
                raise PinConfigError(
                    f"{pins_path}: pins[{index}].files keys must be non-empty strings"
                )
            if not isinstance(digest, str) or not digest.strip():
                raise PinConfigError(
                    f"{pins_path}: pins[{index}].files[{rel_path!r}] must be a non-empty string"
                )
            normalized_files[rel_path] = digest.strip().lower()
        entries.append(
            PinEntry(
                name=item["name"].strip(),
                producer=item["producer"].strip(),
                commit=item["commit"].strip(),
                command=item["command"].strip(),
                files=normalized_files,
            )
        )
    return entries


def parse_extras(raw_extras: Sequence[str]) -> dict[str, str]:
    """Parse repeatable ``KEY=EXTRAS`` CLI values into a mapping."""
    extras: dict[str, str] = {}
    for spec in raw_extras:
        if "=" not in spec:
            raise PinConfigError(f"invalid --extra {spec!r}; expected PRODUCER_OR_PIN=EXTRAS")
        key, value = spec.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise PinConfigError(f"invalid --extra {spec!r}; key and extras must be non-empty")
        extras[key] = value
    return extras


def resolve_producer_source(producer: str) -> tuple[str, bool]:
    """Resolve ``producer`` to ``(git_source, is_local_dir)``."""
    if producer.startswith(_REMOTE_PREFIXES):
        return producer, False
    candidate = Path(producer).expanduser()
    if candidate.is_dir():
        return str(candidate.resolve()), True
    if producer.startswith(("/", "./", "../", "~")):
        return str(candidate.resolve()), True
    return f"https://github.com/{producer}.git", False


def _run_step(
    pin_name: str,
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    display_command: str | None = None,
) -> subprocess.CompletedProcess[str]:
    command_label = display_command or shlex.join(argv)
    try:
        proc = subprocess.run(
            list(argv),
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise ProducerCommandError(pin_name, command_label, None, stderr=str(exc)) from exc
    if proc.returncode != 0:
        raise ProducerCommandError(
            pin_name,
            command_label,
            proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    return proc


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def fetch_producer_commit(pin: PinEntry, checkout_dir: Path) -> None:
    """Fetch ``pin.producer`` at ``pin.commit`` into ``checkout_dir``."""
    source, is_local = resolve_producer_source(pin.producer)
    env = _git_env()

    if is_local:
        _run_step(
            pin.name,
            ["git", "clone", "--no-hardlinks", source, str(checkout_dir)],
            env=env,
        )
        _run_step(
            pin.name,
            ["git", "-C", str(checkout_dir), "checkout", "--detach", pin.commit],
            env=env,
        )
        return

    _run_step(pin.name, ["git", "init", str(checkout_dir)], env=env)
    try:
        _run_step(
            pin.name,
            ["git", "-C", str(checkout_dir), "fetch", "--depth", "1", source, pin.commit],
            env=env,
        )
        _run_step(
            pin.name,
            ["git", "-C", str(checkout_dir), "checkout", "--detach", "FETCH_HEAD"],
            env=env,
        )
    except ProducerCommandError:
        shutil.rmtree(checkout_dir, ignore_errors=True)
        _run_step(pin.name, ["git", "clone", source, str(checkout_dir)], env=env)
        _run_step(
            pin.name,
            ["git", "-C", str(checkout_dir), "checkout", "--detach", pin.commit],
            env=env,
        )


def _venv_bin_dir(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts" if os.name == "nt" else "bin")


def _venv_python(venv_dir: Path) -> Path:
    bin_dir = _venv_bin_dir(venv_dir)
    return bin_dir / ("python.exe" if os.name == "nt" else "python")


def install_producer_env(
    pin: PinEntry,
    checkout_dir: Path,
    venv_dir: Path,
    *,
    base_python: str,
    extras_by_key: Mapping[str, str],
) -> Path:
    """Create an isolated venv and install the checked-out producer into it."""
    _run_step(pin.name, [base_python, "-m", "venv", str(venv_dir)])
    venv_python = _venv_python(venv_dir)

    extra = extras_by_key.get(pin.name) or extras_by_key.get(pin.producer)
    install_target = f".[{extra}]" if extra else "."
    has_packaging_meta = any(
        (checkout_dir / filename).is_file()
        for filename in ("pyproject.toml", "setup.py", "setup.cfg")
    )
    if has_packaging_meta:
        _run_step(
            pin.name,
            [str(venv_python), "-m", "pip", "install", "--quiet", "-e", install_target],
            cwd=checkout_dir,
            env=build_producer_env(venv_dir),
        )
    return venv_dir


def build_producer_env(venv_dir: Path | None) -> dict[str, str]:
    """Build subprocess environment for executing a producer command."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    if venv_dir is not None:
        bin_dir = _venv_bin_dir(venv_dir)
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else str(bin_dir)
        env["VIRTUAL_ENV"] = str(venv_dir)
    return env


def build_command_argv(command: str, output_dir: Path) -> list[str]:
    """Split a pinned command string and substitute ``<dir>`` with ``output_dir``."""
    tokens = shlex.split(command)
    if not tokens:
        raise ValueError("command must not be empty")
    out_str = str(output_dir)
    return [token.replace("<dir>", out_str) for token in tokens]


def run_producer_command(
    pin: PinEntry,
    checkout_dir: Path,
    output_dir: Path,
    *,
    venv_dir: Path | None = None,
) -> None:
    """Execute ``pin.command`` inside ``checkout_dir`` targeting ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    argv = build_command_argv(pin.command, output_dir)
    _run_step(
        pin.name,
        argv,
        cwd=checkout_dir,
        env=build_producer_env(venv_dir),
        display_command=pin.command,
    )


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_pin_files(pin: PinEntry, output_dir: Path) -> list[FileDiff]:
    """Compare SHA-256 digests of every pinned file in ``output_dir``."""
    diffs: list[FileDiff] = []
    output_root = output_dir.resolve()
    for rel_path, expected_sha in pin.files.items():
        candidate = (output_dir / rel_path).resolve()
        if not candidate.is_relative_to(output_root) or not candidate.is_file():
            diffs.append(
                FileDiff(
                    pin_name=pin.name,
                    relative_path=rel_path,
                    expected_sha256=expected_sha,
                    actual_sha256=None,
                )
            )
            continue
        actual_sha = sha256_file(candidate)
        if actual_sha != expected_sha:
            diffs.append(
                FileDiff(
                    pin_name=pin.name,
                    relative_path=rel_path,
                    expected_sha256=expected_sha,
                    actual_sha256=actual_sha,
                )
            )
    return diffs


def check_pin(
    pin: PinEntry,
    *,
    install: bool = False,
    base_python: str = sys.executable,
    extras_by_key: Mapping[str, str] | None = None,
) -> list[FileDiff]:
    """Fetch, optionally install, run, and verify one pin inside a temp directory."""
    with tempfile.TemporaryDirectory(prefix=f"upstream-pin-{pin.name}-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        checkout_dir = tmp_dir / "producer"
        output_dir = tmp_dir / "out"
        fetch_producer_commit(pin, checkout_dir)

        venv_dir: Path | None = None
        if install:
            venv_dir = install_producer_env(
                pin,
                checkout_dir,
                tmp_dir / "venv",
                base_python=base_python,
                extras_by_key=extras_by_key or {},
            )

        run_producer_command(pin, checkout_dir, output_dir, venv_dir=venv_dir)
        return compare_pin_files(pin, output_dir)


def _tail_lines(text: str, max_lines: int = 20) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch each pinned upstream producer commit, run its pinned command, "
            "and verify SHA-256 digests against PINS.json."
        )
    )
    parser.add_argument(
        "--pins",
        type=Path,
        default=DEFAULT_PINS_PATH,
        help="Path to PINS.json (default: tests/fixtures/upstream/PINS.json)",
    )
    parser.add_argument(
        "--pin",
        action="append",
        dest="selected_pins",
        default=[],
        help="Only check the named pin (repeatable; defaults to all pins).",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Create an isolated virtual environment per pin and pip-install the producer.",
    )
    parser.add_argument(
        "--extra",
        action="append",
        dest="extras",
        default=[],
        help="Extras for --install in PRODUCER_OR_PIN=EXTRAS form (repeatable).",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to create producer virtual environments with --install.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        pins = load_pins(args.pins)
        extras_by_key = parse_extras(args.extras)
    except PinConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_EXEC_ERROR

    if args.selected_pins:
        known = {entry.name for entry in pins}
        unknown = [name for name in args.selected_pins if name not in known]
        if unknown:
            print(f"ERROR: unknown pin(s): {', '.join(unknown)}", file=sys.stderr)
            return EXIT_EXEC_ERROR
        selected = set(args.selected_pins)
        pins = [entry for entry in pins if entry.name in selected]

    had_diff = False
    had_error = False

    for pin in pins:
        try:
            diffs = check_pin(
                pin,
                install=args.install,
                base_python=args.python,
                extras_by_key=extras_by_key,
            )
        except ProducerCommandError as exc:
            had_error = True
            print(
                f"ERROR: pin {exc.pin_name} failed running command {exc.command!r} "
                f"(exit code {exc.returncode})",
                file=sys.stderr,
            )
            stderr_tail = _tail_lines(exc.stderr)
            if stderr_tail:
                print(stderr_tail, file=sys.stderr)
            continue

        if diffs:
            had_diff = True
            for diff in diffs:
                actual_display = diff.actual_sha256 if diff.actual_sha256 is not None else "MISSING"
                print(
                    f"DIFF: pin {diff.pin_name} file {diff.relative_path}: "
                    f"expected {diff.expected_sha256}, got {actual_display}",
                    file=sys.stderr,
                )
        else:
            print(f"MATCH: {pin.name} ({len(pin.files)} file(s) verified at {pin.commit[:12]})")

    if had_error:
        return EXIT_EXEC_ERROR
    if had_diff:
        return EXIT_DIFF
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
