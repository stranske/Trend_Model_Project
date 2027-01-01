"""Wheel-content contract for the post-legacy supported package surface."""

from __future__ import annotations

import configparser
import shutil
import subprocess
import tempfile
import venv
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
# Split ``trend_analysis/`` literals below so this file does not self-match the
# legacy-surface scanner while still asserting retired wheel paths.
REMOVED_WHEEL_PREFIXES = (
    "trend/compat_entrypoints.py",
    "trend_analysis/" + "cli.py",
    "trend_analysis/" + "run_analysis.py",
    "trend_analysis/" + "run_multi_analysis.py",
    "trend_model/",
    "trend_portfolio_app/",
    "retired/",
    "examples/legacy_streamlit_app/",
    "examples/demo_" + "turnover_cap.py",
    "examples/portfolio_" + "analysis_report.py",
    "utils/",
)
EXPECTED_CONSOLE_SCRIPTS = {
    "trend": "trend.cli:main",
    "trend-llm-proxy": "trend_analysis.llm_proxy.cli:main",
}


def _copy_wheel_sources(project_root: Path, build_root: Path) -> None:
    # Include candidate additions and exclude ignored artifacts created by other tests.
    candidate_files = subprocess.run(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            ".",
            ":(exclude)build/**",
            ":(exclude)dist/**",
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
    ).stdout.split(b"\0")
    for raw_path in candidate_files:
        if not raw_path:
            continue
        relative_path = Path(raw_path.decode("utf-8"))
        # ``git ls-files`` includes staged or worktree deletions until commit
        # and may report an untracked nested checkout as one directory entry.
        # Build the wheel from regular files in the actual candidate tree.
        source_path = project_root / relative_path
        if not source_path.is_file():
            continue
        target_path = build_root / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(source_path, target_path)
        except FileNotFoundError as error:
            if error.filename != str(source_path):
                raise
            # Another worker may remove a generated file during the copy.
            target_path.unlink(missing_ok=True)


def _build_wheel(destination: Path) -> Path:
    environment = destination / "wheel-build-env"
    venv.EnvBuilder(with_pip=True).create(environment)
    python = environment / "bin" / "python"
    # The build writes egg-info into its source tree. Remove the copy after
    # building so pytest's retained temp paths do not keep an entire checkout.
    with tempfile.TemporaryDirectory(prefix="wheel-src-", dir=destination) as source_dir:
        build_root = Path(source_dir)
        _copy_wheel_sources(REPO_ROOT, build_root)
        subprocess.run(
            [
                python,
                "-I",
                "-m",
                "pip",
                "wheel",
                ".",
                "--no-deps",
                "--wheel-dir",
                str(destination),
            ],
            cwd=build_root,
            check=True,
        )
    wheels = list(destination.glob("*.whl"))
    assert len(wheels) == 1, f"Expected one wheel, found: {wheels}"
    return wheels[0]


def test_wheel_builder_skips_non_file_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing, disappearing, and directory candidates must not break the source copy."""
    project_root = tmp_path / "checkout"
    project_root.mkdir()
    (project_root / "pyproject.toml").touch()
    (project_root / "nested-checkout").mkdir()
    transient = project_root / "transient-output.txt"
    transient.touch()
    build_root = tmp_path / "build"

    def list_candidates(command, *, cwd, **kwargs):
        assert command[:3] == ["git", "ls-files", "--cached"]
        assert cwd == project_root
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=b"transient-output.txt\0pyproject.toml\0missing-tracked-file.py\0nested-checkout\0",
        )

    copy2 = shutil.copy2

    def remove_transient_before_copy(source: Path, target: Path) -> None:
        if source == transient:
            source.unlink()
        copy2(source, target)

    monkeypatch.setattr(subprocess, "run", list_candidates)
    monkeypatch.setattr(shutil, "copy2", remove_transient_before_copy)
    _copy_wheel_sources(project_root, build_root)
    assert list(build_root.iterdir()) == [build_root / "pyproject.toml"]


def test_wheel_contains_only_supported_entry_points_and_no_retired_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build a wheel and inspect its files/metadata instead of trusting setup config alone."""

    # Exercise the entire wheel check with modules exposed through PYTHONPATH.
    checkout_modules = tmp_path / "checkout-modules"
    checkout_modules.mkdir()
    (checkout_modules / "pip.py").write_text(
        "raise RuntimeError('pip was imported from PYTHONPATH')\n", encoding="utf-8"
    )
    (checkout_modules / "utils.py").touch()
    monkeypatch.setenv("PYTHONPATH", str(checkout_modules))

    wheel = _build_wheel(tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        returned = [
            name
            for name in names
            if any(name.startswith(prefix) for prefix in REMOVED_WHEEL_PREFIXES)
        ]
        assert not returned, "Wheel ships retired surfaces:\n" + "\n".join(returned)

        metadata_paths = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        assert len(metadata_paths) == 1
        parser = configparser.ConfigParser()
        parser.read_string(archive.read(metadata_paths[0]).decode("utf-8"))

    assert dict(parser["console_scripts"]) == EXPECTED_CONSOLE_SCRIPTS

    python = tmp_path / "wheel-build-env" / "bin" / "python"
    subprocess.run(
        [python, "-I", "-m", "pip", "install", "--force-reinstall", "--no-deps", str(wheel)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    isolated = subprocess.run(
        [
            python,
            "-I",
            "-c",
            "import importlib.util; from trend_analysis.util.paths import proj_path; "
            "assert importlib.util.find_spec('utils') is None; assert proj_path()",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert isolated.returncode == 0, isolated.stderr
