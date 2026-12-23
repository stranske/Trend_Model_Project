"""Test that xdist matrix configuration is correct and doesn't have literal overrides.

This test verifies that:
1. The workflow matrix tests both pytest versions (9.1.1 and 9.2.0)
2. pytest-xdist==3.8.0 is installed as part of the matrix, not as a separate literal override
3. The dev dependencies include pytest-xdist so no separate install is needed
"""

from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOW_PATH = _ROOT / ".github" / "workflows" / "pr-00-gate.yml"
_PYPROJECT_PATH = _ROOT / "pyproject.toml"


def test_xdist_matrix_includes_both_pytest_versions():
    """Verify the matrix includes pytest 9.1.1 and 9.2.0."""
    content = _WORKFLOW_PATH.read_text()
    # Find the matrix definition
    matrix_pattern = r"pytest-version:\s*\[(.*?)\]"
    match = re.search(matrix_pattern, content, re.DOTALL)
    assert match is not None, "Could not find pytest-version matrix in workflow"

    versions_str = match.group(1)
    # Parse the versions (could be multiline)
    versions = re.findall(r'"([^"]+)"', versions_str)
    assert "9.1.1" in versions, f"pytest 9.1.1 not found in matrix: {versions}"
    assert "9.2.0" in versions, f"pytest 9.2.0 not found in matrix: {versions}"


def test_xdist_no_literal_override_after_matrix_pytest_install():
    """Verify there's no separate literal pytest-xdist install after matrix pytest.

    The xdist matrix should install pytest and pytest-xdist together in one command,
    not install pytest first and then pytest-xdist separately as a literal override.
    """
    content = _WORKFLOW_PATH.read_text()

    # Find the xdist matrix job's install step
    # Look for the pattern where pytest matrix is installed
    xdist_job_pattern = r"xdist-loadgroup-matrix:.*?run:\s*\|\s*(.*?)(?=\n\s+\- name:|\n\s*$)"
    match = re.search(xdist_job_pattern, content, re.DOTALL)
    assert match is not None, "Could not find xdist-loadgroup-matrix install step"

    install_commands = match.group(1)

    # Check that there's NO separate "python -m pip install pytest-xdist" command
    # after the matrix pytest install
    lines = [line.strip() for line in install_commands.split("\n") if line.strip()]

    found_matrix_install = False
    found_separate_xdist = False

    for line in lines:
        if "pytest==${{ matrix.pytest-version }}" in line:
            found_matrix_install = True
            # Check if pytest-xdist is installed in the same command
            if "pytest-xdist" in line:
                # This is the correct pattern - both installed together
                pass
        elif found_matrix_install and "pytest-xdist" in line and "pip install" in line:
            found_separate_xdist = True
            break

    assert not found_separate_xdist, (
        "Found separate literal override for pytest-xdist after matrix pytest install. "
        "pytest-xdist should be installed together with pytest in the matrix install command."
    )


def test_dev_dependencies_include_pytest_xdist():
    """Verify that dev dependencies in pyproject.toml include pytest-xdist==3.8.0."""
    content = _PYPROJECT_PATH.read_text()

    # Find dev dependencies
    dev_deps_pattern = r"dev\s*=\s*\[(.*?)\]"
    match = re.search(dev_deps_pattern, content, re.DOTALL)
    assert match is not None, "Could not find dev dependencies in pyproject.toml"

    deps_str = match.group(1)
    # Check for pytest-xdist
    assert "pytest-xdist" in deps_str, "pytest-xdist not found in dev dependencies"
    assert "3.8.0" in deps_str, "pytest-xdist version 3.8.0 not found in dev dependencies"


def test_xdist_matrix_installs_both_together():
    """Verify that pytest and pytest-xdist are installed together in the matrix step.

    This test ensures they are on the SAME pip install command line, not separate lines.
    """
    content = _WORKFLOW_PATH.read_text()

    # Find the install step for xdist matrix
    # Look for lines in the install step
    xdist_job_start = content.find("xdist-loadgroup-matrix:")
    assert xdist_job_start >= 0, "xdist-loadgroup-matrix job not found"

    # Get the install commands section
    install_start = content.find("pip install", xdist_job_start)
    assert install_start >= 0, "Could not find pip install in xdist matrix job"

    # Find the next command or end of the run block
    next_section = content.find("\n      - name:", install_start)
    if next_section == -1:
        install_section = content[install_start:]
    else:
        install_section = content[install_start:next_section]

    # Check that there's a line with both pytest matrix version AND pytest-xdist
    lines = install_section.split("\n")
    found_combined = False
    for line in lines:
        if "pytest==${{ matrix.pytest-version }}" in line and "pytest-xdist" in line:
            found_combined = True
            break

    assert found_combined, (
        "pytest and pytest-xdist should be installed in the same pip install command. "
        "Found separate install commands instead."
    )


def test_no_standalone_pytest_xdist_install_in_matrix():
    """Verify there's no standalone pytest-xdist install in the xdist matrix job.

    This is the focused regression test for issue #6352.
    """
    content = _WORKFLOW_PATH.read_text()

    # Extract the xdist-loadgroup-matrix job
    # Find the job start
    job_start = content.find("xdist-loadgroup-matrix:")
    assert job_start >= 0, "xdist-loadgroup-matrix job not found"

    # Find the next job or end of file
    next_job = content.find(r"\n  \w+- ", job_start + 1)  # Next top-level job
    if next_job == -1:
        job_content = content[job_start:]
    else:
        job_content = content[job_start:next_job]

    # Check for standalone pytest-xdist install
    # A standalone install would be a separate pip install command for just pytest-xdist
    standalone_pattern = r'^\s+- (python -m )?pip install.*"pytest-xdist'

    for line in job_content.split("\n"):
        # Skip the matrix install line (which should include both)
        if "matrix.pytest-version" in line:
            continue
        if re.match(standalone_pattern, line, re.MULTILINE):
            raise AssertionError(
                f"Found standalone pytest-xdist install that should be removed: {line.strip()}"
            )
