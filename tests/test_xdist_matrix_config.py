"""Guard the loadgroup matrix's repository-owned pytest-xdist pin."""

import tomllib
from pathlib import Path

import yaml


def test_loadgroup_matrix_uses_project_xdist_pin():
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/pr-00-gate.yml").read_text())
    job = workflow["jobs"]["xdist-loadgroup-matrix"]
    step = next(step for step in job["steps"] if step["name"].startswith("Install project"))
    project = tomllib.loads((root / "pyproject.toml").read_text())
    dev = project["project"]["optional-dependencies"]["dev"]

    assert job["strategy"]["matrix"]["pytest-version"] == ["9.1.1", "9.2.0"]
    assert any(requirement.startswith("pytest-xdist==") for requirement in dev)
    assert 'pip install -e ".[dev,app]"' in step["run"]
    assert "pytest==${{ matrix.pytest-version }}" in step["run"]
    assert (
        "pytest-xdist" not in step["run"]
    ), "the install step overrides the declared xdist dependency"
