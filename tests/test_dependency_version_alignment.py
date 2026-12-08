"""Ensure the Linux runtime lock satisfies the declarations in pyproject.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def test_all_pyproject_dependencies_are_in_lock() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    versions = {
        canonicalize_name(name): version
        for line in Path("requirements.lock").read_text(encoding="utf-8").splitlines()
        if (entry := line.strip()) and not entry.startswith(("#", "--")) and "==" in entry
        for name, version in [entry.split("==", 1)]
    }
    failures = []
    groups = {"runtime": project["dependencies"], **project["optional-dependencies"]}
    for group, entries in groups.items():
        for entry in entries:
            requirement = Requirement(entry)
            # The compiled file intentionally excludes this repo's VCS-only test kit.
            if requirement.url:
                continue
            locked = versions.get(canonicalize_name(requirement.name))
            if locked is None:
                failures.append(f"{group}: {entry} is missing")
            elif not requirement.specifier.contains(locked):
                failures.append(f"{group}: {entry} does not allow locked {locked}")

    assert not failures, "requirements.lock disagrees with pyproject.toml:\n" + "\n".join(failures)
