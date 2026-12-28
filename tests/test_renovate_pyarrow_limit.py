"""Keep Renovate's pyarrow limit only while the pinned Streamlit needs it."""

from __future__ import annotations

import json
from importlib.metadata import requires
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def test_pyarrow_limit_is_still_needed_by_streamlit() -> None:
    rules = json.loads((ROOT / ".github" / "renovate.json").read_text(encoding="utf-8"))[
        "packageRules"
    ]
    limits = [
        rule["allowedVersions"]
        for rule in rules
        if rule.get("matchPackageNames") == ["pyarrow"] and "allowedVersions" in rule
    ]
    assert limits == ["<27"]

    pyarrow = next(
        requirement
        for requirement in map(Requirement, requires("streamlit") or [])
        if requirement.name == "pyarrow"
    )
    assert not pyarrow.specifier.contains("27.0.0"), (
        "Streamlit now accepts pyarrow 27: delete the pyarrow allowedVersions rule in "
        ".github/renovate.json and this test"
    )
