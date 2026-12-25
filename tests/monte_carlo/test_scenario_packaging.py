"""Packaging parity checks between packaged presets and config/scenarios."""

from __future__ import annotations

from pathlib import Path

import yaml

from trend_analysis.util.paths import proj_path

_YAML_SUFFIXES = {".yml", ".yaml"}


def _shared_scenario_paths(preset_root: Path, config_root: Path) -> list[Path]:
    shared: list[Path] = []
    for packaged_path in sorted(preset_root.rglob("*")):
        if not packaged_path.is_file() or packaged_path.suffix.lower() not in _YAML_SUFFIXES:
            continue
        rel_path = packaged_path.relative_to(preset_root)
        if (config_root / rel_path).is_file():
            shared.append(rel_path)
    return shared


def test_packaged_scenarios_match_config_tree() -> None:
    preset_root = proj_path("src", "trend_analysis", "preset_data")
    config_root = proj_path("config", "scenarios")

    shared_paths = _shared_scenario_paths(preset_root, config_root)
    assert Path("example_scenario.yml") in shared_paths
    assert len(shared_paths) > 1

    packaged_index = yaml.safe_load(
        (preset_root / "monte_carlo" / "index.yml").read_text(encoding="utf-8")
    )
    assert isinstance(packaged_index, dict)
    for entry in packaged_index.get("scenarios", []):
        resolved = (preset_root / "monte_carlo" / entry["path"]).resolve()
        rel_path = resolved.relative_to(preset_root.resolve())
        assert rel_path in shared_paths, (
            f"Registered packaged scenario '{entry['name']}' ({rel_path}) "
            f"is missing from {config_root}"
        )

    for rel_path in shared_paths:
        packaged_data = yaml.safe_load((preset_root / rel_path).read_text(encoding="utf-8"))
        config_data = yaml.safe_load((config_root / rel_path).read_text(encoding="utf-8"))
        assert isinstance(packaged_data, dict), f"Packaged {rel_path} must be a YAML mapping"
        assert isinstance(config_data, dict), f"Config {rel_path} must be a YAML mapping"
        assert set(packaged_data.keys()) == set(config_data.keys()), (
            f"Top-level keys differ for {rel_path}: "
            f"packaged={sorted(packaged_data.keys())} vs config={sorted(config_data.keys())}"
        )
        assert (
            packaged_data == config_data
        ), f"Packaged scenario {rel_path} differs from config/scenarios/{rel_path}"
