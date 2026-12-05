from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from trend_analysis.monte_carlo.scenario import MonteCarloScenario
from trend_analysis.util.paths import proj_path, repo_root

__all__ = [
    "MonteCarloScenario",
    "ScenarioRegistryEntry",
    "ScenarioRegistryMetadata",
    "get_scenario_path",
    "list_registry_metadata",
    "list_scenarios",
    "load_scenario",
    "load_scenario_for_registry_entry",
    "load_scenario_from_path",
]

_REGISTRY_PATH = proj_path("config", "scenarios", "monte_carlo", "index.yml")
_PACKAGED_REGISTRY_PATH = Path(
    str(files("trend_analysis").joinpath("preset_data", "monte_carlo", "index.yml"))
)
_SUPPORTED_SUFFIXES = (".yml", ".yaml")
_MISSING = object()


@dataclass(frozen=True)
class ScenarioRegistryMetadata:
    name: str
    path_spec: str
    description: str | None
    tags: tuple[str, ...]


@dataclass(frozen=True)
class ScenarioRegistryEntry:
    name: str
    path: Path
    description: str | None
    tags: tuple[str, ...]


def _ensure_mapping(value: object, *, label: str) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return value
    raise ValueError(f"{label} must be a mapping")


def normalize_return_model(value: object) -> dict[str, Any]:
    """Normalize published return-model forms without silently dropping settings."""
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError("return_model must be a mapping")
    aliases = {
        "bootstrap": "stationary_bootstrap",
        "stationary_bootstrap": "stationary_bootstrap",
        "regime_bootstrap": "regime_bootstrap",
        "regime_conditioned": "regime_bootstrap",
        "regime_conditioned_bootstrap": "regime_bootstrap",
    }
    raw_kind = value.get("kind", "stationary_bootstrap")
    if not isinstance(raw_kind, str) or raw_kind.strip().lower() not in aliases:
        raise ValueError(f"return_model.kind unsupported: {raw_kind!r}")
    kind = aliases[raw_kind.strip().lower()]
    common = {"mean_block_len", "block_size", "calibration_window"}
    regime_fields = {"regime_proxy_column", "threshold_percentile", "lookback"}
    parameters = common | regime_fields
    unknown = set(value) - parameters - {"kind", "params", "regime"}
    if unknown:
        raise ValueError(f"return_model has unknown settings: {sorted(map(str, unknown))}")
    nested = value.get("params", {})
    if not isinstance(nested, Mapping):
        raise ValueError("return_model.params must be a mapping")
    unknown = set(nested) - parameters
    if unknown:
        raise ValueError(f"return_model.params has unknown settings: {sorted(map(str, unknown))}")
    params: dict[str, Any] = {}

    def add(key: str, item: Any) -> None:
        key = "mean_block_len" if key == "block_size" else key
        if key in params:
            raise ValueError(f"return_model.{key} specified in multiple locations or aliases")
        params[key] = item

    for source in (nested, {k: v for k, v in value.items() if k in parameters}):
        for key, item in source.items():
            add(key, item)
    if "regime" in value:
        regime = value["regime"]
        if not isinstance(regime, Mapping):
            raise ValueError("return_model.regime must be a mapping")
        unknown = set(regime) - {
            "enabled",
            "kind",
            "proxy_column",
            "threshold_percentile",
            "lookback",
        }
        if unknown:
            raise ValueError(
                f"return_model.regime has unknown settings: {sorted(map(str, unknown))}"
            )
        if not isinstance(regime.get("enabled", True), bool):
            raise ValueError("return_model.regime.enabled must be boolean")
        if regime.get("kind", "proxy_vol_threshold") != "proxy_vol_threshold":
            raise ValueError("return_model.regime.kind must be proxy_vol_threshold")
        if regime.get("enabled", True) is not (kind == "regime_bootstrap"):
            raise ValueError("return_model.kind conflicts with regime.enabled")
        if regime.get("enabled", True):
            for key in ("proxy_column", "threshold_percentile", "lookback"):
                if key in regime:
                    add("regime_proxy_column" if key == "proxy_column" else key, regime[key])
    if kind == "stationary_bootstrap" and regime_fields.intersection(params):
        raise ValueError("return_model stationary_bootstrap does not accept regime parameters")
    return {"kind": kind, "params": params}


def _resolve_registry_path(registry_path: Path | None) -> Path:
    resolved = registry_path or (
        _REGISTRY_PATH if _REGISTRY_PATH.exists() else _PACKAGED_REGISTRY_PATH
    )
    return resolved.resolve()


def _registry_label(registry_path: Path | None) -> str:
    resolved = _resolve_registry_path(registry_path)
    try:
        return str(resolved.relative_to(repo_root()))
    except ValueError:
        return resolved.name or str(resolved)


def _load_yaml(path: Path) -> Mapping[str, object]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"Scenario config '{path}' is empty")
    return _ensure_mapping(raw, label=f"Scenario config '{path}'")


def _load_strategy_pack(path: Path) -> list[object]:
    payload = _load_yaml(path)
    strategies = payload.get("strategies")
    if strategies is not None:
        if not isinstance(strategies, list):
            raise ValueError(f"Strategy pack '{path}' must define 'strategies' as a list")
        return strategies

    curated = payload.get("curated")
    if curated is None:
        raise ValueError(f"Strategy pack '{path}' must define 'strategies' or 'curated'")
    if not isinstance(curated, list):
        raise ValueError(f"Strategy pack '{path}' must define 'curated' as a list")
    return curated


def _coerce_tags(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = list(value)
    else:
        return ()
    cleaned: list[str] = []
    for tag in values:
        if tag is None:
            continue
        label = str(tag).strip().lower()
        if label:
            cleaned.append(label)
    return tuple(cleaned)


def _optional_mapping(
    raw: Mapping[str, object], *, key: str, scenario_name: str
) -> Mapping[str, object] | None:
    if key not in raw:
        return None
    value = raw.get(key)
    if value is None:
        return None
    return _ensure_mapping(value, label=f"Scenario '{scenario_name}' config '{key}'")


def _load_registry_metadata(
    registry_path: Path | None = None,
) -> tuple[Path, list[ScenarioRegistryMetadata]]:
    path = _resolve_registry_path(registry_path)
    if not path.exists():
        registry_label = _registry_label(registry_path)
        raise FileNotFoundError(f"Scenario registry '{registry_label}' does not exist")
    raw = _load_yaml(path)
    entries = raw.get("scenarios")
    if not isinstance(entries, list):
        raise ValueError("Scenario registry must define 'scenarios' as a list")

    scenarios: list[ScenarioRegistryMetadata] = []
    seen_names: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Scenario registry entries must be mappings")
        name = str(entry.get("name") or "").strip()
        if not name:
            raise ValueError("Scenario registry entry missing 'name'")
        if name in seen_names:
            raise ValueError(f"Scenario registry entry '{name}' is duplicated")
        path_value = entry.get("path")
        if not path_value:
            raise ValueError(f"Scenario registry entry '{name}' missing 'path'")
        scenarios.append(
            ScenarioRegistryMetadata(
                name=name,
                path_spec=str(path_value),
                description=str(entry.get("description") or "") or None,
                tags=_coerce_tags(entry.get("tags")),
            )
        )
        seen_names.add(name)

    return path, scenarios


def _load_registry(registry_path: Path | None = None) -> list[ScenarioRegistryEntry]:
    index_path, metadata = _load_registry_metadata(registry_path)
    scenarios: list[ScenarioRegistryEntry] = []
    for entry in metadata:
        resolved_path = _resolve_path(
            entry.path_spec,
            base_dir=index_path.parent,
            search_dirs=[proj_path()],
        )
        scenarios.append(
            ScenarioRegistryEntry(
                name=entry.name,
                path=resolved_path,
                description=entry.description,
                tags=entry.tags,
            )
        )
    return scenarios


def _filter_registry_metadata_by_tags(
    metadata: Sequence[ScenarioRegistryMetadata],
    tags: Iterable[str] | None,
) -> list[ScenarioRegistryMetadata]:
    if not tags:
        return list(metadata)
    tag_set = {str(tag).strip().lower() for tag in tags if str(tag).strip()}
    if not tag_set:
        return list(metadata)
    filtered = [entry for entry in metadata if _matches_any_tag(entry.tags, tag_set)]
    return sorted(filtered, key=lambda item: item.path_spec.casefold())


def list_registry_metadata(
    *, tags: Iterable[str] | None = None, registry_path: Path | None = None
) -> list[ScenarioRegistryMetadata]:
    """Return registry entries without resolving scenario file paths."""

    _, metadata = _load_registry_metadata(registry_path)
    return _filter_registry_metadata_by_tags(metadata, tags)


def no_matching_registry_tags_message(
    tag_set: set[str], *, registry_path: Path | None = None
) -> str:
    registry_label = _registry_label(registry_path)
    tag_labels = ", ".join(sorted(tag_set))
    return f"No matching scenarios found for tags [{tag_labels}] in registry '{registry_label}'"


def load_scenario_for_registry_entry(
    entry: ScenarioRegistryMetadata,
    *,
    registry_path: Path | None = None,
) -> MonteCarloScenario:
    """Resolve a registry entry path and validate using the registry name."""

    index_path = _resolve_registry_path(registry_path)
    resolved_path = _resolve_path(
        entry.path_spec,
        base_dir=index_path.parent,
        search_dirs=[proj_path()],
    )
    raw = _load_yaml(resolved_path)
    return _parse_scenario(entry.name, raw, source_path=resolved_path)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_path(value: str, *, base_dir: Path, search_dirs: Sequence[Path] | None = None) -> Path:
    raw = Path(value).expanduser()
    candidates: list[Path]
    if raw.is_absolute():
        candidates = [raw]
    else:
        candidates = [
            (base_dir / raw).resolve(),
            (base_dir.parent / raw).resolve(),
        ]
        if search_dirs:
            candidates.extend((Path(root) / raw).resolve() for root in search_dirs)
    for candidate in candidates:
        if candidate.exists():
            if candidate.is_dir():
                raise IsADirectoryError(f"Path '{candidate}' must be a file")
            if candidate.suffix not in _SUPPORTED_SUFFIXES:
                allowed = ", ".join(_SUPPORTED_SUFFIXES)
                raise ValueError(f"Scenario config '{candidate}' must use one of: {allowed}")
            return candidate
    raise FileNotFoundError(
        f"Could not locate '{value}'. Checked: {', '.join(str(c) for c in candidates)}"
    )


def _resolve_base_config(value: str, *, source_path: Path) -> Path:
    raw = Path(value).expanduser()
    allowed_roots = [
        source_path.parent.resolve(),
        proj_path().resolve(),
    ]

    candidates: list[Path] = []
    if raw.is_absolute():
        candidate = raw.resolve()
        if not any(_is_within(candidate, root) for root in allowed_roots):
            allowed = ", ".join(str(root) for root in allowed_roots)
            raise ValueError(f"base_config must resolve under: {allowed}")
        candidates = [candidate]
    else:
        candidates = [(root / raw).resolve() for root in allowed_roots]

    for candidate in candidates:
        if candidate.exists():
            if candidate.is_dir():
                raise IsADirectoryError(f"Path '{candidate}' must be a file")
            return candidate

    raise FileNotFoundError(
        f"Could not locate base_config '{value}'. Checked: {', '.join(str(c) for c in candidates)}"
    )


def _resolve_strategy_pack(value: str, *, source_path: Path) -> Path:
    raw = Path(value).expanduser()
    allowed_roots = [
        source_path.parent.resolve(),
        proj_path().resolve(),
    ]

    candidates: list[Path] = []
    if raw.is_absolute():
        candidate = raw.resolve()
        if not any(_is_within(candidate, root) for root in allowed_roots):
            allowed = ", ".join(str(root) for root in allowed_roots)
            raise ValueError(f"strategy_set.curated_pack must resolve under: {allowed}")
        candidates = [candidate]
    else:
        candidates = [(root / raw).resolve() for root in allowed_roots]

    for candidate in candidates:
        if candidate.exists():
            if candidate.is_dir():
                raise IsADirectoryError(f"Path '{candidate}' must be a file")
            if candidate.suffix not in _SUPPORTED_SUFFIXES:
                allowed = ", ".join(_SUPPORTED_SUFFIXES)
                raise ValueError(f"Strategy pack '{candidate}' must use one of: {allowed}")
            return candidate

    raise FileNotFoundError(
        f"Could not locate strategy_set.curated_pack '{value}'. Checked: {', '.join(str(c) for c in candidates)}"
    )


def _matches_any_tag(entry_tags: Iterable[str], tag_set: set[str]) -> bool:
    return bool({tag.lower() for tag in entry_tags}.intersection(tag_set))


def list_scenarios(
    *, tags: Iterable[str] | None = None, registry_path: Path | None = None
) -> list[ScenarioRegistryEntry]:
    """Return registered Monte Carlo scenarios.

    Parameters
    ----------
    tags:
        Optional tag filter. When provided, only scenarios that share at least
        one tag (logical OR) are returned.
    registry_path:
        Optional override for the registry location (useful in tests).
    """

    scenarios = _load_registry(registry_path)
    if not tags:
        return scenarios
    tag_set = {str(tag).strip().lower() for tag in tags if str(tag).strip()}
    if not tag_set:
        return scenarios
    filtered: list[ScenarioRegistryEntry] = []
    for entry in scenarios:
        if _matches_any_tag(entry.tags, tag_set):
            filtered.append(entry)
    return sorted(filtered, key=lambda item: str(item.path).casefold())


def _format_missing(
    name: str,
    scenarios: Sequence[ScenarioRegistryEntry],
    *,
    registry_label: str,
) -> str:
    available = ", ".join(sorted(entry.name for entry in scenarios))
    if available:
        return f"Unknown scenario '{name}' in registry '{registry_label}'. Available: {available}"
    return f"Unknown scenario '{name}' in registry '{registry_label}'. No scenarios registered."


def get_scenario_path(
    name: str | None = None,
    *,
    tags: Iterable[str] | None = None,
    registry_path: Path | None = None,
) -> Path | list[Path]:
    """Return the resolved path(s) for a scenario name or tag filter."""

    normalized = (name or "").strip()
    if normalized:
        scenarios = _load_registry(registry_path)
        registry_label = _registry_label(registry_path)
        for entry in scenarios:
            if entry.name == normalized:
                return entry.path
        raise ValueError(_format_missing(normalized, scenarios, registry_label=registry_label))

    tag_set = {str(tag).strip().lower() for tag in tags or () if str(tag).strip()}
    if not tag_set:
        raise ValueError("Scenario name is required")

    scenarios = list_scenarios(tags=tag_set, registry_path=registry_path)
    if not scenarios:
        raise ValueError(no_matching_registry_tags_message(tag_set, registry_path=registry_path))
    return [entry.path for entry in scenarios]


def _extract_scenario_metadata(
    name: str, raw: Mapping[str, object], *, source_path: Path
) -> tuple[str, str | None, str | None]:
    scenario_block = raw.get("scenario")
    scenario_map: Mapping[str, object] | None = None
    if "scenario" in raw and scenario_block is None:
        raise ValueError("Scenario config 'scenario' must be a mapping (null provided)")
    if scenario_block is not None:
        scenario_map = _ensure_mapping(scenario_block, label="Scenario config 'scenario'")

    top_level = {
        "name": raw.get("name"),
        "description": raw.get("description"),
        "version": raw.get("version"),
    }

    if scenario_map is None:
        merged = dict(top_level)
    else:
        merged = dict(scenario_map)
        for key, value in top_level.items():
            if value is None:
                continue
            if key in merged and merged.get(key) not in (None, ""):
                if str(merged[key]).strip() != str(value).strip():
                    raise ValueError(
                        f"Scenario config has conflicting '{key}' values between scenario block "
                        f"and top-level in '{source_path}'"
                    )
                continue
            merged[key] = value

    scenario_name = str(merged.get("name") or "").strip()
    if not scenario_name:
        raise ValueError("Scenario config must define scenario.name")
    if scenario_name != name:
        raise ValueError(f"Scenario name mismatch: registry '{name}' vs config '{scenario_name}'")

    description_value = merged.get("description")
    description = str(description_value) if description_value is not None else None

    version_value = merged.get("version")
    version = None
    if version_value is not None:
        version = str(version_value).strip()
        if not version:
            raise ValueError("Scenario config must define scenario.version as a non-empty string")

    return scenario_name, description, version


def _parse_scenario(
    name: str, raw: Mapping[str, object], *, source_path: Path
) -> MonteCarloScenario:
    scenario_name, description, version = _extract_scenario_metadata(
        name, raw, source_path=source_path
    )
    scenario_block = raw.get("scenario")
    scenario_map: Mapping[str, object] | None = None
    if scenario_block is not None:
        scenario_map = _ensure_mapping(scenario_block, label="Scenario config 'scenario'")

    def _from_top_or_scenario(key: str) -> object:
        top_has = key in raw
        scenario_value: object | None = None
        scenario_has = False
        if scenario_map is not None and key in scenario_map:
            scenario_value = scenario_map.get(key)
            scenario_has = True
        if top_has and scenario_has and raw.get(key) != scenario_value:
            raise ValueError(
                f"Scenario config has conflicting '{key}' values between scenario block "
                f"and top-level in '{source_path}'"
            )
        if top_has:
            return raw.get(key)
        if scenario_has:
            return scenario_value
        return _MISSING

    base_config_value = raw.get("base_config")
    if not base_config_value:
        raise ValueError("Scenario config must define base_config")
    base_config = _resolve_base_config(str(base_config_value), source_path=source_path)

    monte_carlo_present = "monte_carlo" in raw
    monte_carlo = raw.get("monte_carlo")
    if monte_carlo_present and monte_carlo is None:
        raise ValueError("Scenario config 'monte_carlo' must be a mapping (null provided)")
    if monte_carlo is None:
        raise ValueError("Scenario config must define monte_carlo")
    monte_carlo_map = _ensure_mapping(monte_carlo, label="Scenario config 'monte_carlo'")

    strategy_set = None
    if "strategy_set" in raw and raw.get("strategy_set") is not None:
        strategy_set = _ensure_mapping(
            raw.get("strategy_set"), label="Scenario config 'strategy_set'"
        )
        if "curated_pack" in strategy_set:
            pack_value = strategy_set.get("curated_pack")
            if not pack_value:
                raise ValueError("strategy_set.curated_pack must be a non-empty string")
            pack_path = _resolve_strategy_pack(str(pack_value), source_path=source_path)
            curated_pack = _load_strategy_pack(pack_path)
            merged = dict(strategy_set)
            merged.pop("curated_pack", None)
            if "curated" not in merged:
                merged["curated"] = curated_pack
            else:
                curated_inline = merged.get("curated")
                if curated_inline is None:
                    raise ValueError("strategy_set.curated must be a list (null provided)")
                if not isinstance(curated_inline, list):
                    raise ValueError("strategy_set.curated must be a list")
                merged["curated"] = [*curated_pack, *curated_inline]
            strategy_set = merged

    outputs = None
    if "outputs" in raw and raw.get("outputs") is not None:
        outputs = _ensure_mapping(raw.get("outputs"), label="Scenario config 'outputs'")

    costs = None
    costs_value = _from_top_or_scenario("costs")
    if costs_value is not _MISSING and costs_value is not None:
        costs = _ensure_mapping(costs_value, label="Scenario config 'costs'")

    enable_fold_runs = raw.get("enable_fold_runs", _MISSING)

    scenario_kwargs: dict[str, Any] = {
        "name": scenario_name,
        "description": description,
        "version": version,
        "base_config": base_config,
        "monte_carlo": monte_carlo_map,
        "strategy_set": strategy_set,
        "outputs": outputs,
        "costs": costs,
        "path": source_path,
        "raw": raw,
    }
    if enable_fold_runs is not _MISSING:
        scenario_kwargs["enable_fold_runs"] = enable_fold_runs

    folds_raw = dict(raw)
    folds_source = _from_top_or_scenario("folds")
    if folds_source is not _MISSING:
        folds_raw["folds"] = folds_source
    folds_value = _optional_mapping(folds_raw, key="folds", scenario_name=scenario_name)
    if folds_value is not None:
        scenario_kwargs["folds"] = folds_value

    return_model_raw = dict(raw)
    return_model_source = _from_top_or_scenario("return_model")
    if return_model_source is not _MISSING:
        return_model_raw["return_model"] = return_model_source
    return_model_value = _optional_mapping(
        return_model_raw, key="return_model", scenario_name=scenario_name
    )
    if return_model_value is not None:
        scenario_kwargs["return_model"] = normalize_return_model(return_model_value)

    return MonteCarloScenario(**scenario_kwargs)


def load_scenario(name: str, *, registry_path: Path | None = None) -> MonteCarloScenario:
    """Load and validate a scenario definition by name."""

    normalized = name.strip()
    if not normalized:
        raise ValueError("Scenario name is required")
    scenarios = _load_registry(registry_path)
    registry_label = _registry_label(registry_path)
    entry = next((item for item in scenarios if item.name == normalized), None)
    if entry is None:
        raise ValueError(_format_missing(normalized, scenarios, registry_label=registry_label))

    raw = _load_yaml(entry.path)
    return _parse_scenario(normalized, raw, source_path=entry.path)


def load_scenario_from_path(path: Path | str) -> MonteCarloScenario:
    """Load and validate a scenario definition from a direct file path."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Scenario config '{resolved}' does not exist")
    if resolved.is_dir():
        raise IsADirectoryError(f"Scenario config '{resolved}' must be a file")
    if resolved.suffix not in _SUPPORTED_SUFFIXES:
        allowed = ", ".join(_SUPPORTED_SUFFIXES)
        raise ValueError(f"Scenario config '{resolved}' must use one of: {allowed}")

    raw = _load_yaml(resolved)
    scenario_block = raw.get("scenario")
    name_value = None
    if scenario_block is not None:
        if not isinstance(scenario_block, Mapping):
            raise ValueError("Scenario config 'scenario' must be a mapping")
        name_value = scenario_block.get("name")
    if name_value is None:
        name_value = raw.get("name")
    name = str(name_value or "").strip()
    if not name:
        raise ValueError("Scenario config must define scenario.name")

    return _parse_scenario(name, raw, source_path=resolved)
