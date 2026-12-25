"""Registry of named TrendSpec presets shared across CLI and Streamlit UI."""

from __future__ import annotations

import logging
import math
import os
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, MutableMapping

import yaml

from .signals import TrendSpec, trend_spec_from_mapping

LOGGER = logging.getLogger(__name__)

_DEFAULT_PRESETS_DIR = Path(__file__).resolve().parents[2] / "config" / "presets"
_BUNDLED_PRESETS_DIR = Path(__file__).with_name("preset_data")
PRESETS_DIR = _DEFAULT_PRESETS_DIR

_DEFAULT_VOL_ADJUST: Mapping[str, Any] = MappingProxyType(
    {
        "enabled": True,
        "target_vol": 0.3,
        "window": MappingProxyType({"length": 55}),
    }
)

# Signal windows in presets count monthly periods; daily warm-ups are
# converted with this many trading days per month.
TRADING_DAYS_PER_MONTH = 21

_DEFAULT_TREND_SPEC = TrendSpec()
_DEFAULT_SPEC_WINDOW = _DEFAULT_TREND_SPEC.window
_DEFAULT_SPEC_VOL_ADJUST = _DEFAULT_TREND_SPEC.vol_adjust

# Metric aliases exposed for UI components and pipeline wiring.
UI_METRIC_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "sharpe_ratio": "sharpe",
        "sharpe": "sharpe",
        "return_ann": "return_ann",
        "annual_return": "return_ann",
        "max_drawdown": "drawdown",
        "drawdown": "drawdown",
        "volatility": "vol",
        "vol": "vol",
    }
)

PIPELINE_METRIC_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "sharpe": "Sharpe",
        "return_ann": "AnnualReturn",
        "drawdown": "MaxDrawdown",
        "max_drawdown": "MaxDrawdown",
        "vol": "Volatility",
        "volatility": "Volatility",
    }
)


def _freeze_mapping(data: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return an immutable view over ``data`` suitable for storage on
    presets."""

    return MappingProxyType({k: data[k] for k in data})


def _normalise_metric_weights(raw: Mapping[str, Any]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for key, value in raw.items():
        alias = normalise_metric_key(str(key))
        if alias is None:
            continue
        try:
            weight = float(value)
        except (TypeError, ValueError):
            continue
        weights[alias] = weight
    return weights


def _coerce_int(value: Any, default: int, minimum: int = 1) -> int:
    try:
        coerced = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(coerced, minimum)


def _coerce_optional_int(value: Any | None, minimum: int = 1) -> int | None:
    if value is None:
        return None
    try:
        coerced = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if coerced < minimum:
        return None
    return coerced


def _coerce_optional_float(value: Any | None, minimum: float = 0.0) -> float | None:
    if value is None:
        return None
    try:
        coerced = float(value)
    except (TypeError, ValueError):
        return None
    if coerced < minimum:
        return None
    return coerced


def _monthly_min_periods(config: Mapping[str, Any], min_periods: int | None) -> int | None:
    """Return ``min_periods`` expressed in the monthly periods the pipeline uses.

    The pipeline resamples every input to month-end before computing signals,
    so a preset's signal warm-up counts months.  A warm-up longer than the
    preset's own ``lookback_periods`` (also months) can only be a trading-day
    count carried over from a daily configuration: applied to monthly panels it
    silently blocks every signal, and with it every fund weight, until that many
    months of history exist.  Such values are converted to months.
    """

    if min_periods is None:
        return None
    lookback = _coerce_optional_int(config.get("lookback_periods"))
    if lookback is None or min_periods <= lookback:
        return min_periods
    rescaled = max(1, math.ceil(min_periods / TRADING_DAYS_PER_MONTH))
    LOGGER.warning(
        "Preset signals.min_periods=%d exceeds lookback_periods=%d monthly periods; "
        "treating it as trading days and using %d months",
        min_periods,
        lookback,
        rescaled,
    )
    return rescaled


def _build_trend_spec(config: Mapping[str, Any]) -> TrendSpec:
    signals = config.get("signals")
    if not isinstance(signals, Mapping):
        signals = {}

    # Presets historically clamp an overlong warm-up to their own window. Clamp
    # before TrendSpec construction so __post_init__ validation can still reject
    # direct TrendSpec(min_periods>window) callers without breaking preset policy.
    signals_for_spec: dict[str, Any] = dict(signals)
    window = _coerce_int(signals_for_spec.get("window"), _DEFAULT_SPEC_WINDOW)
    min_periods = _monthly_min_periods(
        config, _coerce_optional_int(signals_for_spec.get("min_periods"))
    )
    if min_periods is not None:
        signals_for_spec["min_periods"] = min_periods
    if min_periods is not None and min_periods > window:
        signals_for_spec["min_periods"] = window

    spec = trend_spec_from_mapping(signals_for_spec, retain_disabled_vol_target=True)
    if spec.min_periods is not None and spec.min_periods > spec.window:
        return replace(spec, min_periods=spec.window)
    return spec


@dataclass(frozen=True)
class TrendPreset:
    """Container holding preset metadata and normalised configuration."""

    slug: str
    label: str
    description: str
    trend_spec: TrendSpec
    _config: Mapping[str, Any]

    def config_mapping(self) -> dict[str, Any]:
        """Return a mutable full-config payload for UI and CLI consumers.

        ``TrendPreset`` is the single preset owner.  Callers that need the
        complete configuration receive a copy, while signal-only callers use
        :meth:`signals_mapping`; neither needs a parallel registry.
        """

        return deepcopy(dict(self._config))

    def form_defaults(self) -> dict[str, Any]:
        """Return UI-ready defaults derived from the preset."""

        preset = self._config
        portfolio = preset.get("portfolio")
        if not isinstance(portfolio, Mapping):
            portfolio = {}
        weighting = portfolio.get("weighting")
        if not isinstance(weighting, Mapping):
            weighting = {}

        defaults = {
            "lookback_periods": _coerce_int(preset.get("lookback_periods"), default=36, minimum=1),
            "rebalance_frequency": str(preset.get("rebalance_frequency", "monthly")),
            "min_track_months": _coerce_int(preset.get("min_track_months"), default=24, minimum=1),
            "selection_count": _coerce_int(preset.get("selection_count"), default=10, minimum=1),
            "risk_target": _coerce_optional_float(preset.get("risk_target"), minimum=0.0) or 0.1,
            "weighting_name": str(weighting.get("name", "equal")),
            "cooldown_periods": _coerce_int(
                portfolio.get("cooldown_periods"), default=3, minimum=0
            ),
            "metrics": _normalise_metric_weights(
                preset.get("metrics", {}) if isinstance(preset.get("metrics"), Mapping) else {}
            ),
        }
        return defaults

    def signals_mapping(self) -> dict[str, Any]:
        """Return a mapping suitable for embedding into configuration."""

        spec = self.trend_spec
        mapping: dict[str, Any] = {
            "kind": spec.kind,
            "window": spec.window,
            "lag": spec.lag,
            "vol_adjust": spec.vol_adjust,
            "zscore": spec.zscore,
        }
        if spec.min_periods is not None:
            mapping["min_periods"] = spec.min_periods
        if spec.vol_target is not None:
            mapping["vol_target"] = spec.vol_target
        return mapping

    def vol_adjust_defaults(self) -> dict[str, Any]:
        """Return a shallow copy of vol adjustment overrides."""

        preset = self._config.get("vol_adjust")
        if isinstance(preset, Mapping):
            base: dict[str, Any] = {
                key: (dict(value) if key == "window" and isinstance(value, Mapping) else value)
                for key, value in preset.items()
            }
        else:
            base = {}

        signals_cfg = self._config.get("signals")
        if not isinstance(signals_cfg, Mapping):
            signals_cfg = None

        vol_adjust_section = (
            self._config.get("vol_adjust")
            if isinstance(self._config.get("vol_adjust"), Mapping)
            else None
        )

        enabled = base.get("enabled")
        if enabled is None:
            if vol_adjust_section is not None:
                enabled = self.trend_spec.vol_adjust
            elif signals_cfg is not None and "vol_adjust" in signals_cfg:
                enabled = bool(signals_cfg.get("vol_adjust"))
            elif self.trend_spec.vol_adjust != _DEFAULT_SPEC_VOL_ADJUST:
                enabled = self.trend_spec.vol_adjust
            else:
                enabled = _DEFAULT_VOL_ADJUST["enabled"]
        base["enabled"] = bool(enabled)

        target = base.get("target_vol")
        if target is None:
            target = self.trend_spec.vol_target
        if target is None:
            target = _DEFAULT_VOL_ADJUST["target_vol"]
        base["target_vol"] = target

        window_cfg = base.get("window")
        if isinstance(window_cfg, MutableMapping):
            window: dict[str, Any] = dict(window_cfg)
        elif isinstance(window_cfg, Mapping):
            window = dict(window_cfg.items())
        else:
            window = {}
        if "length" not in window or window["length"] is None:
            default_length = (
                self.trend_spec.window
                if self.trend_spec.window != _DEFAULT_SPEC_WINDOW
                else _DEFAULT_VOL_ADJUST["window"]["length"]
            )
            window["length"] = default_length
        base["window"] = window

        return base

    def metrics_pipeline(self) -> dict[str, float]:
        """Return metrics mapped to pipeline registry names."""

        weights = self.form_defaults()["metrics"]
        return {
            pipeline_metric_key(metric) or metric: float(weight)
            for metric, weight in weights.items()
        }


def _load_yaml(path: Path) -> Mapping[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        return {}
    return data


def _candidate_preset_dirs() -> tuple[Path, ...]:
    """Return preset directories ordered by precedence.

    The search order prefers the repository copy, then ancestor directories
    discovered while walking up from this module, and finally an optional
    environment override. Later directories have higher precedence: when two
    presets share the same slug, the version discovered later replaces the
    earlier one and a warning is emitted.
    """

    current = Path(__file__).resolve()
    seen: set[Path] = set()
    candidates: list[Path] = []

    def _register(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve(strict=False)
        except RuntimeError:  # pragma: no cover - extremely defensive
            resolved = path
        if resolved in seen:
            return
        if resolved.is_dir():
            seen.add(resolved)
            candidates.append(resolved)

    # Base directory within the source tree or editable install.
    _register(PRESETS_DIR)

    include_defaults = PRESETS_DIR == _DEFAULT_PRESETS_DIR
    if include_defaults:
        for parent in current.parents:
            alt = parent / "config" / "presets"
            _register(alt)
        # Wheels do not contain the repository-level ``config`` directory.
        # Ship an equivalent package-local copy so normal installations retain
        # the same built-in preset vocabulary as editable/source installs.
        if not _DEFAULT_PRESETS_DIR.is_dir():
            _register(_BUNDLED_PRESETS_DIR)

    env_dir = os.environ.get("TREND_PRESETS_DIR")
    if env_dir:
        _register(Path(env_dir))

    return tuple(candidates)


@lru_cache(maxsize=None)
def _preset_registry_for_dirs(
    directories: tuple[Path, ...],
) -> Mapping[str, TrendPreset]:
    registry: dict[str, TrendPreset] = {}
    origins: dict[str, Path] = {}
    for directory in directories:
        for path in sorted(directory.glob("*.yml")):
            slug = path.stem.lower()
            try:
                raw = _load_yaml(path)
            except (OSError, yaml.YAMLError) as exc:
                LOGGER.warning("Skipping unreadable trend preset %s: %s", path, exc)
                continue
            if not raw:
                continue
            label = str(raw.get("name") or slug.title())
            description = str(raw.get("description") or "")
            spec = _build_trend_spec(raw)
            preset = TrendPreset(
                slug=slug,
                label=label,
                description=description,
                trend_spec=spec,
                _config=_freeze_mapping(dict(raw)),
            )
            if slug in registry:
                previous = origins.get(slug) or "<unknown>"
                LOGGER.warning(
                    "Duplicate trend preset slug '%s' from %s overrides definition from %s",
                    slug,
                    path,
                    previous,
                )
            registry[slug] = preset
            origins[slug] = path
    return MappingProxyType(registry)


def _preset_registry() -> Mapping[str, TrendPreset]:
    """Return the cached registry for the current preset-directory selection.

    ``PRESETS_DIR`` and ``TREND_PRESETS_DIR`` are intentionally configurable for
    editable installs and tests.  Keying the cache by the resolved candidate
    directories prevents a temporary override from leaking an empty registry
    after that override has been removed.
    """

    return _preset_registry_for_dirs(_candidate_preset_dirs())


_preset_registry.cache_clear = _preset_registry_for_dirs.cache_clear  # type: ignore[attr-defined]


def list_trend_presets() -> tuple[TrendPreset, ...]:
    """Return all presets sorted by display label."""

    registry = _preset_registry().values()
    return tuple(sorted(registry, key=lambda preset: preset.label.lower()))


def list_preset_slugs() -> tuple[str, ...]:
    """Return available preset slugs (lowercase identifiers)."""

    return tuple(sorted(_preset_registry().keys()))


def get_trend_preset(name: str) -> TrendPreset:
    """Look up a preset by slug or display label."""

    if not name:
        raise KeyError("Preset name must be provided")
    lowered = name.strip().lower()
    registry = _preset_registry()
    if lowered in registry:
        return registry[lowered]
    for preset in registry.values():
        if preset.label.lower() == lowered:
            return preset
    raise KeyError(f"Unknown trend preset: {name}")


def normalise_metric_key(name: str) -> str | None:
    """Return the UI metric key corresponding to ``name`` or ``None``."""

    if not name:
        return None
    key = UI_METRIC_ALIASES.get(name.lower())
    return key if key is not None else None


def pipeline_metric_key(name: str) -> str | None:
    """Return the pipeline metric registry name for ``name`` when available."""

    if not name:
        return None
    key = PIPELINE_METRIC_ALIASES.get(name.lower())
    return key if key is not None else None


def apply_trend_preset(config: Any, preset: TrendPreset) -> None:
    """Mutate ``config`` so future pipeline runs use ``preset`` parameters."""

    signals_mapping = preset.signals_mapping()
    current_signals = getattr(config, "signals", None)
    if isinstance(current_signals, Mapping):
        merged = {**current_signals, **signals_mapping}
    else:
        merged = dict(signals_mapping)
    setattr(config, "signals", merged)

    vol_adjust_cfg = getattr(config, "vol_adjust", {})
    if isinstance(vol_adjust_cfg, MutableMapping):
        vol_adjust = vol_adjust_cfg
    elif isinstance(vol_adjust_cfg, Mapping):
        vol_adjust = dict(vol_adjust_cfg)
    else:
        vol_adjust = {}

    defaults = preset.vol_adjust_defaults()
    vol_adjust.update({k: v for k, v in defaults.items() if v is not None})
    setattr(config, "vol_adjust", vol_adjust)

    run_section = getattr(config, "run", {})
    if isinstance(run_section, MutableMapping):
        run_cfg = run_section
    elif isinstance(run_section, Mapping):
        run_cfg = dict(run_section)
    else:
        run_cfg = {}
    run_cfg["trend_preset"] = preset.slug
    setattr(config, "run", run_cfg)


__all__ = [
    "TrendPreset",
    "apply_trend_preset",
    "get_trend_preset",
    "list_trend_presets",
    "list_preset_slugs",
    "normalise_metric_key",
    "pipeline_metric_key",
    "UI_METRIC_ALIASES",
    "PIPELINE_METRIC_ALIASES",
]
