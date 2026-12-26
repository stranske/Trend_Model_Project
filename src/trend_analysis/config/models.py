"""Configuration models for Streamlit Configure page validation.

This module supports environments with or without Pydantic installed.
Tests import the module twice (with and without Pydantic) and expect the
symbol ``_HAS_PYDANTIC`` to reflect availability.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Protocol, cast

import yaml

from trend_analysis.config.turnover import MAX_TURNOVER_CEILING
from trend_analysis.util.paths import proj_path

# ``models.py`` is executed under different module names in the test suite so we
# import ``validate_trend_config`` via its fully-qualified path to avoid
# relative-import resolution against the temporary alias (for example when the
# module is loaded as ``tests.config_models_fallback``).
# Import primary validator; define a lightweight fallback only if initial import fails.
try:  # pragma: no cover - normal path
    from trend_analysis.config.model import validate_trend_config

    _fallback_validate_trend_config_ref: _ValidateConfigFn | None = None
except Exception:  # pragma: no cover - fallback when model unavailable

    def _fallback_validate_trend_config(
        data: dict[str, Any], *, base_path: Path
    ) -> Any:  # pragma: no cover - exercised only in absence
        version = data.get("version")
        if not isinstance(version, str):
            raise ValueError("version must be a string")
        return {
            "version": version,
            "data": data.get("data", {}),
            "portfolio": data.get("portfolio", {}),
            "vol_adjust": data.get("vol_adjust", {}),
        }

    validate_trend_config = _fallback_validate_trend_config

_SignalSettings: Any
try:  # pragma: no cover - normal path
    from trend_analysis.config.model import SignalSettings

    _SignalSettings = SignalSettings
except Exception:  # pragma: no cover - pydantic-free fallback and loader tests
    _SignalSettings = None


class _ValidateConfigFn(Protocol):
    def __call__(self, data: dict[str, Any], *, base_path: Path) -> Any:
        """Validate configuration data and optionally return a model."""


class ConfigProtocol(Protocol):
    """Type protocol for Config class that works in both Pydantic and fallback
    modes."""

    REQUIRED_DICT_FIELDS: ClassVar[List[str]]
    ALL_FIELDS: ClassVar[List[str]]

    version: str
    identity: dict[str, Any]
    extra: dict[str, Any]
    data: dict[str, Any]
    preprocessing: dict[str, Any]
    vol_adjust: dict[str, Any]
    sample_split: dict[str, Any]
    portfolio: dict[str, Any]
    benchmarks: dict[str, str]
    metrics: dict[str, Any]
    regime: dict[str, Any]
    robustness: dict[str, Any]
    signals: dict[str, Any]
    export: dict[str, Any]
    run: dict[str, Any]
    strategy: dict[str, Any]
    walk_forward: dict[str, Any]
    multi_period: dict[str, Any] | None
    seed: int

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]: ...

    def model_dump_json(self, *args: Any, **kwargs: Any) -> str: ...


ConfigType = ConfigProtocol

# Pydantic import (optional in tests)
# Use temporary underscored names within the branch, then export public names
# Provide explicit annotations so static type checkers accept reassignment
# across the try/except fallback paths.
_BaseModel: Any
_ValidationInfo: Any
try:  # pragma: no cover - exercised via tests toggling availability
    import pydantic as _pyd

    _BaseModel = cast(Any, _pyd.BaseModel)
    _Field = cast(Any, _pyd.Field)
    _ValidationInfo = cast(Any, _pyd.ValidationInfo)
    _field_validator = cast(Any, _pyd.field_validator)

    _HAS_PYDANTIC = True
except ImportError:  # pragma: no cover
    _BaseModel = object

    def _Field(*_args: Any, **_kwargs: Any) -> None:  # noqa: D401 - simple fallback
        """Fallback Field when Pydantic is unavailable."""
        return None

    _ValidationInfo = object

    def _field_validator(*_args: Any, **_kwargs: Any) -> Any:
        def _decorator(func: Any) -> Any:
            return func

        return _decorator

    _HAS_PYDANTIC = False

# Export names with broad Any types for static checkers
BaseModel: Any = cast(Any, _BaseModel)
Field: Any = cast(Any, _Field)
ValidationInfo: Any = cast(Any, _ValidationInfo)
field_validator: Any = cast(Any, _field_validator)


# Simple BaseModel that works without pydantic (used by fallback Config)
class SimpleBaseModel:
    """Simple base model for configuration validation."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize with validation."""
        defaults = self._get_defaults()
        for key, value in defaults.items():
            setattr(self, key, value)

        for key, value in kwargs.items():
            setattr(self, key, value)

        self._validate()

    def _get_defaults(self) -> Dict[str, Any]:
        """Get default values for this model."""
        return {}

    def _validate(self) -> None:
        """Validate the configuration."""
        pass


def _find_config_directory() -> Path:
    """Locate the project's configuration directory.

    Starting from this file's location, walk up the directory tree until a
    ``config`` directory containing ``defaults.yml`` is found. If no suitable
    directory is discovered, a :class:`FileNotFoundError` is raised.
    """

    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "config"
        if candidate.is_dir() and (candidate / "defaults.yml").exists():
            return candidate

    raise FileNotFoundError("Could not find 'config' directory")


def _validate_version_value(v: Any) -> str:
    """Validate the ``version`` field for both pydantic and fallback modes."""
    if not isinstance(v, str):
        # Tests expect a ``ValueError`` for wrong types when pydantic is not
        # available.  Using ``ValueError`` keeps behaviour consistent between
        # the pydantic-backed model (which raises ``ValidationError``) and the
        # simple fallback model used in this repository.
        raise ValueError("version must be a string")
    if len(v) == 0:
        # Match pydantic's wording for empty strings
        raise ValueError("String should have at least 1 character")
    if not v.strip():
        raise ValueError("Version field cannot be empty")
    return v


def _validate_signal_settings_mapping(value: Any) -> dict[str, Any]:
    """Validate canonical signal settings while preserving the runtime dict API."""

    if not isinstance(value, Mapping):
        raise ValueError("signals must be a dictionary")
    if _SignalSettings is not None:
        validated = _SignalSettings.model_validate(dict(value))
        return dict(validated.model_dump(exclude_none=True))

    cleaned = dict(value)
    allowed = {
        "kind",
        "window",
        "lag",
        "min_periods",
        "zscore",
        "vol_adjust",
        "vol_target",
    }
    unknown = sorted(set(cleaned) - allowed)
    if unknown:
        raise ValueError(f"signals contains unknown field(s): {', '.join(unknown)}")

    kind = cleaned.get("kind")
    if kind is not None and kind != "tsmom":
        raise ValueError("signals.kind must be 'tsmom'")
    if kind is None:
        cleaned.pop("kind", None)

    for key in ("window", "lag", "min_periods"):
        raw = cleaned.get(key)
        if raw is None:
            cleaned.pop(key, None)
            continue
        if isinstance(raw, bool):
            raise ValueError(f"signals.{key} must be an integer")
        try:
            parsed = int(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"signals.{key} must be an integer") from exc
        if parsed < 1:
            raise ValueError(f"signals.{key} must be at least 1")
        cleaned[key] = parsed

    raw_zscore = cleaned.get("zscore")
    if raw_zscore is None:
        cleaned.pop("zscore", None)
    elif not isinstance(raw_zscore, bool):
        try:
            parsed_zscore = float(raw_zscore)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("signals.zscore must be true, false, or a positive number") from exc
        if not math.isfinite(parsed_zscore) or parsed_zscore <= 0:
            raise ValueError("signals.zscore must be true, false, or a positive number")
        cleaned["zscore"] = parsed_zscore

    raw_target = cleaned.get("vol_target")
    if raw_target is None:
        cleaned.pop("vol_target", None)
    else:
        try:
            parsed_target = float(raw_target)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("signals.vol_target must be numeric") from exc
        if not math.isfinite(parsed_target) or parsed_target <= 0:
            raise ValueError("signals.vol_target must be greater than zero")
        cleaned["vol_target"] = parsed_target

    if cleaned.get("min_periods") is not None and cleaned.get("window") is not None:
        if int(cleaned["min_periods"]) > int(cleaned["window"]):
            raise ValueError("signals.min_periods cannot exceed signals.window")
    return cleaned


if _HAS_PYDANTIC:
    if TYPE_CHECKING:  # pragma: no cover - typing aid only
        from pydantic import BaseModel as _TypedPydanticBaseModel

        PydanticConfigBase = _TypedPydanticBaseModel
    else:
        PydanticConfigBase = cast(type[BaseModel], BaseModel)

    # Provide a typed decorator wrapper to satisfy mypy in strict mode
    from typing import Callable, TypeVar

    F = TypeVar("F")

    def _fv_typed(*args: Any, **kwargs: Any) -> Callable[[F], F]:
        return cast(Callable[[F], F], field_validator(*args, **kwargs))

    class _PydanticConfigImpl(PydanticConfigBase):
        """Typed access to the YAML configuration (Pydantic mode)."""

        # Field lists generated dynamically from model fields to prevent maintenance burden
        # These sections are accepted by the closed top-level schema but are
        # optional in current configurations. Keep this list in
        # sync with the fallback model: ``_dict_field_names`` drives
        # ``REQUIRED_DICT_FIELDS`` for the runtime validation layer.
        OPTIONAL_DICT_FIELDS: ClassVar[set[str]] = {
            "extra",
            "identity",
            "performance",
            "regime",
            "robustness",
            "signals",
            "strategy",
            "walk_forward",
        }

        @classmethod
        def _dict_field_names(cls) -> List[str]:
            """Return names of fields whose type is dict[str, Any] (or
            compatible)."""
            # Support both Pydantic v2 (model_fields) and v1 (__fields__)
            fields_map = getattr(cls, "model_fields", {})

            # items() for both dict-like types
            def _items(obj: Any) -> list[tuple[str, Any]]:
                try:
                    return list(obj.items())
                except Exception:
                    return []

            items: list[tuple[str, Any]] = _items(fields_map)

            def _is_dict_type(tp: Any) -> bool:
                # Python 3.8+ typing origin helper
                try:
                    from typing import get_origin as _get_origin

                    origin = cast(Any, _get_origin(tp))
                except Exception:  # pragma: no cover - fallback
                    origin = getattr(tp, "__origin__", None)
                if not (origin is dict or tp is dict):
                    return False
                # Prefer to include only dict[str, Any]-like annotations
                try:
                    from typing import get_args as _get_args

                    args = _get_args(tp)
                except Exception:  # pragma: no cover - fallback
                    args = getattr(tp, "__args__", ())
                if len(args) == 2:
                    _key_t, val_t = args
                    # Exclude specific concrete types (e.g., str) for value
                    if (
                        getattr(val_t, "__module__", "") == "typing"
                        and getattr(val_t, "__qualname__", "") == "Any"
                    ):
                        return True
                    # If value annotation is 'Any' from typing, above returns True.
                    # Otherwise, do not include (filters out dict[str, str])
                    return False
                # If no args, fall back to including
                return True

            optional_fields = cast(set[str], getattr(cls, "OPTIONAL_DICT_FIELDS", set()))
            result: List[str] = []
            for name, field in items:
                tp = getattr(field, "annotation", None)
                if tp is None:
                    tp = getattr(field, "outer_type_", None)
                if _is_dict_type(tp) and name not in optional_fields:
                    result.append(name)
            return result

        # Placeholders; computed after class creation for reliability
        REQUIRED_DICT_FIELDS: ClassVar[List[str]] = []
        ALL_FIELDS: ClassVar[List[str]] = []

        # Use a plain dict for model_config to avoid type-checker issues when
        # Pydantic is not installed (tests toggle availability).
        # Keep the production model closed at the top level.  Every supported
        # top-level section is declared below, so a misspelled section cannot be
        # silently discarded before the pipeline sees it.
        model_config = {"extra": "forbid"}
        # ``version`` must be a non-empty string. ``min_length`` handles the empty
        # string case and produces the standard pydantic error message
        # "String should have at least 1 character". A separate validator below
        # ensures the field isn't composed solely of whitespace.
        version: str = Field(min_length=1)
        data: dict[str, Any] = Field(default_factory=dict)
        preprocessing: dict[str, Any] = Field(default_factory=dict)
        vol_adjust: dict[str, Any] = Field(default_factory=dict)
        sample_split: dict[str, Any] = Field(default_factory=dict)
        portfolio: dict[str, Any] = Field(default_factory=dict, validate_default=True)
        benchmarks: dict[str, str] = Field(default_factory=dict)
        metrics: dict[str, Any] = Field(default_factory=dict)
        regime: dict[str, Any] = Field(default_factory=dict)
        robustness: dict[str, Any] = Field(default_factory=dict)
        signals: dict[str, Any] = Field(default_factory=dict)
        export: dict[str, Any] = Field(default_factory=dict)
        performance: dict[str, Any] = Field(default_factory=dict)
        identity: dict[str, Any] = Field(default_factory=dict)
        extra: dict[str, Any] = Field(default_factory=dict)
        run: dict[str, Any] = Field(default_factory=dict)
        multi_period: dict[str, Any] | None = None
        strategy: dict[str, Any] = Field(default_factory=dict)
        walk_forward: dict[str, Any] = Field(default_factory=dict)
        seed: int = 42

        @_fv_typed("version", mode="before")
        def _validate_version(cls, v: Any) -> str:  # noqa: N805 - pydantic validator
            """Reject strings that consist only of whitespace."""
            return _validate_version_value(v)

        @_fv_typed(
            "data",
            "preprocessing",
            "vol_adjust",
            "sample_split",
            "portfolio",
            "metrics",
            "regime",
            "export",
            "run",
            mode="before",
        )
        def _ensure_dict(cls, v: Any, info: Any) -> dict[str, Any]:
            field_name = getattr(info, "field_name", "field")
            if v is None:
                # Maintain backwards-compatible error message checked in tests.
                raise ValueError(f"{field_name} section is required")
            if not isinstance(v, dict):
                raise ValueError(f"{field_name} must be a dictionary")
            return v

        @_fv_typed("portfolio", mode="after")
        def _validate_portfolio_controls(
            cls, v: dict[str, Any]
        ) -> dict[str, Any]:  # noqa: N805 - pydantic validator
            """Validate canonical turnover and transaction-cost controls."""
            if not isinstance(v, dict):  # defensive (already checked above)
                return v
            for key in (
                "weighting_scheme",
                "transaction_cost_bps",
                "slippage_bps",
                "cooldown_months",
                "sticky_add_periods",
                "sticky_drop_periods",
                "min_tenure_periods",
                "metric",
                "z_exit_soft",
                "z_exit_hard",
                "z_entry_soft",
                "z_entry_hard",
                "soft_strikes",
                "entry_soft_strikes",
                "entry_eligible_strikes",
                "target_n",
                "blended_weights",
            ):
                if key in v:
                    raise ValueError(f"portfolio.{key} was removed")
            # Max turnover cap (fraction of portfolio; 1.0 = effectively uncapped)
            if "max_turnover" in v:
                raw = v["max_turnover"]
                if isinstance(raw, Mapping):
                    cleaned: dict[str, float] = {}
                    for regime, cap in raw.items():
                        if not isinstance(regime, str) or not regime.strip():
                            raise ValueError("max_turnover regime keys must be non-empty strings")
                        if isinstance(cap, bool):
                            raise ValueError("max_turnover values must be numeric")
                        try:
                            mt = float(cap)
                        except Exception as exc:  # pragma: no cover - defensive
                            raise ValueError("max_turnover values must be numeric") from exc
                        if mt < 0:
                            raise ValueError("max_turnover values must be >= 0")
                        # Allow values >1.0 (full liquidation + rebuild = 2.0 theoretical upper)
                        if mt > MAX_TURNOVER_CEILING:
                            raise ValueError(
                                f"max_turnover values must be <= {MAX_TURNOVER_CEILING}"
                            )
                        cleaned[regime.strip()] = mt
                    v["max_turnover"] = cleaned
                else:
                    try:
                        mt = float(raw)
                    except Exception as exc:  # pragma: no cover - defensive
                        raise ValueError("max_turnover must be numeric") from exc
                    if mt < 0:
                        raise ValueError("max_turnover must be >= 0")
                    # Allow values >1.0 (full liquidation + rebuild = 2.0 theoretical upper)
                    if mt > MAX_TURNOVER_CEILING:
                        raise ValueError(f"max_turnover must be <= {MAX_TURNOVER_CEILING}")
                    v["max_turnover"] = mt
            if "lambda_tc" in v:
                raw = v["lambda_tc"]
                try:
                    lam = float(raw)
                except Exception as exc:  # pragma: no cover - defensive
                    raise ValueError("lambda_tc must be numeric") from exc
                if not math.isfinite(lam):
                    raise ValueError("lambda_tc must be finite")
                if lam < 0:
                    raise ValueError("lambda_tc must be >= 0")
                if lam > 1:
                    raise ValueError("lambda_tc must be <= 1")
                v["lambda_tc"] = lam
            cost_cfg = v.get("cost_model")
            if not isinstance(cost_cfg, Mapping):
                raise ValueError("portfolio.cost_model is required and must be a mapping")
            cost_cfg = dict(cost_cfg)
            v["cost_model"] = cost_cfg
            missing_cost_keys = {
                "per_trade_bps",
                "half_spread_bps",
            } - set(cost_cfg)
            if missing_cost_keys:
                missing = ", ".join(sorted(missing_cost_keys))
                raise ValueError(f"portfolio.cost_model missing required field(s): {missing}")
            for key in ("bps_per_trade", "slippage_bps"):
                if key in cost_cfg:
                    raise ValueError(f"portfolio.cost_model.{key} was removed")
            for key in ("per_trade_bps", "half_spread_bps"):
                try:
                    parsed = float(cost_cfg[key])
                except Exception as exc:  # pragma: no cover - defensive
                    raise ValueError(f"cost_model.{key} must be numeric") from exc
                if not math.isfinite(parsed):
                    raise ValueError(f"cost_model.{key} must be finite")
                if parsed < 0:
                    raise ValueError(f"cost_model.{key} must be >= 0")
                cost_cfg[key] = parsed
            constraints = v.get("constraints")
            if isinstance(constraints, Mapping) and "max_active" in constraints:
                raise ValueError(
                    "portfolio.constraints.max_active was removed; use "
                    "portfolio.constraints.max_active_positions"
                )
            threshold_hold = v.get("threshold_hold")
            if isinstance(threshold_hold, Mapping):
                for key, replacement in {
                    "min_weight_strikes": "constraints.min_weight_strikes",
                    "min_tenure_n": "min_tenure_n",
                    "min_tenure_periods": "min_tenure_n",
                    "sticky_add_x": "sticky_add_x",
                    "sticky_add_periods": "sticky_add_x",
                    "sticky_drop_y": "sticky_drop_y",
                    "sticky_drop_periods": "sticky_drop_y",
                }.items():
                    if key in threshold_hold:
                        raise ValueError(
                            f"portfolio.threshold_hold.{key} was removed; "
                            f"use portfolio.{replacement}"
                        )
            return v

        @_fv_typed("signals", mode="after")
        def _validate_signal_controls(
            cls, v: dict[str, Any]
        ) -> dict[str, Any]:  # noqa: N805 - pydantic validator
            return _validate_signal_settings_mapping(v)

    # Field constants are already defined as class variables above

    # Compute class-level field lists post definition (works for v1/v2)
    _fields_map = getattr(_PydanticConfigImpl, "model_fields", {})
    try:
        _field_names = list(_fields_map.keys())
    except Exception:  # pragma: no cover
        _field_names = list(_fields_map)
    setattr(_PydanticConfigImpl, "ALL_FIELDS", _field_names)
    setattr(
        _PydanticConfigImpl,
        "REQUIRED_DICT_FIELDS",
        _PydanticConfigImpl._dict_field_names(),
    )

else:  # Fallback mode for tests without pydantic

    class _FallbackConfig(SimpleBaseModel):
        """Simplified Config for environments without Pydantic."""

        # Field lists as class constants to prevent maintenance burden
        REQUIRED_DICT_FIELDS: ClassVar[List[str]] = [
            "data",
            "preprocessing",
            "vol_adjust",
            "sample_split",
            "portfolio",
            "metrics",
            "export",
            "run",
        ]

        ALL_FIELDS: ClassVar[List[str]] = [
            "version",
            "data",
            "preprocessing",
            "vol_adjust",
            "sample_split",
            "portfolio",
            "benchmarks",
            "metrics",
            "regime",
            "robustness",
            "signals",
            "export",
            "performance",
            "identity",
            "extra",
            "run",
            "multi_period",
            "strategy",
            "walk_forward",
            "seed",
        ]

        OPTIONAL_DICT_FIELDS: ClassVar[set[str]] = {
            "extra",
            "identity",
            "performance",
            "regime",
            "robustness",
            "signals",
            "strategy",
            "walk_forward",
        }

        # Attribute declarations for linters/type-checkers
        version: str
        data: Dict[str, Any]
        preprocessing: Dict[str, Any]
        vol_adjust: Dict[str, Any]
        sample_split: Dict[str, Any]
        portfolio: Dict[str, Any]
        benchmarks: Dict[str, str]
        metrics: Dict[str, Any]
        regime: Dict[str, Any]
        robustness: Dict[str, Any]
        signals: Dict[str, Any]
        export: Dict[str, Any]
        performance: Dict[str, Any]
        identity: Dict[str, Any]
        extra: Dict[str, Any]
        run: Dict[str, Any]
        multi_period: Dict[str, Any] | None
        strategy: Dict[str, Any]
        walk_forward: Dict[str, Any]
        seed: int

        def _get_defaults(self) -> Dict[str, Any]:
            return {
                "data": {},
                "preprocessing": {},
                "vol_adjust": {},
                "sample_split": {},
                "portfolio": {},
                "benchmarks": {},
                "metrics": {},
                "regime": {},
                "robustness": {},
                "signals": {},
                "export": {},
                "performance": {},
                "identity": {},
                "extra": {},
                "run": {},
                "multi_period": None,
                "strategy": {},
                "walk_forward": {},
                "seed": 42,
            }

        def _validate(self) -> None:  # Simple runtime validation
            unknown = sorted(set(vars(self)) - set(self.ALL_FIELDS))
            if unknown:
                raise ValueError(f"Unexpected config field(s): {', '.join(unknown)}")
            if getattr(self, "version", None) is None:
                raise ValueError("version field is required")
            if not isinstance(self.version, str):
                raise ValueError("version must be a string")
            if len(self.version) == 0:
                raise ValueError("String should have at least 1 character")
            if not self.version.strip():
                raise ValueError("Version field cannot be empty")

            for field in [
                "data",
                "preprocessing",
                "vol_adjust",
                "sample_split",
                "portfolio",
                "metrics",
                "regime",
                "export",
                "performance",
                "run",
            ]:
                value = getattr(self, field, None)
                if value is None:
                    raise ValueError(f"{field} section is required")
                if not isinstance(value, dict):
                    raise ValueError(f"{field} must be a dictionary")
            for optional_field in self.OPTIONAL_DICT_FIELDS:
                value = getattr(self, optional_field, None)
                if value is None:
                    continue
                if not isinstance(value, dict):
                    raise ValueError(f"{optional_field} must be a dictionary")
            data = getattr(self, "data", {})
            if isinstance(data, dict):
                removed_data_keys = {
                    "missing_fill_limit": "missing_limit",
                    "indices_glob": None,
                    "price_column": None,
                    "currency": None,
                    "lookback_required": None,
                }
                for key, replacement in removed_data_keys.items():
                    if key not in data:
                        continue
                    if replacement:
                        raise ValueError(f"data.{key} was removed; use data.{replacement}")
                    raise ValueError(
                        f"data.{key} was removed because no runtime consumer exists; "
                        "remove it from the configuration"
                    )
            self.signals = _validate_signal_settings_mapping(self.signals)
            # Light-weight validation for turnover / cost controls
            port = getattr(self, "portfolio", {})
            if isinstance(port, dict):
                for key in (
                    "weighting_scheme",
                    "transaction_cost_bps",
                    "slippage_bps",
                    "cooldown_months",
                    "sticky_add_periods",
                    "sticky_drop_periods",
                    "min_tenure_periods",
                    "metric",
                    "z_exit_soft",
                    "z_exit_hard",
                    "z_entry_soft",
                    "z_entry_hard",
                    "soft_strikes",
                    "entry_soft_strikes",
                    "entry_eligible_strikes",
                    "target_n",
                    "blended_weights",
                ):
                    if key in port:
                        raise ValueError(f"portfolio.{key} was removed")
                if "max_turnover" in port:
                    try:
                        mt = float(port["max_turnover"])
                    except Exception as exc:  # pragma: no cover - defensive
                        raise ValueError("max_turnover must be numeric") from exc
                    if mt < 0:
                        raise ValueError("max_turnover must be >= 0")
                    if mt > MAX_TURNOVER_CEILING:
                        raise ValueError(f"max_turnover must be <= {MAX_TURNOVER_CEILING}")
                    port["max_turnover"] = mt
                if "lambda_tc" in port:
                    try:
                        lam = float(port["lambda_tc"])
                    except Exception as exc:  # pragma: no cover - defensive
                        raise ValueError("lambda_tc must be numeric") from exc
                    if not math.isfinite(lam):
                        raise ValueError("lambda_tc must be finite")
                    if lam < 0:
                        raise ValueError("lambda_tc must be >= 0")
                    if lam > 1:
                        raise ValueError("lambda_tc must be <= 1")
                    port["lambda_tc"] = lam
                cost_cfg = port.get("cost_model")
                if not isinstance(cost_cfg, Mapping):
                    raise ValueError("portfolio.cost_model is required and must be a mapping")
                cost_cfg = dict(cost_cfg)
                port["cost_model"] = cost_cfg
                missing_cost_keys = {
                    "per_trade_bps",
                    "half_spread_bps",
                } - set(cost_cfg)
                if missing_cost_keys:
                    missing = ", ".join(sorted(missing_cost_keys))
                    raise ValueError(f"portfolio.cost_model missing required field(s): {missing}")
                for key in ("bps_per_trade", "slippage_bps"):
                    if key in cost_cfg:
                        raise ValueError(f"portfolio.cost_model.{key} was removed")
                for key in ("per_trade_bps", "half_spread_bps"):
                    try:
                        parsed = float(cost_cfg[key])
                    except Exception as exc:  # pragma: no cover - defensive
                        raise ValueError(f"cost_model.{key} must be numeric") from exc
                    if not math.isfinite(parsed):
                        raise ValueError(f"cost_model.{key} must be finite")
                    if parsed < 0:
                        raise ValueError(f"cost_model.{key} must be >= 0")
                    cost_cfg[key] = parsed
                constraints = port.get("constraints")
                if isinstance(constraints, Mapping) and "max_active" in constraints:
                    raise ValueError(
                        "portfolio.constraints.max_active was removed; use "
                        "portfolio.constraints.max_active_positions"
                    )
                threshold_hold = port.get("threshold_hold")
                if isinstance(threshold_hold, Mapping):
                    for key, replacement in {
                        "min_weight_strikes": "constraints.min_weight_strikes",
                        "min_tenure_n": "min_tenure_n",
                        "min_tenure_periods": "min_tenure_n",
                        "sticky_add_x": "sticky_add_x",
                        "sticky_add_periods": "sticky_add_x",
                        "sticky_drop_y": "sticky_drop_y",
                        "sticky_drop_periods": "sticky_drop_y",
                    }.items():
                        if key in threshold_hold:
                            raise ValueError(
                                f"portfolio.threshold_hold.{key} was removed; "
                                f"use portfolio.{replacement}"
                            )

        # Provide a similar API surface to pydantic for callers
        def model_dump(self) -> Dict[str, Any]:
            return {k: getattr(self, k) for k in self.ALL_FIELDS}

        def model_dump_json(self, *, indent: int | None = None) -> str:
            return json.dumps(self.model_dump(), indent=indent, sort_keys=True)

    # Fallback does not modify package attributes at runtime

# Public alias selected at runtime for callers
if _HAS_PYDANTIC:
    Config = cast("type[ConfigType]", globals().get("_PydanticConfigImpl"))
else:
    Config = cast("type[ConfigType]", globals().get("_FallbackConfig"))


def create_config(**kwargs: Any) -> ConfigType:
    """Construct a runtime Config without exposing the Protocol-typed alias to mypy."""
    impl = _PydanticConfigImpl if _HAS_PYDANTIC else _FallbackConfig
    return cast(ConfigType, impl(**kwargs))


class PresetConfig(SimpleBaseModel):
    """Configuration preset with validation."""

    # Field lists as class constants to prevent maintenance burden
    PRESET_DICT_FIELDS: ClassVar[List[str]] = [
        "data",
        "preprocessing",
        "vol_adjust",
        "sample_split",
        "portfolio",
        "metrics",
        "export",
        "run",
    ]

    OPTIONAL_DICT_FIELDS: ClassVar[set[str]] = {"signals"}

    name: str
    description: str
    data: Dict[str, Any]
    preprocessing: Dict[str, Any]
    vol_adjust: Dict[str, Any]
    sample_split: Dict[str, Any]
    portfolio: Dict[str, Any]
    metrics: Dict[str, Any]
    signals: Dict[str, Any]
    export: Dict[str, Any]
    run: Dict[str, Any]

    def _get_defaults(self) -> Dict[str, Any]:
        defaults: Dict[str, Any] = {field: {} for field in self.PRESET_DICT_FIELDS}
        for optional_field in self.OPTIONAL_DICT_FIELDS:
            defaults.setdefault(optional_field, {})
        return defaults

    def _validate(self) -> None:
        """Validate preset configuration."""
        if not self.name or not self.name.strip():
            raise ValueError("Preset name must be specified")


class ColumnMapping(SimpleBaseModel):
    """Column mapping configuration for uploaded data."""

    # Attribute declarations for type checkers
    date_column: str
    return_columns: List[str]
    benchmark_column: str | None
    risk_free_column: str | None
    column_display_names: Dict[str, str]
    column_tickers: Dict[str, str]

    def __init__(
        self,
        date_column: str = "",
        return_columns: List[str] | None = None,
        benchmark_column: str | None = None,
        risk_free_column: str | None = None,
        column_display_names: Dict[str, str] | None = None,
        column_tickers: Dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        if return_columns is None:
            return_columns = []
        if column_display_names is None:
            column_display_names = {}
        if column_tickers is None:
            column_tickers = {}
        super().__init__(
            date_column=date_column,
            return_columns=return_columns,
            benchmark_column=benchmark_column,
            risk_free_column=risk_free_column,
            column_display_names=column_display_names,
            column_tickers=column_tickers,
            **kwargs,
        )

    def _get_defaults(self) -> Dict[str, Any]:
        return {
            "date_column": "",
            "return_columns": [],
            "benchmark_column": None,
            "risk_free_column": None,
            "column_display_names": {},
            "column_tickers": {},
        }

    def _validate(self) -> None:
        """Validate column mapping."""
        if not self.date_column or not self.date_column.strip():
            raise ValueError("Date column must be specified")

        if not self.return_columns:
            raise ValueError("At least one return column must be specified")


class ConfigurationState(SimpleBaseModel):
    """Complete configuration state for the Streamlit app."""

    preset_name: str
    column_mapping: ColumnMapping | None
    config_dict: Dict[str, Any]
    uploaded_data: Any
    analysis_results: Any

    def _get_defaults(self) -> Dict[str, Any]:
        return {
            "preset_name": "",
            "column_mapping": None,
            "config_dict": {},
            "uploaded_data": None,
            "analysis_results": None,
        }

    def _validate(self) -> None:
        """Validate configuration state."""
        pass


def load_preset(preset_name: str) -> PresetConfig:
    """Load a preset configuration from file."""
    # Find the config directory relative to this file
    config_dir = _find_config_directory()
    preset_file = config_dir / f"{preset_name}.yml"

    if not preset_file.exists():
        raise FileNotFoundError(f"Preset file not found: {preset_file}")

    with preset_file.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise TypeError("Preset file must contain a mapping")

    data["name"] = preset_name
    return PresetConfig(**data)


def list_available_presets() -> List[str]:
    """List all available preset names."""
    config_dir = _find_config_directory()

    if not config_dir.exists():
        return []

    presets = []
    for yml_file in config_dir.glob("*.yml"):
        if yml_file.name not in ["defaults.yml"]:  # Exclude defaults
            presets.append(yml_file.stem)

    return sorted(presets)


DEFAULTS = Path(__file__).resolve().parents[3] / "config" / "defaults.yml"
REQUIRED_SECTIONS = (
    "data",
    "preprocessing",
    "vol_adjust",
    "sample_split",
    "portfolio",
    "metrics",
    "export",
    "run",
)


def _reject_unexpected_top_level_keys(data: Mapping[str, Any]) -> None:
    """Reject retired or inert top-level keys before fallback normalization."""

    allowed = set(getattr(Config, "ALL_FIELDS", ()))
    model_fields = getattr(Config, "model_fields", None)
    if isinstance(model_fields, Mapping):
        allowed.update(model_fields)
    unexpected = sorted(set(data) - allowed)
    if unexpected:
        raise ValueError(f"{unexpected[0]}: unexpected or inert config key")


def _config_from_validated(data: dict[str, Any], validated: Any | None) -> ConfigProtocol:
    if isinstance(validated, Config):
        return validated
    if hasattr(validated, "model_dump"):
        try:
            dumped = cast(Any, validated).model_dump(mode="json", by_alias=True)
        except TypeError:
            dumped = cast(Any, validated).model_dump()
        if isinstance(dumped, Mapping):
            merged: dict[str, Any] = dict(data)
            for key, value in dumped.items():
                merged[key] = value
            data_section = merged.get("data")
            if isinstance(data_section, dict):
                if data_section.get("na_as_zero") is None:
                    data_section.pop("na_as_zero", None)
            if "version" not in merged and "version" in data:
                merged["version"] = data["version"]
            return Config(**merged)
    if isinstance(validated, Mapping):
        return Config(**dict(validated))
    return Config(**data)


def load_config(cfg: Mapping[str, Any] | str | Path) -> ConfigProtocol:
    """Load configuration from a mapping or file path."""
    if isinstance(cfg, (str, Path)):
        return load(cfg)
    if not isinstance(cfg, Mapping):
        raise TypeError("cfg must be a mapping or path")
    cfg_dict = dict(cfg)
    _reject_unexpected_top_level_keys(cfg_dict)
    # Early version validation for mapping-based load to surface version
    # errors directly (tests accept ValueError here) regardless of Pydantic.
    if "version" in cfg_dict:
        _validate_version_value(cfg_dict["version"])  # raises ValueError on failure
    # Defer generic required-section checks to Pydantic so tests see
    # field-specific messages unless the user explicitly set a section to None.
    for section in REQUIRED_SECTIONS:
        if section in cfg_dict and cfg_dict[section] is None:
            # Preserve classic message for explicit null
            raise ValueError(f"{section} section is required")
        # If section missing entirely, let Pydantic raise (when available).
        if section in cfg_dict and not isinstance(cfg_dict[section], dict):
            # Preserve type-specific message
            raise ValueError(f"{section} must be a dictionary")
    pydantic_present = sys.modules.get("pydantic") is not None
    validated: Any | None = None
    if _HAS_PYDANTIC:
        # Allow ValidationError to propagate (tests expect this)
        validated = validate_trend_config(cfg_dict, base_path=proj_path())
    else:
        validator_module = str(getattr(validate_trend_config, "__module__", ""))
        if (not pydantic_present) or validator_module.startswith("trend_analysis.config"):
            try:
                validated = validate_trend_config(cfg_dict, base_path=proj_path())
            except Exception:
                pass
    _validate_group_constraints_on_load(cfg_dict, base_path=proj_path())
    return _config_from_validated(cfg_dict, validated)


def load(path: str | Path | None = None) -> ConfigProtocol:
    """Load configuration from ``path`` or ``DEFAULTS``.

    If ``path`` is ``None``, the ``TREND_CFG`` environment variable is
    consulted before falling back to ``DEFAULTS``.
    If ``path`` is a dict, it is used directly as configuration data.
    """
    base_dir = proj_path()
    if isinstance(path, dict):
        data = path.copy()
    elif path is None:
        env = os.environ.get("TREND_CONFIG") or os.environ.get("TREND_CFG")
        cfg_path = Path(env) if env else DEFAULTS
        base_dir = cfg_path.parent
        with cfg_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
            if not isinstance(data, dict):
                raise TypeError("Config file must contain a mapping")
    else:
        cfg_path = Path(path)
        base_dir = cfg_path.parent
        with cfg_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
            if not isinstance(data, dict):
                raise TypeError("Config file must contain a mapping")

    _reject_unexpected_top_level_keys(data)
    # Version validation (type / whitespace). Let ValueError propagate in fallback.
    if "version" in data and not _HAS_PYDANTIC:
        _validate_version_value(data["version"])  # fallback mode only

    for section in REQUIRED_SECTIONS:
        if section in data and data[section] is None:
            raise ValueError(f"{section} section is required")
        if section in data and not isinstance(data[section], dict):
            raise ValueError(f"{section} must be a dictionary")
    validated: Any | None = None
    pydantic_present = sys.modules.get("pydantic") is not None
    if _HAS_PYDANTIC:
        validated = validate_trend_config(data, base_path=base_dir)
    else:
        validator_module = str(getattr(validate_trend_config, "__module__", ""))
        if (not pydantic_present) or validator_module.startswith("trend_analysis.config"):
            try:
                validated = validate_trend_config(data, base_path=base_dir)
            except Exception:
                validated = None
    _validate_group_constraints_on_load(data, base_path=base_dir)

    return _config_from_validated(data, validated)


def _validate_group_constraints_on_load(data: Mapping[str, Any], *, base_path: Path) -> None:
    """Validate group_caps / groups consistency at config load time."""
    portfolio = data.get("portfolio")
    if not isinstance(portfolio, Mapping):
        return
    constraints = portfolio.get("constraints")
    if not isinstance(constraints, Mapping):
        return
    if constraints.get("group_caps") is None and constraints.get("groups") is None:
        return
    try:
        from trend_analysis.config.validation import collect_group_constraint_errors
    except Exception as exc:
        # Fail closed: configured group constraints must never be silently unchecked.
        raise ValueError(
            "portfolio.constraints: group constraint validation is unavailable "
            f"({exc}); refusing to load a config with group_caps/groups."
        ) from exc
    issues = collect_group_constraint_errors(data, base_path=base_path)
    if issues:
        first = issues[0]
        raise ValueError(f"{first.path}: {first.message}")


__all__ = [
    "Config",
    "ConfigType",
    "load",
    "PresetConfig",
    "ColumnMapping",
    "ConfigurationState",
    "load_preset",
    "list_available_presets",
    "load_config",
    "DEFAULTS",
]
