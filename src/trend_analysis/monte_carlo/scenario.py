"""Schema definitions for Monte Carlo scenario configurations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from trend_analysis.monte_carlo.strategy import StrategyVariant

_ALLOWED_MODES = {"two_layer", "mixture"}
_ALLOWED_FREQUENCIES = {"D", "M", "Q"}
_MISSING = object()


def _require_value(value: Any, field: str) -> Any:
    if value is None:
        raise ValueError(f"{field} is required")
    return value


def _require_non_empty_str(value: Any, field: str) -> str:
    _require_value(value, field)
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = value.strip()
    if not text:
        raise ValueError(f"{field} must be a non-empty string")
    return text


def _coerce_int(value: Any, field: str, *, minimum: int | None = None) -> int:
    _require_value(value, field)
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{field} must be an integer")
    if minimum is not None and number < minimum:
        raise ValueError(f"{field} must be >= {minimum} (got {number})")
    return number


def _coerce_float(value: Any, field: str, *, minimum: float | None = None) -> float:
    _require_value(value, field)
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{field} must be >= {minimum} (got {number})")
    return number


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    _require_value(value, field)
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return value


def _require_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _coerce_variant_tags(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values: list[object] = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        return ()
    cleaned: list[str] = []
    for tag in values:
        label = str(tag).strip()
        if label:
            cleaned.append(label)
    return tuple(cleaned)


@dataclass
class MonteCarloSettings:
    """Configuration settings for Monte Carlo path generation.

    Use this dataclass directly or pass a mapping when building
    :class:`MonteCarloScenario`, which will coerce and validate fields.

    Required fields
    ---------------
    - ``mode`` (str): Simulation mode. Allowed values are ``two_layer`` or ``mixture``
      (case-insensitive). Stored lowercase after validation.
    - ``n_paths`` (int): Number of Monte Carlo paths. Must be an integer >= 1.
    - ``horizon_years`` (float): Forecast horizon in years. Must be finite and > 0.
    - ``frequency`` (str): Sampling frequency for generated paths. Allowed values are
      ``D``, ``M``, or ``Q`` (case-insensitive). ``Q`` is simulated at a monthly cadence.
      Stored uppercase after validation.

    Optional fields
    ---------------
    - ``seed`` (int | None): Random seed for reproducibility. Must be an integer >= 0 when set.
    - ``jobs`` (int | None): Parallel job count for simulation execution. Must be an integer >= 1
      when set.

    Validation and normalization
    ----------------------------
    - Required fields must be present and non-empty.
    - ``mode`` is normalized to lowercase and must be in the allowed set.
    - ``frequency`` is normalized to uppercase and must be in the allowed set.
    - ``n_paths`` and ``jobs`` are coerced to integers.
    - ``horizon_years`` is coerced to a float and must be > 0.
    """

    mode: str | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Select the Monte Carlo simulation mode. "
                "Type: str. "
                "Constraints: required, non-empty, allowed values two_layer or mixture "
                "(case-insensitive), stored lowercase."
            )
        },
    )
    n_paths: int | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Number of simulated paths to generate. "
                "Type: int. "
                "Constraints: required, integer >= 1, coerced from integer-like input."
            )
        },
    )
    horizon_years: float | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Forecast horizon in years for each simulated path. "
                "Type: float. "
                "Constraints: required, finite, > 0, coerced from numeric input."
            )
        },
    )
    frequency: str | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Sampling frequency for generated paths. "
                "Type: str. "
                "Constraints: required, allowed values D, M, Q (case-insensitive; Q simulates "
                "monthly), stored uppercase."
            )
        },
    )
    seed: int | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Random seed for reproducible simulations. "
                "Type: int | None. "
                "Constraints: optional, integer >= 0 when set, coerced from integer-like input."
            )
        },
    )
    jobs: int | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Parallel job count for simulation execution. "
                "Type: int | None. "
                "Constraints: optional, integer >= 1 when set, coerced from integer-like input."
            )
        },
    )

    def __post_init__(self) -> None:
        self.mode = _require_non_empty_str(self.mode, "mode").lower()
        if self.mode not in _ALLOWED_MODES:
            allowed = ", ".join(sorted(_ALLOWED_MODES))
            raise ValueError(f"mode must be one of: {allowed} (got {self.mode!r})")

        self.n_paths = _coerce_int(self.n_paths, "n_paths", minimum=1)
        self.horizon_years = _coerce_float(self.horizon_years, "horizon_years")
        if self.horizon_years <= 0.0:
            raise ValueError(f"horizon_years must be > 0 (got {self.horizon_years})")

        self.frequency = _require_non_empty_str(self.frequency, "frequency").upper()
        if self.frequency in {"W", "Y"}:
            from trend_analysis.monte_carlo.models.base import normalize_frequency_code

            try:
                normalize_frequency_code(self.frequency)
            except ValueError:
                allowed = ", ".join(sorted(_ALLOWED_FREQUENCIES))
                raise ValueError(
                    f"frequency: unsupported frequency {self.frequency!r}; use {allowed}"
                ) from None
        if self.frequency not in _ALLOWED_FREQUENCIES:
            allowed = ", ".join(sorted(_ALLOWED_FREQUENCIES))
            raise ValueError(f"frequency must be one of: {allowed} (got {self.frequency!r})")

        if self.seed is not None:
            self.seed = _coerce_int(self.seed, "seed", minimum=0)

        if self.jobs is not None:
            self.jobs = _coerce_int(self.jobs, "jobs", minimum=1)

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, str):
            return False
        return item in self.__dict__


@dataclass
class MonteCarloScenario:
    """Resolved Monte Carlo scenario configuration.

    This dataclass represents the validated schema for a Monte Carlo scenario.
    Required fields such as ``name``, ``base_config``, and ``monte_carlo`` are
    enforced, while nested mappings are coerced and validated when present.

    Required fields
    ---------------
    - ``name`` (str): Scenario identifier used for registry lookups. Must be a non-empty string.
    - ``base_config`` (Path | str): Path to the base configuration file for defaults. Must resolve
      to a file; stored as ``Path`` after validation.
    - ``monte_carlo`` (MonteCarloSettings | Mapping[str, Any]): Monte Carlo settings dataclass or
      a mapping of settings fields. Mappings are coerced into ``MonteCarloSettings`` with nested
      validation.

    Optional fields
    ---------------
    - ``description`` (str | None): Free-form scenario description. Coerced to string when set.
    - ``version`` (str | None): Scenario definition version. Must be a non-empty string when set.
    - ``return_model`` (Mapping[str, Any] | None): Return-model configuration mapping. Must be a
      mapping when supplied; explicit ``null`` is invalid.
    - ``strategy_set`` (Mapping[str, Any] | None): Curated/sampled strategy configuration mapping.
      Must be a mapping when supplied; omitted/``None`` disables overrides.
    - ``folds`` (Mapping[str, Any] | None): Fold definition/calibration mapping. Must be a mapping
      when supplied; explicit ``null`` is invalid.
    - ``enable_fold_runs`` (bool): Flag that controls whether fold generation/execution is active.
      Defaults to ``True``; set ``False`` to skip all fold-related logic.
    - ``outputs`` (Mapping[str, Any] | None): Output locations and formats mapping. Must be a
      mapping when supplied; omitted/``None`` disables output overrides.
    - ``costs`` (Mapping[str, Any] | None): Cost process configuration mapping. Must be a mapping
      when supplied; omitted/``None`` disables regime-aware costs.
    - ``path`` (Path | str | None): Source path for the scenario definition file. Stored as
      ``Path`` when set.
    - ``raw`` (Mapping[str, Any] | None): Raw scenario payload for traceability. Must be a mapping
      when supplied.

    Validation and normalization
    ----------------------------
    - ``base_config`` is stored as a ``Path`` after validation.
    - ``monte_carlo`` mappings are coerced into ``MonteCarloSettings`` with
      nested validation errors prefixed (e.g., ``monte_carlo.n_paths``).
    - Optional mappings must be provided as mappings when present.
    - ``raw`` must be a mapping when provided.
    """

    name: str | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Scenario identifier used for registry lookups. "
                "Type: str. "
                "Constraints: required, non-empty."
            )
        },
    )
    description: str | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Human-readable scenario description. "
                "Type: str | None. "
                "Constraints: optional, coerced to str when set."
            )
        },
    )
    version: str | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Scenario definition version tag. "
                "Type: str | None. "
                "Constraints: optional, non-empty when set."
            )
        },
    )
    base_config: Path | str | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Base configuration file path used for defaults. "
                "Type: Path | str. "
                "Constraints: required, non-empty, stored as Path after validation."
            )
        },
    )
    monte_carlo: MonteCarloSettings | Mapping[str, Any] | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Monte Carlo settings payload for path generation. "
                "Type: MonteCarloSettings | Mapping[str, Any]. "
                "Constraints: required; mappings coerced into MonteCarloSettings with nested "
                "validation."
            )
        },
    )
    return_model: Mapping[str, Any] | None | object = field(
        default=_MISSING,
        metadata={
            "doc": (
                "Purpose: Return-model configuration for simulation inputs. "
                "Type: Mapping[str, Any] | None. "
                "Constraints: optional; mapping required if provided; explicit null is invalid."
            )
        },
    )
    strategy_set: Mapping[str, Any] | None | object = field(
        default=_MISSING,
        metadata={
            "doc": (
                "Purpose: Strategy-set overrides for curated/sampled strategies. "
                "Type: Mapping[str, Any] | None. "
                "Constraints: optional; mapping required when provided; null treated as None."
            )
        },
    )
    folds: Mapping[str, Any] | None | object = field(
        default=_MISSING,
        metadata={
            "doc": (
                "Purpose: Fold definitions/calibration settings. "
                "Type: Mapping[str, Any] | None. "
                "Constraints: optional; mapping required if provided; explicit null is invalid."
            )
        },
    )
    enable_fold_runs: bool = field(
        default=True,
        metadata={
            "doc": (
                "Purpose: Toggle fold generation/execution for Monte Carlo scenarios. "
                "Type: bool. "
                "Constraints: optional; must be boolean when set; default True."
            )
        },
    )
    outputs: Mapping[str, Any] | None | object = field(
        default=_MISSING,
        metadata={
            "doc": (
                "Purpose: Output locations and formats for scenario results. "
                "Type: Mapping[str, Any] | None. "
                "Constraints: optional; mapping required when provided; null treated as None."
            )
        },
    )
    costs: Mapping[str, Any] | None | object = field(
        default=_MISSING,
        metadata={
            "doc": (
                "Purpose: Cost-process settings for regime-aware transaction costs. "
                "Type: Mapping[str, Any] | None. "
                "Constraints: optional; mapping required when provided; null treated as None."
            )
        },
    )
    path: Path | str | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Source file path for the scenario definition. "
                "Type: Path | str | None. "
                "Constraints: optional; stored as Path when set."
            )
        },
    )
    raw: Mapping[str, Any] | None = field(
        default=None,
        metadata={
            "doc": (
                "Purpose: Raw scenario payload retained for traceability. "
                "Type: Mapping[str, Any] | None. "
                "Constraints: optional; mapping required when set."
            )
        },
    )

    def __post_init__(self) -> None:
        self.name = _require_non_empty_str(self.name, "name")
        if self.description is not None and not isinstance(self.description, str):
            self.description = str(self.description)
        if self.version is not None:
            self.version = _require_non_empty_str(self.version, "version")

        base_value = _require_value(self.base_config, "base_config")
        if isinstance(base_value, Path):
            self.base_config = base_value
        else:
            self.base_config = Path(_require_non_empty_str(base_value, "base_config"))

        monte_carlo_value = _require_value(self.monte_carlo, "monte_carlo")
        if isinstance(monte_carlo_value, MonteCarloSettings):
            self.monte_carlo = monte_carlo_value
        else:
            monte_carlo_map = _require_mapping(monte_carlo_value, "monte_carlo")
            try:
                self.monte_carlo = MonteCarloSettings(**monte_carlo_map)
            except ValueError as exc:
                raise ValueError(_prefix_error("monte_carlo", str(exc))) from exc

        if self.return_model is _MISSING:
            self.return_model = None
        elif self.return_model is None:
            raise ValueError("return_model must be a mapping (null provided)")
        else:
            self.return_model = _require_mapping(self.return_model, "return_model")

        self.strategy_set = _coerce_optional_mapping(self.strategy_set, "strategy_set")
        self.strategy_set = _coerce_strategy_set(self.strategy_set)
        self.folds = _coerce_optional_mapping(self.folds, "folds", allow_null=False)
        self.enable_fold_runs = _require_bool(self.enable_fold_runs, "enable_fold_runs")
        self.outputs = _coerce_optional_mapping(self.outputs, "outputs")
        if self.outputs is not None and "store_paths" in self.outputs:
            raise ValueError(
                "outputs.store_paths is not supported; remove it. "
                "NAV diagnostics are exported automatically when available; "
                "configurable NAV retention and weight-path exports are not supported."
            )
        self.costs = _coerce_optional_mapping(self.costs, "costs")

        if self.path is not None and not isinstance(self.path, Path):
            self.path = Path(str(self.path))
        if self.raw is not None:
            self.raw = _require_mapping(self.raw, "raw")

    def simulation_frequency(self) -> str:
        """Return the normalized frequency used by the simulation engine."""
        monte_carlo = self.monte_carlo
        if not isinstance(monte_carlo, MonteCarloSettings):
            raise TypeError("monte_carlo settings are not resolved")
        if monte_carlo.frequency is None:
            raise ValueError("monte_carlo.frequency is required")
        # Both built-in bootstraps simulate quarterly requests at a monthly
        # cadence. Do not count quarters and then generate that many months.
        if monte_carlo.frequency == "Q":
            from trend_analysis.monte_carlo.models.base import normalize_frequency_code

            return normalize_frequency_code(monte_carlo.frequency)
        return monte_carlo.frequency


def _coerce_optional_mapping(
    value: object, field: str, *, allow_null: bool = True
) -> Mapping[str, Any] | None:
    if value is _MISSING:
        return None
    if value is None:
        if allow_null:
            return None
        raise ValueError(f"{field} must be a mapping (null provided)")
    return _require_mapping(value, field)


def _coerce_strategy_set(
    value: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if value is None:
        return None
    sampled = value.get("sampled", _MISSING)
    if sampled is not _MISSING:
        if sampled is None:
            raise ValueError("strategy_set.sampled must be a mapping (null provided)")
        if not isinstance(sampled, Mapping):
            raise ValueError("strategy_set.sampled must be a mapping")
    curated = value.get("curated", _MISSING)
    if curated is _MISSING:
        return value
    if curated is None:
        raise ValueError("strategy_set.curated must be a list (null provided)")
    if not isinstance(curated, list):
        raise ValueError("strategy_set.curated must be a list")

    variants: list[StrategyVariant] = []
    for idx, item in enumerate(curated):
        if isinstance(item, StrategyVariant):
            if item.curated:
                variants.append(item)
            else:
                variants.append(
                    StrategyVariant(
                        name=item.name,
                        overrides=item.overrides,
                        tags=item.tags,
                        curated=True,
                    )
                )
            continue
        if isinstance(item, str):
            variants.append(StrategyVariant(name=item, curated=True))
            continue
        if isinstance(item, Mapping):
            name = _require_non_empty_str(item.get("name"), f"strategy_set.curated[{idx}].name")
            overrides = item.get("overrides", {})
            tags = _coerce_variant_tags(item.get("tags"))
            try:
                variant = StrategyVariant(name=name, overrides=overrides, tags=tags, curated=True)
            except ValueError as exc:
                raise ValueError(f"strategy_set.curated[{idx}] invalid: {exc}") from exc
            variants.append(variant)
            continue
        raise ValueError(f"strategy_set.curated[{idx}] must be a mapping or string")

    updated = dict(value)
    updated["curated"] = variants
    return updated


def _prefix_error(prefix: str, message: str) -> str:
    if message.startswith(f"{prefix}.") or message.startswith(f"{prefix} "):
        return message
    return f"{prefix}.{message}"
