"""Monte Carlo runner for evaluating strategy variants.

Canonical ``nav_paths`` schema (used by Monte Carlo reporting/export):

- Type: ``pandas.DataFrame`` with one column per simulated path.
- Index: datetime-like period-end labels (``DatetimeIndex`` preferred). Each row
  represents a simulation period end date and should be aligned across paths.
- Values: floating-point NAV values normalized to start at ``1.0`` for every
  path (first row equals 1.0 per column).
- Columns: either plain path identifiers (e.g. ``0, 1, 2, ...``) or a
  ``MultiIndex`` with levels ``path`` and ``asset``.
  - ``path``: the integer path identifier.
  - ``asset``: the asset label. For NAV paths this must be ``"NAV"`` (non-NAV
    labels are coerced to ``"NAV"`` during normalization).

Example (plain columns):
```
index = DatetimeIndex(["2024-01-31", "2024-02-29"], name="period")
columns = Index([0, 1], name="path")
```

Example (MultiIndex columns):
```
columns = MultiIndex.from_product([[0, 1], ["NAV"]], names=["path", "asset"])
```
"""

from __future__ import annotations

import logging
import math
import random
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, SupportsFloat, cast

import numpy as np
import pandas as pd

from trend_analysis.api import run_simulation
from trend_analysis.config.models import Config, ConfigType
from trend_analysis.constants import NUMERICAL_TOLERANCE_LOW
from trend_analysis.core.path_metrics import MetricCache, use_metric_cache
from trend_analysis.core.rank_selection import RiskStatsConfig, canonical_metric_list
from trend_analysis.monte_carlo.config import (
    _resolve_indices_list,
    resolve_risk_free_source,
)
from trend_analysis.monte_carlo.costs import CostProcess, CostProcessOutput
from trend_analysis.monte_carlo.history import load_price_history
from trend_analysis.monte_carlo.models import (
    RegimeConditionedBootstrapModel,
    StationaryBootstrapModel,
)
from trend_analysis.monte_carlo.models.base import normalize_price_frequency
from trend_analysis.monte_carlo.scenario import MonteCarloScenario, MonteCarloSettings
from trend_analysis.monte_carlo.seed import SeedManager
from trend_analysis.monte_carlo.strategy import StrategyVariant
from trend_analysis.monte_carlo.strategy.sampler import (
    build_top_n_constraint,
    parse_distribution,
    sample_strategy_variants,
)
from trend_analysis.pipeline_helpers import (
    _resolve_sample_split,
    parse_regime_turnover_caps,
)
from trend_analysis.regime_utils import alias_regime_key, normalize_regime_key
from trend_analysis.regimes import compute_regimes, normalise_settings
from trend_analysis.risk import periods_per_year_from_code
from trend_analysis.stages.portfolio import _compute_stats
from trend_analysis.stages.selection import _resolve_risk_free_column, single_period_run
from trend_analysis.time_utils import resolve_period_bound
from trend_analysis.util.frequency import detect_frequency
from trend_analysis.util.risk_free import resolve_risk_free_settings

from .aggregator import aggregate_monte_carlo_results
from .cache import PathContextCache
from .export import export_aggregation_results
from .folds import Fold, FoldGenerator, count_calibration_observations
from .results import (
    MonteCarloPathError,
    MonteCarloResults,
    StrategyEvaluation,
    _normalize_reason_code,
    build_cross_fold_summary_frame,
    build_diagnostics_frame,
    build_pooled_distribution_frame,
    build_pooled_summary_frame,
    build_results_frame,
    build_summary_frame,
    export_results,
)

__all__ = ["MonteCarloRunner", "evaluate_strategies_for_path"]

_STRATEGY_SELECTION_SEED_TAG = "__strategy_selection__"
_TURNOVER_GUARD_PATH = "strategy_set.guards.max_turnover"


def _utc_output_timestamp() -> str:
    """Return the stable, filename-safe UTC timestamp for MC outputs."""

    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


# nav_paths schema requirements:
# - DataFrame index: datetime-like period ends (DatetimeIndex preferred).
# - Values: float NAVs normalized to start at 1.0 for each path.
# - Columns: plain path ids or MultiIndex with levels (path, asset="NAV").
#   When using a MultiIndex, the path id lives in the "path" level.


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _coerce_optional_bool(value: Any, field: str) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field} must be a boolean")


def _coerce_turnover_guard(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{_TURNOVER_GUARD_PATH} must be numeric or a distribution mapping")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{_TURNOVER_GUARD_PATH} must be numeric or a distribution mapping"
        ) from exc


def _finite_scalar_turnover(value: Any) -> float | None:
    """Return a finite turnover scalar or None when unavailable or non-finite."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        coerced = float(value)
        if np.isfinite(coerced):
            return coerced
    return None


def _is_distribution_mapping(value: Mapping[str, Any]) -> bool:
    dist = value.get("dist")
    return isinstance(dist, str) and bool(dist.strip())


def _has_turnover_override(variant: StrategyVariant) -> bool:
    overrides = variant.overrides
    if not isinstance(overrides, Mapping):
        return False
    portfolio = overrides.get("portfolio")
    if not isinstance(portfolio, Mapping):
        return False
    return "max_turnover" in portfolio


@dataclass(frozen=True)
class _PathContext:
    path_id: int
    prices: pd.DataFrame
    returns: pd.DataFrame
    score_frame: pd.DataFrame
    path_hash: str
    seed: int | None
    fold_id: int | None = None
    fold_label: str | None = None
    metric_cache: MetricCache = field(default_factory=dict)


def evaluate_strategies_for_path(
    path_id: str,
    rebalance_dates: Sequence[str],
    compute_score_frame: Callable[[str], pd.DataFrame],
    strategies: Mapping[str, Callable[[dict[str, pd.DataFrame]], object]],
    *,
    columns_by_strategy: Mapping[str, Sequence[str]] | None = None,
    cache: PathContextCache | None = None,
) -> dict[str, object]:
    """Compute strategy results for a single path using cached score frames."""
    context_cache = cache or PathContextCache()
    results: dict[str, object] = {}
    columns_lookup = columns_by_strategy or {}
    try:
        context_cache.compute_score_frames(path_id, rebalance_dates, compute_score_frame)
        base_frames = {
            date: context_cache.select_score_frame(path_id, date, None) for date in rebalance_dates
        }
        for name, strategy in strategies.items():
            columns = columns_lookup.get(name)
            if columns:
                frames = {
                    date: context_cache.select_score_frame(path_id, date, columns)
                    for date in rebalance_dates
                }
            else:
                frames = dict(base_frames)
            results[name] = strategy(frames)
    finally:
        context_cache.clear(path_id)
    return results


class MonteCarloRunner:
    """Run Monte Carlo path simulations across strategy variants."""

    def __init__(
        self,
        scenario: MonteCarloScenario,
        *,
        base_config: Mapping[str, Any] | None = None,
        price_history: pd.DataFrame | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.scenario = scenario
        self._base_config = self._coerce_base_config(base_config)
        self._price_history = price_history
        self._logger = logger or logging.getLogger("trend_analysis.monte_carlo")
        self._cash_injection_warned = False
        self._seed_manager: SeedManager | None = None
        self._seed_manager_init = False
        self._cost_process: CostProcess | None = None
        self._cost_process_init = False
        self._cost_process_lock = threading.Lock()
        self._regime_cache: dict[tuple[object, ...], pd.Series] = {}
        self._path_generation_mode: str | None = None

    def run(
        self,
        *,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        jobs: int | None = None,
    ) -> MonteCarloResults:
        """Run the Monte Carlo simulation for the configured scenario."""

        settings = self._settings()
        self._path_generation_mode = None
        history = self._resolve_price_history()
        strategies = self._resolve_strategies(history=history)
        folds = self._resolve_folds(history)
        n_periods = self._compute_n_periods()
        path_seeds, strategy_seeds = self._build_seeds()
        worker_count = self._resolve_jobs(jobs)

        mode = settings.mode
        assert mode is not None
        evaluations: list[StrategyEvaluation] = []
        errors: list[MonteCarloPathError] = []
        primary_strategy = None
        if mode != "mixture" and strategies:
            primary_strategy = strategies[0].name
        if folds:
            for fold in folds:
                model = self._build_price_model(
                    history,
                    calibration_start=fold.calibration_start,
                    calibration_end=fold.calibration_end,
                )
                fold_evals, fold_errors = self._run_mode(
                    mode=mode,
                    model=model,
                    n_periods=n_periods,
                    strategies=strategies,
                    path_seeds=path_seeds,
                    strategy_seeds=strategy_seeds,
                    progress_callback=progress_callback,
                    jobs=worker_count,
                    fold_id=fold.fold_id,
                    fold_label=fold.label,
                )
                evaluations.extend(fold_evals)
                errors.extend(fold_errors)
        else:
            model = self._build_price_model(history)
            evaluations, errors = self._run_mode(
                mode=mode,
                model=model,
                n_periods=n_periods,
                strategies=strategies,
                path_seeds=path_seeds,
                strategy_seeds=strategy_seeds,
                progress_callback=progress_callback,
                jobs=worker_count,
                fold_id=None,
                fold_label=None,
            )

        results_frame = build_results_frame(evaluations)
        fold_calibration_observations: dict[int, int] | None = None
        if folds:
            fold_calibration_observations = {
                int(fold.fold_id): int(fold.calibration_observations or 0) for fold in folds
            }
        summary_frame = build_summary_frame(
            results_frame,
            fold_calibration_observations=fold_calibration_observations,
        )
        diagnostics_frame = build_diagnostics_frame(evaluations)
        nav_paths_by_fold: dict[int, pd.DataFrame] | None = None
        nav_paths: pd.DataFrame | None = None
        if folds:
            nav_paths_by_fold = {}
            for fold in folds:
                fold_nav = self._build_nav_paths_frame(
                    evaluations,
                    primary_strategy_name=primary_strategy,
                    fold_id=fold.fold_id,
                )
                nav_paths_by_fold[int(fold.fold_id)] = fold_nav
        else:
            nav_paths = self._build_nav_paths_frame(
                evaluations,
                primary_strategy_name=primary_strategy,
                fold_id=None,
            )
        metadata: dict[str, Any] = {
            "scenario": self.scenario.name,
            "mode": mode,
            "n_paths": settings.n_paths,
            "simulation_periods": n_periods,
            "simulation_frequency": self.scenario.simulation_frequency(),
            "horizon_years": settings.horizon_years,
            "n_strategies": len(strategies),
            "seed": settings.seed,
        }
        if mode == "mixture" and self._path_generation_mode is not None:
            metadata["path_generation_mode"] = self._path_generation_mode
        if nav_paths is not None:
            metadata["nav_paths"] = nav_paths
        if nav_paths_by_fold is not None:
            metadata["nav_paths_by_fold"] = nav_paths_by_fold
        if folds:
            metadata["n_folds"] = len(folds)
            metadata["folds"] = [fold.as_dict() for fold in folds]
        outputs = self.scenario.outputs or {}
        pooled_distributions = False
        if isinstance(outputs, Mapping):
            pooled_distributions = _coerce_optional_bool(
                outputs.get("pooled_distributions"),
                "outputs.pooled_distributions",
            )
        cross_fold_summary_frame = build_cross_fold_summary_frame(results_frame) if folds else None
        pooled_summary_frame = (
            build_pooled_summary_frame(results_frame) if folds and pooled_distributions else None
        )
        pooled_distribution_frame = (
            build_pooled_distribution_frame(results_frame)
            if folds and pooled_distributions
            else None
        )
        if folds:
            metadata["pooled_distributions"] = pooled_distributions
            if pooled_distributions:
                metadata["pooled_scope"] = "summary+distribution"
                metadata["pooled_outputs"] = ["summary", "distribution"]
            else:
                metadata["pooled_scope"] = "none"
                metadata["pooled_outputs"] = []
        results = MonteCarloResults(
            mode=mode,
            evaluations=evaluations,
            errors=errors,
            results_frame=results_frame,
            summary_frame=summary_frame,
            diagnostics_frame=diagnostics_frame,
            cross_fold_summary_frame=cross_fold_summary_frame,
            pooled_summary_frame=pooled_summary_frame,
            pooled_distribution_frame=pooled_distribution_frame,
            metadata=metadata,
        )
        self._maybe_export(results)
        return results

    @property
    def base_config(self) -> Mapping[str, Any]:
        """Return the resolved base configuration used by the runner.

        This is intended for validation and diagnostics; treat the returned
        mapping as read-only to avoid mutating the runner's internal state.
        """

        return self._base_config

    def resolve_strategies(self, *, history: pd.DataFrame | None = None) -> list[StrategyVariant]:
        """Return the resolved strategy variants for the scenario."""

        return self._resolve_strategies(history=history)

    def validate_risk_free_preflight(
        self,
        price_history: pd.DataFrame | None = None,
    ) -> list[str]:
        """Validate effective risk-free settings against ``price_history``.

        Delegates directly to ``stages.selection._resolve_risk_free_column`` using
        the runner's merged ``base_config`` (after scenario overrides) and
        ``CASH`` injection rules so runtime missing-RF errors surface during
        preflight.
        """
        history = price_history if isinstance(price_history, pd.DataFrame) else self._price_history
        if not isinstance(history, pd.DataFrame):
            return []

        available_cols = [str(col) for col in history.columns]
        probe_df = history.copy()
        if self._will_inject_cash(probe_df):
            probe_df["CASH"] = 0.0

        errors = self._validate_risk_free_config(
            self._base_config,
            probe_df,
            available_cols=available_cols,
            prefix="data.risk_free_column",
        )
        base_sig = self._risk_free_config_signature(self._base_config)
        try:
            resolved_strategies = self._resolve_strategies(history=history)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            errors.append(f"strategy_set: {exc}")
            return errors
        for strategy in resolved_strategies:
            if not strategy.curated:
                continue
            try:
                applied = strategy.apply_to(self._base_config)
            except (TypeError, ValueError):
                continue
            if not isinstance(applied, Mapping):
                continue
            if self._risk_free_config_signature(applied) != base_sig:
                errors.extend(
                    self._validate_risk_free_config(
                        applied,
                        probe_df,
                        available_cols=available_cols,
                        prefix=f"strategy_set.curated[{strategy.name}].data.risk_free_column",
                    )
                )
        return errors

    def _will_inject_cash(self, frame: pd.DataFrame) -> bool:
        """Return True when ``_apply_cash_handling`` will inject ``CASH``."""
        if frame.empty:
            return False
        if any(str(col).upper() == "CASH" for col in frame.columns):
            return False
        metrics_settings = self._base_metrics_settings()
        if not self._should_inject_cash(metrics_settings):
            return False
        raw_rate = metrics_settings.get("rf_rate_annual", 0.0)
        try:
            rate = float(raw_rate or 0.0)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(rate) and rate > -1.0):
            return False
        try:
            Config(**self._base_config)
        except Exception:
            return False
        return True

    @staticmethod
    def _risk_free_indices_from_config(config: Mapping[str, Any]) -> list[str]:
        portfolio_cfg = config.get("portfolio")
        portfolio_map = portfolio_cfg if isinstance(portfolio_cfg, Mapping) else {}
        benchmarks_cfg = config.get("benchmarks")
        benchmarks_map = benchmarks_cfg if isinstance(benchmarks_cfg, Mapping) else {}
        indices: list[str] = []
        seen: set[str] = set()
        raw_indices = portfolio_map.get("indices_list")
        if isinstance(raw_indices, (list, tuple, set)):
            for item in raw_indices:
                if item is not None:
                    text = str(item)
                    if text not in seen:
                        seen.add(text)
                        indices.append(text)
        for key, value in benchmarks_map.items():
            for item in (key, value):
                if item is not None:
                    text = str(item)
                    if text not in seen:
                        seen.add(text)
                        indices.append(text)
        return indices

    @classmethod
    def _risk_free_config_signature(
        cls, config: Mapping[str, Any]
    ) -> tuple[str | None, bool, str, tuple[str, ...]]:
        data_cfg = config.get("data")
        data_map = data_cfg if isinstance(data_cfg, Mapping) else {}
        risk_free_col, allow_fallback = resolve_risk_free_settings(data_map)
        cleaned_rf = (risk_free_col or "").strip() or None
        date_col = str(data_map.get("date_column") or "Date")
        indices = tuple(cls._risk_free_indices_from_config(config))
        return (cleaned_rf, allow_fallback, date_col, indices)

    @classmethod
    def _prepare_preflight_frame(cls, probe_df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        frame = probe_df.copy()
        if date_col not in frame.columns:
            if pd.api.types.is_integer_dtype(frame.index):
                dates: Any = pd.date_range("2020-01-31", periods=len(frame), freq="ME")
            else:
                parsed = pd.to_datetime(frame.index, errors="coerce")
                if parsed.isna().any():
                    dates = pd.date_range("2020-01-31", periods=len(frame), freq="ME")
                else:
                    dates = parsed
            frame = frame.reset_index(drop=True)
            frame.insert(0, date_col, dates)
        elif frame.index.name == date_col:
            frame = frame.reset_index(drop=True)
        return frame

    @classmethod
    def _validate_risk_free_config(
        cls,
        config: Mapping[str, Any],
        probe_df: pd.DataFrame,
        *,
        available_cols: Sequence[str],
        prefix: str,
    ) -> list[str]:
        data_cfg = config.get("data")
        data_map = data_cfg if isinstance(data_cfg, Mapping) else {}
        date_col = str(data_map.get("date_column") or "Date")
        risk_free_col, allow_fallback = resolve_risk_free_settings(data_map)
        indices_list = cls._risk_free_indices_from_config(config)
        frame = cls._prepare_preflight_frame(probe_df, date_col)
        try:
            _resolve_risk_free_column(
                frame,
                date_col=date_col,
                indices_list=indices_list,
                risk_free_column=risk_free_col,
                allow_risk_free_fallback=allow_fallback,
            )
        except ValueError as exc:
            message = str(exc)
            if "was not found in the dataset" in message and available_cols:
                available = ", ".join(available_cols)
                message = f"{message} (available columns: {available})"
            return [f"{prefix}: {message}"]
        cleaned_rf = (risk_free_col or "").strip()
        if cleaned_rf and cleaned_rf in frame.columns and not frame[cleaned_rf].notna().any():
            return [
                f"{prefix}: Configured risk-free column '{cleaned_rf}' has no non-null "
                "observations in the dataset"
            ]
        return []

    def _run_mode(
        self,
        *,
        mode: str,
        model: Any,
        n_periods: int,
        strategies: Sequence[StrategyVariant],
        path_seeds: Sequence[int | None],
        strategy_seeds: Sequence[int | None],
        progress_callback: Callable[[Mapping[str, Any]], None] | None,
        jobs: int,
        fold_id: int | None,
        fold_label: str | None,
    ) -> tuple[list[StrategyEvaluation], list[MonteCarloPathError]]:
        if mode == "two_layer":
            return self._run_two_layer(
                model=model,
                n_periods=n_periods,
                strategies=strategies,
                path_seeds=path_seeds,
                progress_callback=progress_callback,
                jobs=jobs,
                fold_id=fold_id,
                fold_label=fold_label,
            )
        if mode == "mixture":
            return self._run_mixture(
                model=model,
                n_periods=n_periods,
                strategies=strategies,
                path_seeds=path_seeds,
                strategy_seeds=strategy_seeds,
                progress_callback=progress_callback,
                jobs=jobs,
                fold_id=fold_id,
                fold_label=fold_label,
            )
        raise ValueError(f"Unsupported Monte Carlo mode '{mode}'")

    def _run_two_layer(
        self,
        *,
        model: Any,
        n_periods: int,
        strategies: Sequence[StrategyVariant],
        path_seeds: Sequence[int | None],
        progress_callback: Callable[[Mapping[str, Any]], None] | None,
        jobs: int,
        fold_id: int | None = None,
        fold_label: str | None = None,
    ) -> tuple[list[StrategyEvaluation], list[MonteCarloPathError]]:
        total = len(path_seeds)
        evaluations: list[StrategyEvaluation] = []
        errors: list[MonteCarloPathError] = []
        base_seed = self._settings().seed
        seed_manager = SeedManager(base_seed) if base_seed is not None else None
        seeds_match_base = False
        if seed_manager is not None:
            seeds_match_base = all(
                seed == seed_manager.get_path_seed(path_id)
                for path_id, seed in enumerate(path_seeds)
                if seed is not None
            )
        shared_paths = seeds_match_base or all(seed is None for seed in path_seeds)

        path_result = None
        if shared_paths:
            try:
                path_result = model.sample_prices(
                    n_periods=n_periods,
                    n_paths=total,
                    frequency=self.scenario.simulation_frequency(),
                    seed=base_seed,
                )
            except Exception as exc:
                for path_id in range(total):
                    self._log_path_error(path_id, None, exc, fold_id=fold_id, fold_label=fold_label)
                    errors.append(
                        self._error_record(
                            path_id, None, exc, fold_id=fold_id, fold_label=fold_label
                        )
                    )
                return evaluations, errors

        def _evaluate_path(
            path_id: int, seed: int | None
        ) -> tuple[list[StrategyEvaluation], list[MonteCarloPathError]]:
            try:
                context = self._generate_path_context(
                    path_id=path_id,
                    seed=seed,
                    model=model,
                    n_periods=n_periods,
                    path_result=path_result,
                    path_index=path_id,
                    fold_id=fold_id,
                    fold_label=fold_label,
                )
            except Exception as exc:
                self._log_path_error(path_id, None, exc, fold_id=fold_id, fold_label=fold_label)
                return [], [
                    self._error_record(path_id, None, exc, fold_id=fold_id, fold_label=fold_label)
                ]

            path_evals: list[StrategyEvaluation] = []
            path_errors: list[MonteCarloPathError] = []
            try:
                for strategy in strategies:
                    try:
                        evaluation = self._evaluate_strategy(strategy, context)
                        path_evals.append(evaluation)
                    except Exception as exc:
                        self._log_path_error(
                            path_id,
                            strategy.name,
                            exc,
                            fold_id=fold_id,
                            fold_label=fold_label,
                        )
                        path_errors.append(
                            self._error_record(
                                path_id,
                                strategy.name,
                                exc,
                                fold_id=fold_id,
                                fold_label=fold_label,
                            )
                        )
            finally:
                context.metric_cache.clear()
            return path_evals, path_errors

        completed = 0
        for path_id, path_eval, path_err in self._execute_paths(path_seeds, _evaluate_path, jobs):
            evaluations.extend(path_eval)
            errors.extend(path_err)
            completed += 1
            self._emit_progress(progress_callback, completed, total, path_id, "two_layer")

        return evaluations, errors

    def _run_mixture(
        self,
        *,
        model: Any,
        n_periods: int,
        strategies: Sequence[StrategyVariant],
        path_seeds: Sequence[int | None],
        strategy_seeds: Sequence[int | None],
        progress_callback: Callable[[Mapping[str, Any]], None] | None,
        jobs: int,
        fold_id: int | None = None,
        fold_label: str | None = None,
    ) -> tuple[list[StrategyEvaluation], list[MonteCarloPathError]]:
        if len(strategy_seeds) != len(path_seeds):
            raise ValueError("strategy_seeds must align with path_seeds")
        total = len(path_seeds)
        evaluations: list[StrategyEvaluation] = []
        errors: list[MonteCarloPathError] = []
        base_seed = self._settings().seed
        seed_manager = SeedManager(base_seed) if base_seed is not None else None
        seeds_match_base = False
        if seed_manager is not None:
            # Seeding contract: keep shared bulk generation when explicit per-path
            # seeds are equivalent to the deterministic SeedManager sequence.
            seeds_match_base = all(
                seed == seed_manager.get_path_seed(path_id)
                for path_id, seed in enumerate(path_seeds)
                if seed is not None
            )
        # Seeding contract: when path seeds are all unset we must stay on shared
        # bulk generation (including unseeded scenarios where base_seed is None).
        all_unset_path_seeds = all(seed is None for seed in path_seeds)
        shared_paths = seeds_match_base or all_unset_path_seeds
        self._path_generation_mode = "shared" if shared_paths else "per-path"
        mode_reason = (
            "matching-base-path-seeds"
            if seeds_match_base
            else ("all-path-seeds-unset" if all_unset_path_seeds else "divergent-path-seeds")
        )
        self._logger.debug(
            "Mixture mode path generation selected mode=%s reason=%s",
            self._path_generation_mode,
            mode_reason,
        )

        path_result = None
        if shared_paths:
            try:
                path_result = model.sample_prices(
                    n_periods=n_periods,
                    n_paths=total,
                    frequency=self.scenario.simulation_frequency(),
                    seed=base_seed,
                )
            except Exception as exc:
                for path_id in range(total):
                    self._log_path_error(path_id, None, exc, fold_id=fold_id, fold_label=fold_label)
                    errors.append(
                        self._error_record(
                            path_id, None, exc, fold_id=fold_id, fold_label=fold_label
                        )
                    )
                return evaluations, errors

        def _evaluate_path(
            path_id: int, seed: int | None
        ) -> tuple[list[StrategyEvaluation], list[MonteCarloPathError]]:
            strategy = self._sample_strategy(strategies, strategy_seeds[path_id])
            try:
                context = self._generate_path_context(
                    path_id=path_id,
                    seed=seed,
                    model=model,
                    n_periods=n_periods,
                    path_result=path_result,
                    path_index=path_id,
                    fold_id=fold_id,
                    fold_label=fold_label,
                )
            except Exception as exc:
                self._log_path_error(path_id, None, exc, fold_id=fold_id, fold_label=fold_label)
                return [], [
                    self._error_record(path_id, None, exc, fold_id=fold_id, fold_label=fold_label)
                ]

            try:
                evaluation = self._evaluate_strategy(strategy, context)
                return [evaluation], []
            except Exception as exc:
                self._log_path_error(
                    path_id,
                    strategy.name,
                    exc,
                    fold_id=fold_id,
                    fold_label=fold_label,
                )
                return [], [
                    self._error_record(
                        path_id,
                        strategy.name,
                        exc,
                        fold_id=fold_id,
                        fold_label=fold_label,
                    )
                ]
            finally:
                context.metric_cache.clear()

        completed = 0
        for path_id, path_eval, path_err in self._execute_paths(path_seeds, _evaluate_path, jobs):
            evaluations.extend(path_eval)
            errors.extend(path_err)
            completed += 1
            self._emit_progress(progress_callback, completed, total, path_id, "mixture")

        return evaluations, errors

    def _generate_path_context(
        self,
        *,
        path_id: int,
        seed: int | None,
        model: Any,
        n_periods: int,
        path_result: Any | None = None,
        path_index: int = 0,
        fold_id: int | None,
        fold_label: str | None,
    ) -> _PathContext:
        if path_result is None:
            result = model.sample_prices(
                n_periods=n_periods,
                n_paths=1,
                frequency=self.scenario.simulation_frequency(),
                seed=seed,
            )
            path_index = 0
        else:
            result = path_result
        prices = self._extract_path_frame(result.prices, path_index)
        log_returns = self._extract_path_frame(result.log_returns, path_index)
        returns = np.expm1(log_returns)
        returns_df = self._returns_with_date(returns)
        returns_df = self._apply_cash_handling(returns_df)
        path_hash = self._hash_frame(prices)
        score_context = _PathContext(
            fold_id=fold_id,
            fold_label=fold_label,
            path_id=path_id,
            prices=prices,
            returns=returns_df,
            score_frame=pd.DataFrame(),
            path_hash=path_hash,
            seed=seed,
        )
        with use_metric_cache(score_context.metric_cache):
            score_frame = self._compute_score_frame(
                returns_df,
                config_data=self._path_aligned_base_config(score_context),
            )
        return _PathContext(
            fold_id=fold_id,
            fold_label=fold_label,
            path_id=path_id,
            prices=prices,
            returns=returns_df,
            score_frame=score_frame,
            metric_cache=score_context.metric_cache,
            path_hash=path_hash,
            seed=seed,
        )

    def _evaluate_strategy(
        self,
        strategy: StrategyVariant,
        context: _PathContext,
    ) -> StrategyEvaluation:
        strategy_seed = self._strategy_seed(context.path_id, strategy.name)
        config = self._build_strategy_config(strategy, strategy_seed, context)
        self._apply_regime_turnover_caps(config, context)
        if self._get_cost_process() is not None:
            # Scenario trading costs replace the engine's base trading-cost debit.
            # Sample against actual turnover, then debit the portfolio once below.
            config.portfolio["cost_model"] = {"per_trade_bps": 0.0, "half_spread_bps": 0.0}
            config.run["monthly_cost"] = 0.0
        with use_metric_cache(context.metric_cache):
            run_result = run_simulation(config, context.returns)
        metrics, source = self._extract_portfolio_metrics(run_result)
        raw_reason_code = (
            getattr(run_result.diagnostic, "reason_code", None)
            if run_result.diagnostic is not None
            else None
        )
        has_failure_diagnostic = _normalize_reason_code(raw_reason_code) is not None
        cost_payload = self._maybe_sample_costs(run_result, context, strategy)
        gross_returns = self._resolve_nav_return_series(run_result, prefer_user=True)
        net_returns = None
        cost_drag_applicable = False
        if cost_payload is not None:
            if isinstance(gross_returns, pd.Series) and not gross_returns.empty:
                # Multi-period costs are sparse rebalance debits. Preserve every
                # evaluated user-weighted return, charging zero on other dates.
                sampled_debits = cost_payload.transaction_costs.copy()
                if isinstance(gross_returns.index, pd.DatetimeIndex):
                    sampled_debits.index = pd.DatetimeIndex(pd.to_datetime(sampled_debits.index))
                if not sampled_debits.index.isin(gross_returns.index).all():
                    raise ValueError("Scenario cost dates do not match portfolio returns")
                debits = sampled_debits.reindex(gross_returns.index, fill_value=0.0)
                if gross_returns.isna().any() or debits.isna().any():
                    raise ValueError("Scenario costs or portfolio returns contain missing values")
                net_returns = gross_returns.astype(float) - debits
                details = run_result.details
                risk_free = details.get("risk_free_out_sample")
                if not isinstance(risk_free, pd.Series):
                    periods = details.get("period_results") or []
                    period_rf = [
                        entry["risk_free_out_sample"]
                        for entry in periods
                        if isinstance(entry, Mapping)
                        and isinstance(entry.get("risk_free_out_sample"), pd.Series)
                    ]
                    if period_rf:
                        risk_free = pd.concat(period_rf)
                        risk_free = risk_free[~risk_free.index.duplicated(keep="last")]
                    else:
                        path_returns = context.returns
                        dates = path_returns.index
                        if "Date" in path_returns.columns:
                            dates = pd.DatetimeIndex(path_returns["Date"])
                            path_returns = path_returns.reset_index(drop=True)
                        risk_free = resolve_risk_free_source(path_returns, config).risk_free
                        if isinstance(risk_free, pd.Series):
                            risk_free = pd.Series(risk_free.to_numpy(), index=dates)
                if isinstance(risk_free, pd.Series):
                    risk_free = risk_free.reindex(net_returns.index)
                else:
                    risk_free = pd.Series(float(risk_free), index=net_returns.index)
                net_stats = _compute_stats(
                    net_returns.to_frame("net"),
                    risk_free,
                    periods_per_year=self._resolve_net_periods_per_year(
                        net_returns, details, config
                    ),
                )["net"]
                metrics = self._stats_to_metrics(net_stats)
                source = "scenario_cost_net"
                cost_drag_applicable = cost_payload.total_cost_drag is not None
            else:
                metrics = dict(metrics)
                has_explicit_turnover = self._resolve_turnover_series(run_result, None) is not None
                cost_drag_applicable = (
                    not has_failure_diagnostic
                    and bool(metrics)
                    and has_explicit_turnover
                    and cost_payload.total_cost_drag is not None
                )
            metrics["total_cost_drag"] = (
                float(cost_payload.total_cost_drag)
                if cost_drag_applicable and cost_payload.total_cost_drag is not None
                else float("nan")
            )
        if (
            not metrics
            and not has_failure_diagnostic
            and isinstance(context.score_frame, pd.DataFrame)
            and not context.score_frame.empty
        ):
            fallback = context.score_frame.mean(numeric_only=True)
            metrics = {str(k): float(v) for k, v in fallback.items()}
            source = "score_frame_mean"
        diagnostic: dict[str, Any] | None = None
        if run_result.diagnostic is not None:
            diagnostic = {
                "reason_code": run_result.diagnostic.reason_code,
                "message": run_result.diagnostic.message,
            }
        portfolio_cfg = getattr(config, "portfolio", {})
        max_turnover = None
        if isinstance(portfolio_cfg, Mapping):
            max_turnover = portfolio_cfg.get("max_turnover")
        regime_cfg = getattr(config, "regime", None)
        regime_settings = (
            normalise_settings(regime_cfg) if isinstance(regime_cfg, Mapping) else None
        )
        turnover_series, binding, cap_series, cap_regimes = self._resolve_turnover_diagnostics(
            run_result,
            context,
            max_turnover=max_turnover,
            regime_settings=regime_settings,
        )
        if turnover_series is not None or binding is not None:
            if diagnostic is None:
                diagnostic = {}
            if turnover_series is not None:
                diagnostic["turnover"] = turnover_series
            if binding is not None:
                diagnostic["turnover_cap_binding"] = binding
            if cap_series is not None:
                diagnostic["turnover_cap"] = cap_series
            if cap_regimes is not None:
                diagnostic["turnover_cap_regime"] = cap_regimes
        if cost_payload is not None:
            if diagnostic is None:
                diagnostic = {}
            diagnostic["costs"] = dict(self._cost_payload_dict(cost_payload))
            if not cost_drag_applicable:
                diagnostic["costs"]["total_cost_drag"] = None
            if net_returns is not None:
                diagnostic["costs"]["gross_returns"] = gross_returns
                diagnostic["costs"]["net_returns"] = net_returns
                diagnostic["costs"]["applied_debits"] = debits
        nav_series = None
        try:
            nav_returns = net_returns if net_returns is not None else gross_returns
            nav_series = self._extract_nav_series(run_result, context, returns=nav_returns)
        except Exception as exc:
            self._logger.debug(
                "Failed to extract NAV series for path %s (%s): %s",
                context.path_id,
                strategy.name,
                exc,
            )
        if nav_series is not None:
            metrics = dict(metrics)
            metrics.update(self._nav_path_metrics(nav_series))
        return StrategyEvaluation(
            fold_id=context.fold_id,
            fold_label=context.fold_label,
            path_id=context.path_id,
            strategy_name=strategy.name,
            metrics=metrics,
            metric_source=source,
            path_hash=context.path_hash,
            seed=context.seed,
            diagnostic=diagnostic,
            turnover=turnover_series,
            turnover_cap_binding=binding,
            nav_series=nav_series,
        )

    @staticmethod
    def _resolve_net_periods_per_year(
        net_returns: pd.Series,
        details: Mapping[str, Any] | None,
        config: ConfigType,
    ) -> float:
        """Determine annualization periods from the evaluated net return series.

        Prefer the observed cadence of ``net_returns`` converted via
        :func:`trend_analysis.risk.periods_per_year_from_code` so resampled
        evaluations never inherit a higher-frequency raw input cadence. Fall
        back to recorded evaluation metadata or configured data frequency only
        when the evaluated index has fewer than two distinct datetime labels or
        cannot be classified.
        """
        index = net_returns.index
        dt_index: pd.DatetimeIndex | None = None
        if isinstance(index, pd.DatetimeIndex):
            dt_index = index
        elif isinstance(index, pd.PeriodIndex):
            dt_index = index.to_timestamp()
        elif not pd.api.types.is_numeric_dtype(index) and not pd.api.types.is_bool_dtype(index):
            try:
                parsed = pd.to_datetime(index, errors="coerce")
            except (TypeError, ValueError):
                parsed = None
            if parsed is not None and not pd.isna(parsed).any():
                dt_index = pd.DatetimeIndex(parsed)

        if dt_index is not None:
            unique_dates = dt_index.dropna().drop_duplicates()
            if len(unique_dates) >= 2:
                try:
                    freq_summary = detect_frequency(unique_dates)
                except ValueError:
                    pass
                else:
                    return float(periods_per_year_from_code(freq_summary.code))

        if isinstance(details, Mapping):
            raw_ppy = details.get("periods_per_year")
            if (
                not isinstance(raw_ppy, bool)
                and isinstance(raw_ppy, (int, float, np.integer, np.floating))
                and math.isfinite(float(raw_ppy))
                and float(raw_ppy) > 0.0
            ):
                return float(raw_ppy)
            periods = details.get("period_results")
            if isinstance(periods, Sequence):
                period_values: set[float] = set()
                for entry in periods:
                    if not isinstance(entry, Mapping):
                        continue
                    candidate = entry.get("periods_per_year")
                    if (
                        not isinstance(candidate, bool)
                        and isinstance(candidate, (int, float, np.integer, np.floating))
                        and math.isfinite(float(candidate))
                        and float(candidate) > 0.0
                    ):
                        period_values.add(float(candidate))
                if len(period_values) == 1:
                    return period_values.pop()

        data_cfg = getattr(config, "data", None)
        freq_code = data_cfg.get("frequency") if isinstance(data_cfg, Mapping) else None
        return float(periods_per_year_from_code(freq_code))

    def _apply_regime_turnover_caps(self, config: ConfigType, context: _PathContext) -> None:
        """Apply turnover-cap regime overrides to ``portfolio.max_turnover``.

        Supported shapes for ``portfolio.max_turnover`` are a numeric scalar or a
        regime mapping. Regime key aliases are normalized so ``calm``/``stress`` map
        to the canonical ``riskon``/``riskoff`` labels. Caps are applied when a
        regime mapping is provided and regime detection is enabled; they are
        bypassed when regime detection is disabled or no mapping can be resolved.
        Numeric coercion happens only in parse_regime_turnover_caps.
        """
        portfolio = getattr(config, "portfolio", None)
        if not isinstance(portfolio, Mapping):
            return
        max_turnover = portfolio.get("max_turnover")
        # Supported shapes for ``portfolio.max_turnover``:
        # - numeric scalar (int/float/np.number): apply as-is without regime lookup. Numeric
        #   coercion/validation happens only inside ``parse_regime_turnover_caps``.
        # - mapping: regime-conditioned caps; keys are normalized/aliased (case-insensitive,
        #   punctuation-stripped, calm/stress -> riskon/riskoff) via
        #   ``parse_regime_turnover_caps`` to canonical regime labels.
        # Caps are applied only when a mapping is provided and regime detection is enabled.
        # Single-period runs resolve the mapping to a scalar for the current path; if no
        # regime label can be resolved or the mapping is empty, the cap is left unchanged.
        # Multi-period runs keep the mapping so the engine can apply per-period caps.
        if max_turnover is None or not isinstance(max_turnover, Mapping):
            return

        multi_period_cfg = getattr(config, "multi_period", None)
        multi_period_enabled = isinstance(multi_period_cfg, Mapping)
        # Control flow:
        # - Single-period runs resolve the mapping to a scalar for the current path.
        # - Multi-period runs keep the mapping so the engine can apply per-period caps.
        if multi_period_enabled:
            resolved: float | Mapping[str, Any] | None = max_turnover
        else:
            resolved = self._resolve_turnover_cap_for_context(config, context, max_turnover)
        if resolved is None or resolved is max_turnover:
            return
        if isinstance(portfolio, dict):
            portfolio["max_turnover"] = resolved

    def _resolve_turnover_cap_for_context(
        self,
        config: ConfigType,
        context: _PathContext,
        max_turnover: Mapping[str, Any],
    ) -> float | Mapping[str, Any] | None:
        regime_cfg = getattr(config, "regime", None)
        if not isinstance(regime_cfg, Mapping):
            return max_turnover
        settings = normalise_settings(regime_cfg)
        if not settings.enabled or not settings.proxy:
            return max_turnover
        split_cfg = getattr(config, "sample_split", None)
        in_sample_returns = self._in_sample_returns(context.returns, split_cfg)
        proxy_col = self._resolve_regime_proxy_column(
            in_sample_returns,
            settings.proxy,
            getattr(config, "benchmarks", None),
        )
        if proxy_col is None:
            return max_turnover
        proxy_series = self._build_regime_proxy_series(in_sample_returns, proxy_col)
        if proxy_series is None or proxy_series.empty:
            return max_turnover
        data_cfg = getattr(config, "data", None)
        freq = None
        if isinstance(data_cfg, Mapping):
            freq = data_cfg.get("frequency")
        freq_label = str(freq or "M")
        periods_per_year = periods_per_year_from_code(freq_label)
        proxy_values = tuple(float(value) for value in proxy_series.to_numpy())
        proxy_window = (
            proxy_series.index[0],
            proxy_series.index[-1],
            len(proxy_series),
            proxy_values,
        )
        cache_key = self._regime_cache_key(
            context,
            proxy_col,
            proxy_window,
            freq_label,
            periods_per_year,
            settings,
        )
        regimes = self._regime_cache.get(cache_key)
        if regimes is None:
            regimes = compute_regimes(
                proxy_series,
                settings,
                freq=freq_label,
                periods_per_year=periods_per_year,
            )
            self._regime_cache[cache_key] = regimes
        if regimes.empty:
            return max_turnover
        regime_label = str(regimes.iloc[-1])
        parsed = parse_regime_turnover_caps(max_turnover, settings)
        resolved = self._resolve_turnover_cap_from_parsed(parsed, regime_label, settings)
        if resolved is None:
            return max_turnover
        return resolved

    def _resolve_turnover_cap_from_parsed(
        self,
        parsed: dict[str, float] | float | None,
        regime_label: str | None,
        settings: Any,
    ) -> float | None:
        if parsed is None:
            return None
        if not isinstance(parsed, Mapping):
            return parsed

        def _lookup(label: str | None) -> float | None:
            normalized = normalize_regime_key(label)
            if not normalized:
                return None
            if normalized in parsed:
                return parsed[normalized]
            return None

        if regime_label:
            resolved = _lookup(regime_label)
            if resolved is not None:
                return resolved

        default_label = getattr(settings, "default_label", None)
        resolved = _lookup(default_label)
        if resolved is not None:
            return resolved

        for fallback in ("default", "all", "any"):
            if fallback in parsed:
                return parsed[fallback]
        return None

    def _regime_cache_key(
        self,
        context: _PathContext,
        proxy_col: str,
        proxy_window: tuple[object, ...],
        freq_label: str,
        periods_per_year: float,
        settings: Any,
    ) -> tuple[object, ...]:
        return (
            context.path_hash,
            proxy_col,
            proxy_window,
            freq_label,
            periods_per_year,
            getattr(settings, "method", None),
            getattr(settings, "lookback", None),
            getattr(settings, "smoothing", None),
            getattr(settings, "threshold", None),
            getattr(settings, "neutral_band", None),
            getattr(settings, "min_obs", None),
            getattr(settings, "risk_on_label", None),
            getattr(settings, "risk_off_label", None),
            getattr(settings, "default_label", None),
            getattr(settings, "annualise_volatility", None),
        )

    @staticmethod
    def _in_sample_returns(returns: pd.DataFrame, split_cfg: Any) -> pd.DataFrame:
        """Restrict returns to the resolved in-sample window for regime proxies."""
        split = _resolve_sample_split(returns, split_cfg or {})
        if "Date" not in returns.columns:
            return returns
        dates = pd.to_datetime(returns["Date"], errors="coerce")
        in_start = resolve_period_bound(split["in_start"], bound="start")
        in_end = resolve_period_bound(split["in_end"], bound="end")
        mask = (dates >= in_start) & (dates <= in_end)
        if not mask.any():
            return returns
        return returns.loc[mask].reset_index(drop=True)

    def _resolve_regime_proxy_column(
        self,
        returns: pd.DataFrame,
        proxy: str,
        benchmarks: Mapping[str, Any] | None,
    ) -> str | None:
        columns = returns.columns
        if proxy in columns:
            return proxy
        proxy_lower = str(proxy).lower()
        if isinstance(benchmarks, Mapping):
            for key, value in benchmarks.items():
                if proxy_lower == str(key).lower() and value in columns:
                    return str(value)
                if proxy_lower == str(value).lower() and value in columns:
                    return str(value)
        for col in columns:
            if proxy_lower == str(col).lower():
                return str(col)
        return None

    def _build_regime_proxy_series(self, returns: pd.DataFrame, proxy_col: str) -> pd.Series | None:
        if proxy_col not in returns.columns:
            return None
        if "Date" in returns.columns:
            index = pd.to_datetime(returns["Date"], errors="coerce")
        else:
            index = returns.index
        series = pd.Series(returns[proxy_col].to_numpy(), index=index)
        return series.dropna()

    def _compute_n_periods(self) -> int:
        settings = self._settings()
        frequency = settings.frequency
        horizon_years = settings.horizon_years
        if frequency is None:
            raise ValueError("monte_carlo.frequency is required")
        if horizon_years is None:
            raise ValueError("monte_carlo.horizon_years is required")
        periods_per_year = periods_per_year_from_code(self.scenario.simulation_frequency())
        n_periods = int(math.ceil(float(horizon_years) * periods_per_year))
        return max(n_periods, 1)

    def _resolve_jobs(self, jobs: int | None) -> int:
        requested = jobs if jobs is not None else self._settings().jobs
        if requested is None:
            return 1
        try:
            count = int(requested)
        except (TypeError, ValueError):
            return 1
        return max(count, 1)

    def _effective_history_for_strategy_resolution(
        self, history: pd.DataFrame | None = None
    ) -> pd.DataFrame | None:
        if history is not None:
            return history
        if self._price_history is not None:
            return self._price_history
        data_cfg = self._base_config.get("data", {})
        csv_path = data_cfg.get("csv_path") if isinstance(data_cfg, Mapping) else None
        if not csv_path:
            return None
        candidate = Path(str(csv_path))
        if not candidate.is_file() and not candidate.is_absolute():
            base_parent = self._base_config_path().parent
            alt = base_parent / candidate
            if alt.is_file():
                candidate = alt
        if not candidate.is_file():
            return None
        return self._load_history_from_path(candidate)

    def _history_for_universe_count(self, history: pd.DataFrame) -> pd.DataFrame:
        data_cfg = self._base_config.get("data")
        data_settings = data_cfg if isinstance(data_cfg, Mapping) else {}
        date_col = str(data_settings.get("date_column") or "Date").strip()

        work = history.copy()
        if date_col in work.columns and work.columns.tolist().count(date_col) == 1:
            if isinstance(work.index, pd.DatetimeIndex) and work.index.name == date_col:
                work = work.reset_index(drop=True)
        elif date_col not in work.columns:
            if isinstance(work.index, pd.DatetimeIndex) or work.index.name:
                work = work.reset_index(names=date_col)
            elif not work.empty:
                work = work.reset_index()
        return work

    def _investable_column_count(self, history: pd.DataFrame | None) -> int | None:
        """Compute investable fund column count from effective history.

        Uses the same risk-free resolution and index exclusions as selection
        so sampled top-N validation matches the runtime fund universe.
        """
        if history is None:
            return None
        if history.empty and not list(history.columns):
            return 0

        work = self._history_for_universe_count(history)

        data_cfg = self._base_config.get("data")
        data_settings = data_cfg if isinstance(data_cfg, Mapping) else {}
        date_col = str(data_settings.get("date_column") or "Date").strip()

        portfolio_cfg = self._base_config.get("portfolio")
        portfolio_settings = portfolio_cfg if isinstance(portfolio_cfg, Mapping) else {}
        indices_raw = portfolio_settings.get("indices_list")
        if indices_raw is None:
            indices_raw = data_settings.get("indices_list")
        indices_list = (
            [str(item) for item in indices_raw]
            if isinstance(indices_raw, (list, tuple, set))
            else None
        )
        benchmarks = self._base_config.get("benchmarks")
        resolved_indices = _resolve_indices_list(work, indices_list, benchmarks)

        risk_free_column, allow_fallback = resolve_risk_free_settings(data_settings)
        if risk_free_column:
            allow_fallback = False
        elif not allow_fallback:
            allow_fallback = False
        elif self._should_inject_cash(self._base_metrics_settings()):
            allow_fallback = False

        try:
            _rf_col, fund_cols, _source = _resolve_risk_free_column(
                work,
                date_col=date_col,
                indices_list=resolved_indices or None,
                risk_free_column=risk_free_column,
                allow_risk_free_fallback=allow_fallback,
            )
            return len(fund_cols)
        except Exception as exc:
            self._logger.warning(
                "Risk-free fallback probe failed while computing investable column count: %s",
                exc,
            )
            columns = [str(col) for col in work.columns]
            col_lut = {col.strip().lower(): col for col in columns}
            excluded: set[str] = set()
            if date_col:
                matched_date = col_lut.get(date_col.lower())
                if matched_date is not None:
                    excluded.add(matched_date)
            for bench_col in resolved_indices:
                excluded.add(bench_col)
            if risk_free_column:
                matched_rf = col_lut.get(str(risk_free_column).strip().lower())
                if matched_rf is not None:
                    excluded.add(matched_rf)
            numeric_cols = [str(col) for col in work.select_dtypes("number").columns]
            candidate_columns = numeric_cols if numeric_cols or not work.empty else columns
            return sum(1 for col in candidate_columns if col not in excluded)

    def _resolve_strategies(self, *, history: pd.DataFrame | None = None) -> list[StrategyVariant]:
        strategy_set = self._strategy_set()
        variants: list[StrategyVariant] = []
        curated = strategy_set.get("curated")
        if isinstance(curated, list) and curated:
            for item in curated:
                if isinstance(item, StrategyVariant):
                    variants.append(item)
                elif isinstance(item, str):
                    variants.append(StrategyVariant(name=item))
        sampled_cfg = strategy_set.get("sampled")
        investable_count: int | None = None
        if isinstance(sampled_cfg, Mapping) and sampled_cfg.get("enabled", True) is True:
            effective_history = self._effective_history_for_strategy_resolution(history)
            investable_count = self._investable_column_count(effective_history)
        sampled = self._resolve_sampled_strategies(
            strategy_set,
            existing=variants,
            investable_count=investable_count,
        )
        if sampled:
            variants.extend(sampled)
        if not variants:
            variants = [StrategyVariant(name="base")]
        return variants

    def _resolve_sampled_strategies(
        self,
        strategy_set: Mapping[str, Any],
        *,
        existing: Sequence[StrategyVariant],
        investable_count: int | None = None,
    ) -> list[StrategyVariant]:
        sampled = strategy_set.get("sampled")
        if not isinstance(sampled, Mapping):
            return []
        enabled = sampled.get("enabled", True)
        if isinstance(enabled, bool):
            if not enabled:
                return []
        elif enabled is None:
            return []
        else:
            raise ValueError("strategy_set.sampled.enabled must be a bool")

        n_value = sampled.get("n_strategies")
        if n_value is None:
            raise ValueError("strategy_set.sampled.n_strategies is required")
        try:
            n_strategies = int(n_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("strategy_set.sampled.n_strategies must be an integer") from exc
        if n_strategies < 1:
            raise ValueError("strategy_set.sampled.n_strategies must be >= 1")

        sampling = sampled.get("sampling")
        if not isinstance(sampling, Mapping):
            raise ValueError("strategy_set.sampled.sampling must be a mapping")

        name_prefix = sampled.get("name_prefix", "sampled")
        seed = sampled.get("seed", self._settings().seed)
        if seed is None:
            seed = self._settings().seed
        if seed is not None:
            try:
                seed = int(seed)
            except (TypeError, ValueError) as exc:
                raise ValueError("strategy_set.sampled.seed must be an integer") from exc

        max_rejection_attempts = sampled.get("max_rejection_attempts", 1000)
        try:
            max_rejection_attempts = int(max_rejection_attempts)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "strategy_set.sampled.max_rejection_attempts must be an integer"
            ) from exc
        if max_rejection_attempts < 0:
            raise ValueError("strategy_set.sampled.max_rejection_attempts must be >= 0")

        existing_names = [variant.name for variant in existing]
        top_n_constraint = (
            build_top_n_constraint(investable_count, self._base_config)
            if investable_count is not None
            else None
        )
        try:
            return sample_strategy_variants(
                sampling,
                n_strategies,
                seed=seed,
                top_n_constraint=top_n_constraint,
                max_rejection_attempts=max_rejection_attempts,
                name_prefix=str(name_prefix),
                existing_names=existing_names,
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    def _build_price_model(
        self,
        history: pd.DataFrame | None = None,
        *,
        calibration_start: pd.Timestamp | None = None,
        calibration_end: pd.Timestamp | None = None,
    ) -> Any:
        from .registry import normalize_return_model

        model_spec = normalize_return_model(self.scenario.return_model)
        kind = model_spec["kind"]
        params = model_spec["params"]
        frequency = self.scenario.simulation_frequency()
        model: Any
        if kind in {"stationary_bootstrap", "bootstrap"}:
            mean_block_len = params.get("mean_block_len", params.get("block_size", 6))
            calibration_window = params.get("calibration_window")
            model = StationaryBootstrapModel(
                mean_block_len=mean_block_len,
                calibration_window=calibration_window,
                frequency=frequency,
            )
        elif kind in {"regime_bootstrap", "regime_conditioned"}:
            mean_block_len = params.get("mean_block_len", params.get("block_size", 6))
            calibration_window = params.get("calibration_window")
            model = RegimeConditionedBootstrapModel(
                mean_block_len=mean_block_len,
                calibration_window=calibration_window,
                frequency=frequency,
                regime_proxy_column=params.get("regime_proxy_column"),
                threshold_percentile=params.get("threshold_percentile", 75.0),
                lookback=params.get("lookback", 20),
            )
        else:
            raise ValueError(f"Unsupported return model '{kind}'")

        resolved_history = history if history is not None else self._resolve_price_history()
        if calibration_start is not None or calibration_end is not None:
            normalized, _summary = normalize_price_frequency(resolved_history, frequency)
            windowed = normalized.loc[calibration_start:calibration_end]
            if windowed.empty:
                raise ValueError(
                    "fold calibration window produced no history data "
                    f"({calibration_start} to {calibration_end})"
                )
            resolved_history = windowed
        return model.fit(resolved_history, frequency=frequency)

    def _resolve_folds(self, history: pd.DataFrame) -> list[Fold]:
        if not self.scenario.enable_fold_runs:
            return []
        folds_config = cast(Mapping[str, Any] | None, self.scenario.folds)
        generator = FoldGenerator.from_config(
            folds_config,
            bootstrap_mean_block_len=self._bootstrap_mean_block_len(),
        )
        if generator is None:
            return []
        folds = generator.generate(history.index)
        self._warn_short_fold_calibration_windows(generator, folds, history.index)
        return folds

    def _bootstrap_mean_block_len(self) -> float | None:
        return_model = self.scenario.return_model
        if not isinstance(return_model, Mapping):
            return None
        params = return_model.get("params")
        if not isinstance(params, Mapping):
            return None
        if "mean_block_len" not in params and "block_size" not in params:
            # Default block size in _build_price_model is 6; align here for consistency
            return 6.0
        raw = params.get("mean_block_len", params.get("block_size"))
        try:
            value = float(cast(SupportsFloat | str, raw))
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        return value

    def _warn_short_fold_calibration_windows(
        self,
        generator: FoldGenerator,
        folds: Sequence[Fold],
        index: pd.DatetimeIndex,
    ) -> None:
        if not folds:
            return
        min_obs = generator.effective_min_calibration_observations(index)
        for fold in folds:
            count = fold.calibration_observations
            if count is None:
                count = count_calibration_observations(
                    fold.calibration_start,
                    fold.calibration_end,
                    index,
                )
            if count < min_obs:
                label = fold.label or str(fold.fold_id)
                self._logger.warning(
                    "Fold %s has %s calibration observations (minimum %s)",
                    label,
                    count,
                    min_obs,
                )

    def _slice_history(self, history: pd.DataFrame, fold: Fold) -> pd.DataFrame:
        sliced = history.loc[fold.calibration_start : fold.calibration_end]
        if sliced.empty:
            raise ValueError(
                "fold calibration window produced no history data "
                f"({fold.calibration_start} to {fold.calibration_end})"
            )
        return sliced

    def _resolve_price_history(self) -> pd.DataFrame:
        if self._price_history is not None:
            return self._price_history.copy()
        data_cfg = self._base_config.get("data", {})
        csv_path = data_cfg.get("csv_path")
        if csv_path:
            return self._load_history_from_path(Path(str(csv_path)))
        raise ValueError("price_history must be provided or data.csv_path must be configured")

    def _load_history_from_path(self, path: Path) -> pd.DataFrame:
        return load_price_history(path)

    def _returns_to_prices(self, returns: pd.DataFrame) -> pd.DataFrame:
        if returns.empty:
            raise ValueError("returns data must not be empty")
        if (returns <= -1.0).any().any():
            raise ValueError("returns contain values <= -1; cannot convert to prices")
        prices = (1.0 + returns).cumprod() * 100.0
        return prices

    def _build_seeds(self) -> tuple[list[int | None], list[int | None]]:
        settings = self._settings()
        n_paths = settings.n_paths
        if n_paths is None:
            raise ValueError("monte_carlo.n_paths is required")
        seed_manager = self._get_seed_manager()
        if seed_manager is None:
            path_seeds: list[int | None] = [None] * n_paths
            strategy_seeds: list[int | None] = [None] * n_paths
            return path_seeds, strategy_seeds
        path_seeds = [seed_manager.get_path_seed(path_id) for path_id in range(n_paths)]
        strategy_seeds = [
            seed_manager.get_strategy_seed(path_id, _STRATEGY_SELECTION_SEED_TAG)
            for path_id in range(n_paths)
        ]
        return path_seeds, strategy_seeds

    def _build_strategy_config(
        self,
        strategy: StrategyVariant,
        seed: int | None,
        context: _PathContext | None = None,
    ) -> ConfigType:
        merged = strategy.apply_to(self._base_config)
        self._apply_strategy_guards(merged)
        self._apply_turnover_guard_distribution(merged, strategy, seed)
        self._align_path_windows(merged, context)
        if seed is not None:
            merged["seed"] = int(seed)
        return Config(**merged)

    def _path_aligned_base_config(self, context: _PathContext) -> dict[str, Any]:
        merged = dict(self._base_config)
        self._align_path_windows(merged, context)
        return merged

    def _align_path_windows(
        self, merged: dict[str, Any], context: _PathContext | None = None
    ) -> None:
        """Align a simulated path's analysis windows to the path's own dates.

        A Monte Carlo path is a *forward* projection over the simulation horizon
        (e.g. ``2025``..``2026``), so the windows used to score and evaluate it
        must be derived from the path itself. The historical windows baked into
        ``base_config`` -- the ``multi_period`` schedule (e.g. ``1990``..
        ``2024``) and a fixed-date ``sample_split`` (e.g. ``2017-12-31``) -- do
        not overlap the simulated horizon, so every in/out window comes back
        empty: the multi-period engine returns no periods (no NAV paths) and the
        single-period split yields no metrics.

        We therefore:

        * Replace ``sample_split`` with a data-relative *ratio* split, which
          derives the in/out boundary from whatever returns ``run_simulation``
          receives and so always lands inside the simulated horizon. An existing
          ratio split's ratio is preserved; otherwise it defaults to 0.7.
        * Re-base ``multi_period`` onto the simulated path's dates and keep it
          only when its schedule still yields at least one window over that span
          (see :meth:`_align_multi_period`); a long historical schedule that
          cannot fit the horizon is dropped so the ratio split takes over.
        * Cap the rolling lookbacks ``vol_adjust.window`` and the trend
          ``signals.window`` -- tuned for long real history (defaults.yml and
          the UI both use 63 periods) -- at the active multi-period in-sample
          span when one is retained, otherwise at half the horizon. Left
          uncapped they never fill on a short path, the volatility estimate /
          trend signal is all-NaN, and the weights collapse to a 100% cash
          portfolio (flat NAV, NaN Sharpe). Windows that already fit are
          untouched.
        """
        # Keep the evaluator's data frequency. It can aggregate the simulated
        # path (for example, daily observations) to its configured cadence.
        ratio = 0.7
        existing = merged.get("sample_split")
        if isinstance(existing, Mapping) and str(existing.get("method", "")).lower() == "ratio":
            ratio_value = existing.get("ratio")
            try:
                candidate = float(ratio_value) if ratio_value is not None else None
            except (TypeError, ValueError):
                candidate = None
            if candidate is not None and 0.0 < candidate < 1.0:
                ratio = candidate
        merged["sample_split"] = {"method": "ratio", "ratio": ratio}
        multi_period_max_window = self._align_multi_period(merged, context)
        horizon_rows = self._compute_n_periods()
        if context is not None and isinstance(context.returns, pd.DataFrame):
            horizon_rows = max(1, len(context.returns))
        fallback_window = min(max(2, horizon_rows // 2), horizon_rows)
        max_window = multi_period_max_window or fallback_window
        self._fit_vol_adjust_window(merged, max_window)
        self._fit_signal_window(merged, max_window)

    def _align_multi_period(
        self, merged: dict[str, Any], context: _PathContext | None
    ) -> int | None:
        """Re-base ``multi_period`` onto the path span, keeping it only if viable.

        The base config's multi-period window is expressed in absolute historical
        dates. Re-base its ``start``/``end`` onto the simulated path's date span
        and keep the schedule only when it still produces at least one rolling
        window there (e.g. a monthly 2-in/2-out schedule over a 6-month path). A
        long schedule that cannot fit the horizon (e.g. defaults.yml's annual
        3-in/1-out over a sub-2-year path) is dropped so the data-relative ratio
        split drives a single in/out evaluation instead.
        """
        multi_period = merged.get("multi_period")
        if not isinstance(multi_period, Mapping):
            merged.pop("multi_period", None)
            return None
        span = self._path_period_span(context)
        if span is None:
            merged.pop("multi_period", None)
            return None
        start, end = span
        rewritten = {**multi_period, "start": start, "end": end}
        from ..multi_period.scheduler import generate_periods

        try:
            periods = generate_periods({"multi_period": rewritten})
        except Exception as exc:  # pragma: no cover - defensive
            self._logger.debug("multi_period re-base failed; dropping for path eval: %s", exc)
            periods = []
        if periods:
            merged["multi_period"] = rewritten
            return self._multi_period_in_sample_cap(context, periods)
        else:
            merged.pop("multi_period", None)
        return None

    @staticmethod
    def _multi_period_in_sample_cap(
        context: _PathContext | None, periods: Sequence[Any]
    ) -> int | None:
        """Return the shortest retained in-sample row count for path windows."""
        if context is None:
            return None
        returns = getattr(context, "returns", None)
        if not isinstance(returns, pd.DataFrame) or "Date" not in returns.columns:
            return None
        dates = pd.to_datetime(returns["Date"], errors="coerce").dropna()
        if dates.empty:
            return None
        caps: list[int] = []
        for period in periods:
            in_start = getattr(period, "in_start", None)
            in_end = getattr(period, "in_end", None)
            if in_start is None or in_end is None:
                continue
            start = pd.to_datetime(in_start, errors="coerce")
            end = pd.to_datetime(in_end, errors="coerce")
            if pd.isna(start) or pd.isna(end):
                continue
            count = int(((dates >= start) & (dates <= end)).sum())
            if count > 0:
                caps.append(count)
        return max(1, min(caps)) if caps else None

    @staticmethod
    def _path_period_span(context: _PathContext | None) -> tuple[str, str] | None:
        """Return the (start, end) ``YYYY-MM`` span of a path's simulated dates."""
        if context is None:
            return None
        returns = getattr(context, "returns", None)
        if not isinstance(returns, pd.DataFrame) or "Date" not in returns.columns:
            return None
        dates = pd.to_datetime(returns["Date"], errors="coerce").dropna()
        if dates.empty:
            return None
        return dates.min().strftime("%Y-%m"), dates.max().strftime("%Y-%m")

    def _fit_vol_adjust_window(self, merged: dict[str, Any], max_window: int) -> None:
        """Cap an over-long vol-adjust rolling window at ``max_window``.

        See :meth:`_align_path_windows`: a window longer than the simulated
        horizon leaves the rolling volatility estimate all-NaN, collapsing the
        vol-scaled weights to a 100% cash portfolio.
        """
        vol_adjust = merged.get("vol_adjust")
        if not isinstance(vol_adjust, Mapping) or not vol_adjust.get("enabled", False):
            return
        window = vol_adjust.get("window")
        if isinstance(window, Mapping):
            window_length = window.get("length")
            try:
                length = int(window_length) if window_length is not None else None
            except (TypeError, ValueError):
                return
            if length is None:
                return
            if length > max_window:
                new_window = dict(window)
                new_window["length"] = max_window
                merged["vol_adjust"] = {**vol_adjust, "window": new_window}
        elif window is not None:
            try:
                length = int(window)
            except (TypeError, ValueError):
                return
            if length > max_window:
                merged["vol_adjust"] = {**vol_adjust, "window": max_window}

    def _fit_signal_window(self, merged: dict[str, Any], max_window: int) -> None:
        """Cap an over-long trend ``signals.window`` at ``max_window``.

        See :meth:`_align_path_windows`: the UI builds a ``tsmom`` signal with a
        63-period window, which is entirely NaN on a short simulated in-sample
        so no fund earns a position and the portfolio is 100% cash.
        """
        signals = merged.get("signals")
        if not isinstance(signals, Mapping):
            return
        window = signals.get("window")
        if window is None:
            return
        try:
            length = int(window)
        except (TypeError, ValueError):
            return
        updated: dict[str, Any] | None = None
        effective_window = length
        if length > max_window:
            updated = {**signals, "window": max_window}
            effective_window = max_window
        min_periods = signals.get("min_periods")
        try:
            min_length = int(min_periods) if min_periods is not None else None
        except (TypeError, ValueError):
            min_length = None
        if min_length is not None and min_length > effective_window:
            updated = {**signals} if updated is None else updated
            updated["min_periods"] = effective_window
        if updated is not None:
            merged["signals"] = updated

    def _apply_strategy_guards(self, merged: dict[str, Any]) -> None:
        strategy_set = self._strategy_set()
        guards = strategy_set.get("guards")
        if not isinstance(guards, Mapping):
            return
        portfolio = merged.setdefault("portfolio", {})
        if not isinstance(portfolio, dict):
            return
        if "max_turnover" in guards:
            guard_value = guards.get("max_turnover")
            if isinstance(guard_value, Mapping):
                if _is_distribution_mapping(guard_value):
                    return
                portfolio["max_turnover"] = dict(guard_value)
                return
            if guard_value is None:
                return
            portfolio["max_turnover"] = _coerce_turnover_guard(guard_value)

    def _apply_turnover_guard_distribution(
        self,
        merged: dict[str, Any],
        strategy: StrategyVariant,
        seed: int | None,
    ) -> None:
        distribution = self._resolve_turnover_guard_distribution()
        if distribution is None:
            return
        if _has_turnover_override(strategy):
            return
        portfolio = merged.setdefault("portfolio", {})
        if not isinstance(portfolio, dict):
            return
        rng = random.Random(seed) if seed is not None else random.Random()
        try:
            value = float(distribution.sample(rng))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{_TURNOVER_GUARD_PATH} distribution must sample numeric values"
            ) from exc
        portfolio["max_turnover"] = value

    def _resolve_turnover_guard_distribution(self) -> Any:
        strategy_set = self._strategy_set()
        guards = strategy_set.get("guards")
        if not isinstance(guards, Mapping):
            return None
        if "max_turnover" not in guards:
            return None
        guard_value = guards.get("max_turnover")
        if isinstance(guard_value, Mapping):
            if _is_distribution_mapping(guard_value):
                return parse_distribution(guard_value, path=_TURNOVER_GUARD_PATH)
            return None
        if guard_value is None:
            return None
        if _is_number(guard_value):
            return None
        _coerce_turnover_guard(guard_value)
        return None

    def _compute_score_frame(
        self, returns: pd.DataFrame, config_data: Mapping[str, Any] | None = None
    ) -> pd.DataFrame:
        try:
            config = Config(**(config_data or self._base_config))
        except (TypeError, ValueError) as exc:
            self._logger.warning("Failed to parse base config for score frame: %s", exc)
            return pd.DataFrame()
        try:
            split = _resolve_sample_split(returns, config.sample_split)
            metrics_raw = config.metrics.get("registry")
            if not metrics_raw:
                metrics_raw = ["annual_return", "volatility", "sharpe_ratio"]
            metrics = canonical_metric_list(metrics_raw)
            data_settings = config.data or {}
            metrics_settings = config.metrics or {}
            use_resolver = self._should_resolve_risk_free(data_settings, metrics_settings)
            risk_free_value: float | pd.Series | None = None
            if use_resolver:
                resolution = resolve_risk_free_source(returns, config)
                risk_free_value = resolution.risk_free
                if isinstance(risk_free_value, pd.Series):
                    date_col = str(data_settings.get("date_column") or "Date")
                    if date_col in returns.columns:
                        risk_free_value = pd.Series(
                            risk_free_value.to_numpy(),
                            index=pd.to_datetime(returns[date_col].values),
                            name=risk_free_value.name,
                        )
            stats_cfg = RiskStatsConfig(
                metrics_to_run=metrics,
                risk_free=(
                    float(risk_free_value) if isinstance(risk_free_value, (int, float)) else 0.0
                ),
                periods_per_year=int(periods_per_year_from_code(config.data.get("frequency"))),
            )
            return single_period_run(
                returns,
                split["in_start"],
                split["in_end"],
                stats_cfg=stats_cfg,
                risk_free=risk_free_value,
            )
        except Exception as exc:
            self._logger.debug("Failed to compute score frame: %s", exc)
            return pd.DataFrame()

    def _warn_cash_once(self, msg: str, *args: object) -> None:
        """Emit a CASH-injection warning at most once per runner lifetime."""
        if self._cash_injection_warned:
            return
        self._cash_injection_warned = True
        self._logger.warning(msg, *args)

    def _should_resolve_risk_free(
        self,
        data_settings: Mapping[str, Any],
        metrics_settings: Mapping[str, Any],
    ) -> bool:
        """Return whether risk-free resolution should run for score/cash handling."""
        override_enabled = self._should_inject_cash(metrics_settings)
        risk_free_column = str(data_settings.get("risk_free_column") or "").strip()
        has_risk_free_column = bool(risk_free_column)
        fallback_enabled = data_settings.get("allow_risk_free_fallback") is True
        return override_enabled or has_risk_free_column or fallback_enabled

    def _should_inject_cash(self, metrics_settings: Mapping[str, Any]) -> bool:
        """Return whether CASH should be injected into simulated returns."""
        return bool(metrics_settings.get("rf_override_enabled", False))

    def _base_metrics_settings(self) -> Mapping[str, Any]:
        """Return raw metrics settings from base config for gate evaluation."""
        if isinstance(self._base_config, Mapping):
            metrics_settings = self._base_config.get("metrics")
            if isinstance(metrics_settings, Mapping):
                return metrics_settings
        return {}

    def _apply_cash_handling(self, returns: pd.DataFrame) -> pd.DataFrame:
        existing_cash = any(str(col).upper() == "CASH" for col in returns.columns)
        if existing_cash:
            return returns
        if returns.empty:
            return returns
        metrics_settings = self._base_metrics_settings()
        inject_cash = self._should_inject_cash(metrics_settings)
        if not inject_cash:
            self._warn_cash_once(
                "CASH injection skipped: gate=false (metrics.rf_override_enabled=%s)",
                bool(metrics_settings.get("rf_override_enabled", False)),
            )
            return returns
        try:
            config = Config(**self._base_config)
        except Exception:
            self._warn_cash_once("CASH injection skipped: failed to parse base config")
            return returns
        try:
            resolution = resolve_risk_free_source(returns, config)
        except Exception as exc:
            self._warn_cash_once("CASH injection failed: %s", exc)
            return returns
        risk_free = resolution.risk_free
        if isinstance(risk_free, (int, float)):
            cash_values = pd.Series(
                np.full(len(returns), float(risk_free), dtype=float),
                index=returns.index,
                name="CASH",
            )
        elif isinstance(risk_free, pd.Series):
            cash_values = pd.to_numeric(risk_free, errors="coerce")
            if not cash_values.index.equals(returns.index):
                cash_values = cash_values.reindex(returns.index)
        else:
            self._warn_cash_once(
                "CASH injection skipped: resolved risk-free source has unsupported type "
                "(source=%s, type=%s)",
                getattr(resolution, "source", "unknown"),
                type(risk_free).__name__,
            )
            return returns
        if cash_values.isna().any():
            self._warn_cash_once(
                "CASH injection skipped: resolved risk-free series contains NaN values"
            )
            return returns
        out = returns.copy()
        out["CASH"] = cash_values.to_numpy(dtype=float, copy=False)
        return out

    def _extract_portfolio_metrics(self, run_result: Any) -> tuple[dict[str, float], str | None]:
        """Return per-path metrics for the evaluated strategy's portfolio.

        The single-period ``run_simulation`` metrics frame is indexed *per
        fund*, so ``_extract_metrics`` (written for the multi-period frame keyed
        by weighting scheme) falls through to its first row -- an arbitrary
        constituent fund rather than the strategy. For the Monte Carlo summary
        and Sharpe distribution we want the out-of-sample *portfolio* stats, so
        prefer the user-weighted result, then the equal-weighted fallback, and
        only then the metrics frame for callers/tests that populate just that.
        """
        details = getattr(run_result, "details", None)
        if isinstance(details, Mapping):
            for key in ("out_user_stats", "out_ew_stats"):
                metrics = self._stats_to_metrics(details.get(key))
                if metrics:
                    return metrics, key
        return self._extract_metrics(getattr(run_result, "metrics", None))

    @staticmethod
    def _stats_to_metrics(stats: Any) -> dict[str, float]:
        """Coerce a portfolio stats object/mapping into a flat float metrics dict."""
        if stats is None:
            return {}
        items: Iterable[tuple[Any, Any]]
        if isinstance(stats, pd.Series):
            items = stats.items()
        elif isinstance(stats, Mapping):
            items = stats.items()
        elif hasattr(stats, "__dict__"):
            items = vars(stats).items()
        else:
            return {}
        metrics: dict[str, float] = {}
        for key, value in items:
            if value is None or isinstance(value, bool):
                continue
            if not isinstance(value, (int, float, np.floating, np.integer)):
                continue
            numeric = float(value)
            if not math.isfinite(numeric):
                continue
            metrics[str(key)] = numeric
        return metrics

    def _extract_metrics(self, metrics_df: pd.DataFrame) -> tuple[dict[str, float], str | None]:
        if metrics_df is None or metrics_df.empty:
            return {}, None
        source = None
        if "user_weight" in metrics_df.index:
            row = metrics_df.loc["user_weight"]
            source = "user_weight"
        elif "equal_weight" in metrics_df.index:
            row = metrics_df.loc["equal_weight"]
            source = "equal_weight"
        else:
            row = metrics_df.iloc[0]
            try:
                source = str(metrics_df.index[0])
            except Exception:
                source = None
        return {str(k): float(v) for k, v in row.items()}, source

    def _maybe_sample_costs(
        self,
        run_result: Any,
        context: _PathContext,
        strategy: StrategyVariant,
    ) -> CostProcessOutput | None:
        cost_process = self._get_cost_process()
        if cost_process is None:
            return None
        out_index = self._resolve_cost_index(run_result, context)
        if out_index is None or len(out_index) == 0:
            return None
        regimes = self._resolve_regime_labels(run_result, out_index)
        turnover = self._resolve_turnover_series(run_result, out_index)
        rng = self._cost_rng(context.path_id, strategy.name)
        return cost_process.sample(
            regimes=regimes,
            turnover=turnover,
            index=out_index,
            rng=rng,
        )

    def _resolve_cost_index(self, run_result: Any, context: _PathContext) -> pd.Index | None:
        details = getattr(run_result, "details", None)
        if isinstance(details, Mapping):
            out_scaled = details.get("out_sample_scaled")
            if isinstance(out_scaled, pd.DataFrame):
                return out_scaled.index
            period_index = self._period_results_index(details.get("period_results"))
            if period_index is not None:
                return period_index
            turnover = details.get("turnover")
            if isinstance(turnover, pd.Series):
                return turnover.index
        turnover_attr = getattr(run_result, "turnover", None)
        if isinstance(turnover_attr, pd.Series):
            return turnover_attr.index
        if isinstance(context.returns, pd.DataFrame) and "Date" in context.returns.columns:
            return pd.DatetimeIndex(context.returns["Date"]).copy()
        return None

    def _resolve_regime_labels(self, run_result: Any, out_index: pd.Index) -> pd.Series | None:
        details = getattr(run_result, "details", None)
        raw: pd.Series | None = None
        if isinstance(details, Mapping):
            labels = details.get("regime_labels_out")
            if isinstance(labels, pd.Series):
                raw = labels
            if raw is None:
                labels = details.get("regime_labels")
                if isinstance(labels, pd.Series):
                    raw = labels
            if raw is None:
                raw = self._period_results_regimes(details.get("period_results"), out_index)
        if raw is None:
            return None
        aligned = raw.reindex(out_index)
        cost_process = self._get_cost_process()
        if cost_process is None:
            return aligned
        regime_keys = set(cost_process._regimes)
        regime_cfg = (
            self.base_config.get("regime") if isinstance(self.base_config, Mapping) else None
        )
        settings = normalise_settings(regime_cfg) if isinstance(regime_cfg, Mapping) else None
        if settings is None:
            settings = normalise_settings(None)

        def _map_label(label: object) -> str:
            text = str(label).strip() if label is not None else ""
            if text in regime_keys:
                return text
            if text == settings.risk_on_label and "calm" in regime_keys:
                return "calm"
            if text == settings.risk_off_label and "stress" in regime_keys:
                return "stress"
            return text

        mapped = aligned.map(_map_label)
        return mapped.astype("string")

    def _resolve_turnover_series(
        self, run_result: Any, out_index: pd.Index | None
    ) -> pd.Series | float | None:
        turnover_attr = getattr(run_result, "turnover", None)
        if isinstance(turnover_attr, pd.Series):
            if out_index is None:
                return turnover_attr
            return turnover_attr.reindex(out_index).fillna(0.0)
        turnover_value = _finite_scalar_turnover(turnover_attr)
        details = getattr(run_result, "details", None)
        if isinstance(details, Mapping):
            turnover = details.get("turnover")
            if isinstance(turnover, pd.Series):
                if out_index is None:
                    return turnover
                return turnover.reindex(out_index).fillna(0.0)
            scalar_turnover = _finite_scalar_turnover(turnover)
            if scalar_turnover is not None:
                turnover_value = scalar_turnover
            risk_diag = details.get("risk_diagnostics")
            if isinstance(risk_diag, Mapping):
                diag_turnover = risk_diag.get("turnover")
                if isinstance(diag_turnover, pd.Series) and len(diag_turnover) > 0:
                    if out_index is None:
                        return diag_turnover
                    return diag_turnover.reindex(out_index).fillna(0.0)
                diag_value = _finite_scalar_turnover(risk_diag.get("turnover_value"))
                if diag_value is not None:
                    turnover_value = diag_value
        if turnover_value is not None:
            if out_index is None:
                return turnover_value
            return self._sparse_opening_turnover(turnover_value, out_index)
        return None

    @staticmethod
    def _sparse_opening_turnover(value: float, out_index: pd.Index) -> pd.Series:
        if isinstance(value, bool) or not np.isfinite(float(value)):
            raise ValueError("turnover scalar must be a finite numeric value")
        coerced = float(value)
        series = pd.Series(0.0, index=out_index, name="turnover")
        if len(out_index) > 0:
            series.iloc[0] = coerced
        return series

    def _resolve_nav_return_series(
        self, run_result: Any, *, prefer_user: bool = False
    ) -> pd.Series | None:
        details = getattr(run_result, "details", None)
        if prefer_user and isinstance(details, Mapping):
            # Structured single-period Results.portfolio may be equal-weighted.
            # Its explicit out-of-sample user stream owns scenario accounting.
            for key in ("portfolio_user_weight", "portfolio_user_weight_combined"):
                candidate = details.get(key)
                if isinstance(candidate, pd.Series) and not candidate.empty:
                    return candidate
        portfolio_attr = getattr(run_result, "portfolio", None)
        if isinstance(portfolio_attr, pd.Series):
            return portfolio_attr
        analysis = getattr(run_result, "analysis", None)
        if analysis is not None:
            candidate = getattr(analysis, "returns", None)
            if isinstance(candidate, pd.Series):
                return candidate
            candidate = getattr(analysis, "portfolio", None)
            if isinstance(candidate, pd.Series):
                return candidate
        details = getattr(run_result, "details", None)
        if isinstance(details, Mapping):
            for key in (
                "portfolio_user_weight_combined",
                "portfolio_user_weight",
                "portfolio_equal_weight_combined",
                "portfolio_equal_weight",
            ):
                candidate = details.get(key)
                if isinstance(candidate, pd.Series):
                    return candidate
        return None

    def _coerce_nav_index(
        self,
        index: pd.Index,
        run_result: Any,
        context: _PathContext,
        length: int,
    ) -> pd.DatetimeIndex | None:
        if isinstance(index, pd.DatetimeIndex):
            return index.copy()
        try:
            coerced = pd.to_datetime(index, errors="coerce")
        except Exception:
            coerced = None
        if coerced is not None:
            dt_index = pd.DatetimeIndex(coerced)
            if not dt_index.isna().all():
                return dt_index
        fallback = self._resolve_cost_index(run_result, context)
        if fallback is not None and len(fallback) == length:
            try:
                return pd.DatetimeIndex(fallback)
            except Exception:
                return None
        return None

    @staticmethod
    def _nav_period_offset(index: pd.DatetimeIndex) -> pd.DateOffset | pd.Timedelta:
        inferred: str | None = None
        if len(index) >= 3:
            try:
                inferred = pd.infer_freq(index)
            except ValueError:
                inferred = None
        if inferred is not None:
            return pd.tseries.frequencies.to_offset(inferred)
        if len(index) >= 2:
            diffs = np.diff(index.values.astype("datetime64[ns]").astype(np.int64))
            median_ns = int(np.median(diffs))
            if median_ns > 0:
                return pd.Timedelta(nanoseconds=median_ns)
        return pd.DateOffset(months=1)

    @staticmethod
    def _nav_opening_timestamp(index: pd.DatetimeIndex) -> pd.Timestamp:
        offset = MonteCarloRunner._nav_period_offset(index)
        return pd.Timestamp(index[0]) - offset

    def _extract_nav_series(
        self,
        run_result: Any,
        context: _PathContext,
        *,
        returns: pd.Series | None = None,
    ) -> pd.Series | None:
        if returns is None:
            returns = self._resolve_nav_return_series(run_result)
        if not isinstance(returns, pd.Series) or returns.empty:
            return None
        returns = returns.astype(float)
        returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
        if returns.empty:
            return None
        nav_index = self._coerce_nav_index(returns.index, run_result, context, len(returns))
        if nav_index is None:
            self._logger.debug(
                "nav_paths: non-datetime index for path %s; skipping NAV series",
                context.path_id,
            )
            return None
        returns = pd.Series(returns.to_numpy(), index=nav_index, name=returns.name)
        nav = (1.0 + returns.fillna(0.0)).cumprod()
        nav = nav.replace([np.inf, -np.inf], np.nan).dropna()
        if nav.empty:
            return None
        first_compounded = float(nav.iloc[0])
        if not np.isfinite(first_compounded) or first_compounded <= 0.0:
            self._logger.debug(
                "nav_paths: invalid starting NAV for path %s (value=%s)",
                context.path_id,
                first_compounded,
            )
            return None
        opening_ts = self._nav_opening_timestamp(nav_index)
        nav = pd.concat(
            [pd.Series([1.0], index=pd.DatetimeIndex([opening_ts])), nav],
        )
        nav.name = "NAV"
        return nav

    @staticmethod
    def _nav_path_metrics(nav: pd.Series) -> dict[str, float]:
        """Return terminal wealth and time underwater for an evaluated NAV path.

        The first NAV point is the opening value (1.0) before any return is applied.
        ``terminal_wealth`` is the final NAV divided by that opening value.
        ``time_underwater`` counts evaluation periods whose NAV is strictly below
        the running peak (``nav.cummax()``).
        """
        values = nav.astype(float)
        terminal_wealth = float(values.iloc[-1] / values.iloc[0])
        time_underwater = int((values < values.cummax()).sum())
        return {"terminal_wealth": terminal_wealth, "time_underwater": time_underwater}

    def _resolve_turnover_diagnostics(
        self,
        run_result: Any,
        context: _PathContext,
        *,
        max_turnover: object | None,
        regime_settings: Any | None,
    ) -> tuple[pd.Series | None, pd.Series | None, pd.Series | float | None, pd.Series | None]:
        out_index = self._resolve_cost_index(run_result, context)
        regimes = (
            self._resolve_regime_labels(run_result, out_index) if out_index is not None else None
        )
        turnover_raw = self._resolve_turnover_series(run_result, out_index)
        turnover_series = self._coerce_turnover_series(turnover_raw, out_index)
        parsed_caps = self._parse_turnover_cap_config(max_turnover, regime_settings)
        cap_series = self._resolve_turnover_cap_series_from_parsed(
            parsed_caps,
            regimes,
            out_index,
        )
        cap_regimes = self._resolve_turnover_cap_regimes(parsed_caps, regimes, out_index)
        binding = self._turnover_cap_binding_indicator(turnover_series, cap_series)
        return turnover_series, binding, cap_series, cap_regimes

    def _period_results_index(self, period_results: Any) -> pd.Index | None:
        if not isinstance(period_results, Sequence):
            return None
        values: list[Any] = []
        for entry in period_results:
            if not isinstance(entry, Mapping):
                continue
            period = entry.get("period")
            if isinstance(period, (list, tuple)) and len(period) > 2:
                values.append(period[2])
        if not values:
            return None
        return pd.Index(values, name="period")

    def _build_nav_paths_frame(
        self,
        evaluations: Sequence[StrategyEvaluation],
        *,
        primary_strategy_name: str | None,
        fold_id: int | None,
    ) -> pd.DataFrame:
        paths: dict[int, pd.Series] = {}
        index_ref: pd.Index | None = None
        for evaluation in evaluations:
            if fold_id is not None and evaluation.fold_id != fold_id:
                continue
            if (
                primary_strategy_name is not None
                and evaluation.strategy_name != primary_strategy_name
            ):
                continue
            nav = evaluation.nav_series
            if not isinstance(nav, pd.Series) or nav.empty:
                continue
            # Enforce canonical NAV normalization: each path must start at 1.0.
            if not np.isclose(nav.iloc[0], 1.0, atol=NUMERICAL_TOLERANCE_LOW):
                self._logger.debug(
                    "nav_paths: path %s did not normalize to 1.0; skipping", evaluation.path_id
                )
                continue
            if index_ref is None:
                index_ref = nav.index
            # All NAV series must share the same datetime-like index.
            elif not nav.index.equals(index_ref):
                self._logger.debug(
                    "nav_paths: index mismatch for path %s; skipping", evaluation.path_id
                )
                continue
            paths[int(evaluation.path_id)] = nav
        if not paths:
            return pd.DataFrame()
        frame = pd.DataFrame(paths)
        # Coerce to DatetimeIndex for canonical period-end semantics.
        frame.index = pd.DatetimeIndex(frame.index)
        frame.sort_index(inplace=True)
        # Ensure columns support either plain path ids or MultiIndex (path, asset="NAV").
        frame = self._coerce_nav_paths_columns(frame)
        return frame

    def _coerce_nav_paths_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Ensure nav_paths columns support both plain and MultiIndex path ids."""
        if isinstance(frame.columns, pd.MultiIndex):
            names = list(frame.columns.names)
            nlevels = frame.columns.nlevels
            # Ensure a "path" level exists (defaults to the first level).
            path_level = names.index("path") if "path" in names else 0
            if len(names) <= path_level:
                names.extend([None] * (path_level + 1 - len(names)))
            names[path_level] = "path"
            asset_level = names.index("asset") if "asset" in names else (1 if nlevels > 1 else None)
            if asset_level is None:
                # Append an "asset" level containing NAV when absent.
                arrays = [frame.columns.get_level_values(i) for i in range(nlevels)]
                arrays.append(pd.Index(["NAV"] * len(frame.columns)))
                names.append("asset")
                frame.columns = pd.MultiIndex.from_arrays(arrays, names=names)
                return frame
            if len(names) <= asset_level:
                names.extend([None] * (asset_level + 1 - len(names)))
            names[asset_level] = "asset"
            frame.columns = frame.columns.set_names(names)
            assets = frame.columns.get_level_values(asset_level)
            if not (assets == "NAV").all():
                # Force asset labels to NAV for the fan-chart input contract.
                arrays = [frame.columns.get_level_values(i) for i in range(nlevels)]
                arrays[asset_level] = pd.Index(["NAV"] * len(frame.columns))
                frame.columns = pd.MultiIndex.from_arrays(arrays, names=frame.columns.names)
            try:
                # Keep paths ordered for deterministic fan chart exports.
                frame = frame.sort_index(axis=1, level=path_level)
            except TypeError:
                pass
            return frame
        frame.columns = pd.Index(frame.columns, name="path")
        try:
            frame = frame.sort_index(axis=1)
        except TypeError:
            pass
        return frame

    def _period_results_regimes(
        self,
        period_results: Any,
        out_index: pd.Index | None,
    ) -> pd.Series | None:
        if not isinstance(period_results, Sequence):
            return None
        values: list[Any] = []
        labels: list[Any] = []
        for entry in period_results:
            if not isinstance(entry, Mapping):
                continue
            period = entry.get("period")
            if not isinstance(period, (list, tuple)) or len(period) <= 2:
                continue
            values.append(period[2])
            label = None
            labels_out = entry.get("regime_labels_out")
            if isinstance(labels_out, pd.Series) and not labels_out.empty:
                label = labels_out.iloc[-1]
            else:
                labels_in = entry.get("regime_labels")
                if isinstance(labels_in, pd.Series) and not labels_in.empty:
                    label = labels_in.iloc[-1]
            labels.append(label)
        if not values:
            return None
        series = pd.Series(labels, index=pd.Index(values, name="period"), name="regime")
        try:
            series = series.astype("string")
        except (TypeError, ValueError) as exc:
            self._logger.debug("Failed to coerce regime labels to string dtype: %s", exc)
        if out_index is None:
            return series
        return series.reindex(out_index)

    def _coerce_turnover_series(
        self, turnover: pd.Series | SupportsFloat | None, out_index: pd.Index | None
    ) -> pd.Series | None:
        if turnover is None:
            return None
        if isinstance(turnover, pd.Series):
            if out_index is None:
                return turnover
            return turnover.reindex(out_index).fillna(0.0)
        if out_index is None:
            return None
        scalar = _finite_scalar_turnover(turnover)
        if scalar is None:
            return None
        return MonteCarloRunner._sparse_opening_turnover(scalar, out_index)

    def _parse_turnover_cap_config(
        self,
        max_turnover: object | None,
        regime_settings: Any | None,
    ) -> dict[str, float] | float | None:
        return parse_regime_turnover_caps(max_turnover, regime_settings)

    def _resolve_turnover_cap_series(
        self,
        max_turnover: object | None,
        regimes: pd.Series | None,
        out_index: pd.Index | None,
        *,
        regime_settings: Any | None,
    ) -> pd.Series | float | None:
        parsed = self._parse_turnover_cap_config(max_turnover, regime_settings)
        return self._resolve_turnover_cap_series_from_parsed(parsed, regimes, out_index)

    def _resolve_turnover_cap_series_from_parsed(
        self,
        parsed: dict[str, float] | float | None,
        regimes: pd.Series | None,
        out_index: pd.Index | None,
    ) -> pd.Series | float | None:
        if parsed is None:
            return None
        if not isinstance(parsed, Mapping):
            if out_index is None:
                return parsed
            return pd.Series(parsed, index=out_index, name="turnover_cap")
        if out_index is None:
            return None
        if regimes is None:
            return pd.Series(np.nan, index=out_index, name="turnover_cap")
        labels = regimes.reindex(out_index).astype("string")

        def _lookup_turnover_cap(label: str | None) -> float:
            if not label:
                return np.nan
            normalized = normalize_regime_key(label)
            if not normalized:
                return np.nan
            if normalized in parsed:
                return parsed[normalized]
            return np.nan

        # pandas 3.1 keeps the string column's Arrow backend here, so an unknown label
        # would come back as pd.NA. Callers need plain floats with NaN.
        caps = labels.map(_lookup_turnover_cap).astype("float64")
        return pd.Series(caps, index=out_index, name="turnover_cap")

    def _resolve_turnover_cap_regimes(
        self,
        parsed: dict[str, float] | float | None,
        regimes: pd.Series | None,
        out_index: pd.Index | None,
    ) -> pd.Series | None:
        if not isinstance(parsed, Mapping):
            return None
        if regimes is None or out_index is None:
            return None
        labels = regimes.reindex(out_index).astype("string")

        def _canonical_label(label: str | None) -> str | None:
            if not label:
                return None
            normalized = normalize_regime_key(label)
            if not normalized:
                return None
            canonical = normalized
            if normalized in ("calm", "stress"):
                alias_key = alias_regime_key(normalized)
                if alias_key:
                    canonical = alias_key
            return canonical

        resolved = labels.map(_canonical_label)
        try:
            resolved = resolved.astype("string")
        except (TypeError, ValueError) as exc:
            self._logger.debug(
                "Failed to coerce turnover-cap regime labels to string dtype: %s",
                exc,
            )
        return resolved.rename("turnover_cap_regime")

    def _turnover_cap_binding_indicator(
        self,
        turnover: pd.Series | None,
        cap: pd.Series | float | None,
    ) -> pd.Series | None:
        if turnover is None or cap is None:
            return None
        if isinstance(cap, pd.Series):
            aligned_cap = cap.reindex(turnover.index)
            valid_cap = aligned_cap.where(aligned_cap > 0)
            binding = turnover >= (valid_cap - NUMERICAL_TOLERANCE_LOW)
            return binding.fillna(False).astype(bool).rename("turnover_cap_binding")
        if cap <= 0:
            return pd.Series(False, index=turnover.index, name="turnover_cap_binding")
        binding = turnover >= (cap - NUMERICAL_TOLERANCE_LOW)
        return binding.astype(bool).rename("turnover_cap_binding")

    def _cost_rng(self, path_id: int, strategy_name: str) -> np.random.Generator:
        manager = self._get_seed_manager()
        if manager is None:
            return np.random.default_rng()
        return manager.get_strategy_rng(path_id, strategy_name)

    def _cost_payload_dict(self, payload: CostProcessOutput) -> Mapping[str, Any]:
        return {
            "regimes": payload.regimes,
            "cost_bps": payload.cost_bps,
            "slippage_multiplier": payload.slippage_multiplier,
            "turnover": payload.turnover,
            "transaction_costs": payload.transaction_costs,
            "cost_drag": payload.cost_drag,
            "total_cost_drag": payload.total_cost_drag,
        }

    def _extract_path_frame(self, frame: pd.DataFrame, path_index: int = 0) -> pd.DataFrame:
        if isinstance(frame.columns, pd.MultiIndex) and "path" in frame.columns.names:
            return frame.xs(path_index, level="path", axis=1)
        return frame.copy()

    def _returns_with_date(self, returns: pd.DataFrame) -> pd.DataFrame:
        if isinstance(returns.index, pd.DatetimeIndex):
            out = returns.copy()
            out.insert(0, "Date", returns.index)
            return out.reset_index(drop=True)
        out = returns.copy()
        out.insert(0, "Date", pd.to_datetime(returns.index, errors="coerce"))
        return out.reset_index(drop=True)

    def _hash_frame(self, frame: pd.DataFrame) -> str:
        if frame.empty:
            return "empty"
        hashed = pd.util.hash_pandas_object(frame, index=True).sum()
        return f"{int(hashed):x}"

    def _sample_strategy(
        self, strategies: Sequence[StrategyVariant], seed: int | None
    ) -> StrategyVariant:
        if len(strategies) == 1:
            return strategies[0]
        rng = np.random.default_rng(seed)
        idx = int(rng.integers(0, len(strategies)))
        return strategies[idx]

    def _emit_progress(
        self,
        progress_callback: Callable[[Mapping[str, Any]], None] | None,
        completed: int,
        total: int,
        path_id: int,
        mode: str,
    ) -> None:
        if progress_callback is None:
            return
        progress_callback(
            {
                "completed": completed,
                "total": total,
                "path_id": path_id,
                "mode": mode,
            }
        )

    def _log_path_error(
        self,
        path_id: int,
        strategy_name: str | None,
        exc: Exception,
        *,
        fold_id: int | None = None,
        fold_label: str | None = None,
    ) -> None:
        label = f"path {path_id}"
        if fold_id is not None or fold_label:
            if fold_id is not None and fold_label:
                label = f"fold {fold_id} ({fold_label}) {label}"
            elif fold_id is not None:
                label = f"fold {fold_id} {label}"
            else:
                label = f"fold {fold_label} {label}"
        if strategy_name:
            label += f" strategy {strategy_name}"
        self._logger.exception("Monte Carlo evaluation failed for %s: %s", label, exc)

    def _error_record(
        self,
        path_id: int,
        strategy_name: str | None,
        exc: Exception,
        *,
        fold_id: int | None = None,
        fold_label: str | None = None,
    ) -> MonteCarloPathError:
        return MonteCarloPathError(
            fold_id=fold_id,
            fold_label=fold_label,
            path_id=path_id,
            strategy_name=strategy_name,
            error_type=type(exc).__name__,
            message=str(exc),
        )

    def _execute_paths(
        self,
        path_seeds: Sequence[int | None],
        fn: Callable[
            [int, int | None],
            tuple[list[StrategyEvaluation], list[MonteCarloPathError]],
        ],
        jobs: int,
    ) -> Iterable[tuple[int, list[StrategyEvaluation], list[MonteCarloPathError]]]:
        if jobs <= 1:
            for path_id, seed in enumerate(path_seeds):
                try:
                    evals, errs = fn(path_id, seed)
                except Exception as exc:
                    self._log_path_error(path_id, None, exc)
                    evals, errs = [], [self._error_record(path_id, None, exc)]
                yield (path_id, evals, errs)
            return

        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=jobs) as executor:
            futures = {
                executor.submit(fn, path_id, seed): path_id
                for path_id, seed in enumerate(path_seeds)
            }
            for future in as_completed(futures):
                path_id = futures[future]
                try:
                    evals, errs = future.result()
                except Exception as exc:
                    self._log_path_error(path_id, None, exc)
                    evals, errs = [], [self._error_record(path_id, None, exc)]
                yield (path_id, evals, errs)

    def _maybe_export(self, results: MonteCarloResults) -> None:
        outputs = self.scenario.outputs or {}
        if not isinstance(outputs, Mapping):
            return
        directory = outputs.get("directory")
        if not directory:
            return
        output_dir = self._resolve_output_dir(str(directory))
        formats = outputs.get("formats", outputs.get("format"))
        export_results(results, output_dir, formats=formats)
        aggregation_config = outputs.get("aggregation", outputs.get("aggregations"))
        quantiles = None
        breach_spec = None
        expected_shortfall_spec = None
        if isinstance(aggregation_config, Mapping):
            quantiles = aggregation_config.get("quantiles")
            breach_spec = aggregation_config.get("breach")
            expected_shortfall_spec = aggregation_config.get("expected_shortfall")
        quantiles = outputs.get("quantiles", quantiles)
        breach_spec = outputs.get("breach", breach_spec)
        expected_shortfall_spec = outputs.get("expected_shortfall", expected_shortfall_spec)
        aggregation = aggregate_monte_carlo_results(
            results.results_frame,
            quantiles=quantiles,
            breach_spec=breach_spec,
            expected_shortfall_spec=expected_shortfall_spec,
        )
        export_aggregation_results(aggregation, output_dir, formats=formats)

    def _resolve_output_dir(self, template: str) -> Path:
        now = _utc_output_timestamp()
        rendered = template.format(scenario_name=self.scenario.name, timestamp=now)
        return Path(rendered)

    def _coerce_base_config(self, base_config: Mapping[str, Any] | None) -> dict[str, Any]:
        if base_config is None:
            path = self._base_config_path()
            if not path.exists():
                raise FileNotFoundError(f"Base config not found: {path}")
            raw = path.read_text(encoding="utf-8")
            import yaml

            payload = yaml.safe_load(raw)
            if not isinstance(payload, dict):
                raise ValueError("Base config must be a mapping")
            payload = self._apply_scenario_overrides(payload, preserve_caller_risk_free=False)
            return self._ensure_required_sections(payload)
        if hasattr(base_config, "model_dump"):
            payload = base_config.model_dump()
        else:
            payload = dict(base_config)
        payload = self._apply_scenario_overrides(payload, preserve_caller_risk_free=True)
        return self._ensure_required_sections(payload)

    def _apply_scenario_overrides(
        self,
        config: dict[str, Any],
        *,
        preserve_caller_risk_free: bool = False,
    ) -> dict[str, Any]:
        """Merge scenario-level section overrides into the base config.

        Scenario YAML files may contain top-level keys like ``data`` that
        should override values inherited from ``base_config``.  Without this
        merge the overrides sit in ``scenario.raw`` but never reach the
        runtime config dict.  When ``preserve_caller_risk_free`` is true
        (caller-supplied ``base_config``), scenario risk-free defaults in
        ``data`` and conflicting ``metrics`` override settings do not overwrite
        a caller's explicit risk-free configuration.
        """
        raw = getattr(self.scenario, "raw", None)
        if not isinstance(raw, Mapping):
            return config
        # Only merge keys that correspond to known config sections so we
        # don't accidentally inject scenario-only keys (e.g. ``costs``,
        # ``strategy_set``) into the pipeline config.
        mergeable_sections = (
            "data",
            "preprocessing",
            "vol_adjust",
            "sample_split",
            "portfolio",
            "metrics",
            "benchmarks",
            "export",
            "run",
            "regime",
            "multi_period",
            "signals",
            "robustness",
            "performance",
        )
        updated = dict(config)
        caller_data = updated.get("data")
        caller_data_map = caller_data if isinstance(caller_data, Mapping) else {}
        caller_metrics = updated.get("metrics")
        caller_metrics_map = caller_metrics if isinstance(caller_metrics, Mapping) else {}
        caller_has_risk_free = preserve_caller_risk_free and self._should_resolve_risk_free(
            caller_data_map,
            caller_metrics_map,
        )
        caller_has_rf_override = preserve_caller_risk_free and self._should_inject_cash(
            caller_metrics_map
        )
        for section in mergeable_sections:
            override = raw.get(section)
            if override is None or not isinstance(override, Mapping):
                continue
            existing = updated.get(section)
            if caller_has_risk_free and section == "data":
                override = {
                    key: value
                    for key, value in override.items()
                    if key not in {"risk_free_column", "allow_risk_free_fallback"}
                }
            elif caller_has_risk_free and section == "metrics":
                drop_metrics_keys = {"rf_override_enabled"}
                if (
                    not caller_has_rf_override
                    or caller_metrics_map.get("rf_rate_annual") is not None
                    or override.get("rf_override_enabled") is False
                ):
                    drop_metrics_keys.add("rf_rate_annual")
                override = {
                    key: value for key, value in override.items() if key not in drop_metrics_keys
                }
            if isinstance(existing, Mapping):
                merged = dict(existing)
                merged.update(override)
                updated[section] = merged
            else:
                updated[section] = dict(override)
        return updated

    def _ensure_required_sections(self, config: dict[str, Any]) -> dict[str, Any]:
        required = [
            "data",
            "preprocessing",
            "vol_adjust",
            "sample_split",
            "portfolio",
            "metrics",
            "export",
            "run",
            "benchmarks",
        ]
        updated = dict(config)
        for key in required:
            updated.setdefault(key, {})
        if "version" not in updated:
            updated["version"] = "0.1.0"
        return updated

    def _settings(self) -> MonteCarloSettings:
        settings = self.scenario.monte_carlo
        if not isinstance(settings, MonteCarloSettings):
            raise TypeError("monte_carlo settings are not resolved")
        return settings

    def _strategy_set(self) -> Mapping[str, Any]:
        strategy_set = self.scenario.strategy_set
        if isinstance(strategy_set, Mapping):
            return strategy_set
        return {}

    def _base_config_path(self) -> Path:
        base_config = self.scenario.base_config
        if isinstance(base_config, Path):
            return base_config
        if isinstance(base_config, str):
            return Path(base_config)
        raise TypeError("base_config must be a path")

    def _get_seed_manager(self) -> SeedManager | None:
        if self._seed_manager_init:
            return self._seed_manager
        self._seed_manager_init = True
        base_seed = self._settings().seed
        if base_seed is None:
            self._seed_manager = None
        else:
            self._seed_manager = SeedManager(int(base_seed))
        return self._seed_manager

    def _get_cost_process(self) -> CostProcess | None:
        with self._cost_process_lock:
            if self._cost_process_init:
                return self._cost_process
            config = getattr(self.scenario, "costs", None)
            if config is not None and not isinstance(config, Mapping):
                raise ValueError("costs must be a mapping or None")
            if config is not None:
                cost_process = CostProcess.from_config(config)
            else:
                cost_process = None
            self._cost_process = cost_process
            self._cost_process_init = True
            return self._cost_process

    def _strategy_seed(self, path_id: int, strategy_name: str) -> int | None:
        manager = self._get_seed_manager()
        if manager is None:
            return None
        return manager.get_strategy_seed(path_id, strategy_name)
