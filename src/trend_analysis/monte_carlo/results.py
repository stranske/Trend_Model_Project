"""Result containers and export helpers for Monte Carlo simulations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "MonteCarloPathError",
    "MonteCarloResults",
    "StrategyEvaluation",
    "build_diagnostics_frame",
    "build_cross_fold_summary_frame",
    "build_pooled_distribution_frame",
    "build_pooled_summary_frame",
    "build_results_frame",
    "build_summary_frame",
    "count_failed_evaluations",
    "export_results",
]

_LOGGER = logging.getLogger(__name__)

RESULT_BASE_COLUMNS = (
    "fold_id",
    "fold_label",
    "path_id",
    "strategy",
    "path_hash",
    "seed",
    "metric_source",
    "reason_code",
)

DIAGNOSTIC_COLUMNS = (
    "fold_id",
    "path_id",
    "strategy",
    "path_hash",
    "seed",
    "period",
    "turnover",
    "turnover_cap_regime",
    "turnover_cap_binding",
    "cost_regime",
)


@dataclass(frozen=True)
class StrategyEvaluation:
    """Single strategy evaluation for one Monte Carlo path."""

    fold_id: int | None
    path_id: int
    strategy_name: str
    metrics: Mapping[str, float]
    metric_source: str | None
    path_hash: str
    fold_label: str | None = None
    seed: int | None = None
    diagnostic: Mapping[str, Any] | None = None
    turnover: pd.Series | None = None
    turnover_cap_binding: pd.Series | None = None
    nav_series: pd.Series | None = None


@dataclass(frozen=True)
class MonteCarloPathError:
    """Error record for a failed path evaluation."""

    fold_id: int | None
    path_id: int
    strategy_name: str | None
    error_type: str
    message: str
    fold_label: str | None = None


@dataclass(frozen=True)
class MonteCarloResults:
    """Container for Monte Carlo evaluation outputs."""

    mode: str
    evaluations: Sequence[StrategyEvaluation]
    errors: Sequence[MonteCarloPathError]
    results_frame: pd.DataFrame
    summary_frame: pd.DataFrame
    diagnostics_frame: pd.DataFrame | None = None
    cross_fold_summary_frame: pd.DataFrame | None = None
    pooled_summary_frame: pd.DataFrame | None = None
    pooled_distribution_frame: pd.DataFrame | None = None
    metadata: Mapping[str, Any] | None = None


def _normalize_reason_code(value: Any) -> str | None:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    text = str(value).strip()
    return text or None


def build_results_frame(evaluations: Iterable[StrategyEvaluation]) -> pd.DataFrame:
    """Return a flat results table for all strategy evaluations."""

    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        diagnostic = evaluation.diagnostic
        raw_reason_code = diagnostic.get("reason_code") if isinstance(diagnostic, Mapping) else None
        reason_code = _normalize_reason_code(raw_reason_code)
        row: dict[str, Any] = {
            "fold_id": (int(evaluation.fold_id) if evaluation.fold_id is not None else None),
            "fold_label": evaluation.fold_label,
            "path_id": int(evaluation.path_id),
            "strategy": evaluation.strategy_name,
            "path_hash": evaluation.path_hash,
            "seed": evaluation.seed,
            "metric_source": evaluation.metric_source,
            "reason_code": reason_code,
        }
        row.update(
            {str(k): (float(v) if v is not None else np.nan) for k, v in evaluation.metrics.items()}
        )
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=list(RESULT_BASE_COLUMNS))
    frame = pd.DataFrame(rows)
    base_cols = [col for col in RESULT_BASE_COLUMNS if col in frame.columns]
    # Metric columns must not depend on evaluation ordering (parallel workers).
    other_cols = sorted(col for col in frame.columns if col not in base_cols)
    return frame[base_cols + other_cols]


def build_diagnostics_frame(evaluations: Iterable[StrategyEvaluation]) -> pd.DataFrame:
    """Return a per-period diagnostics table for evaluations with turnover caps."""

    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        diagnostic = evaluation.diagnostic or {}
        turnover = diagnostic.get("turnover")
        if turnover is None:
            turnover = evaluation.turnover
        binding = diagnostic.get("turnover_cap_binding")
        if binding is None:
            binding = evaluation.turnover_cap_binding
        cap_regime = diagnostic.get("turnover_cap_regime")
        costs = diagnostic.get("costs")
        cost_regimes = costs.get("regimes") if isinstance(costs, Mapping) else None
        if (
            not isinstance(turnover, pd.Series)
            and not isinstance(binding, pd.Series)
            and not isinstance(cost_regimes, pd.Series)
        ):
            continue
        index = None
        if isinstance(turnover, pd.Series):
            index = turnover.index
        if isinstance(binding, pd.Series):
            index = binding.index if index is None else index
        if isinstance(cost_regimes, pd.Series):
            index = cost_regimes.index if index is None else index
        if index is None:
            continue
        turnover_series = None
        if isinstance(turnover, pd.Series):
            turnover_series = turnover.reindex(index)
        elif isinstance(turnover, (float, int)):
            turnover_series = pd.Series(float(turnover), index=index, name="turnover")
        binding_series = None
        if isinstance(binding, pd.Series):
            binding_series = binding.reindex(index)
        elif isinstance(binding, (bool, np.bool_)):
            binding_series = pd.Series(bool(binding), index=index, name="turnover_cap_binding")
        cap_regime_series = None
        if isinstance(cap_regime, pd.Series):
            cap_regime_series = cap_regime.reindex(index)
        cost_regime_series = None
        if isinstance(cost_regimes, pd.Series):
            cost_regime_series = cost_regimes.reindex(index)
        for period in index:
            row: dict[str, Any] = {
                "fold_id": (int(evaluation.fold_id) if evaluation.fold_id is not None else None),
                "path_id": int(evaluation.path_id),
                "strategy": evaluation.strategy_name,
                "path_hash": evaluation.path_hash,
                "seed": evaluation.seed,
                "period": period,
                "turnover": (
                    float(turnover_series.loc[period])
                    if turnover_series is not None and pd.notna(turnover_series.loc[period])
                    else None
                ),
                "turnover_cap_regime": None,
                "turnover_cap_binding": (
                    bool(binding_series.loc[period])
                    if binding_series is not None and pd.notna(binding_series.loc[period])
                    else None
                ),
            }
            if cap_regime_series is not None and pd.notna(cap_regime_series.loc[period]):
                row["turnover_cap_regime"] = str(cap_regime_series.loc[period])
            if cost_regime_series is not None:
                row["cost_regime"] = (
                    str(cost_regime_series.loc[period])
                    if pd.notna(cost_regime_series.loc[period])
                    else None
                )
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=list(DIAGNOSTIC_COLUMNS))
    frame = pd.DataFrame(rows)
    base_cols = [col for col in DIAGNOSTIC_COLUMNS if col in frame.columns]
    other_cols = [col for col in frame.columns if col not in base_cols]
    return frame[base_cols + other_cols]


def _failed_evaluation_mask(frame: pd.DataFrame) -> pd.Series:
    if frame.empty or "reason_code" not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    reason = frame["reason_code"]
    non_null = reason.notna()
    if not non_null.any():
        return pd.Series(False, index=frame.index, dtype=bool)
    mask = pd.Series(False, index=frame.index, dtype=bool)
    mask.loc[non_null] = reason.loc[non_null].astype(str).str.strip().ne("")
    return mask


def count_failed_evaluations(results: MonteCarloResults) -> int:
    """Count strategy evaluations that produced a non-empty diagnostic reason_code."""

    frame = getattr(results, "results_frame", None)
    if isinstance(frame, pd.DataFrame) and "reason_code" in frame.columns:
        return int(_failed_evaluation_mask(frame).sum())
    count = 0
    for evaluation in getattr(results, "evaluations", ()) or ():
        diagnostic = getattr(evaluation, "diagnostic", None)
        if isinstance(diagnostic, Mapping):
            if _normalize_reason_code(diagnostic.get("reason_code")) is not None:
                count += 1
    return count


def build_summary_frame(
    results_frame: pd.DataFrame,
    *,
    fold_calibration_observations: Mapping[int, int] | None = None,
) -> pd.DataFrame:
    """Aggregate results per strategy."""

    fold_group_cols: list[str] = []
    if "fold_id" in results_frame.columns:
        fold_group_cols.append("fold_id")
        if "fold_label" in results_frame.columns:
            fold_group_cols.append("fold_label")

    if results_frame.empty:
        base_cols = ["strategy", "paths", "paths_usable", "paths_failed"]
        if fold_group_cols:
            base_cols = [*fold_group_cols, *base_cols]
        if fold_calibration_observations is not None and fold_group_cols:
            base_cols.insert(len(fold_group_cols), "calibration_observations")
        return pd.DataFrame(columns=base_cols)
    metric_cols = _metric_columns(results_frame)
    working = _coerce_metric_frame(results_frame, metric_cols)
    if working is results_frame:
        working = results_frame.copy()
    failed_mask = _failed_evaluation_mask(results_frame)
    working["__mc_failed__"] = failed_mask.astype(int)
    if metric_cols and failed_mask.any():
        for col in metric_cols:
            working[col] = working[col].astype(float).mask(failed_mask)
    if fold_group_cols:
        grouped = working.groupby(
            [*fold_group_cols, "strategy"],
            dropna=False,
        )
    else:
        grouped = working.groupby(
            "strategy",
            dropna=False,
        )
    summary = grouped[metric_cols].mean(numeric_only=True)
    total_paths = grouped.size().astype(int)
    failed_paths = grouped["__mc_failed__"].sum().astype(int)
    summary["paths"] = total_paths
    summary["paths_usable"] = (total_paths - failed_paths).astype(int)
    summary["paths_failed"] = failed_paths
    summary_frame = summary.reset_index()
    if fold_calibration_observations and "fold_id" in summary_frame.columns:
        summary_frame["calibration_observations"] = summary_frame["fold_id"].map(
            fold_calibration_observations
        )
    return summary_frame


def build_pooled_summary_frame(results_frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate results per strategy across all folds (pooled summary)."""

    if results_frame.empty:
        return pd.DataFrame(
            columns=[
                "scope",
                "pooled_scope",
                "fold_id",
                "fold_label",
                "strategy",
                "paths",
                "paths_usable",
                "paths_failed",
                "folds",
            ]
        )

    metric_cols = _metric_columns(results_frame)
    working = _coerce_metric_frame(results_frame, metric_cols)
    if working is results_frame:
        working = results_frame.copy()
    failed_mask = _failed_evaluation_mask(results_frame)
    working["__mc_failed__"] = failed_mask.astype(int)
    if metric_cols and failed_mask.any():
        for col in metric_cols:
            working[col] = working[col].astype(float).mask(failed_mask)

    grouped = working.groupby(
        "strategy",
        dropna=False,
    )
    summary = grouped[metric_cols].mean(numeric_only=True)
    total_paths = grouped.size().astype(int)
    failed_paths = grouped["__mc_failed__"].sum().astype(int)
    summary["paths"] = total_paths
    summary["paths_usable"] = (total_paths - failed_paths).astype(int)
    summary["paths_failed"] = failed_paths
    if "fold_id" in results_frame.columns:
        summary["folds"] = grouped["fold_id"].nunique(dropna=False)
    pooled = summary.reset_index()
    pooled.insert(0, "scope", "pooled")
    pooled.insert(1, "pooled_scope", "summary")
    pooled.insert(2, "fold_id", None)
    pooled.insert(3, "fold_label", None)
    return pooled


def build_pooled_distribution_frame(results_frame: pd.DataFrame) -> pd.DataFrame:
    """Return a pooled distribution table across all folds."""

    if results_frame.empty:
        return pd.DataFrame(columns=["scope", "pooled_scope", *RESULT_BASE_COLUMNS])
    pooled = results_frame.copy()
    pooled.insert(0, "scope", "pooled")
    pooled.insert(1, "pooled_scope", "distribution")
    return pooled


def build_cross_fold_summary_frame(results_frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize fold-level results for cross-fold comparison."""

    if results_frame.empty or "fold_id" not in results_frame.columns:
        return pd.DataFrame(columns=["scope", "fold_id", "strategy", "folds"])

    fold_summary = build_summary_frame(results_frame)
    if fold_summary.empty:
        return pd.DataFrame(columns=["scope", "fold_id", "strategy", "folds"])

    metric_cols = _metric_columns(fold_summary, include_paths=True)
    grouped = _coerce_metric_frame(fold_summary, metric_cols).groupby(
        "strategy",
        dropna=False,
    )
    stats = grouped[metric_cols].agg(["mean", "std", "min", "max", "median"])
    stats.columns = [f"{col}_{stat}" for col, stat in stats.columns]
    stats["folds"] = grouped.size()
    cross_fold = stats.reset_index()
    cross_fold.insert(0, "scope", "cross_fold")
    cross_fold.insert(1, "fold_id", None)
    return cross_fold


def _metric_columns(frame: pd.DataFrame, *, include_paths: bool = False) -> list[str]:
    excluded = set(RESULT_BASE_COLUMNS)
    excluded.add("folds")
    if not include_paths:
        excluded.update({"paths", "paths_usable", "paths_failed"})
    metric_cols: list[str] = []
    for col in frame.columns:
        if col in excluded:
            continue
        series = frame[col]
        if pd.api.types.is_bool_dtype(series):
            continue
        if pd.api.types.is_numeric_dtype(series):
            metric_cols.append(col)
            continue
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null = series.dropna()
            if non_null.empty:
                continue
            if non_null.map(lambda value: isinstance(value, (bool, np.bool_))).all():
                continue
            coerced = pd.to_numeric(series, errors="coerce")
            values = coerced.to_numpy(dtype=float)
            if np.isfinite(values).any():
                metric_cols.append(col)
    return metric_cols


def _coerce_metric_frame(frame: pd.DataFrame, metric_cols: list[str]) -> pd.DataFrame:
    if not metric_cols:
        return frame
    numeric_cols = [col for col in metric_cols if not pd.api.types.is_numeric_dtype(frame[col])]
    if not numeric_cols:
        return frame
    updated = frame.copy()
    updated[numeric_cols] = updated[numeric_cols].apply(pd.to_numeric, errors="coerce")
    return updated


def export_results(
    results: MonteCarloResults,
    output_dir: Path | str,
    *,
    formats: Sequence[str] | str | None = None,
) -> dict[str, Path]:
    """Export results and summary frames to disk.

    Parameters
    ----------
    results:
        Aggregated Monte Carlo results.
    output_dir:
        Directory to write output files.
    formats:
        Iterable of formats (csv, json, parquet). Defaults to ("csv",).
    """

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt_list = _coerce_formats(formats)
    exported: dict[str, Path] = {}
    for fmt in fmt_list:
        ext = fmt.lower()
        results_path = out_dir / f"results.{ext}"
        summary_path = out_dir / f"summary.{ext}"
        _export_frame(results.results_frame, results_path, ext)
        _export_frame(results.summary_frame, summary_path, ext)
        if results.diagnostics_frame is not None:
            diagnostics_path = out_dir / f"diagnostics.{ext}"
            _export_frame(results.diagnostics_frame, diagnostics_path, ext)
            exported[f"diagnostics_{ext}"] = diagnostics_path
        if results.cross_fold_summary_frame is not None:
            cross_path = out_dir / f"cross_fold_summary.{ext}"
            _export_frame(results.cross_fold_summary_frame, cross_path, ext)
            exported[f"cross_fold_summary_{ext}"] = cross_path
        if results.pooled_summary_frame is not None:
            pooled_path = out_dir / f"pooled_summary.{ext}"
            _export_frame(results.pooled_summary_frame, pooled_path, ext)
            exported[f"pooled_summary_{ext}"] = pooled_path
        if results.pooled_distribution_frame is not None:
            pooled_path = out_dir / f"pooled_distributions.{ext}"
            _export_frame(results.pooled_distribution_frame, pooled_path, ext)
            exported[f"pooled_distributions_{ext}"] = pooled_path
        exported[f"results_{ext}"] = results_path
        exported[f"summary_{ext}"] = summary_path
    metadata = results.metadata
    if isinstance(metadata, Mapping):
        nav_paths = metadata.get("nav_paths")
        if nav_paths is not None:
            nav_path = out_dir / "nav_paths.parquet"
            if _export_nav_paths_frame(nav_paths, nav_path, label="nav_paths"):
                exported["nav_paths_parquet"] = nav_path
        nav_paths_by_fold = metadata.get("nav_paths_by_fold")
        if nav_paths_by_fold is not None:
            if isinstance(nav_paths_by_fold, Mapping):
                for fold_id, frame in nav_paths_by_fold.items():
                    label = f"fold {fold_id}"
                    fold_label = _safe_fold_label(fold_id)
                    fold_path = out_dir / f"nav_paths_fold_{fold_label}.parquet"
                    if _export_nav_paths_frame(frame, fold_path, label=label):
                        exported[f"nav_paths_fold_{fold_label}_parquet"] = fold_path
            else:
                _LOGGER.warning(
                    "nav_paths_by_fold export skipped: expected mapping, got %s",
                    type(nav_paths_by_fold).__name__,
                )
    return exported


def _coerce_formats(formats: Sequence[str] | str | None) -> list[str]:
    if formats is None:
        return ["csv"]
    if isinstance(formats, str):
        items = formats.split(",")
    else:
        items = list(formats)
    cleaned: list[str] = []
    for item in items:
        label = str(item).strip().lower()
        if not label:
            continue
        cleaned.append(label)
    return cleaned or ["csv"]


def _export_frame(frame: pd.DataFrame, path: Path, fmt: str) -> None:
    if fmt == "csv":
        frame.to_csv(path, index=False)
        return
    if fmt == "json":
        frame.to_json(path, orient="records")
        return
    if fmt == "parquet":
        frame.to_parquet(path, index=False)
        return
    raise ValueError(f"Unsupported export format '{fmt}'")


def _safe_fold_label(fold_id: object) -> str:
    label = str(fold_id)
    return label.replace("/", "_").replace("\\", "_").strip() or "unknown"


def _export_nav_paths_frame(frame: object, path: Path, *, label: str) -> bool:
    if not isinstance(frame, pd.DataFrame):
        _LOGGER.warning(
            "nav_paths export skipped for %s: expected DataFrame, got %s",
            label,
            type(frame).__name__,
        )
        return False
    if frame.empty:
        _LOGGER.warning("nav_paths export skipped for %s: empty DataFrame", label)
        return False
    try:
        frame.to_parquet(path, index=True)
    except Exception as exc:
        _LOGGER.warning("nav_paths export failed for %s: %s", label, exc)
        return False
    return True
