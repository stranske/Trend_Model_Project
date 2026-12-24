"""Canonical ``trend mc`` parser and command handlers.

This module owns the public Monte Carlo command tree and delegates scenario
execution to :mod:`trend_analysis.monte_carlo`.
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypedDict, cast

import pandas as pd

from trend.mc.viz import TrendCLIError
from trend_analysis.config import format_validation_messages, validate_config
from trend_analysis.io.market_data import MarketDataValidationError
from trend_analysis.monte_carlo import (
    MonteCarloRunner,
    MonteCarloScenario,
    MonteCarloSettings,
    list_scenarios,
    load_scenario,
)
from trend_analysis.monte_carlo.history import load_price_history
from trend_analysis.monte_carlo.costs import CostProcess
import yaml

from trend_analysis.monte_carlo.registry import (
    load_scenario_for_registry_entry,
    load_scenario_from_path,
    list_registry_metadata,
    no_matching_registry_tags_message,
)
from trend_analysis.monte_carlo.results import (
    MonteCarloResults,
    count_failed_evaluations,
    export_results,
)
from trend_analysis.util.hash import normalise_for_json


def add_mc_subparsers(parent: argparse.ArgumentParser) -> None:
    """Add the complete Monte Carlo command tree to the canonical parser."""

    sub = parent.add_subparsers(dest="mc_command", required=True)

    list_parser = sub.add_parser("list", help="List registered Monte Carlo scenarios")
    list_parser.add_argument("--tags", action="append", default=[], help="Filter by scenario tags")
    list_parser.add_argument("--format", choices=("table", "json"), default="table")
    list_parser.add_argument("--registry", help="Override the scenario registry path")

    validate_parser = sub.add_parser("validate", help="Validate Monte Carlo scenarios")
    validate_parser.add_argument("scenario", nargs="?", help="Scenario name or config path")
    validate_parser.add_argument(
        "--tags", action="append", default=[], help="Filter by scenario tags"
    )
    validate_parser.add_argument("--registry", help="Override the scenario registry path")

    run_parser = sub.add_parser("run", help="Run Monte Carlo scenarios")
    run_parser.add_argument("--scenario", required=True, help="Scenario name or config path")
    run_parser.add_argument("--data", help="CSV/Parquet price or returns history")
    run_parser.add_argument("--out", help="Output directory for the Monte Carlo bundle")
    run_parser.add_argument(
        "--formats", action="append", default=[], help="Repeatable CSV/JSON/Parquet formats"
    )
    run_parser.add_argument("--n-paths", type=int, help="Override number of Monte Carlo paths")
    run_parser.add_argument("--jobs", type=int, help="Override parallel job count")
    run_parser.add_argument("--seed", type=int, help="Override Monte Carlo seed")
    run_parser.add_argument("--dry-run", action="store_true", help="Validate without executing")
    run_parser.add_argument("--no-progress", action="store_true", help="Disable progress output")
    run_parser.add_argument("--registry", help="Override the scenario registry path")

    viz_parser = sub.add_parser("viz", help="Render Monte Carlo chart artifacts from a bundle")
    viz_parser.add_argument("--bundle", required=True, help="Monte Carlo bundle directory")
    viz_parser.add_argument("--out", type=Path, required=True, help="Artifact output directory")
    viz_parser.add_argument("--charts", default="fan,path_dist,risk_return")
    nav_paths_group = viz_parser.add_mutually_exclusive_group()
    nav_paths_group.add_argument("--fold", type=int, help="Fold-exported NAV paths to load")
    nav_paths_group.add_argument("--nav-paths", type=Path, dest="nav_paths")
    viz_parser.add_argument("--html", action="store_true")
    viz_parser.add_argument("--json", action="store_true")
    viz_parser.add_argument("--png", action="store_true")


def handle_mc_command(args: argparse.Namespace) -> int:
    """Dispatch the canonical Monte Carlo commands."""
    command = getattr(args, "mc_command", None)
    if command == "viz":
        from trend.mc.viz import execute_mc_viz_cli

        try:
            return execute_mc_viz_cli(
                bundle_path=args.bundle,
                out_dir=args.out,
                charts=args.charts,
                fold_id=getattr(args, "fold", None),
                nav_paths=getattr(args, "nav_paths", None),
                html=args.html,
                json=args.json,
                png=args.png,
            )
        except TrendCLIError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    registry = (
        Path(args.registry).expanduser().resolve() if getattr(args, "registry", None) else None
    )
    if command == "list":
        try:
            entries = list_scenarios(
                tags=_parse_tags(getattr(args, "tags", None)), registry_path=registry
            )
        except (ValueError, FileNotFoundError, IsADirectoryError) as exc:
            print(f"Failed to list Monte Carlo scenarios: {exc}", file=sys.stderr)
            return 1
        if getattr(args, "format", "table") == "json":
            print(
                json.dumps(
                    [
                        {
                            "name": item.name,
                            "description": item.description,
                            "tags": list(item.tags),
                            "path": str(item.path),
                        }
                        for item in entries
                    ],
                    indent=2,
                )
            )
        else:
            print(_render_table(entries))
        return 0
    if command == "validate" and not (getattr(args, "scenario", None) or "").strip():
        return _validate_registered_scenarios(registry, args)
    if command not in {"validate", "run"}:
        print("Unknown Monte Carlo command.", file=sys.stderr)
        return 2
    try:
        scenario = _load_scenario(getattr(args, "scenario", "") or "", registry)
    except (ValueError, FileNotFoundError, IsADirectoryError) as exc:
        print(f"Scenario {command} failed: {exc}", file=sys.stderr)
        return 1
    formats: list[str] = []
    if command == "run":
        try:
            _apply_overrides(scenario, args)
            formats = _parse_formats(getattr(args, "formats", None)) or ["csv"]
        except ValueError as exc:
            print(f"Scenario run failed: {exc}", file=sys.stderr)
            return 1
    errors = validate_mc_scenario(scenario)
    if errors:
        print(f"Scenario '{scenario.name}' failed validation:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    if command == "validate" or getattr(args, "dry_run", False):
        print(
            f"Scenario '{scenario.name}': OK"
            if command == "validate"
            else f"Scenario '{scenario.name}' validated. Dry run complete."
        )
        return 0
    try:
        price_history = load_price_history(Path(args.data)) if getattr(args, "data", None) else None
        settings = _resolved_mc_settings(scenario)
        progress_callback, close_progress = _build_progress_callback(
            total=int(settings.n_paths) if settings.n_paths is not None else 0,
            enabled=not getattr(args, "no_progress", False),
        )
        try:
            runner = MonteCarloRunner(scenario, base_config=None, price_history=price_history)
            results = runner.run(
                progress_callback=progress_callback,
                jobs=getattr(args, "jobs", None),
            )
        finally:
            close_progress()
        output_dir = Path(
            getattr(args, "out", None)
            or f"outputs/monte_carlo/{scenario.name}/{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
        )
        exported = export_results(results, output_dir, formats=formats)
        write_mc_manifest(
            output_dir,
            scenario=scenario,
            results=results,
            overrides={
                key: getattr(args, key)
                for key in ("n_paths", "jobs", "seed")
                if getattr(args, key, None) is not None
            },
            exported_files=exported,
            data_path=Path(args.data) if getattr(args, "data", None) else None,
            jobs_used=runner._resolve_jobs(getattr(args, "jobs", None)),
            effective_config=runner.base_config,
        )
    except (MarketDataValidationError, OSError, ValueError) as exc:
        print(f"Scenario run failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Scenario run failed: {exc}", file=sys.stderr)
        return 2
    failed_evaluations = count_failed_evaluations(results)
    if failed_evaluations > 0:
        results_files = [
            Path(path).name for key, path in exported.items() if key.startswith("results_")
        ]
        results_hint = ", ".join(results_files) if results_files else "exported results"
        print(
            f"Warning: {failed_evaluations} strategy evaluation(s) produced no result "
            f"(see reason_code in {results_hint}).",
            file=sys.stderr,
        )
    print(f"Monte Carlo run completed. Output: {output_dir}")
    return 0


def _parse_tags(raw: Sequence[str] | None) -> list[str]:
    return [tag.strip() for item in raw or [] for tag in str(item).split(",") if tag.strip()]


def _validate_registered_scenarios(registry: Path | None, args: argparse.Namespace) -> int:
    tags = _parse_tags(getattr(args, "tags", None))
    try:
        entries = list_registry_metadata(tags=tags, registry_path=registry)
    except (ValueError, FileNotFoundError, IsADirectoryError) as exc:
        print(f"Scenario validate failed: {exc}", file=sys.stderr)
        return 1
    if tags:
        tag_set = {tag.strip().lower() for tag in tags if tag.strip()}
        if tag_set and not entries:
            print(
                f"Scenario validate failed: {no_matching_registry_tags_message(tag_set, registry_path=registry)}",
                file=sys.stderr,
            )
            return 1
    if not entries:
        print("No Monte Carlo scenarios found.")
        return 0
    exit_code = 0
    for entry in entries:
        try:
            scenario = load_scenario_for_registry_entry(entry, registry_path=registry)
        except yaml.YAMLError as exc:
            print(f"Scenario '{entry.name}' failed to load: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        except (ValueError, OSError) as exc:
            print(f"Scenario '{entry.name}' failed to load: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        errors = validate_mc_scenario(scenario)
        if errors:
            print(f"Scenario '{scenario.name}' failed validation:", file=sys.stderr)
            for error in errors:
                print(f"- {error}", file=sys.stderr)
            exit_code = 1
            continue
        print(f"Scenario '{scenario.name}': OK")
    return exit_code


def _parse_formats(raw: Sequence[str] | None) -> list[str]:
    formats = [
        item.strip().lower()
        for value in raw or []
        for item in str(value).split(",")
        if item.strip()
    ]
    invalid = sorted(set(formats) - {"csv", "json", "parquet"})
    if invalid:
        raise ValueError(f"format overrides contains unsupported values: {', '.join(invalid)}")
    return formats


def _render_table(entries: Sequence[Any]) -> str:
    if not entries:
        return "No Monte Carlo scenarios found."
    columns = ("Name", "Tags", "Description", "Path")
    rows = [
        {
            "Name": entry.name,
            "Tags": ", ".join(
                sorted(dict.fromkeys(tag.strip() for tag in entry.tags if tag.strip()))
            )
            or "-",
            "Description": entry.description or "",
            "Path": str(entry.path),
        }
        for entry in entries
    ]
    widths = {
        column: max(len(column), *(len(str(row[column])) for row in rows)) for column in columns
    }
    lines = [
        "  ".join(column.ljust(widths[column]) for column in columns),
        "  ".join("-" * widths[column] for column in columns),
    ]
    lines.extend(
        "  ".join(str(row[column]).ljust(widths[column]) for column in columns) for row in rows
    )
    return "\n".join(lines)


def _is_valid_progress_instance(candidate: Any) -> bool:
    return (
        candidate is not None
        and hasattr(candidate, "total")
        and all(
            callable(getattr(candidate, method, None)) for method in ("update", "refresh", "close")
        )
    )


def _build_progress_callback(
    *, total: int, enabled: bool
) -> tuple[Callable[[Mapping[str, Any]], None] | None, Callable[[], None]]:
    if not enabled:
        return None, lambda: None
    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None

    if _is_valid_progress_instance(tqdm):
        bar = tqdm
        bar.total = total
        if hasattr(bar, "unit"):
            bar.unit = "path"
        if hasattr(bar, "file"):
            bar.file = sys.stderr
    elif callable(tqdm):
        try:
            bar = tqdm(total=total, unit="path", file=sys.stderr)
        except Exception:
            bar = None
    else:
        bar = None

    if not _is_valid_progress_instance(bar):
        state = {"last": -1}

        def text_callback(payload: Mapping[str, Any]) -> None:
            completed = int(payload.get("completed", 0))
            if completed == state["last"]:
                return
            state["last"] = completed
            print(f"Progress: {completed}/{int(payload.get('total', total))}", file=sys.stderr)

        return text_callback, lambda: None

    state = {"completed": 0}

    def callback(payload: Mapping[str, Any]) -> None:
        completed = int(payload.get("completed", 0))
        total_value = int(payload.get("total", total))
        if bar.total != total_value:
            bar.total = total_value
        delta = completed - state["completed"]
        if delta > 0:
            bar.update(delta)
        else:
            bar.refresh()
        state["completed"] = completed

    return callback, bar.close


def _load_scenario(raw: str, registry: Path | None) -> MonteCarloScenario:
    if not raw:
        raise ValueError("Scenario name is required")
    path = Path(raw).expanduser()
    if path.exists():
        return load_scenario_from_path(path)
    if path.suffix.lower() in {".yml", ".yaml"}:
        raise FileNotFoundError(f"Scenario config '{path}' does not exist")
    return load_scenario(raw, registry_path=registry)


def _resolved_mc_settings(scenario: MonteCarloScenario) -> MonteCarloSettings:
    settings = scenario.monte_carlo
    if not isinstance(settings, MonteCarloSettings):
        raise ValueError("monte_carlo settings are not resolved")
    return settings


def _apply_overrides(scenario: MonteCarloScenario, args: argparse.Namespace) -> None:
    settings = _resolved_mc_settings(scenario)
    scenario.monte_carlo = MonteCarloSettings(
        mode=settings.mode,
        n_paths=getattr(args, "n_paths", None) or settings.n_paths,
        horizon_years=settings.horizon_years,
        frequency=settings.frequency,
        seed=(
            getattr(args, "seed", None)
            if getattr(args, "seed", None) is not None
            else settings.seed
        ),
        jobs=(
            getattr(args, "jobs", None)
            if getattr(args, "jobs", None) is not None
            else settings.jobs
        ),
    )


class MonteCarloPreflightResult(TypedDict):
    errors: list[str]
    warnings: list[str]
    ok: bool


def validate_effective_mc_scenario(
    scenario: MonteCarloScenario,
    *,
    base_config: Mapping[str, Any] | None = None,
    price_history: pd.DataFrame | None = None,
) -> MonteCarloPreflightResult:
    """Validate an effective scenario using the same preflight path as ``trend mc validate``."""

    errors = validate_mc_scenario(
        scenario,
        base_config=base_config,
        price_history=price_history,
    )
    return {"errors": errors, "warnings": [], "ok": not errors}


def _config_for_mc_preflight(config: Mapping[str, Any]) -> dict[str, Any]:
    """Drop optional sections left as ``null`` by the UI model dump."""
    return {key: value for key, value in dict(config).items() if value is not None}


def runner_generates_cash_column(
    metrics_cfg: Mapping[str, Any] | None,
    price_history: pd.DataFrame | None,
) -> bool:
    """Return True when ``MonteCarloRunner._apply_cash_handling`` will inject ``CASH``."""
    if not isinstance(price_history, pd.DataFrame) or price_history.empty:
        return False
    if any(str(col).upper() == "CASH" for col in price_history.columns):
        return False
    metrics_map = metrics_cfg if isinstance(metrics_cfg, Mapping) else {}
    if not bool(metrics_map.get("rf_override_enabled", False)):
        return False
    raw_rate = metrics_map.get("rf_rate_annual", 0.0)
    try:
        rate = float(raw_rate or 0.0)
    except (TypeError, ValueError):
        return False
    return math.isfinite(rate) and rate > -1.0


def _validate_risk_free_against_history(
    config: Mapping[str, Any],
    price_history: pd.DataFrame,
    *,
    prefix: str = "data.risk_free_column",
    generates_cash: bool = False,
) -> list[str]:
    """Mirror ``stages.selection._resolve_risk_free_column`` checks against history."""
    data_cfg = config.get("data")
    data_map = data_cfg if isinstance(data_cfg, Mapping) else {}
    portfolio_cfg = config.get("portfolio")
    portfolio_map = portfolio_cfg if isinstance(portfolio_cfg, Mapping) else {}
    benchmarks_cfg = config.get("benchmarks")
    benchmarks_map = benchmarks_cfg if isinstance(benchmarks_cfg, Mapping) else {}

    date_col = str(data_map.get("date_column") or "Date")
    configured_rf = str(data_map.get("risk_free_column") or "").strip()
    allow_fallback = data_map.get("allow_risk_free_fallback") is True

    idx_set: set[str] = set()
    indices_list = portfolio_map.get("indices_list")
    if isinstance(indices_list, (list, tuple, set)):
        idx_set.update(str(item) for item in indices_list if item is not None)
    for key, value in benchmarks_map.items():
        if key is not None:
            idx_set.add(str(key))
        if value is not None:
            idx_set.add(str(value))

    if configured_rf:
        if configured_rf == date_col:
            return [f"{prefix}: Risk-free column cannot reuse the date column"]
        if not (configured_rf == "CASH" and generates_cash):
            if configured_rf not in price_history.columns:
                available = ", ".join(str(col) for col in price_history.columns)
                return [
                    f"{prefix}: Configured risk-free column '{configured_rf}' "
                    f"was not found in the dataset (available columns: {available})"
                ]
            numeric_cols = price_history.select_dtypes("number").columns
            if configured_rf not in numeric_cols:
                return [f"{prefix}: Configured risk-free column '{configured_rf}' must be numeric"]
        if configured_rf in idx_set:
            return [
                f"{prefix}: Risk-free column '{configured_rf}' cannot also be "
                "listed as an index/benchmark"
            ]
        return []

    if not allow_fallback:
        return [
            f"{prefix}: Set data.risk_free_column or enable data.allow_risk_free_fallback "
            "to select a risk-free series."
        ]
    return []


def _validate_risk_free_for_runner(
    runner: MonteCarloRunner,
    price_history: pd.DataFrame,
) -> list[str]:
    base_metrics = runner.base_config.get("metrics")
    generates_cash = runner_generates_cash_column(
        base_metrics if isinstance(base_metrics, Mapping) else None,
        price_history,
    )
    errors = _validate_risk_free_against_history(
        runner.base_config,
        price_history,
        generates_cash=generates_cash,
    )
    base_data = runner.base_config.get("data")
    base_rf_col = (
        str(base_data.get("risk_free_column") or "").strip() or None
        if isinstance(base_data, Mapping)
        else None
    )
    try:
        resolved_strategies = runner.resolve_strategies()
    except (OSError, TypeError, ValueError, RuntimeError):
        return errors
    for strategy in resolved_strategies:
        if not strategy.curated:
            continue
        try:
            applied = strategy.apply_to(runner.base_config)
        except (TypeError, ValueError):
            continue
        if not isinstance(applied, Mapping):
            continue
        applied_data = applied.get("data")
        applied_rf = (
            str(applied_data.get("risk_free_column") or "").strip() or None
            if isinstance(applied_data, Mapping)
            else None
        )
        if applied_rf != base_rf_col:
            errors.extend(
                _validate_risk_free_against_history(
                    applied,
                    price_history,
                    prefix=f"strategy_set.curated[{strategy.name}].data.risk_free_column",
                    generates_cash=generates_cash,
                )
            )
    return errors


def validate_mc_risk_free_history(
    scenario: MonteCarloScenario,
    *,
    base_config: Mapping[str, Any] | None = None,
    price_history: pd.DataFrame | None = None,
) -> list[str]:
    """Validate the effective risk-free column against ``price_history`` columns."""
    if not isinstance(price_history, pd.DataFrame):
        return []
    try:
        runner = MonteCarloRunner(
            scenario,
            base_config=base_config,
            price_history=price_history,
        )
    except Exception as exc:
        return [f"base_config: {exc}"]
    return _validate_risk_free_for_runner(runner, price_history)


def validate_mc_scenario(
    scenario: MonteCarloScenario,
    *,
    base_config: Mapping[str, Any] | None = None,
    price_history: pd.DataFrame | None = None,
) -> list[str]:
    errors: list[str] = []
    try:
        # Scenario normalization removes its construction-only missing sentinel.
        CostProcess.from_config(cast(Mapping[str, Any] | None, scenario.costs))
    except ValueError as exc:
        errors.append(f"costs: {exc}")
    try:
        runner = MonteCarloRunner(
            scenario,
            base_config=base_config,
            price_history=price_history,
        )
    except Exception as exc:
        return [*errors, f"base_config: {exc}"]
    result = validate_config(
        _config_for_mc_preflight(runner.base_config),
        base_path=Path(str(scenario.base_config)).parent,
        skip_required_fields=True,
    )
    if base_config is None:
        config_issues = [
            issue for issue in result.errors if issue.message.startswith("Unexpected field")
        ]
    else:
        config_issues = [
            issue for issue in result.errors if not issue.message.startswith("Unexpected field")
        ]
    if config_issues:
        errors.extend(
            f"base_config: {message}"
            for message in format_validation_messages(
                result.model_copy(update={"errors": config_issues}), include_warnings=False
            )
        )
    if base_config is not None and isinstance(price_history, pd.DataFrame):
        errors.extend(_validate_risk_free_for_runner(runner, price_history))
    try:
        resolved_strategies = runner.resolve_strategies()
    except (TypeError, ValueError) as exc:
        errors.append(f"strategy_set: {exc}")
    else:
        for strategy in resolved_strategies:
            if not strategy.curated:
                continue
            try:
                strategy.apply_to(runner.base_config)
            except (TypeError, ValueError) as exc:
                errors.append(f"strategy_set.curated[{strategy.name}]: {exc}")
    return errors


def write_mc_manifest(
    output_dir: Path,
    *,
    scenario: MonteCarloScenario,
    results: MonteCarloResults,
    overrides: Mapping[str, Any],
    exported_files: Mapping[str, Path],
    data_path: Path | None,
    jobs_used: int,
    effective_config: Mapping[str, Any] | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    mc_settings = _resolved_mc_settings(scenario)
    manifest_path.write_text(
        json.dumps(
            {
                "scenario": scenario.name,
                "description": scenario.description,
                "version": scenario.version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "base_config": str(scenario.base_config),
                # Persist the actual runner snapshot, not a later reload of the
                # base file or only the raw scenario overrides. Callers that omit
                # the runner snapshot explicitly record unavailable data.
                "effective_config_sections": (
                    {
                        section: normalise_for_json(dict(values))
                        for section, values in effective_config.items()
                        if isinstance(values, Mapping)
                    }
                    if effective_config is not None
                    else None
                ),
                "data_path": str(data_path) if data_path else None,
                "settings": {
                    "mode": mc_settings.mode,
                    "n_paths": mc_settings.n_paths,
                    "horizon_years": mc_settings.horizon_years,
                    "frequency": mc_settings.frequency,
                    "seed": mc_settings.seed,
                    "jobs": jobs_used,
                },
                "overrides": dict(overrides),
                "results": {
                    "rows": int(results.results_frame.shape[0]),
                    "summary_rows": int(results.summary_frame.shape[0]),
                    "errors": len(results.errors),
                    "failed_evaluations": count_failed_evaluations(results),
                },
                "outputs": {
                    "directory": str(output_dir),
                    "files": {key: str(path) for key, path in exported_files.items()},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def is_valid_tqdm_instance(candidate: Any) -> bool:
    return (
        candidate is not None
        and all(callable(getattr(candidate, attr, None)) for attr in ("update", "refresh", "close"))
        and (
            getattr(candidate, "total", None) is None
            or (
                isinstance(getattr(candidate, "total"), numbers.Real)
                and float(getattr(candidate, "total")) >= 0
            )
        )
    )
