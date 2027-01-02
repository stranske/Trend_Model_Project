"""Focused tests for ``trend.cli`` helper behaviour and command dispatch."""

from __future__ import annotations

import builtins
import contextlib
import copy
import io
import json
import textwrap
import types
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from trend import cli as trend_cli
from trend.cli_support import is_pipeline_hard_failure, run_result_exit_code
from trend.commands import nl as nl_owned
from trend.commands import report_export as owned
from trend.diagnostics import DiagnosticPayload
from trend_analysis.config import DEFAULTS, ConfigPatch, PatchOperation
from trend_analysis.config.validation import ValidationResult
from trend_analysis.logging_setup import RUNS_ROOT


class DummyResult:
    def __init__(self) -> None:
        self.details = {
            "portfolio_equal_weight": [1, 2, 3],
            "benchmarks": {"ref": [0.1, 0.2]},
            "weights_user_weight": [0.5, 0.5],
        }
        turnover_idx = pd.date_range("2020-01-31", periods=2, freq="ME")
        self.details["risk_diagnostics"] = {
            "turnover": pd.Series([0.1, 0.2], index=turnover_idx),
            "turnover_value": 0.3,
        }
        self.metrics = pd.DataFrame({"metric": [1]})


def _make_config(**kwargs: object) -> types.SimpleNamespace:
    base = {
        "data": {"csv_path": "returns.csv"},
        "export": {"directory": "out", "formats": ["csv"]},
        "sample_split": {
            "in_start": "2020-01",
            "in_end": "2020-12",
            "out_start": "2021-01",
            "out_end": "2021-12",
        },
        "portfolio": {"cost_model": {"per_trade_bps": 10.0, "half_spread_bps": 0}},
    }
    base.update(kwargs)
    return types.SimpleNamespace(**base)


def test_noop_maybe_log_step_returns_none() -> None:
    assert trend_cli._noop_maybe_log_step(True, "id", "event", "msg") is None


def test_resolve_returns_path_relative(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text("config", encoding="utf-8")
    config = _make_config()
    resolved = trend_cli._resolve_returns_path(cfg_path, config, None)
    assert resolved == (cfg_path.parent / "returns.csv").resolve()

    override = trend_cli._resolve_returns_path(cfg_path, config, str(tmp_path / "override.csv"))
    assert override == (tmp_path / "override.csv").resolve()


def test_resolve_returns_path_requires_csv(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text("config", encoding="utf-8")
    with pytest.raises(trend_cli.TrendCLIError):
        trend_cli._resolve_returns_path(cfg_path, types.SimpleNamespace(data={}), None)


def test_ensure_dataframe_validates_load(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"a": [1]})
    monkeypatch.setattr(
        trend_cli,
        "load_csv",
        lambda path, **_kwargs: frame if "ok" in path else None,
    )
    assert trend_cli._ensure_dataframe(Path("ok.csv")).equals(frame)

    with pytest.raises(FileNotFoundError):
        trend_cli._ensure_dataframe(Path("missing.csv"))


def test_ensure_dataframe_formats_market_data_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_validation_error(_path: str, **_kwargs: object) -> pd.DataFrame:
        raise trend_cli.MarketDataValidationError(
            "Unable to validate market data", issues=["Date contains malformed values"]
        )

    monkeypatch.setattr(trend_cli, "load_csv", raise_validation_error)

    with pytest.raises(
        trend_cli.TrendCLIError,
        match="Unable to validate market data\\n- Date contains malformed values",
    ):
        trend_cli._ensure_dataframe(Path("invalid.csv"))


def test_ensure_dataframe_surfaces_contracts_gap_message_for_monthly_jump(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "gapped_monthly.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-31", "2024-02-29", "2024-05-31", "2024-06-30"],
            "Fund": [100.0, 101.0, 102.0, 103.0],
        }
    ).to_csv(csv_path, index=False)

    config = types.SimpleNamespace(data={"frequency": "ME"})

    with pytest.raises(trend_cli.TrendCLIError, match=r"First gap at period 2024-03") as exc:
        trend_cli._ensure_dataframe(csv_path, config=config)

    message = str(exc.value)
    assert "2024-02-29" in message
    assert "2024-05-31" in message


def test_ensure_dataframe_surfaces_contracts_gap_message_for_missing_month(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "missing_month.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-31", "2024-03-31", "2024-04-30"],
            "Fund": [100.0, 101.0, 102.0],
        }
    ).to_csv(csv_path, index=False)

    with pytest.raises(trend_cli.TrendCLIError, match=r"First gap at period 2024-02") as exc:
        trend_cli._ensure_dataframe(csv_path)

    message = str(exc.value)
    assert "period 2024-02 (" in message
    assert "2024-02-01" not in message
    assert "2024-01-31" in message
    assert "2024-03-31" in message


@pytest.mark.parametrize(
    ("frequency", "march_observation"),
    [
        pytest.param("ME", "2024-03-31", id="calendar-month-end"),
        pytest.param("ME", "2024-03-29", id="business-month-end"),
        pytest.param("M", "2024-03-31", id="legacy-month-end"),
    ],
)
def test_run_reports_missing_month_for_regular_two_month_observations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    frequency: str,
    march_observation: str,
) -> None:
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text(
        f"Date,Fund\n2024-01-31,100\n{march_observation},101\n2024-05-31,102\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.yml"
    config = yaml.safe_load(DEFAULTS.with_name("demo.yml").read_text(encoding="utf-8"))
    config["data"].update(csv_path=csv_path.name, frequency=frequency)
    config["portfolio"]["rank"]["n"] = 1
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert trend_cli.main(["run", "--config", str(config_path)]) == 2
    assert (
        "First gap at period 2024-02 (prior observation 2024-01-31T00:00:00+00:00, "
        f"next observation {march_observation}T00:00:00+00:00)." in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "dates",
    [
        pytest.param(["2024-01-31", "2024-03-29", "2024-07-31", "2024-09-30"], id="single-gap"),
        pytest.param(["2024-01-31", "2024-03-29", "2024-07-31", "2024-11-29"], id="two-gaps"),
        pytest.param(["2024-03-29", "2024-07-31", "2024-09-30"], id="gap-after-first-observation"),
    ],
)
def test_ensure_dataframe_reports_first_two_month_gap_after_business_month_end(
    tmp_path: Path, dates: list[str]
) -> None:
    csv_path = tmp_path / "prices.csv"
    pd.DataFrame({"Date": dates, "Fund": range(100, 100 + len(dates))}).to_csv(
        csv_path, index=False
    )
    config = _make_config(data={"frequency": "2ME"})

    with pytest.raises(trend_cli.TrendCLIError) as exc:
        trend_cli._ensure_dataframe(csv_path, config=config)

    assert (
        "First gap at period 2024-05 (prior observation 2024-03-29T00:00:00+00:00, "
        "next observation 2024-07-31T00:00:00+00:00)." in str(exc.value)
    )


def test_ensure_dataframe_infers_monthly_gap_without_freq_keyword(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "unlabelled_monthly_gap.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-31", "2024-03-31", "2024-04-30"],
            "Fund": [100.0, 101.0, 102.0],
        }
    ).to_csv(csv_path, index=False)

    def raise_cadence_error(_path: str, **_kwargs: object) -> pd.DataFrame:
        raise trend_cli.MarketDataValidationError(
            "Unable to infer a stable cadence from price data",
            issues=["Mixed timestamp spacing between observations"],
        )

    monkeypatch.setattr(trend_cli, "load_csv", raise_cadence_error)

    with pytest.raises(trend_cli.TrendCLIError, match=r"First gap at period 2024-02") as exc:
        trend_cli._ensure_dataframe(csv_path)

    message = str(exc.value)
    assert "2024-02-01" not in message


def test_ensure_dataframe_preserves_quarterly_cadence_error_without_daily_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "quarterly.csv"
    pd.DataFrame({"Date": ["2024-01-01", "2024-04-01"], "Fund": [1.0, 2.0]}).to_csv(
        csv_path, index=False
    )

    def raise_quarterly(_path: str, **_kwargs: object) -> pd.DataFrame:
        raise trend_cli.MarketDataValidationError(
            "Irregular quarterly spacing detected",
            issues=["expected quarterly cadence"],
        )

    monkeypatch.setattr(trend_cli, "load_csv", raise_quarterly)

    with pytest.raises(trend_cli.TrendCLIError, match="Irregular quarterly spacing") as exc:
        trend_cli._ensure_dataframe(csv_path)

    message = str(exc.value)
    assert "First gap at period" not in message
    assert "expected quarterly cadence" in message


def test_ensure_dataframe_infers_monthly_gap_without_frequency_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "unlabelled_monthly.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-31", "2024-02-29", "2024-04-29", "2024-05-31"],
            "Fund": [100.0, 101.0, 102.0, 103.0],
        }
    ).to_csv(csv_path, index=False)

    def raise_generic_cadence(_path: str, **_kwargs: object) -> pd.DataFrame:
        raise trend_cli.MarketDataValidationError(
            "Unable to infer a stable cadence from price data",
            issues=["stable cadence check failed"],
        )

    monkeypatch.setattr(trend_cli, "load_csv", raise_generic_cadence)

    with pytest.raises(trend_cli.TrendCLIError, match=r"First gap at period 2024-03") as exc:
        trend_cli._ensure_dataframe(csv_path)

    message = str(exc.value)
    assert "2024-01-02" not in message
    assert "2024-02-01" not in message
    assert "2024-02-29" in message
    assert "2024-04-29" in message


def test_ensure_dataframe_keeps_loader_message_for_unclassified_quarterly_csv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "quarterly_gap.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-31", "2024-04-30", "2024-07-31", "2025-01-31"],
            "Fund": [100.0, 101.0, 102.0, 103.0],
        }
    ).to_csv(csv_path, index=False)

    loader_message = "Unable to infer a stable cadence from price data"
    loader_issue = "Mixed timestamp spacing"

    def raise_cadence_error(_path: str, **_kwargs: object) -> pd.DataFrame:
        raise trend_cli.MarketDataValidationError(
            loader_message,
            issues=[loader_issue],
        )

    monkeypatch.setattr(trend_cli, "load_csv", raise_cadence_error)

    with pytest.raises(trend_cli.TrendCLIError) as exc:
        trend_cli._ensure_dataframe(csv_path)

    message = str(exc.value)
    assert loader_message in message
    assert loader_issue in message
    assert "First gap at period" not in message


def test_infer_cadence_freq_hint_classifies_monthly_csv_without_keyword(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "monthly_regular.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-31", "2024-02-29", "2024-03-31"],
            "Fund": [100.0, 101.0, 102.0],
        }
    ).to_csv(csv_path, index=False)
    exc = trend_cli.MarketDataValidationError(
        "Unable to infer a stable cadence from price data",
        issues=["Mixed timestamp spacing"],
    )

    assert trend_cli._infer_cadence_freq_hint(exc, None, csv_path) == "ME"


def test_infer_cadence_freq_hint_returns_none_for_quarterly_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "quarterly.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-31", "2024-04-30", "2024-07-31"],
            "Fund": [100.0, 101.0, 102.0],
        }
    ).to_csv(csv_path, index=False)
    exc = trend_cli.MarketDataValidationError(
        "Unable to infer a stable cadence from price data",
        issues=["Irregular spacing"],
    )

    assert trend_cli._infer_cadence_freq_hint(exc, None, csv_path) is None


def test_infer_cadence_freq_hint_prefers_config_over_csv_classification(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "daily.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "Fund": [100.0, 101.0, 102.0],
        }
    ).to_csv(csv_path, index=False)
    exc = trend_cli.MarketDataValidationError("Unable to infer a stable cadence", issues=[])

    assert trend_cli._infer_cadence_freq_hint(exc, "ME", csv_path) == "ME"


def test_ensure_dataframe_forwards_configured_ingestion_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    frame = pd.DataFrame({"Timestamp": ["2020-01-31"], "Fund": [0.01]})

    def fake_load_csv(path: str, **kwargs: object) -> pd.DataFrame:
        captured["path"] = path
        captured.update(kwargs)
        return frame

    monkeypatch.setattr(trend_cli, "load_csv", fake_load_csv)
    config = types.SimpleNamespace(
        data={
            "date_column": "Timestamp",
            "missing_policy": {"default": "ffill", "Fund": "zero"},
            "missing_limit": {"default": 2},
        }
    )

    result = trend_cli._ensure_dataframe(Path("configured.csv"), config=config)

    assert result is frame
    assert captured == {
        "path": "configured.csv",
        "errors": "raise",
        "date_column": "Timestamp",
        "missing_policy": {"default": "ffill", "Fund": "zero"},
        "missing_limit": {"default": 2},
    }


def test_prepare_command_inputs_passes_loaded_config_to_ingestion() -> None:
    config = types.SimpleNamespace(data={"csv_path": "returns.csv"}, seed=7)
    seen: dict[str, object] = {}

    def ensure_dataframe(path: Path, *, config: object) -> pd.DataFrame:
        seen["path"] = path
        seen["config"] = config
        return pd.DataFrame({"Fund": [0.01]})

    prepared = trend_cli.prepare_command_inputs(
        types.SimpleNamespace(config="config.yml", returns=None, seed=None),
        load_configuration=lambda _path: (Path("config.yml"), config),
        prepare_config=lambda _cfg: None,
        ensure_run_spec=lambda *_args, **_kwargs: None,
        resolve_returns_path=lambda *_args, **_kwargs: Path("returns.csv"),
        ensure_dataframe=ensure_dataframe,
        determine_seed=lambda _cfg, _seed: 7,
    )

    assert prepared.returns_df.equals(pd.DataFrame({"Fund": [0.01]}))
    assert seen == {"path": Path("returns.csv"), "config": config}


def test_prepare_command_inputs_forwards_schema_date_fix_flags() -> None:
    config = types.SimpleNamespace(data={"csv_path": "returns.csv"}, seed=7)
    seen: dict[str, object] = {}

    def ensure_dataframe(
        path: Path, *, config: object, auto_fix_dates: bool, yes: bool
    ) -> pd.DataFrame:
        seen.update(
            path=path,
            config=config,
            auto_fix_dates=auto_fix_dates,
            yes=yes,
        )
        return pd.DataFrame({"Fund": [0.01]})

    trend_cli.prepare_command_inputs(
        types.SimpleNamespace(
            config="config.yml",
            returns=None,
            seed=None,
            auto_fix_dates=True,
            yes=True,
        ),
        load_configuration=lambda _path: (Path("config.yml"), config),
        prepare_config=lambda _cfg: None,
        ensure_run_spec=lambda *_args, **_kwargs: None,
        resolve_returns_path=lambda *_args, **_kwargs: Path("returns.csv"),
        ensure_dataframe=ensure_dataframe,
        determine_seed=lambda _cfg, _seed: 7,
    )

    assert seen == {
        "path": Path("returns.csv"),
        "config": config,
        "auto_fix_dates": True,
        "yes": True,
    }


def test_prepare_command_inputs_path_only_loader_ignores_date_fix_flags() -> None:
    config = types.SimpleNamespace(data={"csv_path": "returns.csv"}, seed=7)
    seen: dict[str, object] = {}

    def ensure_dataframe(path: Path) -> pd.DataFrame:
        seen["path"] = path
        return pd.DataFrame({"Fund": [0.01]})

    prepared = trend_cli.prepare_command_inputs(
        types.SimpleNamespace(
            config="config.yml",
            returns=None,
            seed=None,
            auto_fix_dates=False,
            yes=False,
        ),
        load_configuration=lambda _path: (Path("config.yml"), config),
        prepare_config=lambda _cfg: None,
        ensure_run_spec=lambda *_args, **_kwargs: None,
        resolve_returns_path=lambda *_args, **_kwargs: Path("returns.csv"),
        ensure_dataframe=ensure_dataframe,
        determine_seed=lambda _cfg, _seed: 7,
    )

    assert prepared.returns_df.equals(pd.DataFrame({"Fund": [0.01]}))
    assert seen == {"path": Path("returns.csv")}

    with pytest.raises(ValueError, match="does not support --auto-fix-dates"):
        trend_cli.prepare_command_inputs(
            types.SimpleNamespace(
                config="config.yml",
                returns=None,
                seed=None,
                auto_fix_dates=True,
                yes=True,
            ),
            load_configuration=lambda _path: (Path("config.yml"), config),
            prepare_config=lambda _cfg: None,
            ensure_run_spec=lambda *_args, **_kwargs: None,
            resolve_returns_path=lambda *_args, **_kwargs: Path("returns.csv"),
            ensure_dataframe=ensure_dataframe,
            determine_seed=lambda _cfg, _seed: 7,
        )


def test_ensure_dataframe_applies_confirmed_schema_date_fixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = types.SimpleNamespace(
        data={
            "date_column": "Timestamp",
            "missing_policy": "ffill",
            "missing_limit": 2,
        }
    )
    fixed = pd.DataFrame(
        {"Fund": [0.01]},
        index=pd.DatetimeIndex(["2020-01-31"], name="Timestamp"),
    )
    confirmed: dict[str, object] = {}
    loaded: dict[str, object] = {}

    monkeypatch.setattr(
        trend_cli,
        "_confirm_ui_date_fixes",
        lambda path, *, yes, date_column: confirmed.update(
            path=path,
            yes=yes,
            date_column=date_column,
        ),
    )

    def fake_load_ui_dataset(path: Path, **kwargs: object):
        loaded.update(path=path, **kwargs)
        return (
            fixed,
            SimpleNamespace(frequency="M"),
            SimpleNamespace(corrected_dates=1, dropped_rows=0, dropped_columns=()),
        )

    monkeypatch.setattr(trend_cli, "load_ui_dataset", fake_load_ui_dataset)

    result = trend_cli._ensure_dataframe(
        Path("returns.csv"),
        config=config,
        auto_fix_dates=True,
        yes=True,
    )

    assert result.columns.tolist() == ["Date", "Fund"]
    assert confirmed == {
        "path": Path("returns.csv"),
        "yes": True,
        "date_column": "Timestamp",
    }
    assert loaded == {
        "path": Path("returns.csv"),
        "auto_fix_dates": True,
        "date_column": "Timestamp",
        "missing_policy": "ffill",
        "missing_limit": 2,
    }


def test_determine_seed_prefers_override_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config(seed=99)
    assert trend_cli._determine_seed(config, 7) == 7
    assert config.seed == 7

    monkeypatch.setenv("TREND_SEED", "42")
    assert trend_cli._determine_seed(config, None) == 42

    monkeypatch.setenv("TREND_SEED", "invalid")
    fallback_cfg = _make_config(seed=7)
    assert trend_cli._determine_seed(fallback_cfg, None) == 7


def test_determine_seed_handles_setattr_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Frozen:
        def __init__(self) -> None:
            object.__setattr__(self, "seed", 11)

        def __setattr__(self, name: str, value: object) -> None:
            raise RuntimeError

    monkeypatch.delenv("TREND_SEED", raising=False)
    cfg = Frozen()
    assert trend_cli._determine_seed(cfg, None) == 11


def test_prepare_export_config_merges_directory_and_formats() -> None:
    config = _make_config(export={"formats": ["json"]})
    trend_cli._prepare_export_config(config, Path("custom"), ["csv", "JSON"])
    assert config.export == {"directory": "custom", "formats": ["csv", "JSON"]}

    trend_cli._prepare_export_config(config, None, None)
    assert config.export == {"directory": "custom", "formats": ["csv", "JSON"]}


def test_prepare_export_config_ignores_setattr_failures() -> None:
    class Guarded(types.SimpleNamespace):
        def __setattr__(self, name: str, value: object) -> None:
            if name == "export" and hasattr(self, "export"):
                raise RuntimeError
            super().__setattr__(name, value)

    cfg = Guarded(export={})
    trend_cli._prepare_export_config(cfg, Path("dir"), ["txt"])


def test_handle_exports_invokes_exporters(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _make_config(export={"directory": str(tmp_path), "formats": ["xlsx", "csv"]})
    result = DummyResult()

    summary_called: list[dict[str, object]] = []
    export_calls: list[tuple] = []

    monkeypatch.setattr(owned.export, "make_summary_formatter", lambda *_: lambda name, df: df)
    monkeypatch.setattr(owned.export, "summary_frame_from_result", lambda *_: pd.DataFrame())

    def fake_export_to_excel(data, path, default_sheet_formatter=None):
        summary_called.append({"path": path, "data": data})
        Path(path).touch()

    monkeypatch.setattr(owned.export, "export_to_excel", fake_export_to_excel)
    monkeypatch.setattr(
        owned.export,
        "export_data",
        lambda data, path, formats: export_calls.append((tuple(sorted(formats)), path)),
    )
    log_events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        owned,
        "maybe_log_step",
        lambda _enabled, _run_id, step, _message, **fields: log_events.append((step, fields)),
    )

    owned._handle_exports(cfg, result, structured_log=True, run_id="abc")

    assert summary_called and export_calls
    assert (tmp_path / "analysis.xlsx").exists()
    assert log_events == [
        ("export_start", {"formats": ["xlsx", "csv"]}),
        ("export_complete", {}),
    ]


def test_handle_exports_without_excel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _make_config(export={"directory": str(tmp_path), "formats": ["json"]})
    result = DummyResult()

    calls: list[tuple] = []
    monkeypatch.setattr(
        owned.export,
        "export_data",
        lambda data, path, formats: calls.append((tuple(formats), path)),
    )
    monkeypatch.setattr(owned, "maybe_log_step", lambda *args, **kwargs: None)

    owned._handle_exports(cfg, result, structured_log=False, run_id="abc")
    assert calls == [(("json",), str(Path(cfg.export["directory"]) / "analysis"))]


def test_run_pipeline_sets_metadata_and_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_config()
    returns = pd.DataFrame({"x": [1, 2, 3]})
    result = DummyResult()
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(owned, "run_simulation", lambda *_: result)
    log_events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        owned,
        "maybe_log_step",
        lambda _enabled, _run_id, step, _message, **fields: log_events.append((step, fields)),
    )
    handled: list[tuple] = []
    monkeypatch.setattr(owned, "_handle_exports", lambda *args, **kwargs: handled.append(args))
    written: list[tuple] = []
    monkeypatch.setattr(owned, "_write_bundle", lambda *args, **kwargs: written.append(args))
    monkeypatch.setattr(
        owned.run_logging,
        "get_default_log_path",
        lambda run_id: Path(tmp_path / f"{run_id}.log"),
    )

    result_obj, run_id, log_path = owned._run_pipeline(
        cfg,
        returns,
        source_path=tmp_path / "returns.csv",
        log_file=None,
        structured_log=True,
        bundle=tmp_path / "bundle.zip",
    )

    assert isinstance(run_id, str) and len(run_id) == 12
    assert log_path == tmp_path / f"{run_id}.log"
    assert handled and written
    assert result_obj is result
    assert log_events == [
        ("start", {}),
        ("load_data", {"rows": 3}),
        ("pipeline_complete", {"metrics_rows": len(result.metrics)}),
        ("summary_render", {}),
    ]
    ledger = Path("perf") / run_id / "turnover.csv"
    assert ledger.exists()
    df = pd.read_csv(ledger)
    assert df["turnover"].sum() == pytest.approx(0.3)
    log_path = owned.get_last_perf_log_path()
    assert log_path is not None
    assert log_path.name == "app.log"
    assert log_path.exists()
    assert RUNS_ROOT in log_path.parents


def test_run_pipeline_requires_transaction_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_config()
    cfg.portfolio = {}
    returns = pd.DataFrame({"x": [1, 2, 3]})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(owned, "run_simulation", lambda *_: DummyResult())
    monkeypatch.setattr(owned, "maybe_log_step", lambda *args, **kwargs: None)

    with pytest.raises(owned.TrendCLIError, match="cost_model"):
        owned._run_pipeline(
            cfg,
            returns,
            source_path=None,
            log_file=None,
            structured_log=False,
            bundle=None,
        )


def test_write_bundle_normalises_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()

    recorded: list[Path] = []
    monkeypatch.setattr(
        "trend_analysis.export.bundle.export_bundle",
        lambda result, path: recorded.append(path),
    )
    monkeypatch.setattr(owned, "maybe_log_step", lambda *args, **kwargs: None)

    result = DummyResult()
    cfg = _make_config()
    owned._write_bundle(
        cfg,
        result,
        tmp_path / "returns.csv",
        bundle_dir,
        structured_log=False,
        run_id="abc",
    )

    assert recorded[0].name == "analysis_bundle.zip"
    assert getattr(result, "input_path") == tmp_path / "returns.csv"


def test_print_summary_emits_cache_stats(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    result = DummyResult()
    cfg = _make_config(sample_split={"in_start": "2020-01", "in_end": "2020-02"})
    monkeypatch.setattr(owned.export, "format_summary_text", lambda *_: "SUMMARY")
    monkeypatch.setattr(owned, "extract_cache_stats", lambda *_: {"hits": 2})

    owned._print_summary(cfg, result)
    out = capsys.readouterr().out
    assert "SUMMARY" in out and "Cache statistics" in out


def test_finish_structured_log_emits_cache_stats_before_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(owned, "extract_cache_stats", lambda *_: {"hits": 2})
    monkeypatch.setattr(
        owned,
        "maybe_log_step",
        lambda _enabled, _run_id, event, _message, **_fields: events.append(event),
    )

    owned._finish_structured_log(True, "run123", Path("run.jsonl"), DummyResult())

    assert events == ["cache_stats", "end"]


def test_finish_structured_log_marks_end_as_failure_for_hard_pipeline_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(owned, "extract_cache_stats", lambda *_: None)
    monkeypatch.setattr(
        owned,
        "maybe_log_step",
        lambda _enabled, _run_id, event, _message, **fields: captured.append((event, fields)),
    )
    result = DummyResult()
    result.diagnostic = DiagnosticPayload(
        reason_code="PIPELINE_SAMPLE_WINDOW_EMPTY",
        message="no rows in sample window",
    )

    owned._finish_structured_log(True, "run123", Path("run.jsonl"), result)

    assert captured == [
        (
            "end",
            {
                "level": "ERROR",
                "log_file": "run.jsonl",
                "severity": "failure",
            },
        )
    ]


def test_is_pipeline_hard_failure_classifies_pipeline_reason_codes() -> None:
    assert not is_pipeline_hard_failure(None)
    assert is_pipeline_hard_failure(
        DiagnosticPayload(
            reason_code="PIPELINE_SAMPLE_WINDOW_EMPTY",
            message="empty window",
        )
    )
    assert is_pipeline_hard_failure(
        DiagnosticPayload(reason_code="PIPELINE_INPUT_NONE", message="no input")
    )
    assert is_pipeline_hard_failure(
        DiagnosticPayload(reason_code="PIPELINE_FUTURE_CODE", message="forward compat")
    )
    assert not is_pipeline_hard_failure(
        DiagnosticPayload(reason_code="VALIDATION_FAILED", message="soft")
    )


def test_run_result_exit_code_maps_hard_pipeline_diagnostic_to_failure() -> None:
    diag = DiagnosticPayload(
        reason_code="PIPELINE_SAMPLE_WINDOW_EMPTY",
        message="empty window",
    )
    result = SimpleNamespace(diagnostic=diag, details={})
    assert run_result_exit_code(result) == 1
    assert run_result_exit_code(result, dry_run=True) == 0

    result.details = {"portfolio_equal_weight": [1.0]}
    assert run_result_exit_code(result) == 0

    # Regression case: error-only details should map to failure
    error_result = SimpleNamespace(
        diagnostic=DiagnosticPayload(
            reason_code="PIPELINE_MULTI_PERIOD_ERROR",
            message="Multi-period simulation failed: boom",
        ),
        details={"error": "simulation failed"},
    )
    assert run_result_exit_code(error_result) == 1
    assert run_result_exit_code(error_result, dry_run=True) == 0


def test_write_report_files_creates_expected_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = DummyResult()
    cfg = _make_config(sample_split={"in_start": "2020-01", "in_end": "2020-02"})
    monkeypatch.setattr(owned.export, "format_summary_text", lambda *_: "SUMMARY")

    owned._write_report_files(tmp_path, cfg, result, run_id="xyz")

    metrics_path = tmp_path / "metrics_xyz.csv"
    summary_path = tmp_path / "summary_xyz.txt"
    details_path = tmp_path / "details_xyz.json"
    turnover_path = tmp_path / "turnover.csv"
    assert metrics_path.exists() and summary_path.exists() and details_path.exists()
    assert turnover_path.exists()
    data = json.loads(details_path.read_text())
    assert "benchmarks" in data
    turnover_df = pd.read_csv(turnover_path)
    assert turnover_df["turnover"].sum() == pytest.approx(0.3)


def test_adjust_for_scenario_updates_config() -> None:
    cfg = _make_config(sample_split={})
    trend_cli._adjust_for_scenario(cfg, "2008")
    assert cfg.sample_split["out_end"] == "2009-12"

    with pytest.raises(trend_cli.TrendCLIError):
        trend_cli._adjust_for_scenario(cfg, "missing")


def test_adjust_for_scenario_handles_attr_failure() -> None:
    class Guarded:
        def __init__(self) -> None:
            self.sample_split = {}

        def __setattr__(self, name: str, value: object) -> None:
            if name == "sample_split" and hasattr(self, "sample_split"):
                raise RuntimeError
            super().__setattr__(name, value)

    cfg = Guarded()
    trend_cli._adjust_for_scenario(cfg, "2008")


def test_load_configuration_reads_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.yml"
    csv_path = tmp_path / "returns.csv"
    csv_path.write_text("Date,A\n2020-01-31,0.1\n", encoding="utf-8")
    cfg_file.write_text(
        textwrap.dedent("""
            version: "1"
            data:
              csv_path: returns.csv
              date_column: Date
              frequency: M
            preprocessing: {}
            vol_adjust:
              target_vol: 0.1
            sample_split: {}
            portfolio:
              rebalance_calendar: NYSE
              max_turnover: 1.0
              cost_model:
                per_trade_bps: 1
                half_spread_bps: 0
            metrics: {}
            export: {}
            run: {}
            """),
        encoding="utf-8",
    )

    monkeypatch.setattr(trend_cli, "load_config", lambda path: {"version": "1"})

    path, cfg = trend_cli._load_configuration(str(cfg_file))
    assert path == cfg_file.resolve()
    assert cfg == {"version": "1"}


def test_load_configuration_runs_core_then_full_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.yml"
    csv_path = tmp_path / "returns.csv"
    csv_path.write_text("Date,A\n2020-01-31,0.1\n", encoding="utf-8")
    cfg_file.write_text(
        textwrap.dedent("""
            version: "1"
            data:
              csv_path: returns.csv
              date_column: Date
              frequency: M
            preprocessing: {}
            vol_adjust:
              target_vol: 0.1
            sample_split: {}
            portfolio:
              rebalance_calendar: NYSE
              max_turnover: 1.0
              cost_model:
                per_trade_bps: 1
                half_spread_bps: 0
            metrics: {}
            export: {}
            run: {}
            """),
        encoding="utf-8",
    )

    calls: list[tuple[str, Path]] = []

    def fake_load_core_config(path: Path) -> None:
        calls.append(("core", Path(path)))

    def fake_load_config(path: Path) -> dict[str, str]:
        calls.append(("full", Path(path)))
        return {"version": "1"}

    def fake_ensure_run_spec(cfg: object, base_path: Path, required: bool = False) -> None:
        assert required is True
        calls.append(("run_spec", base_path))

    monkeypatch.setattr(trend_cli, "load_core_config", fake_load_core_config)
    monkeypatch.setattr(trend_cli, "load_config", fake_load_config)
    monkeypatch.setattr(trend_cli, "ensure_run_spec", fake_ensure_run_spec)

    path, cfg = trend_cli._load_configuration(str(cfg_file))

    assert path == cfg_file.resolve()
    assert cfg == {"version": "1"}
    assert calls == [
        ("core", path),
        ("full", path),
        ("run_spec", path.parent),
    ]


def test_load_configuration_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        trend_cli._load_configuration(str(tmp_path / "absent.yml"))


def test_main_check_flag_without_subcommand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: dict[str, object] = {}

    def fake_run_check_command(*, environment_check):
        received["environment_check"] = environment_check
        return environment_check()

    monkeypatch.setattr(trend_cli, "run_check_command", fake_run_check_command)
    monkeypatch.setattr(trend_cli, "_run_environment_check", lambda: 17)

    assert trend_cli.main(["check"]) == 17
    assert callable(received["environment_check"])


def test_main_run_applies_named_universe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _make_config()
    cfg_path = tmp_path / "cfg.yml"
    returns_path = tmp_path / "returns.csv"
    returns_path.write_text("csv", encoding="utf-8")
    base_frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2020-01-31", "2020-02-29"]),
            "A": [0.1, 0.2],
            "B": [0.3, 0.4],
        }
    )
    mask = pd.DataFrame(
        [[True, False], [True, True]],
        index=pd.to_datetime(["2020-01-31", "2020-02-29"]),
        columns=["A", "B"],
    )
    recorded: dict[str, object] = {}

    def fake_load_universe(key: str, prices: pd.DataFrame, **_kwargs: object):
        recorded["universe"] = key
        recorded["prices_snapshot"] = prices.copy()
        return mask, SimpleNamespace(date_column="Date", membership_path=Path("m.csv"))

    def fake_attach_universe_paths(config: object, universe_spec: object, *, csv_path: str) -> None:
        recorded["attach_called"] = True
        getattr(config, "data")["universe_membership_path"] = str(
            getattr(universe_spec, "membership_path")
        )

    pipeline_returns: dict[str, object] = {}

    def fake_run_pipeline(cfg, returns_df, **_kwargs):
        pipeline_returns["returns"] = returns_df.copy()
        return DummyResult(), "run123", None

    monkeypatch.setattr(trend_cli, "_load_configuration", lambda path: (Path(path), cfg))
    monkeypatch.setattr(trend_cli, "_ensure_dataframe", lambda path: base_frame.copy())
    monkeypatch.setattr(trend_cli, "_determine_seed", lambda cfg, override: 123)
    monkeypatch.setattr(trend_cli, "load_universe", fake_load_universe)
    monkeypatch.setattr(trend_cli, "_attach_universe_paths", fake_attach_universe_paths)
    monkeypatch.setattr(trend_cli, "_run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(trend_cli, "_write_trend_run_artifacts", lambda **_kwargs: None)
    monkeypatch.setattr(trend_cli, "_print_summary", lambda *args, **kwargs: None)

    exit_code = trend_cli.main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--returns",
            str(returns_path),
            "--universe",
            "core",
        ]
    )

    assert exit_code == 0
    assert recorded["universe"] == "core"
    assert recorded["attach_called"] is True
    assert "universe_membership_path" in getattr(cfg, "data")
    masked_returns = pipeline_returns["returns"]
    assert masked_returns["B"].isna().iloc[0]
    assert not masked_returns["B"].isna().iloc[1]


def test_main_run_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_config()
    cfg_path = tmp_path / "cfg.yml"
    returns_path = tmp_path / "returns.csv"
    returns_path.write_text("csv", encoding="utf-8")

    monkeypatch.setattr(trend_cli, "_load_configuration", lambda path: (Path(path), cfg))
    monkeypatch.setattr(trend_cli, "_ensure_dataframe", lambda path: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(trend_cli, "_determine_seed", lambda cfg, override: 123)
    monkeypatch.setattr(
        trend_cli,
        "_run_pipeline",
        lambda *_args, **_kwargs: (DummyResult(), "run123", tmp_path / "log.jsonl"),
    )
    monkeypatch.setattr(trend_cli, "_write_trend_run_artifacts", lambda **_kwargs: None)
    monkeypatch.setattr(trend_cli, "_print_summary", lambda *args, **kwargs: None)
    log_steps: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        owned,
        "maybe_log_step",
        lambda *args, **_kwargs: log_steps.append(args),
    )

    exit_code = trend_cli.main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--returns",
            str(returns_path),
            "--log-file",
            str(tmp_path / "custom.log"),
        ]
    )

    assert exit_code == 0
    assert any(step[2] == "end" for step in log_steps)
    assert "Structured log" in capsys.readouterr().out


def test_main_run_command_uses_extracted_shared_preparation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_config()
    prepared = SimpleNamespace(
        cfg_path=tmp_path / "cfg.yml",
        cfg=cfg,
        returns_path=tmp_path / "returns.csv",
        returns_df=pd.DataFrame({"x": [1]}),
        seed=123,
    )
    received: dict[str, object] = {}

    monkeypatch.setattr(trend_cli, "prepare_command_inputs", lambda *_args, **_kwargs: prepared)

    def fake_run_analysis_command(args, cfg_path, command_cfg, returns_path, returns_df, **_kwargs):
        received.update(
            args=args,
            cfg_path=cfg_path,
            cfg=command_cfg,
            returns_path=returns_path,
            returns_df=returns_df,
        )
        return 0

    monkeypatch.setattr(trend_cli, "run_analysis_command", fake_run_analysis_command)

    assert trend_cli.main(["run", "--config", str(tmp_path / "cfg.yml")]) == 0
    assert received["cfg_path"] == prepared.cfg_path
    assert received["cfg"] is cfg
    assert received["returns_path"] == prepared.returns_path
    assert received["returns_df"].equals(prepared.returns_df)


def _structured_log_steps(log_path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]


def test_run_exits_nonzero_on_empty_sample_window(tmp_path: Path) -> None:
    base_config = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config/single_period.yml").read_text(
            encoding="utf-8"
        )
    )
    returns_path = (Path(__file__).resolve().parents[1] / "demo/demo_returns.csv").resolve()
    export_dir = tmp_path / "out"
    export_dir.mkdir()

    def invoke(split_change: Callable[[dict[str, object]], None], *, log_path: Path) -> int:
        cfg = copy.deepcopy(base_config)
        split_change(cfg["sample_split"])  # type: ignore[index]
        cfg["data"]["csv_path"] = str(returns_path)  # type: ignore[index]
        cfg["export"]["directory"] = str(export_dir)  # type: ignore[index]
        config_path = tmp_path / f"empty_window_{log_path.stem}.yml"
        config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            return trend_cli.main(
                [
                    "run",
                    "--config",
                    str(config_path),
                    "--returns",
                    str(returns_path),
                    "--log-file",
                    str(log_path),
                ]
            )

    out_log = tmp_path / "out_sample.jsonl"
    in_log = tmp_path / "in_sample.jsonl"
    out_sample_rc = invoke(
        lambda split: split.update({"out_start": "2025-01", "out_end": "2025-01"}),
        log_path=out_log,
    )
    in_sample_rc = invoke(
        lambda split: split.update(
            {
                "in_start": "2000-01",
                "in_end": "2000-12",
                "out_start": "2023-01",
                "out_end": "2024-12",
            }
        ),
        log_path=in_log,
    )

    assert out_sample_rc == 1
    assert in_sample_rc == 1

    for log_path in (out_log, in_log):
        steps = _structured_log_steps(log_path)
        diagnostic_lines = [
            record for record in steps if record.get("step") == "pipeline_diagnostic"
        ]
        assert diagnostic_lines, f"expected pipeline_diagnostic in {log_path.name}"
        assert diagnostic_lines[0]["extra"]["severity"] == "failure"
        end_lines = [record for record in steps if record.get("step") == "end"]
        assert end_lines and end_lines[-1]["extra"]["severity"] == "failure"


def test_skip_if_exists_emits_complete_structured_log(tmp_path: Path) -> None:
    log_path = tmp_path / "skip.jsonl"
    manifest_path = tmp_path / "manifest.json"
    events: list[tuple[str, dict[str, object]]] = []
    initialized: list[tuple[str, Path]] = []
    finished: list[tuple[bool, str, Path | None, object]] = []
    coverage_finalized: list[bool] = []
    args = SimpleNamespace(
        no_cache=False,
        preset=None,
        universe=None,
        skip_if_exists=True,
        no_structured_log=False,
        log_file=str(log_path),
        bundle=None,
    )

    def unexpected_pipeline(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("existing runs must not execute the pipeline")

    exit_code = trend_cli.run_analysis_command(
        args,
        tmp_path / "config.yml",
        _make_config(),
        tmp_path / "returns.csv",
        pd.DataFrame({"x": [1]}),
        error=trend_cli.TrendCLIError,
        set_cache=lambda _enabled: None,
        get_spec_preset=lambda _name: None,
        list_spec_presets=lambda: [],
        apply_spec_preset=lambda _cfg, _preset: None,
        get_portfolio_preset=lambda _name: None,
        list_portfolio_presets=lambda: [],
        apply_portfolio_preset=lambda _cfg, _preset: None,
        load_universe=lambda *_args, **_kwargs: (None, None),
        apply_universe_mask=lambda frame, *_args, **_kwargs: frame,
        attach_universe_paths=lambda *_args, **_kwargs: None,
        find_existing_run=lambda _cfg, _run_id: manifest_path,
        calculate_run_id=lambda _cfg, _path: "existing123",
        get_default_log_path=lambda _run_id: tmp_path / "default.jsonl",
        init_run_logger=lambda run_id, path: initialized.append((run_id, path)),
        log_step=lambda _enabled, _run_id, step, _message, **fields: events.append((step, fields)),
        run_pipeline=unexpected_pipeline,
        write_artifacts=lambda **_kwargs: None,
        print_summary=lambda *_args: None,
        finish_structured_log=lambda enabled, run_id, path, result: finished.append(
            (enabled, run_id, path, result)
        ),
        finalize_coverage=lambda: coverage_finalized.append(True),
    )

    assert exit_code == 0
    assert initialized == [("existing123", log_path)]
    assert events == [
        ("start", {}),
        ("already_done", {"manifest": str(manifest_path)}),
    ]
    assert finished == [(True, "existing123", log_path, None)]
    assert coverage_finalized == [True]


def test_main_run_replays_streamlit_json_through_canonical_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    params_path = tmp_path / "streamlit-export.json"
    params_path.write_text(
        json.dumps(
            {
                "model_state": {
                    "selection_count": 3,
                    "metric_weights": {"Sharpe": 1.0},
                    "signal_window": 63,
                    "missing_policy": {"default": "ffill", "A": "zero"},
                    "missing_limit": {"default": 2},
                },
                "selected_benchmark": "SPX",
                "selected_risk_free": "RF",
            }
        ),
        encoding="utf-8",
    )
    data_path = tmp_path / "returns.csv"
    data_path.write_text("Date,A\n2020-01-31,0.01\n", encoding="utf-8")
    returns = pd.DataFrame(
        {"A": [0.01]},
        index=pd.DatetimeIndex(["2020-01-31"], name="Date"),
    )
    cfg = _make_config()
    mapped: dict[str, object] = {}
    dispatched: dict[str, object] = {}
    ingestion: dict[str, object] = {}

    def fake_build_config_from_ui_state(**kwargs: object) -> object:
        mapped.update(kwargs)
        return cfg

    def fake_run_analysis_command(
        args: object,
        cfg_path: Path,
        command_cfg: object,
        returns_path: Path,
        returns_df: pd.DataFrame,
        **_kwargs: object,
    ) -> int:
        dispatched.update(
            cfg_path=cfg_path,
            cfg=command_cfg,
            returns_path=returns_path,
            returns_df=returns_df,
        )
        return 0

    def fake_load_ui_dataset(path: Path, **kwargs: object):
        ingestion.update(path=path, **kwargs)
        return (
            returns,
            SimpleNamespace(frequency="M"),
            SimpleNamespace(corrected_dates=0, dropped_rows=0, dropped_columns=()),
        )

    monkeypatch.setattr(trend_cli, "load_ui_dataset", fake_load_ui_dataset)
    monkeypatch.setattr(trend_cli, "build_config_from_ui_state", fake_build_config_from_ui_state)
    monkeypatch.setattr(trend_cli, "ensure_run_spec", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(trend_cli, "run_analysis_command", fake_run_analysis_command)

    exit_code = trend_cli.main(["run", "--config", str(params_path), "--input", str(data_path)])

    assert exit_code == 0
    assert mapped["benchmark"] == "SPX"
    assert mapped["frequency"] == "M"
    assert mapped["csv_path"] == str(data_path.resolve())
    assert mapped["model_state"]["risk_free_column"] == "RF"
    assert ingestion == {
        "path": data_path.resolve(),
        "auto_fix_dates": False,
        "missing_policy": {"default": "ffill", "A": "zero"},
        "missing_limit": {"default": 2},
    }
    assert dispatched["cfg_path"] == params_path.resolve()
    assert dispatched["cfg"] is cfg
    assert dispatched["returns_path"] == data_path.resolve()
    assert dispatched["returns_df"].columns.tolist() == ["Date", "A"]


def test_flat_streamlit_json_detection_excludes_schema_config(tmp_path: Path) -> None:
    flat_path = tmp_path / "flat.json"
    flat_path.write_text(
        json.dumps(
            {
                "selection_count": 3,
                "metric_weights": {"Sharpe": 1.0},
                "signal_window": 63,
            }
        ),
        encoding="utf-8",
    )
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps({"version": "1", "portfolio": {"selection_count": 3}}),
        encoding="utf-8",
    )

    assert trend_cli._should_handle_as_ui_config(flat_path)
    assert not trend_cli._should_handle_as_ui_config(schema_path)


def test_main_report_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _make_config()
    returns_path = tmp_path / "returns.csv"
    returns_path.write_text("csv", encoding="utf-8")

    monkeypatch.setattr(trend_cli, "_load_configuration", lambda path: (Path(path), cfg))
    monkeypatch.setattr(trend_cli, "_ensure_dataframe", lambda path: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(trend_cli, "_determine_seed", lambda cfg, override: 123)
    monkeypatch.setattr(
        trend_cli,
        "_run_pipeline",
        lambda *_args, **_kwargs: (DummyResult(), "run123", None),
    )
    monkeypatch.setattr(trend_cli, "_print_summary", lambda *args, **kwargs: None)
    created: list[Path] = []
    monkeypatch.setattr(
        trend_cli,
        "_write_report_files",
        lambda out, cfg, result, run_id: created.append(out),
    )
    monkeypatch.setattr(
        trend_cli,
        "generate_unified_report",
        lambda *a, **k: SimpleNamespace(html="<html>report</html>", pdf_bytes=None, context={}),
    )

    exit_code = trend_cli.main(
        [
            "report",
            "--config",
            str(tmp_path / "cfg.yml"),
            "--returns",
            str(returns_path),
            "--out",
            str(tmp_path / "reports"),
            "--formats",
            "csv",
        ]
    )

    assert exit_code == 0 and created


def test_main_nl_diff_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text(
        "version: 1\nportfolio:\n  constraints:\n    max_weight: 0.2\n",
        encoding="utf-8",
    )

    patch = ConfigPatch(
        operations=[
            PatchOperation(
                op="set",
                path="portfolio.constraints.max_weight",
                value=0.1,
            )
        ],
        summary="Adjust max weight",
    )

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())

    exit_code = trend_cli.main(["nl", "Lower max weight", "--in", str(cfg_path), "--diff"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "--- before" in output
    assert "-    max_weight: 0.2" in output
    assert "+    max_weight: 0.1" in output
    assert cfg_path.read_text(encoding="utf-8") == (
        "version: 1\nportfolio:\n  constraints:\n    max_weight: 0.2\n"
    )


def test_main_nl_passes_model_and_temperature(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text(
        "version: 1\nportfolio:\n  constraints:\n    max_weight: 0.2\n",
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    patch = ConfigPatch(
        operations=[
            PatchOperation(
                op="set",
                path="portfolio.constraints.max_weight",
                value=0.1,
            )
        ],
        summary="Adjust max weight",
    )

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    def _capture_build_chain(
        provider: str | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> DummyChain:
        captured["provider"] = provider
        captured["model"] = model
        captured["temperature"] = temperature
        return DummyChain()

    monkeypatch.setattr(nl_owned, "_build_nl_chain", _capture_build_chain)

    exit_code = trend_cli.main(
        [
            "nl",
            "Lower max weight",
            "--in",
            str(cfg_path),
            "--diff",
            "--provider",
            "openai",
            "--model",
            "custom-model",
            "--temperature",
            "0.7",
        ]
    )

    assert exit_code == 0
    assert captured == {
        "provider": "openai",
        "model": "custom-model",
        "temperature": 0.7,
    }


def test_main_nl_explain_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text(
        "version: 1\nportfolio:\n  constraints:\n    max_weight: 0.2\n",
        encoding="utf-8",
    )

    patch = ConfigPatch(
        operations=[
            PatchOperation(
                op="set",
                path="portfolio.constraints.max_weight",
                value=0.1,
                rationale="Lower concentration risk",
            )
        ],
        summary="Adjust max weight",
    )

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())

    exit_code = trend_cli.main(
        ["nl", "Lower max weight", "--in", str(cfg_path), "--explain", "--diff"]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Summary: Adjust max weight" in output
    assert "portfolio.constraints.max_weight" in output
    assert "Lower concentration risk" in output
    assert cfg_path.read_text(encoding="utf-8") == (
        "version: 1\nportfolio:\n  constraints:\n    max_weight: 0.2\n"
    )


def _write_explain_details(tmp_path: Path) -> Path:
    details = {
        "out_sample_stats": {
            "portfolio": {
                "cagr": 0.08,
                "vol": 0.12,
                "sharpe": 1.2,
                "sortino": 1.1,
                "information_ratio": 0.4,
                "max_drawdown": -0.2,
            }
        }
    }
    details_path = tmp_path / "details.json"
    details_path.write_text(json.dumps(details), encoding="utf-8")
    return details_path


def _write_explain_details_with_run_id(tmp_path: Path, run_id: str) -> Path:
    details_path = tmp_path / f"details_{run_id}.json"
    details_path.write_text(
        json.dumps(
            {
                "out_sample_stats": {
                    "portfolio": {
                        "cagr": 0.08,
                        "vol": 0.12,
                        "sharpe": 1.2,
                        "sortino": 1.1,
                        "information_ratio": 0.4,
                        "max_drawdown": -0.2,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return details_path


def test_main_explain_command_accepts_cited_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    details_path = _write_explain_details(tmp_path)

    class DummyChain:
        def run(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(text="CAGR was 8% [from out_sample_stats].")

    monkeypatch.setattr(trend_cli, "_build_result_chain", lambda *_args, **_kwargs: DummyChain())

    exit_code = trend_cli.main(["explain", "--details", str(details_path)])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "CAGR was 8% [from out_sample_stats]." in output
    assert "This is analytical output, not financial advice." in output
    assert "metric catalog" not in output


def test_main_explain_command_blocks_unknown_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    details_path = _write_explain_details(tmp_path)

    class DummyChain:
        def run(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(text="Alpha was 1.2 [from alpha_stats].")

    monkeypatch.setattr(trend_cli, "_build_result_chain", lambda *_args, **_kwargs: DummyChain())

    exit_code = trend_cli.main(
        ["explain", "--details", str(details_path), "--question", "What is alpha?"]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Unable to verify the generated explanation" in output
    assert "Discrepancy log:" in output
    assert "This is analytical output, not financial advice." in output


def test_main_explain_command_writes_json_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    details_path = _write_explain_details_with_run_id(tmp_path, "run-009")
    output_dir = tmp_path / "artifacts"
    question = "Summarize the results."

    class DummyChain:
        def run(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                text="CAGR was 8% [from out_sample_stats].",
                trace_url="trace://cli",
            )

    monkeypatch.setattr(trend_cli, "_build_result_chain", lambda *_args, **_kwargs: DummyChain())

    exit_code = trend_cli.main(
        [
            "explain",
            "--details",
            str(details_path),
            "--output",
            str(output_dir),
            "--question",
            question,
        ]
    )

    assert exit_code == 0
    txt_path = output_dir / "explanation_run-009.txt"
    json_path = output_dir / "explanation_run-009.json"
    assert txt_path.exists()
    assert json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["run_id"] == "run-009"
    assert payload["trace_url"] == "trace://cli"
    assert payload["metric_count"] > 0
    assert payload["claim_issues"] == []
    assert payload["questions"] == f"- {question}"
    assert "CAGR was 8%" in payload["text"]
    assert "This is analytical output, not financial advice." in payload["text"]
    assert txt_path.read_text(encoding="utf-8") == payload["text"]


def test_main_nl_run_command_executes_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output_path = tmp_path / "updated.yml"
    patch = ConfigPatch(
        operations=[
            PatchOperation(
                op="set",
                path="data.csv_path",
                value="data/raw/indices/sample_index.csv",
            )
        ],
        summary="Add CSV path for run",
    )

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())
    monkeypatch.setattr(trend_cli, "_ensure_dataframe", lambda *_args, **_kwargs: pd.DataFrame())

    def _valid_config(*_args: object, **_kwargs: object) -> ValidationResult:
        return ValidationResult(valid=True)

    monkeypatch.setattr(nl_owned, "validate_config", _valid_config)
    monkeypatch.setattr(trend_cli, "validate_config", _valid_config)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_run_pipeline(*args: object, **kwargs: object) -> tuple[DummyResult, str, None]:
        calls.append((args, kwargs))
        return DummyResult(), "run123", None

    monkeypatch.setattr(trend_cli, "_run_pipeline", _fake_run_pipeline)
    monkeypatch.setattr(trend_cli, "_print_summary", lambda *args, **kwargs: None)

    exit_code = trend_cli.main(
        [
            "nl",
            "Add CSV path",
            "--in",
            str(DEFAULTS),
            "--out",
            str(output_path),
            "--run",
        ]
    )

    assert exit_code == 0
    assert output_path.exists()
    assert "csv_path: data/raw/indices/sample_index.csv" in output_path.read_text(encoding="utf-8")
    assert calls


def test_main_nl_run_requires_valid_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output_path = tmp_path / "invalid.yml"
    patch = ConfigPatch(
        operations=[PatchOperation(op="set", path="version", value="")],
        summary="Invalidate version",
    )

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())
    monkeypatch.setattr(
        trend_cli,
        "_run_pipeline",
        lambda *_args, **_kwargs: pytest.fail("Pipeline should not run for invalid config"),
    )

    exit_code = trend_cli.main(
        [
            "nl",
            "Invalidate version",
            "--in",
            str(DEFAULTS),
            "--out",
            str(output_path),
            "--run",
        ]
    )

    assert exit_code == 2
    assert not output_path.exists()


def test_main_nl_run_requires_existing_csv_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output_path = tmp_path / "invalid.yml"
    patch = ConfigPatch(
        operations=[PatchOperation(op="set", path="data.csv_path", value="missing.csv")],
        summary="Missing CSV path",
    )

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())
    monkeypatch.setattr(
        trend_cli,
        "_run_pipeline",
        lambda *_args, **_kwargs: pytest.fail("Pipeline should not run for invalid CSV"),
    )

    exit_code = trend_cli.main(
        [
            "nl",
            "Set missing csv path",
            "--in",
            str(DEFAULTS),
            "--out",
            str(output_path),
            "--run",
        ]
    )

    assert exit_code == 2
    assert not output_path.exists()


def test_main_nl_replay_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_path = tmp_path / "nl.jsonl"
    log_path.write_text("{}", encoding="utf-8")
    sentinel = object()
    calls: dict[str, object] = {}

    def _fake_load(path: Path, entry: int) -> object:
        calls["path"] = path
        calls["entry"] = entry
        return sentinel

    result = SimpleNamespace(
        prompt="prompt",
        prompt_hash="prompt-hash",
        output="new-output",
        output_hash="new-hash",
        recorded_output="old-output",
        recorded_hash="old-hash",
        diff="diff",
        matches=False,
        trace_url=None,
    )

    def _fake_replay(
        entry: object,
        *,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> object:
        calls["entry_obj"] = entry
        calls["provider"] = provider
        calls["model"] = model
        calls["temperature"] = temperature
        return result

    monkeypatch.setattr(nl_owned, "_load_nl_log_entry", _fake_load)
    monkeypatch.setattr(nl_owned, "_replay_nl_entry", _fake_replay)

    exit_code = trend_cli.main(["nl", "replay", str(log_path), "--entry", "2"])

    captured = capsys.readouterr().out
    assert exit_code == 1
    assert "Prompt hash: prompt-hash" in captured
    assert "Matches: False" in captured
    assert "Comparison: mismatch" in captured
    assert "Recorded output:" in captured
    assert "Replay output:" in captured
    assert calls["path"] == log_path
    assert calls["entry"] == 2
    assert calls["entry_obj"] is sentinel


def test_main_nl_run_schema_validation_blocks_invalid_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "returns.csv"
    csv_path.write_text(
        "Date,A,B,C,D,E,F,G,H,I,J\n2020-01-01,1,1,1,1,1,1,1,1,1,1\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "invalid.yml"
    patch = ConfigPatch(
        operations=[
            PatchOperation(op="set", path="data.csv_path", value=str(csv_path)),
            PatchOperation(op="set", path="data.managers_glob", value=None),
            PatchOperation(op="set", path="portfolio", value="invalid"),
        ],
        summary="Break schema",
    )

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())
    monkeypatch.setattr(
        trend_cli,
        "_run_pipeline",
        lambda *_args, **_kwargs: pytest.fail("Pipeline should not run for schema errors"),
    )

    exit_code = trend_cli.main(
        [
            "nl",
            "Break config schema",
            "--in",
            str(DEFAULTS),
            "--out",
            str(output_path),
            "--run",
            "--no-confirm",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Config validation failed" in captured.err
    assert not output_path.exists()


def test_main_nl_requires_confirmation_for_risky_patch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_path = tmp_path / "confirmed.yml"
    patch = ConfigPatch(
        operations=[PatchOperation(op="remove", path="portfolio.constraints")],
        summary="Remove constraints",
    )
    called: dict[str, str] = {}

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    def _fake_input(prompt: str = "") -> str:
        called["prompt"] = prompt
        return "n"

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())
    monkeypatch.setattr(trend_cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(builtins, "input", _fake_input)

    exit_code = trend_cli.main(
        ["nl", "Remove constraints", "--in", str(DEFAULTS), "--out", str(output_path)]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Update cancelled by user." in captured.err
    assert called
    assert not output_path.exists()


def test_main_nl_requires_confirmation_for_unknown_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_path = tmp_path / "confirmed.yml"
    patch = ConfigPatch(
        operations=[
            PatchOperation(op="set", path="portfolio.constraints", value={"max_weight": 0.5})
        ],
        summary="Set max weight",
        needs_review=True,
    )
    called: dict[str, str] = {}

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    def _fake_input(prompt: str = "") -> str:
        called["prompt"] = prompt
        return "n"

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())
    monkeypatch.setattr(trend_cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(builtins, "input", _fake_input)

    exit_code = trend_cli.main(
        ["nl", "Set max weight", "--in", str(DEFAULTS), "--out", str(output_path)]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Update cancelled by user." in captured.err
    assert "UNKNOWN_KEYS" in called.get("prompt", "")
    assert not output_path.exists()


def test_main_nl_no_confirm_skips_prompt_for_risky_patch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_path = tmp_path / "confirmed.yml"
    patch = ConfigPatch(
        operations=[PatchOperation(op="remove", path="portfolio.constraints")],
        summary="Remove constraints",
    )

    class DummyChain:
        model = "test-model"
        temperature = 0.5

        def run(self, **kwargs: object) -> ConfigPatch:
            return patch

    def _fail_input(prompt: str = "") -> str:
        raise AssertionError("Prompt should be skipped when --no-confirm is set.")

    monkeypatch.setattr(nl_owned, "_build_nl_chain", lambda *_args, **_kwargs: DummyChain())
    monkeypatch.setattr(builtins, "input", _fail_input)

    exit_code = trend_cli.main(
        [
            "nl",
            "Remove constraints",
            "--in",
            str(DEFAULTS),
            "--out",
            str(output_path),
            "--no-confirm",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Updated config written" in captured.out
    assert output_path.exists()


def test_main_stress_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_config()
    returns_path = tmp_path / "returns.csv"
    returns_path.write_text("csv", encoding="utf-8")

    monkeypatch.setattr(trend_cli, "_load_configuration", lambda path: (Path(path), cfg))
    monkeypatch.setattr(trend_cli, "_ensure_dataframe", lambda path: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(trend_cli, "_determine_seed", lambda cfg, override: 123)
    monkeypatch.setattr(
        trend_cli,
        "_run_pipeline",
        lambda *_args, **_kwargs: (DummyResult(), "run123", None),
    )
    monkeypatch.setattr(trend_cli, "_print_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr(trend_cli, "_write_report_files", lambda *args, **kwargs: None)

    exit_code = trend_cli.main(
        [
            "stress",
            "--config",
            str(tmp_path / "cfg.yml"),
            "--returns",
            str(returns_path),
            "--scenario",
            "2008",
        ]
    )

    captured = capsys.readouterr().out
    assert exit_code == 0 and "Stress scenario" in captured


def test_main_stress_with_export_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _make_config()
    returns_path = tmp_path / "returns.csv"
    returns_path.write_text("csv", encoding="utf-8")

    monkeypatch.setattr(trend_cli, "_load_configuration", lambda path: (Path(path), cfg))
    monkeypatch.setattr(trend_cli, "_ensure_dataframe", lambda path: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(trend_cli, "_determine_seed", lambda cfg, override: 123)
    monkeypatch.setattr(
        trend_cli,
        "_run_pipeline",
        lambda *_args, **_kwargs: (DummyResult(), "run123", None),
    )
    monkeypatch.setattr(trend_cli, "_print_summary", lambda *args, **kwargs: None)

    wrote: list[Path] = []
    monkeypatch.setattr(
        trend_cli,
        "_write_report_files",
        lambda out, cfg, result, run_id: wrote.append(out),
    )

    exit_code = trend_cli.main(
        [
            "stress",
            "--config",
            str(tmp_path / "cfg.yml"),
            "--returns",
            str(returns_path),
            "--scenario",
            "2008",
            "--out",
            str(tmp_path / "stress"),
        ]
    )

    assert exit_code == 0 and wrote


def test_main_app_command(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = types.SimpleNamespace(returncode=5)
    monkeypatch.setattr(trend_cli.subprocess, "run", lambda args: proc)
    assert trend_cli.main(["app"]) == 5


def test_main_app_command_uses_extracted_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: dict[str, object] = {}

    def fake_run_app_command(args, extra_args, *, app_path, run_process):
        received.update(
            args=args,
            extra_args=extra_args,
            app_path=app_path,
            run_process=run_process,
        )
        return 11

    monkeypatch.setattr(trend_cli, "run_app_command", fake_run_app_command)

    assert trend_cli.main(["app"]) == 11
    assert received["extra_args"] == []
    assert received["app_path"] == trend_cli.APP_PATH
    assert received["run_process"] is trend_cli.subprocess.run


def test_main_handles_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        trend_cli, "_load_configuration", lambda *_: (Path("cfg.yml"), _make_config())
    )
    exit_code = trend_cli.main(["run"])
    assert exit_code == 2

    monkeypatch.setattr(
        trend_cli, "_load_configuration", lambda *_: (Path("cfg.yml"), _make_config())
    )
    monkeypatch.setattr(
        trend_cli,
        "_ensure_dataframe",
        lambda *_: exec('raise FileNotFoundError("missing")'),
    )
    exit_code = trend_cli.main(["run", "--config", "cfg.yml"])
    assert exit_code == 2


def test_main_unknown_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        trend_cli, "_load_configuration", lambda *_: (Path("cfg.yml"), _make_config())
    )
    monkeypatch.setattr(trend_cli, "_ensure_dataframe", lambda *_: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(trend_cli, "_determine_seed", lambda *_: 1)
    with pytest.raises(SystemExit) as excinfo:
        trend_cli.main(["unknown", "--config", "cfg.yml", "--returns", "data.csv"])
    assert excinfo.value.code == 2
