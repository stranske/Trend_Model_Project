from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping

import pandas as pd
import pytest

import trend_analysis.monte_carlo.runner as runner_module
from trend import cli
from trend.mc.commands import is_valid_tqdm_instance, write_mc_manifest
from trend_analysis.api import RunResult
from trend_analysis.monte_carlo.results import MonteCarloResults
from trend_analysis.monte_carlo.scenario import MonteCarloScenario, MonteCarloSettings
from trend_analysis.perf.rolling_cache import get_cache


def _write_scenario(path: Path, *, name: str = "mc_test", extra: str = "") -> None:
    payload = f"""
scenario:
  name: {name}
  description: Test scenario

base_config: config/defaults.yml

monte_carlo:
  mode: two_layer
  n_paths: 1
  horizon_years: 1.0
  frequency: M
  seed: 7
"""
    if extra:
        payload = payload + "\n" + extra
    path.write_text(payload.strip() + "\n", encoding="utf-8")


def _write_prices(path: Path) -> None:
    payload = "\n".join(
        [
            "Date,AssetA,AssetB",
            "2020-01-31,100,101",
            "2020-02-29,102,103",
            "2020-03-31,104,105",
            "2020-04-30,106,107",
        ]
    )
    path.write_text(payload + "\n", encoding="utf-8")


def _write_registry(path: Path) -> None:
    registry = """
scenarios:
  - name: alpha
    description: Alpha scenario
    tags: [alpha, core]
    path: alpha.yml
  - name: beta
    description: Beta scenario
    tags: [beta]
    path: beta.yml
"""
    path.write_text(registry.strip() + "\n", encoding="utf-8")
    for scenario in ("alpha.yml", "beta.yml"):
        (path.parent / scenario).write_text("", encoding="utf-8")


def test_mc_validate_success(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scenario_path = tmp_path / "scenario.yml"
    _write_scenario(scenario_path)

    rc = cli.main(["mc", "validate", str(scenario_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "mc_test" in out


def test_validate_effective_mc_scenario_delegates_to_validate_mc_scenario(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trend.mc import commands as mc_commands

    scenario = MonteCarloScenario(
        name="adapter_check",
        base_config=Path("config/defaults.yml"),
        monte_carlo=MonteCarloSettings(
            mode="mixture",
            n_paths=100,
            horizon_years=10,
            frequency="M",
            seed=1,
            jobs=1,
        ),
    )
    calls: list[tuple[MonteCarloScenario, Mapping[str, Any] | None, pd.DataFrame | None]] = []

    def _track(
        passed: MonteCarloScenario,
        *,
        base_config: Mapping[str, Any] | None = None,
        price_history: pd.DataFrame | None = None,
    ) -> list[str]:
        calls.append((passed, base_config, price_history))
        return []

    monkeypatch.setattr(mc_commands, "validate_mc_scenario", _track)

    result = mc_commands.validate_effective_mc_scenario(
        scenario,
        base_config={"version": 1},
        price_history=pd.DataFrame({"A": [1.0]}),
    )

    assert result == {"errors": [], "warnings": [], "ok": True}
    assert len(calls) == 1
    assert calls[0][0] is scenario
    assert calls[0][1] == {"version": 1}
    pd.testing.assert_frame_equal(calls[0][2], pd.DataFrame({"A": [1.0]}))


def test_validate_effective_mc_scenario_reports_invalid_session_rank_n() -> None:
    import yaml
    from trend.mc import commands as mc_commands

    scenario = MonteCarloScenario(
        name="session_rank_check",
        base_config=Path("config/defaults.yml"),
        monte_carlo=MonteCarloSettings(
            mode="mixture",
            n_paths=100,
            horizon_years=10,
            frequency="M",
            seed=1,
            jobs=1,
        ),
    )
    with Path("config/defaults.yml").open(encoding="utf-8") as handle:
        base_config = yaml.safe_load(handle)
    assert isinstance(base_config, dict)
    portfolio = dict(base_config.get("portfolio") or {})
    portfolio["rank"] = {"inclusion_approach": "top_n", "n": -1}
    base_config["portfolio"] = portfolio

    result = mc_commands.validate_effective_mc_scenario(scenario, base_config=base_config)

    assert result["ok"] is False
    assert any("top_n must be a positive integer" in error for error in result["errors"])


def test_validate_effective_mc_scenario_allows_runner_generated_cash_column() -> None:
    from trend.mc import commands as mc_commands
    from trend_analysis.config.ui_mapping import build_config_from_ui_state
    from trend_analysis.monte_carlo.registry import load_scenario

    scenario = MonteCarloScenario(
        name="cash_override_check",
        base_config=Path("config/defaults.yml"),
        monte_carlo=MonteCarloSettings(
            mode="two_layer",
            n_paths=1,
            horizon_years=2,
            frequency="M",
            seed=1,
            jobs=1,
        ),
        raw={
            "data": {"risk_free_column": "CASH", "allow_risk_free_fallback": False},
            "metrics": {"rf_override_enabled": True, "rf_rate_annual": 0.03},
        },
    )
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    returns = pd.DataFrame(
        {"FundA": [0.01] * len(dates), "FundB": [0.005] * len(dates)},
        index=dates,
    )
    price_history = (1.0 + returns).cumprod() * 100.0

    # Standalone scenario (base_config=None): preset CASH + rf_override_enabled is valid.
    standalone_result = mc_commands.validate_effective_mc_scenario(
        scenario,
        price_history=price_history,
    )
    assert standalone_result["ok"] is True
    assert standalone_result["errors"] == []

    # Standalone scenario (base_config=None) without rf_override_enabled must fail preflight.
    standalone_disabled = MonteCarloScenario(
        name="cash_override_disabled_check",
        base_config=Path("config/defaults.yml"),
        monte_carlo=scenario.monte_carlo,
        raw={
            "data": {"risk_free_column": "CASH", "allow_risk_free_fallback": False},
            "metrics": {"rf_override_enabled": False},
        },
    )
    standalone_disabled_result = mc_commands.validate_effective_mc_scenario(
        standalone_disabled,
        price_history=price_history,
    )
    assert standalone_disabled_result["ok"] is False
    assert any("CASH" in err for err in standalone_disabled_result["errors"])

    # Standalone preset requiring RF must fail preflight when history only has TBill.
    tbill_history = price_history.assign(TBill=(1.0 + pd.Series(0.001, index=dates)).cumprod())
    hf_scenario = load_scenario("hf_equity_ls_10y")
    standalone_missing_rf = mc_commands.validate_effective_mc_scenario(
        hf_scenario,
        price_history=tbill_history,
    )
    assert standalone_missing_rf["ok"] is False
    assert any(
        "Configured risk-free column 'RF' was not found in the dataset" in err and "TBill" in err
        for err in standalone_missing_rf["errors"]
    )

    # Caller-supplied session config with CASH + rf_override_enabled=True is valid.
    session_config = build_config_from_ui_state(
        returns=returns,
        model_state={
            "metric_weights": {"sharpe": 1.0},
            "selection_count": 2,
            "multi_period_frequency": "M",
            "lookback_periods": 6,
            "evaluation_periods": 3,
            "max_weight": 0.5,
            "risk_free_column": "CASH",
            "rf_override_enabled": True,
            "rf_rate_annual": 0.03,
        },
        benchmark=None,
        frequency="M",
        csv_path=None,
    )
    enabled_result = mc_commands.validate_effective_mc_scenario(
        scenario,
        base_config=session_config,
        price_history=price_history,
    )
    assert enabled_result["ok"] is True
    assert enabled_result["errors"] == []
    assert (
        mc_commands.validate_mc_risk_free_history(
            scenario,
            base_config=session_config,
            price_history=price_history,
        )
        == []
    )

    # Without rf_override_enabled, CASH is not injected and must still be rejected.
    disabled_config = session_config.model_copy(
        update={
            "metrics": {
                **dict(session_config.metrics),
                "rf_override_enabled": False,
            }
        }
    )
    disabled_result = mc_commands.validate_effective_mc_scenario(
        scenario,
        base_config=disabled_config,
        price_history=price_history,
    )
    assert disabled_result["ok"] is False
    assert any("CASH" in err for err in disabled_result["errors"])


def test_streamlit_mc_validation_uses_canonical_preflight() -> None:
    from streamlit_app.monte_carlo_page import (
        validate_effective_mc_scenario as streamlit_preflight,
    )
    from trend.mc import commands as mc_commands

    assert streamlit_preflight is mc_commands.validate_effective_mc_scenario


def test_mc_validate_invalid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scenario_path = tmp_path / "invalid.yml"
    scenario_path.write_text(
        """
scenario:
  name: broken
monte_carlo:
  mode: two_layer
  n_paths: 1
  horizon_years: 1.0
  frequency: M
""".strip() + "\n",
        encoding="utf-8",
    )

    rc = cli.main(["mc", "validate", str(scenario_path)])

    assert rc == 1
    err = capsys.readouterr().err
    assert "base_config" in err


def test_mc_validate_path_yaml_skips_registry_enumeration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from trend.mc import commands as mc_commands

    scenario_path = tmp_path / "scenario.yml"
    _write_scenario(scenario_path)

    def forbidden(*_args: object, **_kwargs: object) -> list[object]:
        raise AssertionError("list_scenarios must not run for explicit config paths")

    monkeypatch.setattr("trend.mc.commands.list_scenarios", forbidden)

    load_calls: list[str] = []
    original_load = mc_commands._load_scenario

    def track_load(raw: str, registry: Path | None) -> MonteCarloScenario:
        load_calls.append(raw)
        return original_load(raw, registry)

    monkeypatch.setattr(mc_commands, "_load_scenario", track_load)

    rc = cli.main(["mc", "validate", str(scenario_path)])

    assert rc == 0
    assert load_calls == [str(scenario_path)]
    assert "OK" in capsys.readouterr().out


def test_mc_validate_reports_misspelled_rf_override_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = tmp_path / "invalid_rf_override.yml"
    _write_scenario(
        scenario_path,
        name="invalid_rf_override",
        extra="""
metrics:
  rf_override_enbaled: true
""".strip(),
    )

    rc = cli.main(["mc", "validate", str(scenario_path)])

    assert rc == 1
    err = capsys.readouterr().err
    assert "base_config" in err
    assert "metrics.rf_override_enbaled" in err


def test_mc_validate_reports_unknown_curated_override_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shipped = Path("config/scenarios/monte_carlo/hf_equity_ls_10y.yml").read_text(encoding="utf-8")
    broken_payload = shipped.replace("score_by: sharpe_ratio", "metric: Sharpe")
    if "metric: Sharpe" not in broken_payload:
        raise AssertionError("Expected shipped HF Equity scenario to contain canonical score_by")
    scenario_path = tmp_path / "hf_equity_ls_10y_invalid.yml"
    scenario_path.write_text(broken_payload, encoding="utf-8")

    rc = cli.main(["mc", "validate", str(scenario_path)])

    assert rc == 1
    err = capsys.readouterr().err
    assert "Rank_12_Equal_TightTurnover" in err
    assert "portfolio.rank.metric" in err
    assert "does not exist in base config" in err


def test_mc_validate_accepts_shipped_hf_equity_scenario(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.main(["mc", "validate", "config/scenarios/monte_carlo/hf_equity_ls_10y.yml"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "hf_equity_ls_10y" in out
    assert "OK" in out


def test_trend_mc_run_dispatches_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario_path = tmp_path / "scenario.yml"
    data_path = tmp_path / "prices.csv"
    output_dir = tmp_path / "bundle"
    _write_scenario(scenario_path)
    _write_prices(data_path)

    def fake_run_simulation(*_args, **_kwargs) -> RunResult:
        metrics = pd.DataFrame({"sharpe_ratio": [1.23]}, index=["equal_weight"])
        return RunResult(metrics=metrics, details={}, seed=0, environment={})

    monkeypatch.setattr(runner_module, "run_simulation", fake_run_simulation)

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
            "--n-paths",
            "3",
            "--jobs",
            "2",
            "--seed",
            "99",
        ]
    )

    assert rc == 0

    manifest_path = output_dir / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["settings"]["n_paths"] == 3
    assert manifest["settings"]["seed"] == 99
    assert manifest["settings"]["jobs"] == 2

    assert (output_dir / "results.csv").exists()
    assert (output_dir / "summary.csv").exists()


def test_mc_run_runtime_error_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = tmp_path / "scenario.yml"
    data_path = tmp_path / "prices.csv"
    _write_scenario(scenario_path)
    _write_prices(data_path)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _boom)

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
        ]
    )

    assert rc == 2
    err = capsys.readouterr().err
    assert "boom" in err


def test_mc_run_rejects_invalid_format_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = tmp_path / "scenario.yml"
    _write_scenario(scenario_path)

    rc = cli.main(["mc", "run", "--scenario", str(scenario_path), "--formats", "xml"])

    assert rc == 1
    err = capsys.readouterr().err
    assert "format overrides contains unsupported values: xml" in err


def test_mc_manifest_includes_required_keys_and_uses_utc_timestamp(tmp_path: Path) -> None:
    settings = MonteCarloSettings(
        mode="two_layer",
        n_paths=5,
        horizon_years=1.0,
        frequency="M",
        seed=12,
        jobs=2,
    )
    scenario = MonteCarloScenario(
        name="alpha",
        description="Alpha scenario",
        version="1.0",
        base_config=tmp_path / "config.yml",
        monte_carlo=settings,
    )
    results_frame = pd.DataFrame({"path_id": [1], "strategy": ["eq"]})
    summary_frame = pd.DataFrame({"strategy": ["eq"], "paths": [1]})
    results = MonteCarloResults(
        mode="two_layer",
        evaluations=[],
        errors=[],
        results_frame=results_frame,
        summary_frame=summary_frame,
    )

    output_dir = tmp_path / "manifest"
    manifest_path = write_mc_manifest(
        output_dir,
        scenario=scenario,
        results=results,
        overrides={},
        exported_files={},
        data_path=None,
        jobs_used=4,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    settings_payload = manifest["settings"]
    assert {"n_paths", "jobs", "seed"} <= set(settings_payload)
    assert settings_payload["n_paths"] == 5
    assert settings_payload["seed"] == 12
    assert settings_payload["jobs"] == 4
    created_at = datetime.fromisoformat(manifest["created_at"])
    assert created_at.tzinfo is not None
    assert created_at.utcoffset() == timezone.utc.utcoffset(created_at)


def test_mc_run_shows_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = tmp_path / "scenario.yml"
    data_path = tmp_path / "prices.csv"
    output_dir = tmp_path / "bundle"
    _write_scenario(scenario_path)
    _write_prices(data_path)

    monkeypatch.setitem(sys.modules, "tqdm", ModuleType("tqdm"))

    def _fake_run(self, progress_callback=None, jobs=None):  # type: ignore[no-untyped-def]
        if progress_callback is not None:
            progress_callback({"completed": 1, "total": 1})
        results_frame = pd.DataFrame({"path_id": [1], "strategy": ["eq"]})
        summary_frame = pd.DataFrame({"strategy": ["eq"], "paths": [1]})
        return MonteCarloResults(
            mode="two_layer",
            evaluations=[],
            errors=[],
            results_frame=results_frame,
            summary_frame=summary_frame,
        )

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _fake_run)

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
        ]
    )

    assert rc == 0
    err = capsys.readouterr().err
    assert "Progress: 1/1" in err


def test_mc_run_uses_tqdm_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = tmp_path / "scenario.yml"
    data_path = tmp_path / "prices.csv"
    output_dir = tmp_path / "bundle"
    _write_scenario(scenario_path)
    _write_prices(data_path)

    class _DummyTqdm:
        def __init__(self) -> None:
            self.total = 0
            self.updated = 0
            self.refreshed = 0
            self.closed = 0

        def update(self, value: int) -> None:
            self.updated += value

        def refresh(self) -> None:
            self.refreshed += 1

        def close(self) -> None:
            self.closed += 1

    dummy = _DummyTqdm()
    dummy.total = 1
    tqdm_module = ModuleType("tqdm")
    tqdm_module.tqdm = dummy
    monkeypatch.setitem(sys.modules, "tqdm", tqdm_module)

    def _fake_run(self, progress_callback=None, jobs=None):  # type: ignore[no-untyped-def]
        if progress_callback is not None:
            progress_callback({"completed": 1, "total": 1})
        results_frame = pd.DataFrame({"path_id": [1], "strategy": ["eq"]})
        summary_frame = pd.DataFrame({"strategy": ["eq"], "paths": [1]})
        return MonteCarloResults(
            mode="two_layer",
            evaluations=[],
            errors=[],
            results_frame=results_frame,
            summary_frame=summary_frame,
        )

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _fake_run)

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
        ]
    )

    assert rc == 0
    err = capsys.readouterr().err
    assert "Progress: " not in err
    assert dummy.updated == 1
    assert dummy.closed == 1


def test_is_valid_tqdm_instance_requires_callable_methods() -> None:
    class _DummyTqdm:
        def __init__(self) -> None:
            self.total = 1
            self.update = 1

        def refresh(self) -> None:
            return None

        def close(self) -> None:
            return None

    assert is_valid_tqdm_instance(_DummyTqdm()) is False


def test_mc_run_reconfigures_tqdm_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = tmp_path / "scenario.yml"
    data_path = tmp_path / "prices.csv"
    output_dir = tmp_path / "bundle"
    _write_scenario(scenario_path)
    _write_prices(data_path)

    class _DummyTqdm:
        def __init__(self) -> None:
            self.total = 0
            self.unit = "items"
            self.updated = 0
            self.refreshed = 0
            self.closed = 0

        def update(self, value: int) -> None:
            self.updated += value

        def refresh(self) -> None:
            self.refreshed += 1

        def close(self) -> None:
            self.closed += 1

    dummy = _DummyTqdm()
    tqdm_module = ModuleType("tqdm")
    tqdm_module.tqdm = dummy
    monkeypatch.setitem(sys.modules, "tqdm", tqdm_module)

    def _fake_run(self, progress_callback=None, jobs=None):  # type: ignore[no-untyped-def]
        if progress_callback is not None:
            progress_callback({"completed": 1, "total": 1})
        results_frame = pd.DataFrame({"path_id": [1], "strategy": ["eq"]})
        summary_frame = pd.DataFrame({"strategy": ["eq"], "paths": [1]})
        return MonteCarloResults(
            mode="two_layer",
            evaluations=[],
            errors=[],
            results_frame=results_frame,
            summary_frame=summary_frame,
        )

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _fake_run)

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
        ]
    )

    assert rc == 0
    err = capsys.readouterr().err
    assert "Progress: " not in err
    assert dummy.total == 1
    assert dummy.unit == "path"
    assert dummy.updated == 1
    assert dummy.closed == 1


def test_mc_run_dry_run_skips_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = tmp_path / "scenario.yml"
    _write_scenario(scenario_path)

    called = {"run": False}

    def _run(self, progress_callback=None):  # type: ignore[no-untyped-def]
        called["run"] = True
        results_frame = pd.DataFrame({"path_id": [1], "strategy": ["eq"]})
        summary_frame = pd.DataFrame({"strategy": ["eq"], "paths": [1]})
        return MonteCarloResults(
            mode="two_layer",
            evaluations=[],
            errors=[],
            results_frame=results_frame,
            summary_frame=summary_frame,
        )

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _run)

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--dry-run",
        ]
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert "Dry run complete" in out
    assert called["run"] is False


def test_mc_run_invalid_formats_rejects_before_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = tmp_path / "scenario.yml"
    _write_scenario(scenario_path)

    called = {"run": False}

    def _run(self, progress_callback=None):  # type: ignore[no-untyped-def]
        called["run"] = True
        raise AssertionError("MonteCarloRunner.run should not be invoked for invalid formats")

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _run)

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--formats",
            "bogus",
        ]
    )

    assert rc == 1
    err = capsys.readouterr().err
    assert "unsupported values" in err
    assert called["run"] is False


def test_mc_run_dry_run_applies_overrides_before_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from trend.mc import commands as mc_commands

    scenario_path = tmp_path / "scenario.yml"
    _write_scenario(scenario_path)
    observed_paths: dict[str, int] = {}

    original_validate = mc_commands.validate_mc_scenario

    def _capture_validate(scenario: MonteCarloScenario) -> list[str]:
        settings = scenario.monte_carlo
        if isinstance(settings, MonteCarloSettings):
            observed_paths["n_paths"] = settings.n_paths
        return original_validate(scenario)

    monkeypatch.setattr(mc_commands, "validate_mc_scenario", _capture_validate)

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--dry-run",
            "--n-paths",
            "42",
        ]
    )

    assert rc == 0
    assert observed_paths.get("n_paths") == 42
    out = capsys.readouterr().out
    assert "Dry run complete" in out


@pytest.mark.parametrize(
    "costs, field",
    [
        ("kind: regime_stochastic\n  regimes: {}", "unsupported legacy costs key"),
        (
            "kind: regime_stochastic\n  calm:\n    trade_cost_bps: {kind: normal, mean: 1, std: -1}",
            "std must be >= 0.0",
        ),
        (
            "kind: regime_stochastic\n  calm:\n    trade_cost_bps: {kind: fixed, value: 1}\n    slippage_multiplier: -1",
            "slippage_multiplier must be >= 0.0",
        ),
        (
            "kind: regime_stochastic\n  calm:\n    trade_cost_bps: {kind: fixed, value: 1}\n    slippage_multiplier: .nan",
            "slippage_multiplier must be finite",
        ),
        *[
            pytest.param(
                "kind: regime_stochastic\n  calm:\n    trade_cost_bps: "
                f"{{kind: {kind}, 7: 1, other: 2}}",
                f"{kind} distribution has unsupported key(s)",
                id=f"mixed-keys-{kind}",
            )
            for kind in ("fixed", "normal", "lognormal")
        ],
        pytest.param(
            "kind: regime_stochastic\n  calm:\n    trade_cost_bps: {kind: fixed, value: "
            + "9" * 400
            + "}",
            "value must be a number",
            id="numeric-overflow",
        ),
    ],
)
@pytest.mark.parametrize("command", [("validate",), ("run", "--dry-run")])
def test_mc_cost_preflight_rejects_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    costs: str,
    field: str,
    command: tuple[str, ...],
) -> None:
    scenario_path = tmp_path / "invalid-costs.yml"
    _write_scenario(scenario_path, extra=f"costs:\n  {costs}")
    before = set(tmp_path.rglob("*"))

    def _unexpected(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("execution/output must not occur after failed cost preflight")

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _unexpected)
    monkeypatch.setattr("trend.mc.commands.export_results", _unexpected)
    rc = cli.main(
        ["mc", *command, *(["--scenario"] if command[0] == "run" else []), str(scenario_path)]
    )
    assert rc == 1
    stderr = capsys.readouterr().err
    assert "costs:" in stderr and field in stderr
    assert set(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("frequency", ["W", "Y"])
@pytest.mark.parametrize(
    "return_model_kind",
    ["stationary_bootstrap", "regime_bootstrap"],
)
@pytest.mark.parametrize("command", [("validate",), ("run", "--dry-run")])
def test_mc_frequency_preflight_rejects_weekly_and_annual_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    frequency: str,
    return_model_kind: str,
    command: tuple[str, ...],
) -> None:
    scenario_path = tmp_path / f"invalid-frequency-{frequency}-{return_model_kind}.yml"
    scenario_path.write_text(
        f"""
scenario:
  name: mc_frequency_preflight
  description: Unsupported cadence

base_config: config/defaults.yml

monte_carlo:
  mode: two_layer
  n_paths: 1
  horizon_years: 1.0
  frequency: {frequency}
  seed: 7

return_model:
  kind: {return_model_kind}
""".strip() + "\n",
        encoding="utf-8",
    )
    before = set(tmp_path.rglob("*"))

    def _unexpected(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("execution/output must not occur after failed frequency preflight")

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _unexpected)
    monkeypatch.setattr("trend.mc.commands.export_results", _unexpected)
    rc = cli.main(
        ["mc", *command, *(["--scenario"] if command[0] == "run" else []), str(scenario_path)]
    )
    assert rc == 1
    stderr = capsys.readouterr().err
    assert "monte_carlo." in stderr and "frequency" in stderr.lower()
    assert set(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("costs", ["", "costs: null", "costs:\n  enabled: false"])
def test_mc_cost_preflight_accepts_omitted_null_and_disabled_costs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], costs: str
) -> None:
    scenario_path = tmp_path / "valid-costs.yml"
    _write_scenario(scenario_path, extra=costs)
    assert cli.main(["mc", "validate", str(scenario_path)]) == 0
    assert "OK" in capsys.readouterr().out


@pytest.mark.parametrize("command", [("validate",), ("run", "--dry-run")])
def test_mc_cost_preflight_accepts_documented_example_without_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...]
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("preflight must not execute prices or output writers")

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", unexpected)
    monkeypatch.setattr("trend.mc.commands.export_results", unexpected)
    monkeypatch.setattr("trend.mc.commands.write_mc_manifest", unexpected)
    args = ["mc", *command]
    if command[0] == "run":
        args += ["--scenario"]
    args += ["config/scenarios/monte_carlo/cost_regime_example.yml"]
    if command[0] == "run":
        args += ["--out", str(tmp_path / "forbidden-output")]
    assert cli.main(args) == 0
    assert not list(tmp_path.iterdir())


def test_mc_list_registry_and_tags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    registry_path = tmp_path / "index.yml"
    _write_registry(registry_path)

    rc = cli.main(["mc", "list", "--registry", str(registry_path), "--format", "json"])

    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert {entry["name"] for entry in payload} == {"alpha", "beta"}

    rc = cli.main(
        [
            "mc",
            "list",
            "--registry",
            str(registry_path),
            "--tags",
            "alpha",
            "--format",
            "json",
        ]
    )

    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert [entry["name"] for entry in payload] == ["alpha"]

    rc = cli.main(
        [
            "mc",
            "list",
            "--registry",
            str(registry_path),
            "--tags",
            "alpha",
            "--tags",
            "beta",
            "--format",
            "json",
        ]
    )

    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert {entry["name"] for entry in payload} == {"alpha", "beta"}

    rc = cli.main(
        [
            "mc",
            "list",
            "--registry",
            str(registry_path),
            "--tags",
            "alpha,beta",
            "--format",
            "json",
        ]
    )

    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert {entry["name"] for entry in payload} == {"alpha", "beta"}

    rc = cli.main(
        [
            "mc",
            "list",
            "--registry",
            str(registry_path),
            "--tags",
            " Alpha , BETA ",
            "--format",
            "json",
        ]
    )

    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert {entry["name"] for entry in payload} == {"alpha", "beta"}


def _write_validatable_registry(registry_path: Path) -> None:
    _write_registry(registry_path)
    for scenario_name in ("alpha", "beta"):
        _write_scenario(registry_path.parent / f"{scenario_name}.yml", name=scenario_name)


def test_mc_validate_all_registered_scenarios(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)

    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])

    assert rc == 0
    captured = capsys.readouterr()
    assert "Scenario 'alpha': OK" in captured.out
    assert "Scenario 'beta': OK" in captured.out
    assert "Scenario name is required" not in captured.err


def _scenario_names_from_validate_output(stdout: str) -> set[str]:
    names: set[str] = set()
    for line in stdout.splitlines():
        if not (line.startswith("Scenario '") and line.endswith(": OK")):
            continue
        names.add(line.split("'")[1])
    return names


def test_mc_validate_registry_enumeration_matches_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)
    registry = str(registry_path)

    rc = cli.main(["mc", "list", "--registry", registry, "--format", "json"])
    assert rc == 0
    listed_all = {entry["name"] for entry in json.loads(capsys.readouterr().out)}

    rc = cli.main(["mc", "validate", "--registry", registry])
    captured = capsys.readouterr()
    assert rc == 0
    assert _scenario_names_from_validate_output(captured.out) == listed_all

    rc = cli.main(
        ["mc", "list", "--registry", registry, "--tags", "alpha,core", "--format", "json"]
    )
    assert rc == 0
    listed_tagged = {entry["name"] for entry in json.loads(capsys.readouterr().out)}

    rc = cli.main(["mc", "validate", "--registry", registry, "--tags", "alpha,core"])
    captured = capsys.readouterr()
    assert rc == 0
    assert _scenario_names_from_validate_output(captured.out) == listed_tagged


def test_mc_validate_bare_skips_load_scenario_with_empty_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from trend.mc import commands as mc_commands

    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)

    original_load = mc_commands._load_scenario

    def forbidden_empty(raw: str, registry: Path | None) -> MonteCarloScenario:
        if not (raw or "").strip():
            raise AssertionError("_load_scenario must not run for bare mc validate")
        return original_load(raw, registry)

    monkeypatch.setattr(mc_commands, "_load_scenario", forbidden_empty)

    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])

    assert rc == 0
    captured = capsys.readouterr()
    assert "Scenario 'alpha': OK" in captured.out
    assert "Scenario 'beta': OK" in captured.out


def test_mc_validate_named_scenario_uses_load_scenario_not_enumeration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)

    def forbidden_list(*_args: object, **_kwargs: object) -> list[object]:
        raise AssertionError("list_scenarios must not run for named mc validate")

    monkeypatch.setattr("trend.mc.commands.list_scenarios", forbidden_list)

    rc = cli.main(["mc", "validate", "alpha", "--registry", str(registry_path)])

    assert rc == 0
    assert "Scenario 'alpha': OK" in capsys.readouterr().out


def test_mc_validate_load_scenario_still_requires_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trend.mc import commands as mc_commands

    with pytest.raises(ValueError, match="Scenario name is required"):
        mc_commands._load_scenario("", None)

    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)
    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Scenario name is required" not in captured.err


def test_mc_validate_registry_mixed_validity_invalid_costs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)
    _write_scenario(
        registry_path.parent / "beta.yml",
        name="beta",
        extra="""
costs:
  enabled: true
  model: invalid_model_name
""".strip(),
    )

    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "Scenario 'alpha': OK" in captured.out
    assert "Scenario 'beta' failed validation:" in captured.err
    assert "costs:" in captured.err


def test_mc_validate_registry_mixed_validity_invalid_base_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)
    bad_base = registry_path.parent / "bad_base.yml"
    bad_base.write_text("unexpected_top_level_key: true\n", encoding="utf-8")
    _write_scenario(
        registry_path.parent / "beta.yml",
        name="beta",
        extra=f"base_config: {bad_base.name}",
    )

    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "Scenario 'alpha': OK" in captured.out
    assert "Scenario 'beta' failed validation:" in captured.err
    assert "base_config:" in captured.err


def test_mc_validate_cost_tag_filters_temp_registry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    registry_path.write_text(
        """
scenarios:
  - name: cost_one
    tags: [cost]
    path: cost_one.yml
  - name: other
    tags: [core]
    path: other.yml
""".strip() + "\n",
        encoding="utf-8",
    )
    _write_scenario(registry_path.parent / "cost_one.yml", name="cost_one")
    _write_scenario(registry_path.parent / "other.yml", name="other")

    rc = cli.main(["mc", "validate", "--tags", "cost", "--registry", str(registry_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Scenario 'cost_one': OK" in captured.out
    assert "Scenario 'other': OK" not in captured.out
    assert captured.out.count(": OK") == 1
    assert "Scenario name is required" not in captured.err


def test_mc_validate_shipped_registry_cost_tag_and_named_scenario(
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry = "config/scenarios/monte_carlo/index.yml"

    rc = cli.main(["mc", "validate", "cost_regime_example", "--registry", registry])
    assert rc == 0
    assert "Scenario 'cost_regime_example': OK" in capsys.readouterr().out

    rc = cli.main(["mc", "validate", "--tags", "cost", "--registry", registry])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Scenario 'cost_regime_example': OK" in captured.out
    assert captured.out.count(": OK") == 1
    assert "Scenario name is required" not in captured.err


def test_mc_validate_registry_tags_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)

    rc = cli.main(
        [
            "mc",
            "validate",
            "--registry",
            str(registry_path),
            "--tags",
            "alpha",
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert "Scenario 'alpha': OK" in captured.out
    assert "Scenario 'beta': OK" not in captured.out
    assert "Scenario name is required" not in captured.err


def test_mc_validate_registry_tags_use_parse_tags_like_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)

    rc = cli.main(
        [
            "mc",
            "validate",
            "--registry",
            str(registry_path),
            "--tags",
            "alpha,beta",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Scenario 'alpha': OK" in out
    assert "Scenario 'beta': OK" in out

    rc = cli.main(
        [
            "mc",
            "validate",
            "--registry",
            str(registry_path),
            "--tags",
            "alpha",
            "--tags",
            "beta",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert {line for line in out.splitlines() if line.endswith(": OK")} == {
        "Scenario 'alpha': OK",
        "Scenario 'beta': OK",
    }

    rc = cli.main(
        [
            "mc",
            "validate",
            "--registry",
            str(registry_path),
            "--tags",
            " Alpha , BETA ",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Scenario 'alpha': OK" in out
    assert "Scenario 'beta': OK" in out


def test_mc_validate_registry_no_matching_tags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_validatable_registry(registry_path)

    rc = cli.main(
        [
            "mc",
            "validate",
            "--registry",
            str(registry_path),
            "--tags",
            "missing-tag",
        ]
    )

    assert rc == 1
    captured = capsys.readouterr()
    assert "Scenario validate failed:" in captured.err
    assert "No matching scenarios found for tags [missing-tag]" in captured.err
    assert "Scenario name is required" not in captured.err


def test_mc_validate_registry_excluded_missing_path_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    registry_path.write_text(
        """
scenarios:
  - name: healthy
    tags: [cost]
    path: healthy.yml
  - name: missing
    tags: [other]
    path: does_not_exist.yml
""".strip() + "\n",
        encoding="utf-8",
    )
    _write_scenario(registry_path.parent / "healthy.yml", name="healthy")

    rc = cli.main(["mc", "validate", "--tags", "cost", "--registry", str(registry_path)])

    assert rc == 0
    captured = capsys.readouterr()
    assert "Scenario 'healthy': OK" in captured.out
    assert "missing" not in captured.err


def test_mc_validate_registry_selected_missing_path_continues(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    registry_path.write_text(
        """
scenarios:
  - name: healthy
    tags: [cost]
    path: healthy.yml
  - name: missing
    tags: [cost]
    path: does_not_exist.yml
""".strip() + "\n",
        encoding="utf-8",
    )
    _write_scenario(registry_path.parent / "healthy.yml", name="healthy")

    rc = cli.main(["mc", "validate", "--tags", "cost", "--registry", str(registry_path)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "Scenario 'healthy': OK" in captured.out
    assert "Scenario 'missing' failed to load:" in captured.err
    assert "Could not locate" in captured.err


def test_mc_validate_registry_name_mismatch_returns_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    _write_registry(registry_path)
    _write_scenario(registry_path.parent / "alpha.yml", name="wrong_name")
    _write_scenario(registry_path.parent / "beta.yml", name="beta")

    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "Scenario 'alpha' failed to load:" in captured.err
    assert "Scenario name mismatch" in captured.err
    assert "Scenario 'beta': OK" in captured.out


def test_mc_validate_registry_malformed_yaml_then_healthy_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    registry_path.write_text(
        """
scenarios:
  - name: bad_yaml
    path: bad.yml
  - name: healthy
    path: healthy.yml
""".strip() + "\n",
        encoding="utf-8",
    )
    (registry_path.parent / "bad.yml").write_text(
        "scenario:\n  name: [unterminated\n", encoding="utf-8"
    )
    _write_scenario(registry_path.parent / "healthy.yml", name="healthy")

    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "Scenario 'bad_yaml' failed to load:" in captured.err
    assert "Scenario 'healthy': OK" in captured.out


def test_mc_validate_registry_unreadable_first_then_healthy_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    registry_path.write_text(
        """
scenarios:
  - name: unreadable
    path: unreadable.yml
  - name: healthy
    path: healthy.yml
""".strip() + "\n",
        encoding="utf-8",
    )
    unreadable_path = registry_path.parent / "unreadable.yml"
    _write_scenario(unreadable_path, name="unreadable")
    _write_scenario(registry_path.parent / "healthy.yml", name="healthy")

    original_read_text = Path.read_text
    blocked = unreadable_path.resolve()

    def _read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self.resolve() == blocked:
            raise PermissionError(13, "Permission denied", str(self))
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _read_text)

    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "Scenario 'unreadable' failed to load:" in captured.err
    assert "Permission denied" in captured.err
    assert "Scenario 'healthy': OK" in captured.out


def test_mc_list_table_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    registry_path = tmp_path / "index.yml"
    _write_registry(registry_path)

    rc = cli.main(["mc", "list", "--registry", str(registry_path)])

    assert rc == 0
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert lines
    header = lines[0]
    assert "Name" in header
    assert "Tags" in header
    assert "Description" in header
    assert "Path" in header
    assert "alpha" in out
    assert "beta" in out


def test_mc_list_missing_registry_returns_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_registry = tmp_path / "missing.yml"

    rc = cli.main(["mc", "list", "--registry", str(missing_registry)])

    assert rc == 1
    err = capsys.readouterr().err
    assert "Failed to list Monte Carlo scenarios" in err


def test_mc_list_empty_registry_shows_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "index.yml"
    registry_path.write_text("scenarios: []\n", encoding="utf-8")

    rc = cli.main(["mc", "list", "--registry", str(registry_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "No Monte Carlo scenarios found." in out


def test_mc_validate_empty_registry_exits_zero_without_load_scenario(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry_path = tmp_path / "index.yml"
    registry_path.write_text("scenarios: []\n", encoding="utf-8")

    def forbidden(*_args: object, **_kwargs: object) -> list[object]:
        raise AssertionError("_load_scenario must not run for registry-wide validate")

    monkeypatch.setattr("trend.mc.commands._load_scenario", forbidden)

    rc = cli.main(["mc", "validate", "--registry", str(registry_path)])

    assert rc == 0
    captured = capsys.readouterr()
    assert "No Monte Carlo scenarios found." in captured.out
    assert "Scenario name is required" not in captured.err


def test_mc_viz_requires_at_least_one_output_flag(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["mc", "viz", "--bundle", "bundle_dir", "--out", "export_dir"])

    assert rc == 1
    err = capsys.readouterr().err
    assert "requires at least one output flag" in err


def test_mc_viz_loads_summary_and_results_frames(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan,risk_return",
            "--html",
        ]
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert "Loaded MC bundle frames" in out
    assert "summary_rows=1" in out
    assert "results_rows=2" in out
    assert (tmp_path / "exports" / "plots").is_dir()


def test_mc_viz_errors_when_summary_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"path_id": [1], "terminal_nav": [101.0]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--json",
        ]
    )

    assert rc == 1
    err = capsys.readouterr().err
    assert "Missing required MC summary file" in err


def test_mc_viz_errors_when_results_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["vol"], "value": [0.09]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )

    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--html",
        ]
    )

    assert rc == 1
    err = capsys.readouterr().err
    assert "Missing required MC results file" in err


def test_mc_viz_errors_when_multiple_required_inputs_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()

    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--json",
        ]
    )

    assert rc == 1
    err = capsys.readouterr().err
    assert "Missing required MC input files" in err
    assert "summary" in err
    assert "results" in err


def test_mc_viz_errors_when_results_file_is_corrupted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["vol"], "value": [0.09]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    (bundle_dir / "results.json").write_text("{bad json", encoding="utf-8")

    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--html",
        ]
    )

    assert rc == 1
    err = capsys.readouterr().err
    assert "Failed to read results data" in err


def test_mc_viz_loads_optional_nav_paths_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )
    (bundle_dir / "nav_paths.parquet").write_text("placeholder", encoding="utf-8")

    import trend.mc.io as _mc_io

    monkeypatch.setattr(
        _mc_io.pd, "read_parquet", lambda _path: pd.DataFrame({"path_id": [1, 2, 3]})
    )

    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan,risk_return",
            "--html",
        ]
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert "nav_paths_rows=3" in out


def test_mc_viz_errors_when_chart_identifier_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan,unknown",
            "--html",
        ]
    )

    assert rc == 1
    err = capsys.readouterr().err
    assert "Unsupported chart identifier" in err


def test_mc_viz_routes_selected_charts_and_exports_requested_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    call_order: list[str] = []

    def _builder(name: str):
        def _inner(
            _summary: pd.DataFrame, _results: pd.DataFrame, _nav: pd.DataFrame | None
        ) -> object:
            call_order.append(name)
            return object()

        return _inner

    import trend.mc.viz as _mc_viz

    monkeypatch.setattr(_mc_viz, "check_png_dependency", lambda: True)

    monkeypatch.setattr(
        _mc_viz,
        "_mc_chart_builders",
        lambda: {
            "fan": _builder("fan"),
            "path_dist": _builder("path_dist"),
            "risk_return": _builder("risk_return"),
        },
    )

    captured: dict[str, object] = {}

    def fake_save(
        charts: dict[str, object],
        destination: Path | str | None = None,
        *,
        include_json: bool = True,
        include_html: bool = True,
        include_png: bool = False,
        warnings: list[str] | None = None,
        **_kwargs: object,
    ) -> Path:
        assert destination is not None
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        captured["charts"] = list(charts.keys())
        captured["include_json"] = include_json
        captured["include_html"] = include_html
        captured["include_png"] = include_png
        with zipfile.ZipFile(dest_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in charts:
                if include_json:
                    archive.writestr(f"{name}.json", "{}")
                if include_html:
                    archive.writestr(f"{name}.html", "<html></html>")
                if include_png:
                    archive.writestr(f"{name}.png", b"PNG")
        if warnings is not None:
            warnings.append("stub warning")
        return dest_path

    from trend_analysis.monte_carlo import export_bundle as mc_export_bundle

    monkeypatch.setattr(mc_export_bundle, "save", fake_save)

    out_dir = tmp_path / "exports"
    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(out_dir),
            "--charts",
            "risk_return,fan",
            "--json",
            "--png",
        ]
    )

    assert rc == 0
    assert call_order == ["risk_return", "fan"]
    assert captured["charts"] == ["risk_return", "fan"]
    assert captured["include_json"] is True
    assert captured["include_html"] is False
    assert captured["include_png"] is True
    plots_dir = out_dir / "plots"
    assert plots_dir.is_dir()
    assert (plots_dir / "risk_return.json").exists()
    assert (plots_dir / "fan.json").exists()
    assert (plots_dir / "risk_return.png").exists()
    assert (plots_dir / "fan.png").exists()
    assert not (plots_dir / "risk_return.html").exists()


def test_mc_viz_acceptance_command_writes_plots_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    import trend.mc.viz as _mc_viz

    monkeypatch.setattr(_mc_viz, "check_png_dependency", lambda: True)

    monkeypatch.setattr(
        _mc_viz,
        "_mc_chart_builders",
        lambda: {
            "fan": lambda _summary, _results, _nav: object(),
            "path_dist": lambda _summary, _results, _nav: object(),
            "risk_return": lambda _summary, _results, _nav: object(),
        },
    )

    def fake_save(
        charts: dict[str, object],
        destination: Path | str | None = None,
        *,
        include_json: bool = True,
        include_html: bool = True,
        include_png: bool = False,
        warnings: list[str] | None = None,
        **_kwargs: object,
    ) -> Path:
        assert destination is not None
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in charts:
                if include_json:
                    archive.writestr(f"{name}.json", "{}")
                if include_html:
                    archive.writestr(f"{name}.html", "<html></html>")
                if include_png:
                    archive.writestr(f"{name}.png", b"PNG")
        if warnings is not None:
            warnings.append("stub warning")
        return dest_path

    from trend_analysis.monte_carlo import export_bundle as mc_export_bundle

    monkeypatch.setattr(mc_export_bundle, "save", fake_save)

    out_dir = tmp_path / "exports"
    rc = cli.main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(out_dir),
            "--charts",
            "fan,risk_return",
            "--html",
            "--json",
            "--png",
        ]
    )

    assert rc == 0
    plots_dir = out_dir / "plots"
    assert plots_dir.is_dir()
    for chart in ("fan", "risk_return"):
        for ext in ("html", "json", "png"):
            assert (plots_dir / f"{chart}.{ext}").exists()


@pytest.mark.parametrize(
    "invalid",
    [pytest.param(False, id="documented-fragment"), pytest.param(True, id="negative-sigma")],
)
def test_audit_documented_cost_fragment_reaches_cli_preflight(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    invalid: bool,
) -> None:
    import copy
    import textwrap

    import yaml

    from tests.monte_carlo.test_monte_carlo_docs_schema import DOC_PATH, _yaml_blocks

    fragments = []
    for index, block in enumerate(_yaml_blocks(DOC_PATH.read_text()), start=1):
        try:
            fragments.append(yaml.safe_load(block))
        except yaml.YAMLError as exc:
            pytest.fail(f"{DOC_PATH}: YAML block {index} failed to parse: {exc}")
    costs = [
        block["costs"]
        for block in fragments
        if isinstance(block, dict)
        and isinstance(block.get("costs"), dict)
        and block["costs"].get("kind") == "regime_stochastic"
    ]
    assert len(costs) == 1, f"{DOC_PATH}: expected one costs fragment, found {len(costs)}"
    payload = copy.deepcopy(costs[0])
    assert isinstance(payload.get("calm"), dict), f"{DOC_PATH}: costs.calm must be a mapping"
    assert "trade_cost_bps" in payload["calm"], f"{DOC_PATH}: missing calm.trade_cost_bps"
    if invalid:
        payload["calm"]["trade_cost_bps"]["sigma"] = -1
    path = tmp_path / "doc-fragment.yml"
    _write_scenario(path, extra="costs:\n" + textwrap.indent(yaml.safe_dump(payload), "  "))
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob("*"))
    result = cli.main(["mc", "validate", str(path)])
    captured = capsys.readouterr()
    assert result == (1 if invalid else 0)
    if invalid:
        assert "costs:" in captured.err and "sigma must be >= 0.0" in captured.err
        assert "base_config:" not in captured.err
        assert captured.out == ""
    else:
        assert captured.out == "Scenario 'mc_test': OK\n"
        assert captured.err == ""
    assert set(tmp_path.rglob("*")) == before


def test_mc_run_bundle_surfaces_no_result_failed_evaluations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    prices = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "AssetA": [100.0 * (1.01**i) for i in range(len(dates))],
            "AssetB": [100.0 * (1.005**i) for i in range(len(dates))],
        }
    )
    data_path = tmp_path / "prices.csv"
    prices.to_csv(data_path, index=False)

    scenario_path = tmp_path / "no_result_scenario.yml"
    _write_scenario(
        scenario_path,
        name="mc_no_result",
        extra="""
data:
  allow_risk_free_fallback: true
costs:
  kind: regime_stochastic
  default_regime: calm
  calm:
    trade_cost_bps:
      kind: fixed
      value: 10
    slippage_multiplier: 1.0
strategy_set:
  curated:
    - name: UsableStrategy
      overrides:
        portfolio:
          selection_mode: all
    - name: NoFundsStrategy
      overrides:
        portfolio:
          selection_mode: manual
          manual_list:
            - NONEXISTENT_FUND
""".strip(),
    )

    output_dir = tmp_path / "bundle"
    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
            "--n-paths",
            "2",
            "--jobs",
            "1",
            "--seed",
            "7",
            "--no-progress",
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert "Warning:" in captured.err
    assert "2 strategy evaluation(s) produced no result" in captured.err
    assert "results.csv" in captured.err

    results_df = pd.read_csv(output_dir / "results.csv")
    failing_rows = results_df[results_df["strategy"] == "NoFundsStrategy"]
    usable_rows = results_df[results_df["strategy"] == "UsableStrategy"]
    assert len(failing_rows) == 2
    assert len(usable_rows) == 2
    assert (failing_rows["reason_code"] == "PIPELINE_NO_FUNDS_SELECTED").all()
    assert failing_rows["total_cost_drag"].isna().all()
    assert usable_rows["reason_code"].isna().all()
    assert usable_rows["total_cost_drag"].notna().all()

    summary_df = pd.read_csv(output_dir / "summary.csv").set_index("strategy")
    assert summary_df.loc["NoFundsStrategy", "paths"] == 2
    assert summary_df.loc["NoFundsStrategy", "paths_usable"] == 0
    assert summary_df.loc["NoFundsStrategy", "paths_failed"] == 2
    assert pd.isna(summary_df.loc["NoFundsStrategy", "total_cost_drag"])
    assert summary_df.loc["UsableStrategy", "paths"] == 2
    assert summary_df.loc["UsableStrategy", "paths_usable"] == 2
    assert summary_df.loc["UsableStrategy", "paths_failed"] == 0

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["failed_evaluations"] == 2
    assert manifest["results"]["errors"] == 0


def test_packaged_example_scenario_mc_run_produces_usable_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression for #6372: packaged example_scenario must run without all evaluations failing."""
    repo_root = Path(__file__).resolve().parents[1]
    packaged_source = repo_root / "src/trend_analysis/preset_data/example_scenario.yml"
    scenario_text = packaged_source.read_text(encoding="utf-8")
    strategy_root = (repo_root / "config" / "scenarios" / "monte_carlo" / "strategies").as_posix()
    defaults_path = (repo_root / "config" / "defaults.yml").as_posix()
    scenario_text = scenario_text.replace("monte_carlo/strategies", strategy_root).replace(
        "config/defaults.yml", defaults_path
    )
    scenario_path = tmp_path / "packaged_example.yml"
    scenario_path.write_text(scenario_text, encoding="utf-8")

    output_dir = tmp_path / "packaged_example_out"
    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(repo_root / "demo" / "demo_returns.csv"),
            "--out",
            str(output_dir),
            "--n-paths",
            "2",
            "--jobs",
            "1",
            "--no-progress",
        ]
    )
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    assert "Monte Carlo run completed" in captured.out
    assert "all strategy evaluations produced no result" not in captured.err

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["errors"] == 0
    assert manifest["results"]["rows"] > 0

    results_df = pd.read_csv(output_dir / "results.csv")
    failed_rows = results_df[results_df["reason_code"].notna()]
    assert len(failed_rows) == manifest["results"]["failed_evaluations"]
    assert len(failed_rows) < len(results_df)
    assert (failed_rows["fold_id"] == 1).all()
    assert (failed_rows["reason_code"] == "PIPELINE_NO_FUNDS_SELECTED").all()


def test_mc_run_without_any_result_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    prices = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "AssetA": [100.0 * (1.01**i) for i in range(len(dates))],
            "AssetB": [100.0 * (1.005**i) for i in range(len(dates))],
        }
    )
    data_path = tmp_path / "prices.csv"
    prices.to_csv(data_path, index=False)

    all_fail_scenario = tmp_path / "all_fail_scenario.yml"
    _write_scenario(
        all_fail_scenario,
        name="mc_all_fail",
        extra="""
data:
  allow_risk_free_fallback: true
strategy_set:
  curated:
    - name: NoFundsStrategy
      overrides:
        portfolio:
          selection_mode: manual
          manual_list:
            - NONEXISTENT_FUND
""".strip(),
    )

    fail_output_dir = tmp_path / "bundle_all_fail"
    fail_rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(all_fail_scenario),
            "--data",
            str(data_path),
            "--out",
            str(fail_output_dir),
            "--n-paths",
            "2",
            "--jobs",
            "1",
            "--seed",
            "7",
            "--no-progress",
        ]
    )
    fail_captured = capsys.readouterr()

    assert fail_rc != 0
    assert "2 strategy evaluation(s) produced no result" in fail_captured.err
    assert "all strategy evaluations produced no result" in fail_captured.err
    fail_manifest = json.loads((fail_output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert fail_manifest["results"]["rows"] == 2
    assert fail_manifest["results"]["failed_evaluations"] == 2

    partial_scenario = tmp_path / "partial_success_scenario.yml"
    _write_scenario(
        partial_scenario,
        name="mc_partial_success",
        extra="""
data:
  allow_risk_free_fallback: true
strategy_set:
  curated:
    - name: UsableStrategy
      overrides:
        portfolio:
          selection_mode: all
    - name: NoFundsStrategy
      overrides:
        portfolio:
          selection_mode: manual
          manual_list:
            - NONEXISTENT_FUND
""".strip(),
    )

    partial_output_dir = tmp_path / "bundle_partial_success"
    partial_rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(partial_scenario),
            "--data",
            str(data_path),
            "--out",
            str(partial_output_dir),
            "--n-paths",
            "2",
            "--jobs",
            "1",
            "--seed",
            "7",
            "--no-progress",
        ]
    )
    partial_captured = capsys.readouterr()

    assert partial_rc == 0
    assert "Warning:" in partial_captured.err
    partial_manifest = json.loads(
        (partial_output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert partial_manifest["results"]["rows"] == 4
    assert partial_manifest["results"]["failed_evaluations"] == 2


def test_mc_run_bundle_zero_failed_evaluations_emits_no_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    prices = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "AssetA": [100.0 * (1.01**i) for i in range(len(dates))],
            "AssetB": [100.0 * (1.005**i) for i in range(len(dates))],
        }
    )
    data_path = tmp_path / "prices.csv"
    prices.to_csv(data_path, index=False)

    scenario_path = tmp_path / "all_usable_scenario.yml"
    _write_scenario(
        scenario_path,
        name="mc_all_usable",
        extra="""
data:
  allow_risk_free_fallback: true
strategy_set:
  curated:
    - name: UsableStrategy
      overrides:
        portfolio:
          selection_mode: all
""".strip(),
    )

    output_dir = tmp_path / "bundle_ok"
    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
            "--n-paths",
            "2",
            "--jobs",
            "1",
            "--seed",
            "7",
            "--no-progress",
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert "Warning:" not in captured.err

    summary_df = pd.read_csv(output_dir / "summary.csv").set_index("strategy")
    assert summary_df.loc["UsableStrategy", "paths"] == 2
    assert summary_df.loc["UsableStrategy", "paths_usable"] == 2
    assert summary_df.loc["UsableStrategy", "paths_failed"] == 0

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["failed_evaluations"] == 0
    assert manifest["results"]["errors"] == 0


def test_mc_run_json_only_failed_evaluation_warning_does_not_cite_results_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    prices = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "AssetA": [100.0 * (1.01**i) for i in range(len(dates))],
            "AssetB": [100.0 * (1.005**i) for i in range(len(dates))],
        }
    )
    data_path = tmp_path / "prices.csv"
    prices.to_csv(data_path, index=False)

    scenario_path = tmp_path / "json_no_result_scenario.yml"
    _write_scenario(
        scenario_path,
        name="mc_json_no_result",
        extra="""
data:
  allow_risk_free_fallback: true
strategy_set:
  curated:
    - name: UsableStrategy
      overrides:
        portfolio:
          selection_mode: all
    - name: NoFundsStrategy
      overrides:
        portfolio:
          selection_mode: manual
          manual_list:
            - NONEXISTENT_FUND
""".strip(),
    )

    output_dir = tmp_path / "bundle_json"
    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
            "--formats",
            "json",
            "--n-paths",
            "2",
            "--jobs",
            "1",
            "--seed",
            "7",
            "--no-progress",
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert "Warning:" in captured.err
    assert "2 strategy evaluation(s) produced no result" in captured.err
    assert "results.csv" not in captured.err
    assert "results.json" in captured.err
    assert (output_dir / "results.json").exists()
    assert not (output_dir / "results.csv").exists()

    results_df = pd.read_json(output_dir / "results.json")
    failing_rows = results_df[results_df["strategy"] == "NoFundsStrategy"]
    assert len(failing_rows) == 2
    assert (failing_rows["reason_code"] == "PIPELINE_NO_FUNDS_SELECTED").all()

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["failed_evaluations"] == 2
    assert manifest["results"]["errors"] == 0


def _extract_documented_mc_run_command(
    doc_path: Path,
    scenario_name: str,
    *,
    dry_run: bool | None = None,
) -> str:
    import re

    blocks = re.findall(r"```bash\n(.*?)```", doc_path.read_text(encoding="utf-8"), re.DOTALL)
    for block in blocks:
        joined = re.sub(r"\\\n\s*", " ", block)
        for raw_line in joined.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if not line.startswith(f"trend mc run --scenario {scenario_name}"):
                continue
            is_dry_run = "--dry-run" in line.split()
            if dry_run is None or dry_run == is_dry_run:
                return line
    suffix = ""
    if dry_run is True:
        suffix = " with --dry-run"
    elif dry_run is False:
        suffix = " without --dry-run"
    raise AssertionError(
        f"Could not find documented 'trend mc run --scenario {scenario_name}'{suffix} "
        f"command in {doc_path}"
    )


def _extract_first_documented_mc_run_command(doc_path: Path, scenario_name: str) -> str:
    return _extract_documented_mc_run_command(doc_path, scenario_name, dry_run=None)


def test_documented_mc_run_command_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import shlex
    import shutil

    import numpy as np

    from trend_analysis.monte_carlo.registry import load_scenario

    root = Path(__file__).resolve().parents[1]
    command_line = _extract_first_documented_mc_run_command(
        root / "docs" / "CLI.md",
        "cost_regime_example",
    )
    tokens = shlex.split(command_line)
    assert tokens[:3] == ["trend", "mc", "run"]

    demo_src = root / "demo" / "demo_returns.csv"
    demo_dst = tmp_path / "demo" / "demo_returns.csv"
    demo_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(demo_src, demo_dst)
    monkeypatch.chdir(tmp_path)

    output_dir = tmp_path / "mc_bundle"
    rc = cli.main([*tokens[1:], "--n-paths", "3", "--out", str(output_dir)])
    captured = capsys.readouterr()

    assert rc == 0, f"Documented command failed ({command_line!r}):\n{captured.err}"
    for artifact in ("manifest.json", "results.csv", "summary.csv", "diagnostics.csv"):
        assert (output_dir / artifact).is_file(), f"Missing {artifact} in {output_dir}"

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["scenario"] == "cost_regime_example"
    assert manifest["results"]["errors"] == 0

    scenario = load_scenario("cost_regime_example")
    expected_strategies = {variant.name for variant in scenario.strategy_set["curated"]}

    results_df = pd.read_csv(output_dir / "results.csv")
    assert set(results_df["strategy"]) == expected_strategies
    assert set(results_df["path_id"]) == {0, 1, 2}
    assert len(results_df) == len(expected_strategies) * 3
    assert set(zip(results_df["path_id"], results_df["strategy"])) == {
        (path_id, strategy) for path_id in (0, 1, 2) for strategy in expected_strategies
    }
    assert results_df["cagr"].notna().all(), (
        "Null cagr by strategy: "
        f"{results_df.groupby('strategy')['cagr'].apply(lambda s: int(s.isna().sum())).to_dict()}"
    )
    assert np.isfinite(results_df["cagr"].to_numpy(dtype=float)).all()

    summary_df = pd.read_csv(output_dir / "summary.csv")
    assert set(summary_df["strategy"]) == expected_strategies

    diagnostics_df = pd.read_csv(output_dir / "diagnostics.csv")
    assert "cost_regime" in diagnostics_df.columns
    sampled_regimes = set(diagnostics_df["cost_regime"].dropna().astype(str))
    assert {"calm", "stress"}.issubset(
        sampled_regimes
    ), f"Expected both calm and stress cost regimes in diagnostics, got {sampled_regimes}"


def test_documented_hf_equity_mc_run_command_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """MonteCarlo.md:753 — non-dry-run HF equity run against demo returns."""
    import shlex
    import shutil

    import numpy as np

    root = Path(__file__).resolve().parents[1]
    monte_carlo_doc = root / "docs" / "phase-3" / "MonteCarlo.md"
    command_line = _extract_documented_mc_run_command(
        monte_carlo_doc,
        "hf_equity_ls_10y",
        dry_run=False,
    )

    tokens = shlex.split(command_line)
    assert tokens[:3] == ["trend", "mc", "run"]

    demo_src = root / "demo" / "demo_returns.csv"
    demo_dst = tmp_path / "demo" / "demo_returns.csv"
    demo_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(demo_src, demo_dst)
    monkeypatch.chdir(tmp_path)

    output_dir = tmp_path / "mc_hf_equity_bundle"
    rc = cli.main([*tokens[1:], "--n-paths", "3", "--out", str(output_dir)])
    captured = capsys.readouterr()

    assert rc == 0, f"Documented command failed ({command_line!r}):\n{captured.err}"
    assert (output_dir / "manifest.json").is_file()

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["scenario"] == "hf_equity_ls_10y"
    assert manifest["results"]["failed_evaluations"] == 0
    assert manifest["results"]["errors"] == 0

    results_df = pd.read_csv(output_dir / "results.csv")
    assert results_df["cagr"].notna().all()
    assert np.isfinite(results_df["cagr"].to_numpy(dtype=float)).all()

    nav_paths_path = output_dir / "nav_paths.parquet"
    assert nav_paths_path.is_file()
    nav_paths = pd.read_parquet(nav_paths_path)
    assert not nav_paths.empty


def test_documented_hf_equity_mc_dry_run_command_validates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """MonteCarlo.md:757 — dry-run HF equity validate-only command."""
    import shlex
    import shutil

    root = Path(__file__).resolve().parents[1]
    monte_carlo_doc = root / "docs" / "phase-3" / "MonteCarlo.md"
    command_line = _extract_documented_mc_run_command(
        monte_carlo_doc,
        "hf_equity_ls_10y",
        dry_run=True,
    )

    tokens = shlex.split(command_line)
    assert tokens[:3] == ["trend", "mc", "run"]

    demo_src = root / "demo" / "demo_returns.csv"
    demo_dst = tmp_path / "demo" / "demo_returns.csv"
    demo_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(demo_src, demo_dst)
    monkeypatch.chdir(tmp_path)

    optional_out = tmp_path / "dry_run_out"
    optional_out.mkdir()
    rc = cli.main([*tokens[1:], "--out", str(optional_out)])
    captured = capsys.readouterr()

    assert rc == 0, f"Documented dry-run failed ({command_line!r}):\n{captured.err}"
    assert "Scenario 'hf_equity_ls_10y' validated. Dry run complete." in captured.out
    assert not (optional_out / "manifest.json").exists()
    assert list(optional_out.iterdir()) == []


def _run_bounded_mc_demo(scenario_path: Path, data_path: Path, output_dir: Path) -> int:
    return cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
            "--n-paths",
            "1",
            "--jobs",
            "1",
            "--no-progress",
        ]
    )


@pytest.mark.parametrize(
    "preset_dir",
    [
        pytest.param("config/scenarios/monte_carlo", id="source"),
        pytest.param("src/trend_analysis/preset_data/monte_carlo", id="packaged"),
    ],
)
@pytest.mark.parametrize("name", ["hf_macro_20y", "hf_credit_liquidity_7y", "credit_stress_15y"])
def test_mc_preset_demo_risk_free_readiness(
    name: str,
    preset_dir: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    scenario_path = root / preset_dir / f"{name}.yml"
    output_dir = tmp_path / "bundle"
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    rc = _run_bounded_mc_demo(scenario_path, root / "demo/demo_returns.csv", output_dir)
    captured = capsys.readouterr()
    assert rc == 0, captured.err

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["scenario"] == name
    assert manifest["results"]["errors"] == 0, captured.err
    assert manifest["results"]["failed_evaluations"] == 0, captured.err
    results = pd.read_csv(output_dir / "results.csv")
    assert not results.empty
    assert np.isfinite(results["cagr"]).all()
    assert not pd.read_parquet(output_dir / "nav_paths.parquet").empty
    assert manifest["effective_config_sections"]["data"]["risk_free_column"] == "RF"


def test_mc_demo_reports_missing_configured_risk_free_column(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    demo_without_rf = tmp_path / "demo_without_rf.csv"
    demo = pd.read_csv(root / "demo/demo_returns.csv")
    demo.drop(columns="RF").to_csv(demo_without_rf, index=False)
    scenario_path = root / "config/scenarios/monte_carlo/hf_macro_20y.yml"
    output_dir = tmp_path / "bundle"
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)

    _run_bounded_mc_demo(scenario_path, demo_without_rf, output_dir)

    assert "Configured risk-free column 'RF' was not found in the dataset" in caplog.text
    assert "1 strategy evaluation(s) produced no result" in capsys.readouterr().err


def test_mc_run_without_data_or_csv_path_raises_value_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = tmp_path / "no_data.yml"
    _write_scenario(scenario_path, name="no_data")

    runner = runner_module.MonteCarloRunner(
        runner_module.MonteCarloScenario(
            name="no_data",
            base_config="config/defaults.yml",
            monte_carlo={
                "mode": "two_layer",
                "n_paths": 1,
                "horizon_years": 1.0,
                "frequency": "M",
                "seed": 7,
            },
        )
    )
    with pytest.raises(
        ValueError,
        match="price_history must be provided or data.csv_path must be configured",
    ):
        runner._resolve_price_history()

    rc = cli.main(["mc", "run", "--scenario", str(scenario_path), "--out", str(tmp_path / "out")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "price_history must be provided or data.csv_path must be configured" in err


def test_mc_run_cli_daily_input_monthly_eval_scenario_cost_annualization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import numpy as np

    from trend_analysis.util.frequency import detect_frequency

    dates = pd.date_range("2020-01-01", periods=600, freq="B")
    rng = np.random.default_rng(42)
    prices = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "AssetA": 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(dates))),
            "AssetB": 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.008, len(dates))),
            "AssetC": 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.009, len(dates))),
        }
    )
    data_path = tmp_path / "daily_prices.csv"
    prices.to_csv(data_path, index=False)

    scenario_path = tmp_path / "daily_input_monthly_eval.yml"
    scenario_path.write_text(
        """
scenario:
  name: daily_input_monthly_eval
  description: Daily input evaluated monthly with scenario costs

base_config: config/defaults.yml

data:
  frequency: D
  allow_risk_free_fallback: true

multi_period:
  frequency: M
  in_sample_len: 6
  out_sample_len: 3
  start: "2020-01"
  end: "2022-12"

monte_carlo:
  mode: two_layer
  n_paths: 1
  horizon_years: 2.0
  frequency: D
  seed: 7
  jobs: 1

costs:
  kind: regime_stochastic
  default_regime: calm
  calm:
    trade_cost_bps:
      kind: fixed
      value: 50.0

strategy_set:
  curated:
    - name: DailyInputMonthlyEval
      overrides:
        portfolio:
          selection_mode: all
          weighting:
            name: equal
""".strip() + "\n",
        encoding="utf-8",
    )

    captured_results: list[MonteCarloResults] = []
    original_run = runner_module.MonteCarloRunner.run

    def _capture_run(
        self: runner_module.MonteCarloRunner, *args: Any, **kwargs: Any
    ) -> MonteCarloResults:
        res = original_run(self, *args, **kwargs)
        captured_results.append(res)
        return res

    monkeypatch.setattr(runner_module.MonteCarloRunner, "run", _capture_run)

    output_dir = tmp_path / "cli_bundle"
    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
            "--n-paths",
            "1",
            "--jobs",
            "1",
            "--seed",
            "7",
            "--no-progress",
        ]
    )
    captured = capsys.readouterr()

    assert rc == 0, f"CLI run failed:\n{captured.err}"
    assert len(captured_results) == 1
    mc_results = captured_results[0]
    assert not mc_results.errors, mc_results.errors
    assert len(mc_results.evaluations) == 1

    evaluation = mc_results.evaluations[0]
    costs = evaluation.diagnostic["costs"]
    net_returns = costs["net_returns"]
    assert isinstance(net_returns, pd.Series)
    assert isinstance(net_returns.index, pd.DatetimeIndex)
    assert len(net_returns) >= 2
    assert detect_frequency(net_returns.index).code == "M"
    assert costs["applied_debits"].sum() > 0.0

    expected_cagr = float((1.0 + net_returns).prod() ** (12.0 / len(net_returns)) - 1.0)
    expected_vol = float(net_returns.std(ddof=1) * np.sqrt(12.0))
    daily_cagr = float((1.0 + net_returns).prod() ** (252.0 / len(net_returns)) - 1.0)
    daily_vol = float(net_returns.std(ddof=1) * np.sqrt(252.0))

    results_df = pd.read_csv(output_dir / "results.csv")
    summary_df = pd.read_csv(output_dir / "summary.csv")
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["settings"]["frequency"] == "D"
    assert manifest["results"]["errors"] == 0
    assert manifest["results"]["failed_evaluations"] == 0

    assert results_df.loc[0, "strategy"] == "DailyInputMonthlyEval"
    assert results_df.loc[0, "metric_source"] == "scenario_cost_net"
    assert results_df.loc[0, "cagr"] == pytest.approx(expected_cagr)
    assert results_df.loc[0, "vol"] == pytest.approx(expected_vol)
    assert not np.isclose(results_df.loc[0, "cagr"], daily_cagr)
    assert not np.isclose(results_df.loc[0, "vol"], daily_vol)

    assert summary_df.loc[0, "strategy"] == "DailyInputMonthlyEval"
    assert summary_df.loc[0, "cagr"] == pytest.approx(expected_cagr)
    assert summary_df.loc[0, "vol"] == pytest.approx(expected_vol)


@pytest.mark.parametrize("extra_args", [[], ["--dry-run"]])
def test_mc_run_exits_1_for_infeasible_sampled_top_n_draw(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
) -> None:
    root = Path(__file__).resolve().parents[1]
    scenario_path = tmp_path / "infeasible_top_n.yml"
    _write_scenario(
        scenario_path,
        name="infeasible_top_n",
        extra="""
data:
  risk_free_column: RF
portfolio:
  selection_mode: rank
strategy_set:
  sampled:
    enabled: true
    n_strategies: 1
    max_rejection_attempts: 3
    sampling:
      portfolio.rank.n:
        dist: categorical
        values: [999]
""".strip(),
    )
    output_dir = tmp_path / "bundle"

    rc = cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(scenario_path),
            "--data",
            str(root / "demo/demo_returns.csv"),
            "--out",
            str(output_dir),
            "--n-paths",
            "1",
            "--jobs",
            "1",
            "--no-progress",
            *extra_args,
        ]
    )

    assert rc == 1
    stderr = capsys.readouterr().err
    assert "999" in stderr
    assert "20" in stderr
    assert "universe" in stderr.lower()
    assert not output_dir.exists()


def test_mc_validate_exits_1_for_infeasible_sampled_top_n_with_csv_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = Path(__file__).resolve().parents[1]
    scenario_path = tmp_path / "infeasible_validate.yml"
    _write_scenario(
        scenario_path,
        name="infeasible_validate",
        extra=f"""
data:
  csv_path: {root / "demo/demo_returns.csv"}
  risk_free_column: RF
portfolio:
  selection_mode: rank
strategy_set:
  sampled:
    enabled: true
    n_strategies: 1
    max_rejection_attempts: 3
    sampling:
      portfolio.rank.n:
        dist: categorical
        values: [999]
""".strip(),
    )

    rc = cli.main(["mc", "validate", str(scenario_path)])

    assert rc == 1
    stderr = capsys.readouterr().err
    assert "999" in stderr
    assert "20" in stderr
    assert "universe" in stderr.lower()


@pytest.mark.parametrize(
    "argv_builder",
    [
        lambda scenario_path: ["mc", "validate", str(scenario_path)],
        lambda scenario_path: ["mc", "run", "--scenario", str(scenario_path), "--dry-run"],
    ],
)
def test_mc_validation_reports_unreadable_configured_csv_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv_builder: Any,
) -> None:
    from trend_analysis.monte_carlo import runner as mc_runner

    csv_path = tmp_path / "unreadable.csv"
    csv_path.write_text("Date,Mgr_01\n2020-01-31,0.01\n", encoding="utf-8")
    scenario_path = tmp_path / "unreadable_csv_scenario.yml"
    _write_scenario(
        scenario_path,
        name="unreadable_csv_scenario",
        extra=f"""
data:
  csv_path: {csv_path}
strategy_set:
  sampled:
    enabled: true
    n_strategies: 1
    sampling:
      portfolio.rank.n:
        dist: categorical
        values: [8]
""".strip(),
    )

    def _raise_permission_error(_path: Path) -> Any:
        raise PermissionError("cannot read configured csv")

    monkeypatch.setattr(mc_runner, "load_price_history", _raise_permission_error)

    rc = cli.main(argv_builder(scenario_path))

    assert rc == 1
    stderr = capsys.readouterr().err
    assert "strategy_set:" in stderr
    assert "cannot read configured csv" in stderr


def test_manual_strategy_with_missing_funds_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that manual strategies with missing funds are named in warnings.

    This test verifies that:
    1. When all manual_list funds are absent, the pre-flight warning names the strategy and all missing funds
    2. When only some manual_list funds are absent, the pre-flight warning names the strategy, missing funds, and present funds
    3. When all manual_list funds are present, no pre-flight warning is emitted
    """
    # Create price data with specific columns
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    prices = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "AssetA": [100.0 * (1.01**i) for i in range(len(dates))],
            "AssetB": [100.0 * (1.005**i) for i in range(len(dates))],
            "AssetC": [100.0 * (1.008**i) for i in range(len(dates))],
        }
    )
    data_path = tmp_path / "prices.csv"
    prices.to_csv(data_path, index=False)

    # Test 1: All manual_list funds are missing
    all_missing_scenario = tmp_path / "all_missing.yml"
    _write_scenario(
        all_missing_scenario,
        name="all_missing_test",
        extra="""
data:
  allow_risk_free_fallback: true
strategy_set:
  curated:
    - name: AllMissingStrategy
      overrides:
        portfolio:
          selection_mode: manual
          manual_list:
            - MISSING_FUND_1
            - MISSING_FUND_2
""",
    )

    output_dir = tmp_path / "all_missing_out"
    cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(all_missing_scenario),
            "--data",
            str(data_path),
            "--out",
            str(output_dir),
            "--n-paths",
            "1",
            "--jobs",
            "1",
            "--no-progress",
        ]
    )
    captured = capsys.readouterr()
    # Should have pre-flight warning about all missing funds
    assert "AllMissingStrategy" in captured.err
    assert "MISSING_FUND_1" in captured.err
    assert "MISSING_FUND_2" in captured.err
    assert "all manual_list funds" in captured.err or "missing funds" in captured.err

    # Test 2: Some manual_list funds are missing
    some_missing_scenario = tmp_path / "some_missing.yml"
    _write_scenario(
        some_missing_scenario,
        name="some_missing_test",
        extra="""
data:
  allow_risk_free_fallback: true
strategy_set:
  curated:
    - name: SomeMissingStrategy
      overrides:
        portfolio:
          selection_mode: manual
          manual_list:
            - AssetA
            - MISSING_FUND_1
            - AssetB
""",
    )

    output_dir2 = tmp_path / "some_missing_out"
    cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(some_missing_scenario),
            "--data",
            str(data_path),
            "--out",
            str(output_dir2),
            "--n-paths",
            "1",
            "--jobs",
            "1",
            "--no-progress",
        ]
    )
    captured2 = capsys.readouterr()
    # Should have pre-flight warning about missing funds
    assert "SomeMissingStrategy" in captured2.err
    assert "MISSING_FUND_1" in captured2.err
    assert (
        "AssetA" in captured2.err or "AssetB" in captured2.err
    )  # present funds should be mentioned

    # Test 3: All manual_list funds are present
    all_present_scenario = tmp_path / "all_present.yml"
    _write_scenario(
        all_present_scenario,
        name="all_present_test",
        extra="""
data:
  allow_risk_free_fallback: true
strategy_set:
  curated:
    - name: AllPresentStrategy
      overrides:
        portfolio:
          selection_mode: manual
          manual_list:
            - AssetA
            - AssetB
""",
    )

    output_dir3 = tmp_path / "all_present_out"
    cli.main(
        [
            "mc",
            "run",
            "--scenario",
            str(all_present_scenario),
            "--data",
            str(data_path),
            "--out",
            str(output_dir3),
            "--n-paths",
            "1",
            "--jobs",
            "1",
            "--no-progress",
        ]
    )
    captured3 = capsys.readouterr()
    # Should NOT have pre-flight warning about missing funds for this strategy
    assert "AllPresentStrategy" not in captured3.err or "manual_list" not in captured3.err
