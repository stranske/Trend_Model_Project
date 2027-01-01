from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from trend_analysis.monte_carlo.registry import load_scenario_from_path
from trend_analysis.monte_carlo.runner import MonteCarloRunner


def _scenario(tmp_path: Path, overrides: dict) -> MonteCarloRunner:
    path = tmp_path / "scenario.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "scenario": {"name": "section-overrides"},
                "base_config": str(Path("config/defaults.yml").resolve()),
                "monte_carlo": {
                    "mode": "two_layer",
                    "n_paths": 1,
                    "horizon_years": 1,
                    "frequency": "M",
                    "seed": 7,
                },
                **overrides,
            }
        ),
        encoding="utf-8",
    )
    return MonteCarloRunner(load_scenario_from_path(path))


def test_scenario_multi_period_override_reaches_base_config(tmp_path: Path) -> None:
    runner = _scenario(tmp_path, {"multi_period": {"min_funds": 99}})
    assert runner.base_config["multi_period"]["min_funds"] == 99
    assert runner.base_config["multi_period"]["max_funds"] == 25


@pytest.mark.parametrize(
    ("section", "override"),
    [
        ("signals", {"window": 27}),
        ("robustness", {"bootstrap_samples": 17}),
        ("performance", {"enable_cache": False}),
    ],
)
def test_scenario_pipeline_sections_reach_base_config(
    tmp_path: Path, section: str, override: dict
) -> None:
    runner = _scenario(tmp_path, {section: override})
    for key, value in override.items():
        assert runner.base_config[section][key] == value


def test_scenario_only_sections_do_not_leak_into_pipeline_config(tmp_path: Path) -> None:
    runner = _scenario(tmp_path, {"outputs": {"formats": ["csv"]}})
    assert "outputs" not in runner.base_config
    assert "monte_carlo" not in runner.base_config


def test_cli_manifest_records_effective_scenario_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    from trend import cli
    from trend_analysis.api import RunResult

    runner = _scenario(
        tmp_path,
        {
            # A monthly schedule fits the simulated year, so the real runner
            # retains this section when preparing each simulation config.
            "multi_period": {
                "min_funds": 2,
                "frequency": "M",
                "in_sample_len": 3,
                "out_sample_len": 1,
            },
            "metrics": {"rf_override_enabled": True, "rf_rate_annual": 0.0},
            "signals": {"window": 2},
            "performance": {"enable_cache": False},
        },
    )
    used_configs = []

    def run_simulation(config, *_args, **_kwargs):
        used_configs.append(config)
        return RunResult(
            metrics=pd.DataFrame({"sharpe_ratio": [1.23]}, index=["equal_weight"]),
            details={},
            seed=0,
            environment={},
        )

    monkeypatch.setattr("trend_analysis.monte_carlo.runner.run_simulation", run_simulation)
    data = tmp_path / "prices.csv"
    data.write_text(
        "Date,AssetA,AssetB\n2020-01-31,100,101\n2020-02-29,102,103\n"
        "2020-03-31,104,105\n2020-04-30,106,107\n",
        encoding="utf-8",
    )
    output = tmp_path / "bundle"
    assert (
        cli.main(
            [
                "mc",
                "run",
                "--scenario",
                str(tmp_path / "scenario.yml"),
                "--data",
                str(data),
                "--out",
                str(output),
                "--n-paths",
                "2",
                "--jobs",
                "1",
                "--seed",
                "99",
                "--no-progress",
            ]
        )
        == 0
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    effective = manifest["effective_config_sections"]
    assert effective["multi_period"] == runner.base_config["multi_period"]
    assert effective["multi_period"]["min_funds"] == 2
    assert effective["multi_period"]["max_funds"] == 25
    assert effective["signals"] == runner.base_config["signals"]
    assert effective["signals"]["window"] == 2
    assert effective["metrics"] == runner.base_config["metrics"]
    assert effective["metrics"]["rf_override_enabled"] is True
    assert effective["performance"]["enable_cache"] is False
    assert "monte_carlo" not in effective
    assert manifest["overrides"] == {"n_paths": 2, "jobs": 1, "seed": 99}
    assert manifest["settings"]["n_paths"] == 2
    assert manifest["settings"]["jobs"] == 1
    assert manifest["settings"]["seed"] == 99
    assert manifest["results"]["errors"] == 0
    assert len(used_configs) == 2
    for config in used_configs:
        # The runner rebases dates to each path; the other settings must agree
        # with the merged snapshot recorded in the manifest.
        assert {
            key: value for key, value in config.multi_period.items() if key not in {"start", "end"}
        } == {
            key: value
            for key, value in effective["multi_period"].items()
            if key not in {"start", "end"}
        }
        assert config.signals == effective["signals"]
        assert config.metrics == effective["metrics"]
        assert config.performance == effective["performance"]


def test_cli_manifest_serialises_unquoted_yaml_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import date

    import pandas as pd

    from trend import cli
    from trend_analysis.api import RunResult

    base_config = Path("config/defaults.yml").resolve()
    scenario_path = tmp_path / "scenario.yml"
    scenario_path.write_text(
        "\n".join(
            [
                "scenario:",
                "  name: yaml-date-manifest",
                f"base_config: {base_config}",
                "monte_carlo:",
                "  mode: two_layer",
                "  n_paths: 1",
                "  horizon_years: 1",
                "  frequency: M",
                "  seed: 7",
                "sample_split:",
                "  date: 2017-12-31",
            ]
        ),
        encoding="utf-8",
    )
    runner = MonteCarloRunner(load_scenario_from_path(scenario_path))
    assert runner.base_config["sample_split"]["date"] == date(2017, 12, 31)

    def run_simulation(config, *_args, **_kwargs):
        return RunResult(
            metrics=pd.DataFrame({"sharpe_ratio": [1.0]}, index=["equal_weight"]),
            details={},
            seed=0,
            environment={},
        )

    monkeypatch.setattr("trend_analysis.monte_carlo.runner.run_simulation", run_simulation)
    data = tmp_path / "prices.csv"
    data.write_text(
        "Date,AssetA,AssetB\n2020-01-31,100,101\n2020-02-29,102,103\n"
        "2020-03-31,104,105\n2020-04-30,106,107\n",
        encoding="utf-8",
    )
    output = tmp_path / "bundle"
    assert (
        cli.main(
            [
                "mc",
                "run",
                "--scenario",
                str(scenario_path),
                "--data",
                str(data),
                "--out",
                str(output),
                "--no-progress",
            ]
        )
        == 0
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["effective_config_sections"]["sample_split"]["date"] == "2017-12-31"


@pytest.mark.parametrize("scenario_name", ["hf_credit_liquidity_7y", "credit_stress_15y"])
def test_caller_base_config_risk_free_column_not_overwritten_by_scenario(
    scenario_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    import numpy as np
    import pandas as pd

    from trend_analysis.monte_carlo.history import load_price_history
    from trend_analysis.monte_carlo.registry import load_scenario
    from trend_analysis.monte_carlo.results import count_failed_evaluations
    from trend_analysis.monte_carlo.scenario import MonteCarloSettings
    from trend_analysis.perf.rolling_cache import get_cache

    root = Path(__file__).resolve().parents[2]
    tbill_csv = tmp_path / "demo_tbill.csv"
    demo = pd.read_csv(root / "demo" / "demo_returns.csv").rename(columns={"RF": "TBILL"})
    demo.to_csv(tbill_csv, index=False)
    price_history = load_price_history(tbill_csv)

    base_config = yaml.safe_load((root / "config" / "defaults.yml").read_text(encoding="utf-8"))
    base_config["data"]["risk_free_column"] = "TBILL"

    scenario = load_scenario(scenario_name)
    assert isinstance(scenario.monte_carlo, MonteCarloSettings)
    scenario.monte_carlo = replace(scenario.monte_carlo, n_paths=1, jobs=1)

    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    runner = MonteCarloRunner(scenario, base_config=base_config, price_history=price_history)

    assert runner.base_config["data"]["risk_free_column"] == "TBILL"

    results = runner.run(jobs=1)
    assert results.errors == []
    assert count_failed_evaluations(results) == 0
    assert not results.results_frame.empty
    assert np.isfinite(results.results_frame["cagr"]).all()
    nav_paths = results.metadata.get("nav_paths") if results.metadata else None
    assert isinstance(nav_paths, pd.DataFrame) and not nav_paths.empty


def test_streamlit_config_model_preserves_risk_free_column_and_fallback() -> None:
    import pandas as pd

    from trend_analysis.config.ui_mapping import build_config_from_ui_state
    from trend_analysis.monte_carlo.registry import load_scenario

    dates = pd.date_range("2020-01-31", periods=12, freq="ME")
    returns = pd.DataFrame(
        {
            "FundA": [0.01] * 12,
            "FundB": [0.02] * 12,
            "TBILL": [0.001] * 12,
        },
        index=dates,
    )
    scenario = load_scenario("hf_credit_liquidity_7y")

    explicit_rf_cfg = build_config_from_ui_state(
        returns=returns,
        model_state={"risk_free_column": "TBILL", "metric_weights": {"sharpe": 1.0}},
        benchmark=None,
        frequency="M",
        csv_path=None,
    )
    runner_explicit = MonteCarloRunner(scenario, base_config=explicit_rf_cfg)
    assert runner_explicit.base_config["data"]["risk_free_column"] == "TBILL"

    fallback_cfg = build_config_from_ui_state(
        returns=returns[["FundA", "FundB"]],
        model_state={"metric_weights": {"sharpe": 1.0}},
        benchmark=None,
        frequency="M",
        csv_path=None,
    )
    runner_fallback = MonteCarloRunner(scenario, base_config=fallback_cfg)
    assert runner_fallback.base_config["data"].get("risk_free_column") is None
    assert runner_fallback.base_config["data"]["allow_risk_free_fallback"] is True


def test_scenario_risk_free_default_applies_when_caller_has_no_risk_free_and_keeps_other_data_keys(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[2]
    defaults = yaml.safe_load((root / "config" / "defaults.yml").read_text(encoding="utf-8"))
    scenario_path = tmp_path / "scenario.yml"
    scenario_path.write_text(
        yaml.safe_dump(
            {
                "scenario": {"name": "rf-default-and-data"},
                "base_config": str((root / "config" / "defaults.yml").resolve()),
                "data": {"risk_free_column": "RF", "missing_policy": "zero"},
                "monte_carlo": {
                    "mode": "two_layer",
                    "n_paths": 1,
                    "horizon_years": 1,
                    "frequency": "M",
                    "seed": 7,
                },
            }
        ),
        encoding="utf-8",
    )
    scenario = load_scenario_from_path(scenario_path)

    # base_config=None (CLI path) applies scenario data.risk_free_column.
    runner_none = MonteCarloRunner(scenario)
    assert runner_none.base_config["data"]["risk_free_column"] == "RF"
    assert runner_none.base_config["data"]["missing_policy"] == "zero"

    # Explicit base_config with no risk-free configured still inherits scenario default.
    runner_defaults = MonteCarloRunner(scenario, base_config=defaults)
    assert runner_defaults.base_config["data"]["risk_free_column"] == "RF"
    assert runner_defaults.base_config["data"]["missing_policy"] == "zero"

    # Explicit base_config with TBILL keeps TBILL while still merging other data keys.
    custom = yaml.safe_load((root / "config" / "defaults.yml").read_text(encoding="utf-8"))
    custom["data"]["risk_free_column"] = "TBILL"
    runner_custom = MonteCarloRunner(scenario, base_config=custom)
    assert runner_custom.base_config["data"]["risk_free_column"] == "TBILL"
    assert runner_custom.base_config["data"]["missing_policy"] == "zero"


@pytest.fixture
def risk_free_price_history():
    import numpy as np
    import pandas as pd

    dates = pd.date_range("2020-01-31", periods=48, freq="ME")
    monthly_returns = pd.DataFrame(
        {
            "FundA": np.tile([0.03, -0.01, 0.04, 0.01], 12),
            "FundB": np.tile([0.01, 0.02, -0.02, 0.03], 12),
            "TBILL": np.tile([0.002, 0.001, 0.002, 0.001], 12),
        },
        index=dates,
    )
    return (1.0 + monthly_returns).cumprod() * 100.0


def test_scenario_overrides_preserve_consistent_risk_free_precedence_for_fallback_and_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    risk_free_price_history,
) -> None:
    import pandas as pd

    from trend_analysis.monte_carlo import runner as runner_module
    from trend_analysis.monte_carlo.results import count_failed_evaluations
    from trend_analysis.perf.rolling_cache import get_cache

    root = Path(__file__).resolve().parents[2]
    scenario_path = tmp_path / "scenario_conflict.yml"
    scenario_path.write_text(
        yaml.safe_dump(
            {
                "scenario": {"name": "rf-precedence-conflict"},
                "base_config": str((root / "config" / "defaults.yml").resolve()),
                "data": {
                    "risk_free_column": "RF",
                    "allow_risk_free_fallback": False,
                    "missing_policy": "zero",
                },
                "metrics": {
                    "rf_override_enabled": False,
                    "rf_rate_annual": 0.0,
                    "registry": ["sharpe_ratio"],
                },
                "monte_carlo": {
                    "mode": "two_layer",
                    "n_paths": 1,
                    "horizon_years": 1,
                    "frequency": "M",
                    "seed": 7,
                },
            }
        ),
        encoding="utf-8",
    )
    scenario = load_scenario_from_path(scenario_path)

    # Caller fallback enabled + no risk_free_column: scenario's risk_free_column
    # and allow_risk_free_fallback=False must not leave the merged config without
    # any risk-free source.
    fallback_cfg = yaml.safe_load((root / "config" / "defaults.yml").read_text(encoding="utf-8"))
    fallback_cfg["data"]["allow_risk_free_fallback"] = True
    fallback_cfg["data"].pop("risk_free_column", None)
    fallback_cfg["data"]["frequency"] = "M"
    fallback_cfg["sample_split"]["method"] = "ratio"
    fallback_cfg.pop("multi_period")
    runner_fallback = MonteCarloRunner(
        scenario, base_config=fallback_cfg, price_history=risk_free_price_history
    )
    assert runner_fallback.base_config["data"].get("risk_free_column") is None
    assert runner_fallback.base_config["data"]["allow_risk_free_fallback"] is True
    assert runner_fallback.base_config["data"]["missing_policy"] == "zero"
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    run_simulation = runner_module.run_simulation
    risk_free_outputs = []

    def capture_risk_free_output(config, returns):
        result = run_simulation(config, returns)
        risk_free = result.details["risk_free_out_sample"]
        expected = returns.set_index("Date")["TBILL"].reindex(risk_free.index)
        risk_free_outputs.append((risk_free, expected))
        return result

    monkeypatch.setattr(runner_module, "run_simulation", capture_risk_free_output)
    results = runner_fallback.run(jobs=1)
    assert results.errors == []
    assert count_failed_evaluations(results) == 0
    assert risk_free_outputs
    for risk_free, expected in risk_free_outputs:
        assert not risk_free.empty
        pd.testing.assert_series_equal(risk_free, expected, check_names=False)

    # Caller metrics.rf_override_enabled=True: scenario's data.risk_free_column
    # and metrics.rf_override_enabled=False must not drop the caller's override.
    override_cfg = yaml.safe_load((root / "config" / "defaults.yml").read_text(encoding="utf-8"))
    override_cfg["data"].pop("risk_free_column", None)
    override_cfg["data"].pop("allow_risk_free_fallback", None)
    override_cfg["metrics"]["rf_override_enabled"] = True
    override_cfg["metrics"]["rf_rate_annual"] = 0.04
    runner_override = MonteCarloRunner(scenario, base_config=override_cfg)
    assert runner_override.base_config["data"].get("risk_free_column") is None
    assert runner_override.base_config["metrics"]["rf_override_enabled"] is True
    assert runner_override.base_config["metrics"]["rf_rate_annual"] == 0.04
    assert runner_override.base_config["metrics"]["registry"] == ["sharpe_ratio"]
    assert runner_override._should_resolve_risk_free(
        runner_override.base_config["data"],
        runner_override.base_config["metrics"],
    )

    override_cfg["metrics"]["rf_rate_annual"] = None
    runner_no_rate = MonteCarloRunner(scenario, base_config=override_cfg)
    assert runner_no_rate.base_config["metrics"]["rf_override_enabled"] is True
    assert runner_no_rate.base_config["metrics"]["rf_rate_annual"] is None


def test_caller_risk_free_column_blocks_scenario_cash_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    risk_free_price_history,
) -> None:
    from trend_analysis.monte_carlo.results import count_failed_evaluations
    from trend_analysis.perf.rolling_cache import get_cache

    scenario = _scenario(
        tmp_path, {"metrics": {"rf_override_enabled": True, "rf_rate_annual": 0.05}}
    ).scenario
    base_config = yaml.safe_load(Path("config/defaults.yml").read_text(encoding="utf-8"))
    base_config["data"].update(risk_free_column="TBILL", frequency="M")
    base_config["metrics"]["rf_override_enabled"] = False
    base_config["sample_split"]["method"] = "ratio"
    base_config.pop("multi_period")
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    runner = MonteCarloRunner(
        scenario, base_config=base_config, price_history=risk_free_price_history
    )

    assert runner.base_config["data"]["risk_free_column"] == "TBILL"
    assert runner.base_config["metrics"]["rf_override_enabled"] is False
    assert (
        runner.base_config["metrics"]["rf_rate_annual"] == base_config["metrics"]["rf_rate_annual"]
    )
    returns = risk_free_price_history.pct_change().dropna()
    assert "CASH" not in runner._apply_cash_handling(returns).columns
    results = runner.run(jobs=1)
    assert results.errors == []
    assert count_failed_evaluations(results) == 0


def test_runner_validate_risk_free_preflight_surfaces_selection_errors(
    tmp_path: Path,
    risk_free_price_history,
) -> None:
    import numpy as np

    from trend_analysis.monte_carlo.registry import load_scenario

    scenario = load_scenario("hf_equity_ls_10y")

    # Standalone scenario overlays preset data.risk_free_column='RF'; missing from TBILL history.
    standalone_runner = MonteCarloRunner(scenario, price_history=risk_free_price_history)
    standalone_errors = standalone_runner.validate_risk_free_preflight()
    assert len(standalone_errors) == 1
    assert "Configured risk-free column 'RF' was not found in the dataset" in standalone_errors[0]
    assert "TBILL" in standalone_errors[0]

    # Caller base_config with TBILL succeeds in preflight.
    defaults = yaml.safe_load(Path("config/defaults.yml").read_text(encoding="utf-8"))
    tbill_cfg = yaml.safe_load(Path("config/defaults.yml").read_text(encoding="utf-8"))
    tbill_cfg["data"]["risk_free_column"] = "TBILL"
    tbill_runner = MonteCarloRunner(
        scenario, base_config=tbill_cfg, price_history=risk_free_price_history
    )
    assert tbill_runner.validate_risk_free_preflight() == []

    # Non-numeric configured risk-free column surfaces selection.py error.
    bad_type_history = risk_free_price_history.copy()
    bad_type_history["TBILL"] = "not-numeric"
    non_numeric_errors = tbill_runner.validate_risk_free_preflight(bad_type_history)
    assert any(
        "Configured risk-free column 'TBILL' must be numeric" in err for err in non_numeric_errors
    )

    # All-NaN configured risk-free column has no usable observations.
    all_nan_history = risk_free_price_history.copy()
    all_nan_history["TBILL"] = np.nan
    all_nan_errors = tbill_runner.validate_risk_free_preflight(all_nan_history)
    assert any(
        "Configured risk-free column 'TBILL' has no non-null observations" in err
        for err in all_nan_errors
    )

    # Configured risk-free column that collides with benchmarks/indices is rejected.
    bench_cfg = yaml.safe_load(Path("config/defaults.yml").read_text(encoding="utf-8"))
    bench_cfg["data"]["risk_free_column"] = "TBILL"
    bench_cfg["benchmarks"] = {"TBILL": "TBILL"}
    bench_runner = MonteCarloRunner(
        scenario, base_config=bench_cfg, price_history=risk_free_price_history
    )
    bench_errors = bench_runner.validate_risk_free_preflight()
    assert any(
        "Risk-free column 'TBILL' cannot also be listed as an index/benchmark" in err
        for err in bench_errors
    )

    # Sparse configured risk-free column surfaces coverage failure from selection.py.
    sparse_history = risk_free_price_history.copy()
    sparse_history.loc[sparse_history.index[1:-1], "TBILL"] = np.nan
    sparse_errors = tbill_runner.validate_risk_free_preflight(sparse_history)
    assert any(
        "Configured risk-free column 'TBILL' has insufficient coverage" in err
        for err in sparse_errors
    )

    # Lowercase 'cash' prevents _apply_cash_handling from injecting uppercase 'CASH'.
    cash_cfg = yaml.safe_load(Path("config/defaults.yml").read_text(encoding="utf-8"))
    cash_cfg["data"]["risk_free_column"] = "CASH"
    cash_cfg["metrics"]["rf_override_enabled"] = True
    cash_cfg["metrics"]["rf_rate_annual"] = 0.03
    lowercase_cash_history = risk_free_price_history.rename(columns={"TBILL": "cash"})
    cash_runner = MonteCarloRunner(
        scenario, base_config=cash_cfg, price_history=lowercase_cash_history
    )
    cash_errors = cash_runner.validate_risk_free_preflight()
    assert any(
        "Configured risk-free column 'CASH' was not found in the dataset" in err
        for err in cash_errors
    )

    # Curated strategy disabling fallback when base relies on fallback is caught.
    fallback_cfg = dict(defaults)
    fallback_cfg["data"] = {
        **dict(defaults["data"]),
        "risk_free_column": None,
        "allow_risk_free_fallback": True,
    }
    curated_runner = _scenario(
        tmp_path,
        {
            "strategy_set": {
                "curated": [
                    {
                        "name": "NoFallbackStrategy",
                        "overrides": {
                            "data": {"allow_risk_free_fallback": False},
                        },
                    }
                ]
            }
        },
    )
    curated_with_base = MonteCarloRunner(
        curated_runner.scenario,
        base_config=fallback_cfg,
        price_history=risk_free_price_history,
    )
    curated_errors = curated_with_base.validate_risk_free_preflight()
    assert any(
        "strategy_set.curated[NoFallbackStrategy].data.risk_free_column" in err
        and "allow_risk_free_fallback" in err
        for err in curated_errors
    )


def test_runner_validate_risk_free_preflight_reports_strategy_resolution_failure(
    tmp_path: Path,
    risk_free_price_history,
) -> None:
    defaults = yaml.safe_load(Path("config/defaults.yml").read_text(encoding="utf-8"))
    defaults["data"]["risk_free_column"] = "TBILL"
    broken = _scenario(
        tmp_path,
        {"strategy_set": {"sampled": {"enabled": True, "n_strategies": 0}}},
    )
    runner = MonteCarloRunner(
        broken.scenario,
        base_config=defaults,
        price_history=risk_free_price_history,
    )
    errors = runner.validate_risk_free_preflight()
    assert errors == ["strategy_set: strategy_set.sampled.n_strategies must be >= 1"]
