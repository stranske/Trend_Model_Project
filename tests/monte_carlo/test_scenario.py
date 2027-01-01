from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pytest
import yaml

from trend.mc.commands import validate_mc_scenario
from trend_analysis.monte_carlo import (
    MonteCarloScenario,
    MonteCarloSettings,
    load_scenario,
)
from trend_analysis.monte_carlo.registry import load_scenario_from_path
from trend_analysis.monte_carlo.strategy import StrategyVariant


def _load_example_payload() -> dict:
    root = Path(__file__).resolve().parents[2]
    scenario_path = root / "config" / "scenarios" / "example_scenario.yml"

    return yaml.safe_load(scenario_path.read_text(encoding="utf-8"))


def _extract_complete_schema_payload() -> dict:
    root = Path(__file__).resolve().parents[2]
    docs_path = root / "docs" / "phase-3" / "MonteCarlo.md"
    lines = docs_path.read_text(encoding="utf-8").splitlines()

    in_section = False
    in_fence = False
    yaml_lines: list[str] = []
    for line in lines:
        if line == "### Complete Scenario Schema":
            in_section = True
            continue
        if not in_section:
            continue
        if line.startswith("### "):
            break
        if line == "```yaml" and not in_fence:
            in_fence = True
            continue
        if line == "```" and in_fence:
            break
        if in_fence:
            yaml_lines.append(line)

    assert yaml_lines, "Complete Scenario Schema YAML block was not found"
    payload = yaml.safe_load("\n".join(yaml_lines))
    assert isinstance(payload, dict)
    return payload


def test_monte_carlo_settings_validates_and_normalizes() -> None:
    settings = MonteCarloSettings(
        mode="Two_Layer",
        n_paths=250,
        horizon_years=7.5,
        frequency="m",
        seed=42,
        jobs=4,
    )

    assert settings.mode == "two_layer"
    assert settings.n_paths == 250
    assert settings.horizon_years == 7.5
    assert settings.frequency == "M"
    assert settings.seed == 42
    assert settings.jobs == 4


def test_monte_carlo_scenario_accepts_valid_config() -> None:
    settings = MonteCarloSettings(
        mode="mixture",
        n_paths=100,
        horizon_years=5,
        frequency="Q",
        seed=None,
        jobs=None,
    )

    scenario = MonteCarloScenario(
        name="demo_scenario",
        description="Demo scenario",
        base_config="config/defaults.yml",
        monte_carlo=settings,
        return_model={"kind": "stationary_bootstrap"},
        strategy_set={"curated": []},
        folds={"enabled": False},
        outputs={"directory": "outputs/monte_carlo/demo"},
    )

    assert scenario.monte_carlo is settings
    assert scenario.return_model["kind"] == "stationary_bootstrap"


def test_monte_carlo_scenario_defaults_enable_fold_runs_true() -> None:
    scenario = MonteCarloScenario(
        name="enable_fold_runs_default",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 10,
            "horizon_years": 1.0,
            "frequency": "M",
        },
    )

    assert scenario.enable_fold_runs is True


def test_monte_carlo_scenario_rejects_non_bool_enable_fold_runs() -> None:
    with pytest.raises(ValueError, match="enable_fold_runs must be a boolean"):
        MonteCarloScenario(
            name="enable_fold_runs_invalid",
            base_config="config/defaults.yml",
            monte_carlo={
                "mode": "two_layer",
                "n_paths": 10,
                "horizon_years": 1.0,
                "frequency": "M",
            },
            enable_fold_runs="nope",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("frequency", ["W", "Y"])
@pytest.mark.parametrize(
    "return_model_kind",
    ["stationary_bootstrap", "regime_bootstrap"],
)
def test_monte_carlo_scenario_rejects_unsupported_bootstrap_frequencies(
    frequency: str, return_model_kind: str
) -> None:
    with pytest.raises(ValueError, match=r"monte_carlo\.frequency"):
        MonteCarloScenario(
            name="unsupported_frequency",
            base_config="config/defaults.yml",
            monte_carlo={
                "mode": "mixture",
                "n_paths": 1,
                "horizon_years": 1.0,
                "frequency": frequency,
            },
            return_model={"kind": return_model_kind},
        )


@pytest.mark.parametrize("frequency", ["X", "Weekly"])
def test_monte_carlo_frequency_typo_lists_only_runnable_codes(frequency: str) -> None:
    with pytest.raises(ValueError, match=r"monte_carlo\.frequency") as excinfo:
        MonteCarloScenario(
            name="typo_frequency",
            base_config="config/defaults.yml",
            monte_carlo={
                "mode": "mixture",
                "n_paths": 1,
                "horizon_years": 1.0,
                "frequency": frequency,
            },
            return_model={"kind": "stationary_bootstrap"},
        )
    message = str(excinfo.value)
    assert "D, M, Q" in message
    assert "W, Y" not in message
    assert "use W" not in message
    assert "use Y" not in message


@pytest.mark.parametrize(
    "return_model_kind",
    ["stationary_bootstrap", "regime_bootstrap"],
)
@pytest.mark.parametrize("frequency", ["D", "M"])
def test_monte_carlo_scenario_accepts_daily_and_monthly_frequencies(
    frequency: str, return_model_kind: str
) -> None:
    from tests.monte_carlo.test_runner import _base_config, _price_history
    from trend_analysis.monte_carlo.runner import MonteCarloRunner

    scenario = MonteCarloScenario(
        name="supported_frequency",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": frequency,
        },
        return_model={"kind": return_model_kind, "params": {"block_size": 2}},
    )
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=_price_history())
    runner._build_price_model()


def test_quarterly_ten_year_scenario_requests_120_monthly_periods() -> None:
    from tests.monte_carlo.test_runner import _base_config, _price_history
    from trend_analysis.monte_carlo.runner import MonteCarloRunner

    scenario = MonteCarloScenario(
        name="quarterly_ten_year",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "mixture",
            "n_paths": 1,
            "horizon_years": 10,
            "frequency": "Q",
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 2}},
    )
    assert scenario.simulation_frequency() == "M"
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=_price_history())
    assert runner._compute_n_periods() == 120


def test_monte_carlo_scenario_normalizes_frequency_for_stationary_bootstrap() -> None:
    settings = MonteCarloSettings(
        mode="mixture",
        n_paths=100,
        horizon_years=5,
        frequency="Q",
    )

    scenario = MonteCarloScenario(
        name="demo_scenario",
        base_config="config/defaults.yml",
        monte_carlo=settings,
        return_model={"kind": "stationary_bootstrap"},
        outputs={"directory": "outputs/monte_carlo/demo"},
    )

    assert scenario.monte_carlo.frequency == "Q"
    assert scenario.simulation_frequency() == "M"


def test_monte_carlo_scenario_builds_nested_configs_from_mappings() -> None:
    scenario = MonteCarloScenario(
        name="nested_demo",
        description="Nested mapping inputs",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 150,
            "horizon_years": 3.0,
            "frequency": "q",
            "seed": 7,
            "jobs": 2,
        },
        return_model={"kind": "stationary_bootstrap", "params": {"block_size": 12}},
        strategy_set={"curated": ["trend_basic"], "guards": {"max_turnover": 0.2}},
        folds={"enabled": True, "n_folds": 4},
        outputs={"directory": "outputs/monte_carlo/nested", "format": "parquet"},
    )

    assert isinstance(scenario.monte_carlo, MonteCarloSettings)
    assert scenario.monte_carlo.mode == "two_layer"
    assert scenario.monte_carlo.frequency == "Q"
    assert scenario.return_model["params"]["block_size"] == 12
    assert scenario.strategy_set["guards"]["max_turnover"] == 0.2
    curated = scenario.strategy_set["curated"]
    assert isinstance(curated, list)
    assert isinstance(curated[0], StrategyVariant)
    assert curated[0].name == "trend_basic"
    assert scenario.folds["n_folds"] == 4
    assert scenario.outputs["format"] == "parquet"


def test_monte_carlo_scenario_validates_full_schema_from_yaml() -> None:
    payload = yaml.safe_load("""
name: example_scenario
description: Example schema payload for validation
base_config: config/defaults.yml
monte_carlo:
  mode: mixture
  n_paths: 500
  horizon_years: 4.0
  frequency: M
  seed: 123
  jobs: 8
return_model:
  kind: stationary_bootstrap
  params:
    block_size: 6
strategy_set:
  curated:
    - trend_basic
  guards:
    max_turnover: 0.15
folds:
  enabled: true
  n_folds: 3
outputs:
  directory: outputs/monte_carlo/example
  format: parquet
""")

    scenario = MonteCarloScenario(**payload)

    assert scenario.name == "example_scenario"
    assert scenario.monte_carlo.n_paths == 500
    assert scenario.monte_carlo.frequency == "M"
    assert scenario.return_model["params"]["block_size"] == 6
    assert scenario.strategy_set["guards"]["max_turnover"] == 0.15
    curated = scenario.strategy_set["curated"]
    assert isinstance(curated, list)
    assert curated[0].name == "trend_basic"
    assert scenario.folds["n_folds"] == 3
    assert scenario.outputs["directory"] == "outputs/monte_carlo/example"


def test_complete_schema_markdown_example_loads_through_registry(tmp_path: Path) -> None:
    payload = _extract_complete_schema_payload()

    scenario_meta = payload.get("scenario")
    assert isinstance(scenario_meta, dict)
    assert "folds" in scenario_meta
    assert "return_model" in scenario_meta
    assert "costs" in scenario_meta

    monte_carlo = payload["monte_carlo"]
    assert isinstance(monte_carlo, dict)
    assert "folds" not in monte_carlo
    assert "return_model" not in monte_carlo
    assert "costs" not in monte_carlo

    scenario_path = tmp_path / "hf_equity_ls_10y.yml"
    scenario_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    registry_path = tmp_path / "index.yml"
    registry_path.write_text(
        yaml.safe_dump(
            {
                "scenarios": [
                    {
                        "name": "hf_equity_ls_10y",
                        "path": str(scenario_path),
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    scenario = load_scenario("hf_equity_ls_10y", registry_path=registry_path)

    assert scenario.name == "hf_equity_ls_10y"
    assert scenario.monte_carlo.mode == "two_layer"
    assert scenario.monte_carlo.n_paths == 2000
    assert scenario.folds is not None
    assert scenario.folds["enabled"] is False
    assert scenario.return_model is not None
    assert scenario.return_model["kind"] == "regime_bootstrap"
    assert scenario.costs is not None
    assert scenario.costs["kind"] == "regime_stochastic"
    assert scenario.outputs is not None
    assert scenario.outputs["formats"] == ["parquet", "csv"]


def test_validate_mc_scenario_reports_misspelled_rf_override(tmp_path: Path) -> None:
    base_config = {
        "version": "1",
        "data": {},
        "preprocessing": {},
        "vol_adjust": {},
        "sample_split": {},
        "portfolio": {},
        "metrics": {},
        "benchmarks": {},
        "export": {},
        "run": {},
    }
    base_path = tmp_path / "base.yml"
    base_path.write_text(yaml.safe_dump(base_config, sort_keys=False), encoding="utf-8")
    scenario = MonteCarloScenario(
        name="typo_scenario",
        base_config=base_path,
        monte_carlo={
            "mode": "mixture",
            "n_paths": 1,
            "horizon_years": 1.0,
            "frequency": "M",
        },
        return_model={"kind": "stationary_bootstrap"},
        strategy_set={"curated": []},
        raw={"metrics": {"rf_override_enbaled": True}},
    )

    errors = validate_mc_scenario(scenario)

    assert any("metrics.rf_override_enbaled" in error for error in errors)
    assert not any("Strategy 'base' config invalid" in error for error in errors)


def test_validate_mc_scenario_reports_invalid_costs(tmp_path: Path) -> None:
    base_path = tmp_path / "base.yml"
    base_path.write_text("version: '1'\n", encoding="utf-8")
    scenario = MonteCarloScenario(
        name="invalid_costs",
        base_config=base_path,
        monte_carlo={"mode": "mixture", "n_paths": 1, "horizon_years": 1.0, "frequency": "M"},
        costs={"kind": "regime_stochastic", "regimes": {}},
    )
    assert any(
        "costs: unsupported legacy costs key" in error for error in validate_mc_scenario(scenario)
    )


def test_validate_mc_scenario_reports_unknown_curated_override() -> None:
    scenario = MonteCarloScenario(
        name="invalid_curated_override",
        base_config="config/defaults.yml",
        monte_carlo={"mode": "two_layer", "n_paths": 1, "horizon_years": 1.0, "frequency": "M"},
        strategy_set={
            "curated": [
                {
                    "name": "Rank_12_InvalidMetric",
                    "overrides": {
                        "portfolio": {
                            "selection_mode": "rank",
                            "rank": {"n": 12, "metric": "Sharpe"},
                        }
                    },
                }
            ]
        },
    )

    errors = validate_mc_scenario(scenario)

    assert any(
        "strategy_set.curated[Rank_12_InvalidMetric]" in error
        and "portfolio.rank.metric" in error
        and "does not exist in base config" in error
        for error in errors
    )


def test_monte_carlo_scenario_coerces_curated_variants() -> None:
    scenario = MonteCarloScenario(
        name="curated_demo",
        base_config="config/defaults.yml",
        monte_carlo={
            "mode": "two_layer",
            "n_paths": 5,
            "horizon_years": 1.0,
            "frequency": "M",
        },
        strategy_set={
            "curated": [
                "trend_basic",
                {
                    "name": "Rank_12",
                    "overrides": {"portfolio": {"rank": {"n": 12}}},
                    "tags": ["fast"],
                },
            ]
        },
    )

    curated = scenario.strategy_set["curated"]
    assert [variant.name for variant in curated] == ["trend_basic", "Rank_12"]
    assert curated[1].overrides["portfolio"]["rank"]["n"] == 12
    assert curated[1].tags == ("fast",)


def test_example_scenario_file_loads_and_validates() -> None:
    scenario = load_scenario("example_scenario")

    assert scenario.name == "example_scenario"
    assert isinstance(scenario.monte_carlo, MonteCarloSettings)
    assert scenario.monte_carlo.n_paths == 500
    assert isinstance(scenario.monte_carlo.n_paths, int)
    assert scenario.monte_carlo.n_paths >= 1
    assert isinstance(scenario.monte_carlo.horizon_years, float)
    assert scenario.monte_carlo.horizon_years > 0.0
    assert scenario.monte_carlo.frequency == "M"
    assert scenario.monte_carlo.frequency in {"D", "M", "Q"}
    assert isinstance(scenario.base_config, Path)
    assert scenario.return_model is not None
    assert isinstance(scenario.return_model, Mapping)
    assert isinstance(scenario.return_model.get("kind"), str)
    assert scenario.return_model["kind"]
    assert scenario.strategy_set is not None
    assert isinstance(scenario.strategy_set, Mapping)
    assert scenario.folds is not None
    assert isinstance(scenario.folds, Mapping)
    assert isinstance(scenario.folds.get("enabled"), bool)
    assert scenario.outputs is not None
    assert isinstance(scenario.outputs, Mapping)
    assert scenario.outputs["format"] == "parquet"
    assert isinstance(scenario.outputs.get("directory"), str)


def test_example_scenario_file_invalid_monte_carlo_raises_clear_error(tmp_path: Path) -> None:
    payload = _load_example_payload()
    payload["monte_carlo"]["n_paths"] = 0
    pack = payload["strategy_set"]["curated_pack"]
    payload["strategy_set"]["curated_pack"] = f"config/scenarios/{pack}"
    scenario_path = tmp_path / "example_scenario.yml"
    scenario_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=r"monte_carlo\.n_paths must be >= 1"):
        load_scenario_from_path(scenario_path)


def test_example_scenario_file_missing_base_config_raises_clear_error(tmp_path: Path) -> None:
    payload = _load_example_payload()
    del payload["base_config"]
    scenario_path = tmp_path / "example_scenario.yml"
    scenario_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Scenario config must define base_config"):
        load_scenario_from_path(scenario_path)


def test_monte_carlo_settings_missing_required_fields_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="mode is required"):
        MonteCarloSettings()


@pytest.mark.parametrize(
    ("field", "payload", "message"),
    [
        (
            "mode",
            {"mode": "invalid", "n_paths": 10, "horizon_years": 1.0, "frequency": "M"},
            r"mode must be one of: .*\(got 'invalid'\)",
        ),
        (
            "n_paths",
            {"mode": "mixture", "n_paths": 0, "horizon_years": 1.0, "frequency": "M"},
            r"n_paths must be >= 1 \(got 0\)",
        ),
        (
            "horizon_years",
            {"mode": "mixture", "n_paths": 10, "horizon_years": 0.0, "frequency": "M"},
            r"horizon_years must be > 0 \(got 0.0\)",
        ),
        (
            "frequency",
            {"mode": "mixture", "n_paths": 10, "horizon_years": 1.0, "frequency": "Z"},
            r"frequency must be one of: .*\(got 'Z'\)",
        ),
        (
            "seed",
            {
                "mode": "mixture",
                "n_paths": 10,
                "horizon_years": 1.0,
                "frequency": "M",
                "seed": -1,
            },
            r"seed must be >= 0 \(got -1\)",
        ),
        (
            "jobs",
            {
                "mode": "mixture",
                "n_paths": 10,
                "horizon_years": 1.0,
                "frequency": "M",
                "jobs": 0,
            },
            r"jobs must be >= 1 \(got 0\)",
        ),
    ],
)
def test_monte_carlo_settings_invalid_fields_raise_clear_errors(
    field: str, payload: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        MonteCarloSettings(**payload)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -float("inf"), "nan", "inf", "-inf"],
)
def test_monte_carlo_settings_rejects_non_finite_horizon_years(value: object) -> None:
    with pytest.raises(ValueError, match="horizon_years must be a finite number"):
        MonteCarloSettings(
            mode="mixture",
            n_paths=10,
            horizon_years=value,
            frequency="M",
        )


def test_monte_carlo_settings_coerces_individual_fields() -> None:
    settings = MonteCarloSettings(
        mode=" mixture ",
        n_paths="250",
        horizon_years="2.5",
        frequency=" q ",
        seed="12",
        jobs="3",
    )

    assert settings.mode == "mixture"
    assert settings.n_paths == 250
    assert settings.horizon_years == 2.5
    assert settings.frequency == "Q"
    assert settings.seed == 12
    assert settings.jobs == 3


def test_monte_carlo_settings_allows_optional_seed_and_jobs() -> None:
    settings = MonteCarloSettings(
        mode="two_layer",
        n_paths=10,
        horizon_years=1.0,
        frequency="M",
        seed=None,
        jobs=None,
    )

    assert settings.seed is None
    assert settings.jobs is None


def test_monte_carlo_scenario_missing_required_fields_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="name is required"):
        MonteCarloScenario()


def test_monte_carlo_scenario_missing_base_config_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="base_config is required"):
        MonteCarloScenario(
            name="missing_base_config",
            description="Missing base_config",
            monte_carlo={
                "mode": "mixture",
                "n_paths": 10,
                "horizon_years": 1.0,
                "frequency": "M",
            },
        )


def test_monte_carlo_scenario_missing_monte_carlo_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="monte_carlo is required"):
        MonteCarloScenario(
            name="missing_monte_carlo",
            description="Missing monte_carlo",
            base_config="config/defaults.yml",
        )


def test_monte_carlo_scenario_missing_mapping_fields_raise_clear_errors() -> None:
    settings = MonteCarloSettings(
        mode="mixture",
        n_paths=10,
        horizon_years=1.0,
        frequency="M",
        seed=None,
        jobs=None,
    )

    with pytest.raises(ValueError, match="return_model must be a mapping \\(null provided\\)"):
        MonteCarloScenario(
            name="missing_mappings",
            description="Missing return_model mapping",
            base_config="config/defaults.yml",
            monte_carlo=settings,
            return_model=None,
            strategy_set={"curated": []},
            folds={"enabled": False},
            outputs={"directory": "outputs/monte_carlo/demo"},
        )


def test_monte_carlo_scenario_rejects_null_folds_mapping() -> None:
    settings = MonteCarloSettings(
        mode="mixture",
        n_paths=10,
        horizon_years=1.0,
        frequency="M",
        seed=None,
        jobs=None,
    )

    with pytest.raises(ValueError, match="folds must be a mapping \\(null provided\\)"):
        MonteCarloScenario(
            name="null_folds",
            description="Null folds mapping",
            base_config="config/defaults.yml",
            monte_carlo=settings,
            return_model={"kind": "stationary_bootstrap"},
            folds=None,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("return_model", "bootstrap", "return_model must be a mapping"),
        ("strategy_set", ["trend_basic"], "strategy_set must be a mapping"),
        ("folds", ["2020-01-01"], "folds must be a mapping"),
        ("outputs", ["outputs/dir"], "outputs must be a mapping"),
    ],
)
def test_monte_carlo_scenario_invalid_nested_configs_raise_clear_errors(
    field: str, value: object, message: str
) -> None:
    payload = {
        "name": "invalid_nested",
        "description": "Invalid nested config",
        "base_config": "config/defaults.yml",
        "monte_carlo": {
            "mode": "mixture",
            "n_paths": 10,
            "horizon_years": 1.0,
            "frequency": "M",
        },
        "return_model": {"kind": "stationary_bootstrap"},
        "strategy_set": {"curated": []},
        "folds": {"enabled": False},
        "outputs": {"directory": "outputs/monte_carlo/demo"},
    }
    payload[field] = value

    with pytest.raises(ValueError, match=message):
        MonteCarloScenario(**payload)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("name", "", "name must be a non-empty string"),
        ("name", 123, "name must be a string"),
        ("base_config", " ", "base_config must be a non-empty string"),
        ("base_config", 456, "base_config must be a string"),
        ("version", "", "version must be a non-empty string"),
        ("version", 789, "version must be a string"),
        ("monte_carlo", "invalid", "monte_carlo must be a mapping"),
        ("raw", "payload", "raw must be a mapping"),
    ],
)
def test_monte_carlo_scenario_invalid_field_values_raise_clear_errors(
    field: str, value: object, message: str
) -> None:
    payload = {
        "name": "invalid_field_values",
        "description": "Invalid field values",
        "version": "v1",
        "base_config": "config/defaults.yml",
        "monte_carlo": {
            "mode": "mixture",
            "n_paths": 10,
            "horizon_years": 1.0,
            "frequency": "M",
        },
        "return_model": {"kind": "stationary_bootstrap"},
        "strategy_set": {"curated": []},
        "folds": {"enabled": False},
        "outputs": {"directory": "outputs/monte_carlo/demo"},
    }
    payload[field] = value

    with pytest.raises(ValueError, match=message):
        MonteCarloScenario(**payload)
