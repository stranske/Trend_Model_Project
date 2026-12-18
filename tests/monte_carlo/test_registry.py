from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from trend_analysis.monte_carlo.registry import (
    MonteCarloScenario,
    ScenarioRegistryEntry,
    _coerce_tags,
    get_scenario_path,
    list_scenarios,
    load_scenario,
)
from trend_analysis.monte_carlo.scenario import MonteCarloSettings
from trend_analysis.monte_carlo.strategy import StrategyVariant
from trend_analysis.util.paths import proj_path, repo_root


def test_list_scenarios_basic() -> None:
    scenarios = list_scenarios()
    names = {entry.name for entry in scenarios}
    assert "hf_equity_ls_10y" in names
    assert "hf_macro_20y" in names
    assert "hf_diversified_5y" in names
    assert "hf_credit_liquidity_7y" in names
    assert "example_scenario" in names


def test_list_scenarios_returns_registry_entries() -> None:
    scenarios = list_scenarios()
    assert scenarios
    assert all(isinstance(entry, ScenarioRegistryEntry) for entry in scenarios)
    assert all(entry.name for entry in scenarios)


def test_list_scenarios_returns_entries_with_paths() -> None:
    scenarios = {entry.name: entry for entry in list_scenarios()}
    equity = scenarios["hf_equity_ls_10y"]
    macro = scenarios["hf_macro_20y"]

    for entry in (equity, macro):
        assert entry.path.exists()
        assert entry.path.suffix == ".yml"
        assert isinstance(entry.tags, tuple)


def test_list_scenarios_matches_registry() -> None:
    registry_path = proj_path("config", "scenarios", "monte_carlo", "index.yml")
    raw = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    expected = {entry["name"] for entry in raw["scenarios"]}

    scenarios = list_scenarios()
    assert {entry.name for entry in scenarios} == expected


def test_list_scenarios_reflects_registry_updates(tmp_path: Path) -> None:
    alpha_path = tmp_path / "alpha.yml"
    beta_path = tmp_path / "beta.yml"
    alpha_path.write_text("{}", encoding="utf-8")
    beta_path.write_text("{}", encoding="utf-8")
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n",
        encoding="utf-8",
    )

    scenarios = list_scenarios(registry_path=registry)
    assert [entry.name for entry in scenarios] == ["alpha"]

    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "  - name: beta\n"
        "    path: beta.yml\n",
        encoding="utf-8",
    )

    scenarios = list_scenarios(registry_path=registry)
    assert {entry.name for entry in scenarios} == {"alpha", "beta"}


def test_list_scenarios_normalizes_tags(tmp_path: Path) -> None:
    scenario_a = tmp_path / "alpha.yml"
    scenario_a.write_text("{}", encoding="utf-8")

    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "    tags: [' Core ', 'Stress']\n",
        encoding="utf-8",
    )

    scenarios = list_scenarios(registry_path=registry)
    assert scenarios[0].tags == ("core", "stress")


def test_coerce_tags_lowercases_single_string() -> None:
    assert _coerce_tags(" Core ") == ("core",)


def test_coerce_tags_lowercases_list_values() -> None:
    assert _coerce_tags(["Core", "Stress"]) == ("core", "stress")


def test_coerce_tags_lowercases_tuple_values() -> None:
    assert _coerce_tags(("Core", "Stress")) == ("core", "stress")


def test_coerce_tags_skips_blank_list_values() -> None:
    assert _coerce_tags(["Core", " ", "STRESS"]) == ("core", "stress")


def test_coerce_tags_skips_none_values() -> None:
    assert _coerce_tags(["Core", None, "STRESS"]) == ("core", "stress")


def test_list_scenarios_normalizes_string_tag(tmp_path: Path) -> None:
    scenario_a = tmp_path / "alpha.yml"
    scenario_a.write_text("{}", encoding="utf-8")

    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n" "    tags: Core\n",
        encoding="utf-8",
    )

    scenarios = list_scenarios(registry_path=registry)
    assert scenarios[0].tags == ("core",)


def test_list_scenarios_filters_by_tags(tmp_path: Path) -> None:
    scenario_a = tmp_path / "alpha.yml"
    scenario_b = tmp_path / "beta.yml"
    scenario_a.write_text("{}", encoding="utf-8")
    scenario_b.write_text("{}", encoding="utf-8")

    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "    tags: [core, beta]\n"
        "  - name: beta\n"
        "    path: beta.yml\n"
        "    tags: [stress]\n",
        encoding="utf-8",
    )

    filtered = list_scenarios(tags=["stress"], registry_path=registry)
    assert [entry.name for entry in filtered] == ["beta"]

    # Also assert the real example scenario can be discovered by both registry tags.
    for tag in ("example", "cost"):
        names = {entry.name for entry in list_scenarios(tags=[tag])}
        assert "cost_regime_example" in names


def test_cost_regime_example_entry_has_both_discovery_tags_in_index() -> None:
    registry_path = proj_path("config", "scenarios", "monte_carlo", "index.yml")
    entries = list_scenarios(registry_path=registry_path)
    record = next(entry for entry in entries if entry.name == "cost_regime_example")
    assert {"cost", "example"}.issubset(set(record.tags))


def test_list_scenarios_filters_by_tags_sorted_by_path(tmp_path: Path) -> None:
    scenario_a = tmp_path / "b.yml"
    scenario_b = tmp_path / "a.yml"
    scenario_a.write_text("{}", encoding="utf-8")
    scenario_b.write_text("{}", encoding="utf-8")

    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: beta\n"
        "    path: b.yml\n"
        "    tags: [stress]\n"
        "  - name: alpha\n"
        "    path: a.yml\n"
        "    tags: [stress]\n",
        encoding="utf-8",
    )

    filtered = list_scenarios(tags=["stress"], registry_path=registry)
    assert [entry.path.name for entry in filtered] == ["a.yml", "b.yml"]


def test_list_scenarios_filters_by_tags_or(tmp_path: Path) -> None:
    scenario_a = tmp_path / "alpha.yml"
    scenario_b = tmp_path / "beta.yml"
    scenario_c = tmp_path / "gamma.yml"
    scenario_a.write_text("{}", encoding="utf-8")
    scenario_b.write_text("{}", encoding="utf-8")
    scenario_c.write_text("{}", encoding="utf-8")

    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "    tags: [core]\n"
        "  - name: beta\n"
        "    path: beta.yml\n"
        "    tags: [stress]\n"
        "  - name: gamma\n"
        "    path: gamma.yml\n"
        "    tags: [other]\n",
        encoding="utf-8",
    )

    filtered = list_scenarios(tags=["core", "stress"], registry_path=registry)
    assert {entry.name for entry in filtered} == {"alpha", "beta"}


def test_list_scenarios_filters_by_tags_or_does_not_require_all(tmp_path: Path) -> None:
    scenario_a = tmp_path / "alpha.yml"
    scenario_b = tmp_path / "beta.yml"
    scenario_c = tmp_path / "gamma.yml"
    scenario_a.write_text("{}", encoding="utf-8")
    scenario_b.write_text("{}", encoding="utf-8")
    scenario_c.write_text("{}", encoding="utf-8")

    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "    tags: [core]\n"
        "  - name: beta\n"
        "    path: beta.yml\n"
        "    tags: [stress]\n"
        "  - name: gamma\n"
        "    path: gamma.yml\n"
        "    tags: [core, stress]\n",
        encoding="utf-8",
    )

    filtered = list_scenarios(tags=["core", "stress"], registry_path=registry)
    assert {entry.name for entry in filtered} == {"alpha", "beta", "gamma"}


def test_list_scenarios_filters_by_tags_ignores_case_and_whitespace(
    tmp_path: Path,
) -> None:
    scenario_a = tmp_path / "alpha.yml"
    scenario_b = tmp_path / "beta.yml"
    scenario_a.write_text("{}", encoding="utf-8")
    scenario_b.write_text("{}", encoding="utf-8")

    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "    tags: [Core]\n"
        "  - name: beta\n"
        "    path: beta.yml\n"
        "    tags: [stress]\n",
        encoding="utf-8",
    )

    filtered = list_scenarios(tags=["  core  "], registry_path=registry)
    assert [entry.name for entry in filtered] == ["alpha"]


def test_load_scenario_null_optional_sections_match_omitted_sections(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")

    scenario_with_nulls = tmp_path / "with_nulls.yml"
    scenario_with_nulls.write_text(
        "scenario:\n"
        "  name: with_nulls\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: two_layer\n"
        "  n_paths: 25\n"
        "  horizon_years: 1.0\n"
        "  frequency: M\n"
        "strategy_set: null\n"
        "outputs: null\n"
        "costs: null\n",
        encoding="utf-8",
    )

    scenario_without_optionals = tmp_path / "without_optionals.yml"
    scenario_without_optionals.write_text(
        "scenario:\n"
        "  name: without_optionals\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: two_layer\n"
        "  n_paths: 25\n"
        "  horizon_years: 1.0\n"
        "  frequency: M\n",
        encoding="utf-8",
    )

    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: with_nulls\n"
        "    path: with_nulls.yml\n"
        "  - name: without_optionals\n"
        "    path: without_optionals.yml\n",
        encoding="utf-8",
    )

    with_nulls = load_scenario("with_nulls", registry_path=registry)
    without_optionals = load_scenario("without_optionals", registry_path=registry)

    assert with_nulls.strategy_set is None
    assert with_nulls.outputs is None
    assert with_nulls.costs is None
    assert without_optionals.strategy_set is None
    assert without_optionals.outputs is None
    assert without_optionals.costs is None


def test_load_scenario_rejects_null_required_monte_carlo(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario = tmp_path / "null_required.yml"
    scenario.write_text(
        "scenario:\n"
        "  name: null_required\n"
        "base_config: base.yml\n"
        "monte_carlo: null\n"
        "strategy_set: null\n"
        "outputs: null\n"
        "costs: null\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: null_required\n" "    path: null_required.yml\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="monte_carlo.*null provided"):
        load_scenario("null_required", registry_path=registry)


def test_cost_regime_example_discoverable_by_example_and_cost_tags() -> None:
    for tag in ("example", "cost"):
        names = {entry.name for entry in list_scenarios(tags=[tag])}
        assert "cost_regime_example" in names
    combined = {entry.name for entry in list_scenarios(tags=["example", "cost"])}
    assert "cost_regime_example" in combined


def test_list_scenarios_missing_registry(tmp_path: Path) -> None:
    registry = tmp_path / "missing.yml"
    with pytest.raises(FileNotFoundError, match="Scenario registry"):
        list_scenarios(registry_path=registry)


def test_list_scenarios_missing_file(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="Could not locate"):
        list_scenarios(registry_path=registry)


def test_list_scenarios_rejects_non_list_entries(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="scenarios.*list"):
        list_scenarios(registry_path=registry)


def test_list_scenarios_rejects_non_mapping_entry(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios:\n  - 42\n", encoding="utf-8")

    with pytest.raises(ValueError, match="entries must be mappings"):
        list_scenarios(registry_path=registry)


def test_list_scenarios_rejects_missing_name(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios:\n  - path: alpha.yml\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing 'name'"):
        list_scenarios(registry_path=registry)


def test_list_scenarios_rejects_duplicate_names(tmp_path: Path) -> None:
    scenario_path = tmp_path / "alpha.yml"
    scenario_path.write_text("{}", encoding="utf-8")
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicated"):
        list_scenarios(registry_path=registry)


def test_load_scenario_returns_model() -> None:
    scenario = load_scenario("hf_equity_ls_10y")
    assert isinstance(scenario, MonteCarloScenario)
    assert scenario.name == "hf_equity_ls_10y"
    assert scenario.base_config.name == "defaults.yml"
    assert "mode" in scenario.monte_carlo
    assert scenario.strategy_set is not None
    curated = scenario.strategy_set["curated"]
    assert isinstance(curated, list)
    assert isinstance(curated[0], StrategyVariant)
    assert scenario.outputs is not None
    assert "directory" in scenario.outputs


def test_load_scenario_validates_types() -> None:
    scenario = load_scenario("hf_equity_ls_10y")
    assert isinstance(scenario.monte_carlo, MonteCarloSettings)
    assert isinstance(scenario.base_config, Path)
    assert scenario.base_config.exists()
    assert scenario.path is not None
    assert isinstance(scenario.path, Path)
    assert scenario.path.exists()


def test_load_scenario_diversified_projection() -> None:
    scenario = load_scenario("hf_diversified_5y")
    assert isinstance(scenario, MonteCarloScenario)
    assert scenario.name == "hf_diversified_5y"
    assert scenario.base_config.name == "defaults.yml"
    assert scenario.monte_carlo.n_paths == 300
    assert scenario.monte_carlo.horizon_years == 5.0
    assert scenario.monte_carlo.frequency == "Q"
    assert scenario.outputs is not None
    assert scenario.outputs["directory"] == "outputs/monte_carlo/hf_diversified_5y"


def test_load_scenario_credit_liquidity_projection() -> None:
    scenario = load_scenario("hf_credit_liquidity_7y")
    assert isinstance(scenario, MonteCarloScenario)
    assert scenario.name == "hf_credit_liquidity_7y"
    assert scenario.base_config.name == "defaults.yml"
    assert scenario.monte_carlo.mode == "mixture"
    assert scenario.monte_carlo.n_paths == 400
    assert scenario.monte_carlo.horizon_years == 7.0
    assert scenario.monte_carlo.frequency == "Q"
    assert scenario.return_model is not None
    assert scenario.return_model["kind"] == "stationary_bootstrap"
    assert scenario.outputs is not None
    assert scenario.outputs["directory"] == "outputs/monte_carlo/hf_credit_liquidity_7y"


@pytest.mark.parametrize("name", ["hf_macro_20y", "hf_credit_liquidity_7y", "credit_stress_15y"])
def test_scenario_demo_risk_free_source_and_package_parity(name: str) -> None:
    source_index = proj_path("config", "scenarios", "monte_carlo", "index.yml")
    package_index = proj_path("src", "trend_analysis", "preset_data", "monte_carlo", "index.yml")
    source = load_scenario(name, registry_path=source_index)
    packaged = load_scenario(name, registry_path=package_index)

    assert source.raw is not None
    assert source.raw["data"]["risk_free_column"] == "RF"
    assert packaged.raw == source.raw
    assert packaged.strategy_set == source.strategy_set


def test_load_scenario_includes_optional_sections() -> None:
    scenario = load_scenario("example_scenario")
    assert scenario.return_model is not None
    assert scenario.return_model["kind"] == "stationary_bootstrap"
    assert scenario.folds is not None
    assert scenario.folds["enabled"] is True


def test_load_scenario_cost_regime_example_uses_canonical_direct_regime_shape() -> None:
    scenario = load_scenario("cost_regime_example")
    assert scenario.costs is not None
    assert scenario.costs.get("kind") == "regime_stochastic"
    assert "regimes" not in scenario.costs
    for regime in ("calm", "stress"):
        assert regime in scenario.costs
        assert "trade_cost_bps" in scenario.costs[regime]


def test_load_scenario_accepts_null_return_model(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "null_return.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: null_return\n"
        "  version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 5\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "return_model: null\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: null_return\n" "    path: null_return.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("null_return", registry_path=registry)
    assert scenario.return_model is None


def test_load_scenario_accepts_null_folds(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "null_folds.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: null_folds\n"
        "  version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 5\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "folds: null\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: null_folds\n" "    path: null_folds.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("null_folds", registry_path=registry)
    assert scenario.folds is None


def test_load_scenario_example_config_path() -> None:
    scenario = load_scenario("example_scenario")
    assert scenario.path is not None
    assert scenario.path.name == "example_scenario.yml"
    assert scenario.path.exists()
    assert scenario.base_config.name == "defaults.yml"


def test_example_scenario_conforms_to_schema() -> None:
    scenario = load_scenario("example_scenario")
    assert isinstance(scenario.monte_carlo, MonteCarloSettings)
    assert scenario.monte_carlo.mode == "mixture"
    assert scenario.monte_carlo.n_paths == 500
    assert scenario.monte_carlo.horizon_years == 4.0
    assert scenario.monte_carlo.frequency == "M"
    assert scenario.return_model is not None
    assert scenario.folds is not None
    assert scenario.outputs is not None


def test_load_scenario_supports_curated_pack(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    base_config = scenario_dir / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    pack_path = scenario_dir / "pack.yml"
    pack_path.write_text(
        "curated:\n  - Pack_One\n  - Pack_Two\n",
        encoding="utf-8",
    )
    scenario_path = scenario_dir / "pack_scenario.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: pack_scenario\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 2\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "strategy_set:\n"
        "  curated_pack: pack.yml\n"
        "  curated:\n"
        "    - Inline\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n  - name: pack_scenario\n    path: scenarios/pack_scenario.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("pack_scenario", registry_path=registry)
    curated = scenario.strategy_set["curated"]
    assert [variant.name for variant in curated] == ["Pack_One", "Pack_Two", "Inline"]


def test_load_scenario_rejects_invalid(tmp_path: Path) -> None:
    scenario_path = tmp_path / "broken.yml"
    scenario_path.write_text("monte_carlo: {}\n", encoding="utf-8")
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: broken\n" "    path: broken.yml\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="scenario"):
        load_scenario("broken", registry_path=registry)


def test_load_scenario_supports_top_level_metadata(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "legacy.yml"
    scenario_path.write_text(
        "name: legacy\n"
        "description: Legacy scenario\n"
        "version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 10\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "return_model:\n"
        "  kind: stationary_bootstrap\n"
        "  params:\n"
        "    block_size: 3\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: legacy\n" "    path: legacy.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("legacy", registry_path=registry)
    assert scenario.name == "legacy"
    assert scenario.description == "Legacy scenario"
    assert scenario.version == "1"
    assert scenario.return_model is not None


def test_load_scenario_from_registry_entry_only(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    base_config = scenario_dir / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = scenario_dir / "new.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: new\n"
        "  version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 5\n"
        "  horizon_years: 1\n"
        "  frequency: M\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: new\n" "    path: scenarios/new.yml\n",
        encoding="utf-8",
    )

    scenarios = {entry.name: entry for entry in list_scenarios(registry_path=registry)}
    assert scenarios["new"].path == scenario_path.resolve()

    loaded = load_scenario("new", registry_path=registry)
    assert loaded.name == "new"
    assert loaded.base_config == base_config.resolve()
    assert loaded.path == scenario_path.resolve()


def test_load_scenario_discovers_registry_updates(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    alpha_path = tmp_path / "alpha.yml"
    alpha_path.write_text(
        "scenario:\n"
        "  name: alpha\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 3\n"
        "  horizon_years: 1\n"
        "  frequency: M\n",
        encoding="utf-8",
    )
    beta_path = tmp_path / "beta.yml"
    beta_path.write_text(
        "scenario:\n"
        "  name: beta\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 4\n"
        "  horizon_years: 1\n"
        "  frequency: M\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n",
        encoding="utf-8",
    )

    assert load_scenario("alpha", registry_path=registry).path == alpha_path.resolve()

    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "  - name: beta\n"
        "    path: beta.yml\n",
        encoding="utf-8",
    )

    assert load_scenario("beta", registry_path=registry).path == beta_path.resolve()


def test_load_scenario_accepts_folds_mapping(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "folds.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: folds\n"
        "  version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 10\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "folds:\n"
        "  train_years: 5\n"
        "  test_years: 2\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: folds\n" "    path: folds.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("folds", registry_path=registry)
    assert scenario.folds == {"train_years": 5, "test_years": 2}


def test_load_scenario_accepts_return_model_mapping(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "return_model.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: return_model\n"
        "  version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 10\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "return_model:\n"
        "  kind: stationary_bootstrap\n"
        "  params:\n"
        "    block_size: 4\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: return_model\n" "    path: return_model.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("return_model", registry_path=registry)
    assert scenario.return_model == {
        "kind": "stationary_bootstrap",
        "params": {"mean_block_len": 4},
    }


def test_load_scenario_accepts_null_optional_mappings(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "null_optional.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: null_optional\n"
        "  version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 10\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "strategy_set: null\n"
        "outputs: null\n"
        "costs: null\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: null_optional\n" "    path: null_optional.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("null_optional", registry_path=registry)
    assert scenario.strategy_set is None
    assert scenario.outputs is None
    assert scenario.costs is None


def test_load_scenario_accepts_null_folds_mapping(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "null_folds.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: null_folds\n"
        "  version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 10\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "folds: null\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: null_folds\n" "    path: null_folds.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("null_folds", registry_path=registry)
    assert scenario.folds is None


def test_load_scenario_accepts_null_return_model_mapping(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "null_return_model.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: null_return_model\n"
        "  version: '1'\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 10\n"
        "  horizon_years: 1\n"
        "  frequency: M\n"
        "return_model: null\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: null_return_model\n" "    path: null_return_model.yml\n",
        encoding="utf-8",
    )

    scenario = load_scenario("null_return_model", registry_path=registry)
    assert scenario.return_model is None


def test_load_scenario_rejects_null_scenario_block(tmp_path: Path) -> None:
    base_config = tmp_path / "base.yml"
    base_config.write_text("{}", encoding="utf-8")
    scenario_path = tmp_path / "null_scenario.yml"
    scenario_path.write_text(
        "scenario: null\n"
        "name: null_scenario\n"
        "base_config: base.yml\n"
        "monte_carlo:\n"
        "  mode: mixture\n"
        "  n_paths: 10\n"
        "  horizon_years: 1\n"
        "  frequency: M\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: null_scenario\n" "    path: null_scenario.yml\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Scenario config 'scenario' must be a mapping \\(null provided\\)",
    ):
        load_scenario("null_scenario", registry_path=registry)


def test_load_scenario_missing(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios: []\n", encoding="utf-8")

    pattern = re.escape("registry 'index.yml'")
    with pytest.raises(ValueError, match=pattern):
        load_scenario("missing", registry_path=registry)


def test_load_scenario_missing_custom_registry_uses_basename(tmp_path: Path) -> None:
    registry = tmp_path / "custom_registry.yml"
    registry.write_text("scenarios: []\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        load_scenario("missing", registry_path=registry)

    message = str(excinfo.value)
    assert "registry 'custom_registry.yml'" in message
    assert str(tmp_path) not in message


def test_load_scenario_missing_default_registry_uses_stable_label() -> None:
    with pytest.raises(ValueError) as excinfo:
        load_scenario("missing_default_registry")

    message = str(excinfo.value)
    assert "config/scenarios/monte_carlo/index.yml" in message
    assert str(repo_root()) not in message


def test_load_scenario_missing_reports_unknown_name() -> None:
    with pytest.raises(ValueError) as excinfo:
        load_scenario("missing_registry_name")

    message = str(excinfo.value)
    assert "Unknown scenario 'missing_registry_name'" in message
    assert "config/scenarios/monte_carlo/index.yml" in message


def test_load_scenario_missing_registry(tmp_path: Path) -> None:
    registry = tmp_path / "missing.yml"
    with pytest.raises(FileNotFoundError, match="Scenario registry"):
        load_scenario("alpha", registry_path=registry)


def test_load_scenario_rejects_registry_format(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="scenarios.*list"):
        load_scenario("alpha", registry_path=registry)


def test_load_scenario_rejects_non_mapping_entry(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios:\n  - 42\n", encoding="utf-8")

    with pytest.raises(ValueError, match="entries must be mappings"):
        load_scenario("alpha", registry_path=registry)


def test_load_scenario_rejects_missing_name(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios:\n  - path: alpha.yml\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing 'name'"):
        load_scenario("alpha", registry_path=registry)


def test_load_scenario_rejects_missing_path(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios:\n  - name: alpha\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing 'path'"):
        load_scenario("alpha", registry_path=registry)


def test_load_scenario_missing_file(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="Could not locate"):
        load_scenario("alpha", registry_path=registry)


def test_load_scenario_missing_includes_available(tmp_path: Path) -> None:
    scenario_path = tmp_path / "alpha.yml"
    scenario_path.write_text(
        "scenario:\n"
        "  name: alpha\n"
        "  version: '1'\n"
        "base_config: alpha.yml\n"
        "monte_carlo: {}\n",
        encoding="utf-8",
    )
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Available: alpha"):
        load_scenario("missing", registry_path=registry)


def test_load_scenario_requires_name() -> None:
    with pytest.raises(ValueError, match="Scenario name is required"):
        load_scenario(" ")


def test_get_scenario_path() -> None:
    path = get_scenario_path("hf_macro_20y")
    assert path.name == "hf_macro_20y.yml"


def test_get_scenario_path_resolves_from_registry(tmp_path: Path) -> None:
    scenario_path = tmp_path / "alpha.yml"
    scenario_path.write_text("{}", encoding="utf-8")
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n",
        encoding="utf-8",
    )

    path = get_scenario_path("alpha", registry_path=registry)
    assert path == scenario_path.resolve()


def test_get_scenario_path_filters_by_tags(tmp_path: Path) -> None:
    alpha_path = tmp_path / "alpha.yml"
    alpha_path.write_text("{}", encoding="utf-8")
    beta_path = tmp_path / "beta.yml"
    beta_path.write_text("{}", encoding="utf-8")
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "    tags: [core, Stress]\n"
        "  - name: beta\n"
        "    path: beta.yml\n"
        "    tags: [stress_test]\n",
        encoding="utf-8",
    )

    paths = get_scenario_path(tags=["STRESS"], registry_path=registry)
    assert paths == [alpha_path.resolve()]


def test_get_scenario_path_filters_by_tags_mixed_case(tmp_path: Path) -> None:
    alpha_path = tmp_path / "alpha.yml"
    alpha_path.write_text("{}", encoding="utf-8")
    beta_path = tmp_path / "beta.yml"
    beta_path.write_text("{}", encoding="utf-8")
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n"
        "  - name: alpha\n"
        "    path: alpha.yml\n"
        "    tags: [stress]\n"
        "  - name: beta\n"
        "    path: beta.yml\n"
        "    tags: [Stress]\n",
        encoding="utf-8",
    )

    paths = get_scenario_path(tags=["  StReSs  "], registry_path=registry)
    assert paths == [alpha_path.resolve(), beta_path.resolve()]


def test_get_scenario_path_requires_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Scenario name is required"):
        get_scenario_path("")
    with pytest.raises(ValueError, match="Scenario name is required"):
        get_scenario_path("", tags=[" ", "\t"])

    scenario_path = tmp_path / "alpha.yml"
    scenario_path.write_text("{}", encoding="utf-8")
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n" "    tags: [core]\n",
        encoding="utf-8",
    )

    pattern = re.escape("No matching scenarios found for tags [missing] in registry 'index.yml'")
    with pytest.raises(ValueError, match=pattern):
        get_scenario_path("", tags=["missing"], registry_path=registry)


def test_get_scenario_path_reports_no_matching_tags(tmp_path: Path) -> None:
    scenario_path = tmp_path / "alpha.yml"
    scenario_path.write_text("{}", encoding="utf-8")
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n" "    tags: [core]\n",
        encoding="utf-8",
    )

    pattern = re.escape("No matching scenarios found for tags [missing] in registry 'index.yml'")
    with pytest.raises(ValueError, match=pattern):
        get_scenario_path(tags=["missing"], registry_path=registry)


def test_get_scenario_path_missing(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios: []\n", encoding="utf-8")

    pattern = re.escape("registry 'index.yml'")
    with pytest.raises(ValueError, match=pattern):
        get_scenario_path("missing", registry_path=registry)


def test_get_scenario_path_missing_registry(tmp_path: Path) -> None:
    registry = tmp_path / "missing.yml"
    with pytest.raises(FileNotFoundError, match="Scenario registry"):
        get_scenario_path("alpha", registry_path=registry)


def test_get_scenario_path_missing_file(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text(
        "scenarios:\n" "  - name: alpha\n" "    path: alpha.yml\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="Could not locate"):
        get_scenario_path("alpha", registry_path=registry)


def test_get_scenario_path_rejects_registry_format(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="scenarios.*list"):
        get_scenario_path("alpha", registry_path=registry)


def test_get_scenario_path_rejects_non_mapping_entry(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios:\n  - 42\n", encoding="utf-8")

    with pytest.raises(ValueError, match="entries must be mappings"):
        get_scenario_path("alpha", registry_path=registry)


def test_get_scenario_path_rejects_missing_name(tmp_path: Path) -> None:
    registry = tmp_path / "index.yml"
    registry.write_text("scenarios:\n  - path: alpha.yml\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing 'name'"):
        get_scenario_path("alpha", registry_path=registry)
