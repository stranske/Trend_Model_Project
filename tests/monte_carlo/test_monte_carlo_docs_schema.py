from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

DOC_PATH = Path("docs/phase-3/MonteCarlo.md")


def _yaml_blocks(text: str) -> list[str]:
    return re.findall(r"```ya?ml\n(.*?)\n```", text, flags=re.DOTALL)


def _path_export_example_payload(text: str) -> dict[str, Any]:
    matches: list[dict[str, Any]] = []
    for block in _yaml_blocks(text):
        parsed = yaml.safe_load(block)
        if not isinstance(parsed, dict):
            continue
        outputs = parsed.get("outputs")
        if not isinstance(outputs, dict) or "breach" not in outputs:
            continue
        matches.append(parsed)
    assert len(matches) == 1, "expected exactly one path-export example with outputs.breach"
    return matches[0]


def _canonical_standalone_costs(text: str) -> dict[str, Any]:
    for block in _yaml_blocks(text):
        parsed = yaml.safe_load(block)
        if not isinstance(parsed, dict) or set(parsed.keys()) != {"costs"}:
            continue
        costs = parsed["costs"]
        if isinstance(costs, dict) and costs.get("kind") == "regime_stochastic":
            return costs
    raise AssertionError(f"{DOC_PATH}: missing standalone canonical costs example")


def _cost_blocks(text: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for block in _yaml_blocks(text):
        if not re.search(r"(^|\n)\s+costs:|(^|\n)costs:", block):
            continue
        cleaned = "\n".join(line for line in block.splitlines() if line.strip() not in {"..."})
        parsed = yaml.safe_load(cleaned)
        if not isinstance(parsed, dict):
            continue
        costs = parsed.get("costs")
        scenario = parsed.get("scenario")
        if costs is None and isinstance(scenario, dict):
            costs = scenario.get("costs")
        assert isinstance(costs, dict), f"costs block should parse as mapping:\n{block}"
        blocks.append(costs)
    return blocks


def _walk_keys(value: Any, prefix: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    keys: set[tuple[str, ...]] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            path = (*prefix, str(key))
            keys.add(path)
            keys.update(_walk_keys(child, path))
    return keys


def test_monte_carlo_cost_examples_use_canonical_shape() -> None:
    text = DOC_PATH.read_text(encoding="utf-8")
    cost_blocks = _cost_blocks(text)

    assert len(cost_blocks) == 2
    for costs in cost_blocks:
        assert costs["kind"] == "regime_stochastic"
        assert costs["default_regime"] == "calm"
        forbidden_paths = {
            path
            for path in _walk_keys(costs)
            if path[-1] in {"regimes", "distribution", "std", "default"}
        }
        assert not forbidden_paths

        regime_names = [name for name in costs if name not in {"kind", "default_regime"}]
        assert regime_names
        for regime in regime_names:
            regime_block = costs[regime]
            assert isinstance(regime_block, dict)
            assert "trade_cost_bps" in regime_block
            distribution = regime_block["trade_cost_bps"]
            assert isinstance(distribution, dict)
            assert {"kind", "mean", "sigma"} <= set(distribution)
            assert "dist" not in distribution


def test_documentation_states_that_legacy_cost_shapes_are_rejected() -> None:
    text = DOC_PATH.read_text(encoding="utf-8")
    assert "\n## Rejected legacy cost shapes\n" in text
    assert "rejects nested `costs.regimes`" in text
    assert "`distribution` and `dist` aliases" in text
    assert "numeric shorthand" in text


def _loaded_model(spec, tmp_path, *, nested=False):
    from tests.monte_carlo.test_runner import _base_config, _price_history
    from trend_analysis.monte_carlo.registry import load_scenario_from_path
    from trend_analysis.monte_carlo.runner import MonteCarloRunner

    payload = {
        "scenario": {"name": "published-model"},
        "base_config": str(Path("config/defaults.yml").resolve()),
        "monte_carlo": {"mode": "two_layer", "n_paths": 1, "horizon_years": 1, "frequency": "M"},
    }
    (payload["scenario"] if nested else payload)["return_model"] = spec
    path = tmp_path / "scenario.yml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    scenario = load_scenario_from_path(path)
    history = _price_history()
    history["SPX"] = history["AssetA"]
    runner = MonteCarloRunner(scenario, base_config=_base_config(), price_history=history)
    return scenario, runner._build_price_model()


def test_published_return_model_yaml_constructs_real_models(tmp_path):
    from trend_analysis.monte_carlo.models import (
        RegimeConditionedBootstrapModel,
        StationaryBootstrapModel,
    )

    specs = []
    for block in _yaml_blocks(DOC_PATH.read_text()):
        if not re.search(r"(^|\n)\s*return_model:", block):
            continue
        parsed = yaml.safe_load(
            "\n".join(line for line in block.splitlines() if line.strip() != "...")
        )
        spec = parsed.get("return_model") or parsed.get("scenario", {}).get("return_model")
        assert isinstance(spec, dict)
        specs.append(spec)
    assert len(specs) == 3
    for spec in specs:
        scenario, model = _loaded_model(spec, tmp_path)
        assert model.mean_block_len == spec["mean_block_len"]
        assert model.calibration_window == spec.get("calibration_window")
        assert set(scenario.return_model) == {"kind", "params"}
        if "regime" in spec:
            assert isinstance(model, RegimeConditionedBootstrapModel)
            assert model.regime_proxy_column == spec["regime"]["proxy_column"]
            assert model.threshold_percentile == spec["regime"]["threshold_percentile"]
            assert model._labels is not None and model._transition is not None
            assert model._regime_buckets is not None
        else:
            assert isinstance(model, StationaryBootstrapModel)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "kind", ["stationary_bootstrap", "bootstrap", "regime_conditioned_bootstrap"]
)
def test_nondefault_return_model_parameters_survive_loading(kind, nested, tmp_path):
    spec = {"kind": kind, "mean_block_len": 12, "calibration_window": 24}
    if kind == "regime_conditioned_bootstrap":
        spec["regime"] = {
            "enabled": True,
            "kind": "proxy_vol_threshold",
            "proxy_column": "SPX",
            "lookback": 7,
        }
    scenario, model = _loaded_model(spec, tmp_path, nested=nested)
    assert model.mean_block_len == 12
    assert model.calibration_window == 24
    assert scenario.return_model["params"]["mean_block_len"] == 12
    if kind == "regime_conditioned_bootstrap":
        assert model.regime_proxy_column == "SPX"
        assert model.lookback == 7
        assert model._labels is not None and model._transition is not None
        assert model._regime_buckets is not None


@pytest.mark.parametrize(
    "spec",
    [
        {"kind": "hmm"},
        {"kind": "stationary_bootstrap", "unknown": 1},
        {"kind": "stationary_bootstrap", "params": {"unknown": 1}},
        {"kind": "stationary_bootstrap", "mean_block_len": 12, "params": {"mean_block_len": 6}},
        {"kind": "stationary_bootstrap", "params": {"mean_block_len": 12, "block_size": 12}},
        {"kind": "stationary_bootstrap", "regime": {"enabled": True}},
        {"kind": "regime_conditioned_bootstrap", "regime": {"enabled": False}},
        {"kind": "regime_conditioned_bootstrap", "regime": {"kind": "hmm"}},
        {"kind": "stationary_bootstrap", "params": None},
        {"kind": "stationary_bootstrap", "regime_proxy_column": "SPX"},
        {"kind": "regime_bootstrap", "regime": {"enabled": "false"}},
    ],
)
def test_return_model_rejects_unknown_or_conflicting_settings(spec, tmp_path):
    with pytest.raises(ValueError, match="return_model"):
        _loaded_model(spec, tmp_path)


@pytest.mark.parametrize("nested", [False, True])
def test_disabled_regime_preserves_dormant_settings_as_a_toggle(tmp_path, nested):
    from trend_analysis.monte_carlo.models import (
        RegimeConditionedBootstrapModel,
        StationaryBootstrapModel,
    )

    spec = {
        "kind": "stationary_bootstrap",
        "mean_block_len": 12,
        "regime": {
            "enabled": False,
            "kind": "proxy_vol_threshold",
            "proxy_column": "SPX",
            "threshold_percentile": 75,
            "lookback": 7,
        },
    }
    scenario, model = _loaded_model(spec, tmp_path, nested=nested)
    assert isinstance(model, StationaryBootstrapModel)
    assert not isinstance(model, RegimeConditionedBootstrapModel)
    assert scenario.return_model == {
        "kind": "stationary_bootstrap",
        "params": {"mean_block_len": 12},
    }


@pytest.mark.parametrize("section", ["curated", "sampled", "folds"])
def test_published_configuration_fragments_reach_their_consumers(tmp_path, section):
    from tests.monte_carlo.test_runner import _base_config
    from trend_analysis.monte_carlo.folds import FoldGenerator
    from trend_analysis.monte_carlo.history import load_price_history
    from trend_analysis.monte_carlo.registry import load_scenario_from_path
    from trend_analysis.monte_carlo.runner import MonteCarloRunner

    blocks = [yaml.safe_load(block) for block in _yaml_blocks(DOC_PATH.read_text())]
    matching = [block for block in blocks if isinstance(block, dict) and section in block]
    assert len(matching) == 1, f"Inventory the published {section} fragments explicitly"
    fragment = matching[0][section]
    payload = {
        "scenario": {"name": f"audit-{section}"},
        "base_config": str(Path("config/defaults.yml").resolve()),
        "monte_carlo": {
            "mode": "two_layer",
            "n_paths": 1,
            "horizon_years": 1,
            "frequency": "M",
            "seed": 7,
        },
    }
    payload["folds" if section == "folds" else "strategy_set"] = (
        fragment if section == "folds" else {section: fragment}
    )
    path = tmp_path / "published-fragment.yml"
    path.write_text(yaml.safe_dump(payload))
    scenario = load_scenario_from_path(path)
    if section == "folds":
        assert scenario.folds == fragment
        assert FoldGenerator.from_config(scenario.folds) is not None
    else:
        base_config = _base_config()
        base_config["benchmarks"] = {"spx": "SPX"}
        base_config["data"]["risk_free_column"] = "RF"
        base_config["data"]["allow_risk_free_fallback"] = False
        history = load_price_history(Path("demo/demo_returns.csv"))
        runner = MonteCarloRunner(scenario, base_config=base_config, price_history=history)
        strategies = runner._resolve_strategies()
        if section == "curated":
            assert [strategy.name for strategy in strategies] == [item["name"] for item in fragment]
            defaults = yaml.safe_load(Path(scenario.base_config).read_text(encoding="utf-8"))
            for strategy, item in zip(strategies, fragment, strict=True):
                assert strategy.overrides == item["overrides"]
                merged = strategy.apply_to(defaults)
                assert isinstance(merged, dict)
        else:
            assert len(strategies) == fragment["n_strategies"]
            assert all(
                strategy.overrides["portfolio"]["rank"]["n"] in [8, 12, 16, 20]
                for strategy in strategies
            )


def test_complete_published_scenario_reaches_actual_model_strategy_and_cost_consumers(tmp_path):
    from tests.monte_carlo.test_runner import _base_config
    from trend_analysis.monte_carlo.history import load_price_history
    from trend_analysis.monte_carlo.models import RegimeConditionedBootstrapModel
    from trend_analysis.monte_carlo.registry import load_scenario_from_path
    from trend_analysis.monte_carlo.runner import MonteCarloRunner

    blocks = [yaml.safe_load(block) for block in _yaml_blocks(DOC_PATH.read_text())]
    complete = [
        block
        for block in blocks
        if isinstance(block, dict)
        and "scenario" in block
        and not (isinstance(block.get("outputs"), dict) and "breach" in block.get("outputs", {}))
    ]
    assert len(complete) == 1
    payload = complete[0]
    payload["base_config"] = str(Path("config/defaults.yml").resolve())
    path = tmp_path / "published-complete.yml"
    path.write_text(yaml.safe_dump(payload))
    scenario = load_scenario_from_path(path)
    history = load_price_history(Path("demo/demo_returns.csv"))
    base_config = _base_config()
    base_config["benchmarks"] = {"spx": "SPX"}
    base_config["data"]["risk_free_column"] = "RF"
    base_config["data"]["allow_risk_free_fallback"] = False
    runner = MonteCarloRunner(scenario, base_config=base_config, price_history=history)
    model = runner._build_price_model()
    assert isinstance(model, RegimeConditionedBootstrapModel)
    assert (
        model.regime_proxy_column
        == payload["scenario"]["return_model"]["regime"]["proxy_column"]
        == "SPX"
    )
    assert model._labels is not None and not model._labels.empty
    assert model._transition is not None and not model._transition.empty
    assert model._regime_buckets is not None
    strategies = runner._resolve_strategies()
    curated = payload["strategy_set"]["curated"]
    assert [item.name for item in strategies[: len(curated)]] == [item["name"] for item in curated]
    defaults = yaml.safe_load(Path(scenario.base_config).read_text(encoding="utf-8"))
    for strategy in strategies[: len(curated)]:
        merged = strategy.apply_to(defaults)
        assert isinstance(merged, dict)
    assert len(strategies) == len(curated) + payload["strategy_set"]["sampled"]["n_strategies"]
    process = runner._get_cost_process()
    assert process is not None
    from trend_analysis.monte_carlo.costs import LognormalCostDistribution

    for label, mean, sigma in [("calm", 6.0, 0.25), ("stress", 18.0, 0.35)]:
        distribution = process._regimes[label].distribution
        assert isinstance(distribution, LognormalCostDistribution)
        assert distribution.mean == mean
        assert distribution.sigma == sigma
    import numpy as np
    import pandas as pd

    sample = process.sample(
        regimes=["calm", "stress"],
        turnover=0.1,
        index=pd.RangeIndex(2),
        rng=np.random.default_rng(7),
    )
    assert sample.slippage_multiplier.tolist() == [1.0, 1.5]
    assert (sample.cost_bps > 0).all()
    np.testing.assert_allclose(
        sample.transaction_costs, 0.1 * sample.cost_bps / 10000 * sample.slippage_multiplier
    )
    assert scenario.folds == payload["scenario"]["folds"]
    assert runner._resolve_folds(history) == []
    assert scenario.outputs == payload["outputs"]


def test_published_example_scenario_runs_all_three_folds_on_demo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    import numpy as np

    from trend_analysis.monte_carlo.history import load_price_history
    from trend_analysis.monte_carlo.registry import load_scenario_from_path
    from trend_analysis.monte_carlo.results import count_failed_evaluations
    from trend_analysis.monte_carlo.runner import MonteCarloRunner
    from trend_analysis.monte_carlo.scenario import MonteCarloSettings
    from trend_analysis.perf.rolling_cache import get_cache

    root = Path(__file__).resolve().parents[2]
    scenario = load_scenario_from_path(root / "config/scenarios/example_scenario.yml")
    assert scenario.base_config == root / "config/defaults.yml"
    assert isinstance(scenario.monte_carlo, MonteCarloSettings)
    scenario.monte_carlo = replace(scenario.monte_carlo, n_paths=1, jobs=1)
    history = load_price_history(root / "demo/demo_returns.csv")
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path)
    runner = MonteCarloRunner(scenario, price_history=history)
    results = runner.run()

    assert runner.base_config["data"]["risk_free_column"] == "RF"
    assert not results.errors
    assert count_failed_evaluations(results) == 0
    assert sorted(results.results_frame["fold_id"]) == [1, 2, 3]
    assert np.isfinite(results.results_frame["cagr"]).all()
    folds = runner._resolve_folds(history)
    assert folds
    fold_one = folds[0]
    assert fold_one.calibration_observations is not None
    assert fold_one.calibration_observations >= 36
    summary = results.summary_frame
    assert "calibration_observations" in summary.columns
    summary_fold_one = int(summary.loc[summary["fold_id"] == 1, "calibration_observations"].iloc[0])
    assert summary_fold_one == fold_one.calibration_observations
    assert summary_fold_one >= 36


def _join_alias_to_results(alias: Any, results: Any) -> Any:
    left = alias.copy()
    right = results.copy()
    for frame in (left, right):
        if "fold_id" in frame.columns:
            frame["fold_id"] = (
                frame["fold_id"].astype("object").where(frame["fold_id"].notna(), None)
            )
    return left.merge(
        right,
        left_on=["strategy", "path", "fold_id"],
        right_on=["strategy", "path_id", "fold_id"],
        how="inner",
        validate="one_to_one",
    )


def _documented_path_summary_headers(text: str) -> list[str]:
    match = re.search(
        r"Seeded example header \(with scenario costs enabled\):\s*`([^`]+)`",
        text,
    )
    assert match is not None, "expected documented path_summary header in documentation"
    return [col.strip() for col in match.group(1).split(",") if col.strip()]


def test_published_path_export_example_matches_aggregation_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import pandas as pd

    from trend_analysis.monte_carlo.aggregator import (
        aggregate_monte_carlo_results,
        build_breach_frame,
        build_path_frame,
    )
    from trend_analysis.monte_carlo.export import (
        _supports_parquet,
        export_aggregation_results,
    )
    from trend_analysis.monte_carlo.history import load_price_history
    from trend_analysis.monte_carlo.registry import load_scenario_from_path
    from trend_analysis.monte_carlo.results import _failed_evaluation_mask
    from trend_analysis.monte_carlo.runner import MonteCarloRunner
    from trend_analysis.perf.rolling_cache import get_cache

    root = Path(__file__).resolve().parents[2]
    text = DOC_PATH.read_text(encoding="utf-8")
    documented_headers = _documented_path_summary_headers(text)
    payload = _path_export_example_payload(text)
    if "costs" not in payload:
        payload["costs"] = _canonical_standalone_costs(text)
    payload["base_config"] = str((root / "config/defaults.yml").resolve())
    scenario_path = tmp_path / "path-export-example.yml"
    scenario_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    scenario = load_scenario_from_path(scenario_path)
    outputs = payload["outputs"]
    breach_spec = outputs["breach"]
    breach_cfg = breach_spec["max_drawdown"]
    assert breach_cfg["direction"] == "upper"
    threshold = float(breach_cfg["threshold"])

    history = load_price_history(root / "demo/demo_returns.csv")
    monkeypatch.setattr(get_cache(), "cache_dir", tmp_path / "cache")
    bundle = tmp_path / "bundle"
    runner = MonteCarloRunner(scenario, price_history=history)
    monkeypatch.setattr(runner, "_resolve_output_dir", lambda _template: bundle)
    results = runner.run()

    results_frame = results.results_frame
    assert len(results_frame) == 2
    usable = results_frame[~_failed_evaluation_mask(results_frame)]
    assert len(usable) == 2
    assert usable.loc[usable["path_id"] == 0, "max_drawdown"].iloc[0] >= threshold
    assert usable.loc[usable["path_id"] == 1, "max_drawdown"].iloc[0] < threshold

    path_csv = bundle / "path_summary.csv"
    assert path_csv.exists()
    alias_a = bundle / "per_strategy_stats.csv"
    alias_b = bundle / "per_strategy_path.csv"
    path_frame = pd.read_csv(path_csv)
    alias_a_frame = pd.read_csv(alias_a)
    alias_b_frame = pd.read_csv(alias_b)
    assert (
        documented_headers
        == list(path_frame.columns)
        == list(alias_a_frame.columns)
        == list(alias_b_frame.columns)
    )
    pd.testing.assert_frame_equal(path_frame, alias_a_frame)
    pd.testing.assert_frame_equal(path_frame, alias_b_frame)
    if _supports_parquet():
        parquet_bundle = tmp_path / "parquet_bundle"
        aggregation = aggregate_monte_carlo_results(
            results_frame,
            quantiles=outputs.get("quantiles"),
            breach_spec=breach_spec,
        )
        export_aggregation_results(aggregation, parquet_bundle, formats=["parquet"])
        for alias_name in (
            "path_summary.parquet",
            "per_strategy_stats.parquet",
            "per_strategy_path.parquet",
        ):
            parquet_frame = pd.read_parquet(parquet_bundle / alias_name)
            assert list(parquet_frame.columns) == documented_headers
            assert parquet_frame["fold_id"].isna().all()

    exported_path = build_path_frame(results_frame)
    assert list(exported_path.columns) == documented_headers
    join = _join_alias_to_results(path_frame, results_frame)
    assert len(join) == len(results_frame) == len(path_frame)
    assert {"total_cost_drag_x", "total_cost_drag_y"} <= set(join.columns)
    assert np.isfinite(join["total_cost_drag_x"].to_numpy(dtype=float)).all()
    pd.testing.assert_series_equal(
        join["total_cost_drag_x"],
        join["total_cost_drag_y"],
        check_names=False,
        rtol=1e-12,
        atol=1e-12,
    )

    summary_quantiles = pd.read_csv(bundle / "summary_quantiles.csv")
    csv_blocks = re.findall(r"```csv\n(.*?)\n```", text, flags=re.DOTALL)
    assert csv_blocks, "expected summary_quantiles.csv example in documentation"
    documented_quantiles = pd.read_csv(pd.io.common.StringIO(csv_blocks[0]))
    assert list(documented_quantiles.columns) == list(summary_quantiles.columns)
    exported_max_dd = summary_quantiles.loc[
        summary_quantiles["metric"] == "max_drawdown", ["q01", "q50", "q99"]
    ].iloc[0]
    documented_max_dd = documented_quantiles.loc[
        documented_quantiles["metric"] == "max_drawdown", ["q01", "q50", "q99"]
    ].iloc[0]
    pd.testing.assert_series_equal(
        documented_max_dd, exported_max_dd, rtol=1e-5, atol=1e-6, check_names=False
    )
    q50 = float(exported_max_dd["q50"])
    assert min(usable["max_drawdown"]) <= q50 <= max(usable["max_drawdown"])

    breach_frame = pd.read_csv(bundle / "breach_probabilities.csv")
    breach_row = breach_frame.loc[breach_frame["metric"] == "max_drawdown"].iloc[0]
    assert breach_row["direction"] == "upper"
    assert breach_row["threshold"] == pytest.approx(threshold)
    assert breach_row["paths"] == 2
    assert breach_row["breach_probability"] == pytest.approx(0.5)

    exact_frame = build_path_frame(
        pd.DataFrame(
            [
                {"strategy": "S", "path_id": 0, "fold_id": None, "max_drawdown": threshold},
                {"strategy": "S", "path_id": 1, "fold_id": None, "max_drawdown": threshold},
            ]
        )
    )
    exact_prob = build_breach_frame(
        exact_frame,
        {"max_drawdown": {"threshold": threshold, "direction": "upper"}},
    ).iloc[0]["breach_probability"]
    assert exact_prob == pytest.approx(1.0)

    # Asymmetric around the threshold: a lower-tail comparison would give 0.5.
    asymmetric_frame = build_path_frame(
        pd.DataFrame(
            [
                {"strategy": "S", "path_id": path_id, "fold_id": None, "max_drawdown": value}
                for path_id, value in enumerate([0.04, 0.05, 0.06, 0.07])
            ]
        )
    )
    asymmetric_prob = build_breach_frame(
        asymmetric_frame,
        {"max_drawdown": {"threshold": 0.05, "direction": "upper"}},
    ).iloc[0]["breach_probability"]
    assert asymmetric_prob == pytest.approx(0.75)

    failed_results = pd.concat(
        [
            results_frame,
            pd.DataFrame(
                [
                    {
                        "fold_id": None,
                        "path_id": 99,
                        "strategy": results_frame["strategy"].iloc[0],
                        "reason_code": "PIPELINE_NO_FUNDS_SELECTED",
                        "max_drawdown": 999.0,
                        "total_cost_drag": 0.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    failed_breach = build_breach_frame(
        build_path_frame(failed_results),
        {"max_drawdown": {"threshold": threshold, "direction": "upper"}},
    ).iloc[0]
    assert failed_breach["paths"] == 2
    assert failed_breach["breach_probability"] == pytest.approx(0.5)
