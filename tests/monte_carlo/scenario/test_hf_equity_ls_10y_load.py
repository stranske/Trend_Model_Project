from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import yaml

from trend_analysis.monte_carlo.history import load_price_history
from trend_analysis.monte_carlo.registry import load_scenario
from trend_analysis.monte_carlo.results import RESULT_BASE_COLUMNS
from trend_analysis.monte_carlo.runner import MonteCarloRunner
from trend_analysis.monte_carlo.scenario import MonteCarloSettings

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_hf_equity_ls_10y_loads_with_canonical_costs_shape() -> None:
    scenario = load_scenario("hf_equity_ls_10y")

    assert scenario.costs is not None
    assert isinstance(scenario.costs, Mapping)
    assert scenario.costs.get("kind") == "regime_stochastic"
    assert scenario.costs.get("default_regime") == "calm"

    calm = scenario.costs.get("calm")
    stress = scenario.costs.get("stress")
    assert isinstance(calm, Mapping)
    assert isinstance(stress, Mapping)

    calm_trade_cost = calm.get("trade_cost_bps")
    stress_trade_cost = stress.get("trade_cost_bps")
    assert isinstance(calm_trade_cost, Mapping)
    assert isinstance(stress_trade_cost, Mapping)
    assert calm_trade_cost.get("kind") == "lognormal"
    assert calm_trade_cost.get("mean") == 6
    assert calm_trade_cost.get("sigma") == 0.25
    assert stress_trade_cost.get("kind") == "lognormal"
    assert stress_trade_cost.get("mean") == 18
    assert stress_trade_cost.get("sigma") == 0.35
    assert stress.get("slippage_multiplier") == 1.5


def test_hf_equity_ls_10y_bounded_run_succeeds_end_to_end() -> None:
    scenario = load_scenario("hf_equity_ls_10y")
    settings = scenario.monte_carlo
    assert isinstance(settings, MonteCarloSettings)

    n_paths = 2
    scenario.monte_carlo = MonteCarloSettings(
        mode=settings.mode,
        n_paths=n_paths,
        horizon_years=2,
        frequency=settings.frequency,
        seed=settings.seed,
        jobs=1,
    )

    price_history = load_price_history(REPO_ROOT / "demo" / "demo_returns.csv")
    base_config = yaml.safe_load(Path(scenario.base_config).read_text(encoding="utf-8"))
    assert isinstance(base_config, dict)
    base_config["data"]["risk_free_column"] = "RF"

    runner = MonteCarloRunner(
        scenario,
        base_config=base_config,
        price_history=price_history,
    )
    strategies = runner._resolve_strategies()
    results = runner.run(jobs=1)

    assert results.errors == []
    assert len(results.results_frame) == len(strategies) * n_paths
    expected_pairs = {
        (path_id, strategy.name) for path_id in range(n_paths) for strategy in strategies
    }
    actual_pairs = set(
        zip(
            results.results_frame["path_id"].tolist(),
            results.results_frame["strategy"].tolist(),
            strict=True,
        )
    )
    assert actual_pairs == expected_pairs

    metric_columns = [
        column for column in results.results_frame.columns if column not in RESULT_BASE_COLUMNS
    ]
    assert metric_columns
    assert np.isfinite(results.results_frame[metric_columns].to_numpy(dtype=float)).all()

    assert results.metadata is not None
    nav_paths = results.metadata.get("nav_paths")
    assert isinstance(nav_paths, pd.DataFrame)
    assert not nav_paths.empty
    assert nav_paths.shape[1] == n_paths
    assert np.isfinite(nav_paths.to_numpy(dtype=float)).all()
