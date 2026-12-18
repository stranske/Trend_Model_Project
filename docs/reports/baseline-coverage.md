# Baseline coverage manifest

- Input parameters: **171**
- Exercised by a scenario: **14** (8.2%)
- Observed read at runtime: **67**

## Priority parameters

- [x] `vol_adjust.target_vol`
- [x] `vol_adjust.enabled`
- [x] `portfolio.constraints.max_weight`
- [x] `portfolio.rank.n`
- [x] `portfolio.cost_model.per_trade_bps`
- [x] `portfolio.max_turnover`
- [x] `portfolio.weighting.name`
- [x] `portfolio.robustness.shrinkage.enabled`
- [x] `regime.enabled`
- [x] `metrics.rf_rate_annual`
- [x] `portfolio.constraints.long_only`

## Scenario dispositions

- `vol_target_up`: report-only, direction=increase, evaluation=default (config-selected)
- `max_weight_down`: enforced, direction=decrease, evaluation=default (config-selected)
- `rank_n_down`: enforced, direction=decrease, evaluation=default (config-selected)
- `cost_up`: enforced, direction=decrease_or_equal, evaluation=default (config-selected)
- `rf_up`: enforced, direction=decrease, evaluation=default (config-selected)
- `long_only_off`: report-only, direction=increase_or_equal, evaluation=default (config-selected)
- `weighting_risk_parity`: enforced, direction=change, evaluation=default (config-selected)
- `turnover_cap_down`: enforced, direction=decrease, evaluation=single_period
