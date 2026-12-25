# Configuration Reference

This document describes the configuration options for the Trend Model Project.

## Configuration Files

### File Locations

| File | Purpose |
|------|---------|
| `config/defaults.yml` | Default values (fallback) |
| `config/demo.yml` | Demo/test configuration |
| `config/presets/*.yml` | Risk profile presets |
| `config/universe/*.yml` | Universe definitions |

### Loading Priority

1. Command-line argument: `-c path/to/config.yml`
2. Environment variable: `TREND_CFG=path/to/config.yml`
3. Default: `config/defaults.yml`

## Minimal configuration layers

Two lightweight schemas validate configuration long before the full analysis
model is constructed:

- `trend.config_schema.CoreConfig` is a stdlib-only contract used by the CLI
  and Streamlit app to fail fast on missing CSV inputs, invalid frequencies, or
  obviously broken cost settings. It resolves data paths relative to the config
  file, normalises them to absolute paths, and defaults the canonical
  `cost_model` fields when explicit values are not provided.
- `trend_analysis.config.model.TrendConfig` is a pared-down Pydantic model
  enforced at runtime. It re-validates the same data/portfolio knobs while also
  covering runtime-only options such as calendars, risk targets, and turnover
  controls.

### How the layers map into the full config

| Concern | CoreConfig behaviour | TrendConfig behaviour |
| --- | --- | --- |
| Data paths | Resolves `csv_path`, `universe_membership_path`, and `managers_glob` relative to the config file or project root; rejects missing files | Accepts the normalised values from `CoreConfig.to_payload()` and re-validates they point to real files or matching globs using the same base path |
| Frequency | Normalises to upper-case strings and restricts values to `D`, `W`, `M`, `ME` | Enforces the same allowed set (with `ME` preserved) |
| Costs | Fills canonical `cost_model` defaults so the payload is always explicit | Reads the explicit values and keeps them non-negative during model validation |
| Data source selection | Accepts either `csv_path` or `managers_glob` (or both) but requires at least one | Same contract; rejects empty inputs after `CoreConfig` has already normalised them |
| Risk controls | Not present; only used later in the pipeline | Validates `vol_adjust` and other runtime-only knobs |

### Invariants to keep aligned

- `data.csv_path` or `data.managers_glob` **must** point to existing files when
  resolved relative to the config location; both schemas reject missing
  matches.
- `data.date_column` and `data.frequency` are normalised to non-empty strings
  with the same allowed frequency values (`D`, `W`, `M`, `ME`).
- `data.universe_membership_path`, when provided, is resolved to an existing
  file in both layers.
- `portfolio.cost_model.per_trade_bps` and
  `portfolio.cost_model.half_spread_bps` remain non-negative and must
  round-trip unchanged through `CoreConfig.to_payload()` into `TrendConfig`.
  These are turnover-based levers charged only by the multi-period engine;
  use `run.monthly_cost` for flat single-period cost modeling.
- `run.monthly_cost` is a flat decimal per-period fee. It is subtracted from
  every fund return before statistics are calculated and is not scaled by
  turnover or exposure.
- Relative paths must resolve to the same absolute targets in both layers when
  the same `base_path` is supplied.

### Intentional differences

- `TrendConfig` requires runtime controls that the minimal core layer ignores
  (for example `portfolio.rebalance_calendar`, turnover caps, and
  `vol_adjust` settings). Changes to those fields do not affect the core
  contract.
- Risk-free column, missing-data policies, and other data-cleaning fields are
  only enforced in `TrendConfig`; the core schema leaves them unchecked so the
  CLI/UI stays lean.
- `TrendConfig` forbids glob characters in `data.csv_path` while
  `data.managers_glob` explicitly accepts globs; `CoreConfig` mirrors the same
  behaviour but reports errors using stdlib helpers instead of Pydantic.

## Configuration Sections

### Data Section

```yaml
data:
  csv_path: demo/demo_returns.csv
  date_column: Date
  columns: null  # null = all columns except date
  missing_policy: drop  # drop, ffill, zero
  missing_limit: 3  # max consecutive fills
```

### Portfolio Section

```yaml
portfolio:
  top_n: 8                    # Number of assets to select
  lookback: 12                # Months for trend calculation
  rebalance_frequency: M      # M=monthly, Q=quarterly
  weighting:
    name: equal               # equal, score_prop, score_prop_bayes, risk_parity, hrp
    params: {}
  ci_level: 0.0               # Reporting-only confidence interval level (0 disables)
  
  # Selection options
  selection:
    mode: rank                # all, random, manual, rank
    score_by: Sharpe          # Sharpe, AnnualReturn, blended
```

### Risk Section

```yaml
risk:
  vol_target: 0.10            # Target volatility (10%)
  max_position: 0.25          # Max 25% per position
  min_position: 0.02          # Min 2% per position
```

### Export Section

```yaml
export:
  directory: outputs          # Output directory
  filename: analysis          # Output filename/prefix
  formats: [xlsx, csv, json]
  include_raw_metrics: true   # Include detailed metrics
```

Flat metrics exports (CSV/JSON/TXT and the Excel ``metrics`` sheet) include a
leading identifier column: the metrics frame index name when set (for example
``fund``), otherwise ``name``. Portfolio aggregate rows use ``equal_weight`` and
``user_weight`` in that column when those stats are present in the run details.

### Run Section

```yaml
run:
  monthly_cost: 0.0            # flat decimal per-period fee, e.g. 0.001 = 10 bps
  jobs: -1                     # parallel worker count
```

### Walk-Forward Section

```yaml
walk_forward:
  train: 36                   # In-sample months
  test: 12                    # Out-of-sample months
  step: 6                     # Step size
```

## Preset Configurations

Pre-built risk profiles in `config/presets/`:

| Preset | Description |
|--------|-------------|
| `conservative.yml` | Lower risk, stable returns |
| `balanced.yml` | Moderate risk/return |
| `aggressive.yml` | Higher risk, growth focus |
| `cash_constrained.yml` | Limited cash allocation |

### Using Presets

```bash
PYTHONPATH="./src" python -m trend.cli run -c config/presets/balanced.yml
```

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `TREND_CFG` | Default config file path |
| `PYTHONPATH` | Add `./src` for module imports |

## See Also

- [ConfigMap.md](ConfigMap.md) - Complete config file inventory
- [PresetStrategies.md](PresetStrategies.md) - Preset details
- [UserGuide.md](UserGuide.md) - User documentation
