# Trend Model CLI Quickstart

This guide defines the supported command surface after installation (for example
via `pip install -e .`). The supported entry point is `trend`.

## Prerequisites

1. Create and activate a virtual environment (optional but recommended).
2. Install the project in editable mode so the console scripts are available:

   ```bash
   pip install -e .[app]
   ```

   The optional `app` extra pulls in Streamlit for `trend app`.

3. Generate the demo dataset that the sample configuration relies on:

   ```bash
   python scripts/generate_demo.py
   ```

   This writes `demo/demo_returns.csv`, which the sample configuration file
   references.

## Supported surface

| Command | Supported purpose | Current state |
| --- | --- | --- |
| `trend run` | Execute an analysis from a YAML config or a Streamlit JSON export. | Supported |
| `trend report` | Generate report artefacts from a configuration. | Supported |
| `trend quick-report` | Build a compact report from existing run artefacts. | Supported |
| `trend app` | Launch the Streamlit application. | Supported |
| `trend check` | Print environment and dependency diagnostics. | Supported |
| `trend mc` | List, validate, run, and render Monte Carlo scenarios and bundles. | Supported. |

New scenario instructions use the canonical `trend mc` command tree.

## Retired root utility commands

The uninstalled root utility and its `cv` and Markdown-tearsheet commands have
been removed. They were isolated compatibility surfaces with no active callers.
Use `trend run` for supported analysis execution and `trend report` or `trend
quick-report` for supported report artefacts; no replacement command is
provided for the retired standalone cross-validation utility.

## Launching the Streamlit UI (`trend app`)

Run the supported command to launch the Streamlit interface:

```bash
trend app
```

The command proxies directly to `streamlit run streamlit_app/app.py`, so any
arguments you provide are forwarded to Streamlit itself. For example, to launch
headless on a specific port:

```bash
trend app --server.headless true --server.port 8502
```

## Running analyses headlessly (`trend run`)

The `trend run` command executes the full volatility-adjusted trend pipeline
using a YAML configuration file such as `config/demo.yml` (multi-period) or
`config/single_period.yml` (single-period). The repository also ships a TOML
reference file at `config/trend.toml` for programmatic spec loading
(`trend.spec.load_run_spec_from_file`), whereas the `trend` CLI consumes YAML
configs and Streamlit JSON exports.

If you pass a Streamlit JSON export instead of YAML, the `run` command will
auto-detect it and replay the UI settings using the same mapping logic as the
app.

Generate the demo dataset first (see the prerequisites above), then invoke the
command:

```bash
trend run -c config/demo.yml
```

Use `trend report` when you need an HTML report or summary artefacts. It accepts
`--output` for the HTML path, `--out` for the artefact directory, and
`--formats` for the emitted artefact formats.

Example:

```bash
trend report -c config/demo.yml \
  --output reports/cli_demo.html \
  --out reports/artefacts \
  --formats csv json xlsx
```

### PDF export

Pass `--pdf` to `trend report` to render a PDF alongside the HTML report. This requires the
`fpdf2` dependency (install with `pip install "fpdf2>=2.7"`). When enabled, the
command writes `<output>.pdf` next to the HTML file.

### Configuration tips

* Relative paths inside the configuration are resolved relative to the config
  file, so `config/demo.yml` can reference `../demo/demo_returns.csv` without an
  absolute path.
* For single-period evaluation, pass `config/single_period.yml` to `trend run`
  or `trend report`. The TOML reference file `config/trend.toml` mirrors the
  same schema for programmatic spec loading (`trend.spec.load_run_spec_from_file`).
* The `seed` parameter ensures deterministic behaviour. Adjust it or pass
  `--seed` on the command line to override per run.

---

For advanced usage—including multi-period backtesting and custom selector or
weighting logic—refer to the broader documentation under `docs/` and the
configuration schema in `config/defaults.yml`.

---

## Replaying Streamlit JSON runs

Use `trend run` with the JSON file exported from the Streamlit Model page.
The CLI auto-detects the JSON format and applies the same UI mapping and data
contract checks.

Historical compatibility aliases are removal-bound; use `trend run` for all
new replay instructions.

## Monte Carlo Commands

Use `trend mc` for scenario discovery, validation, simulation, and chart
exports. Scenario authoring and output interpretation stay in
`docs/phase-3/MonteCarlo.md`.

### List Scenarios (`trend mc list`)

List registered scenarios from the default registry.

```bash
trend mc list
```

Filter by tags with `--tags`. The option accepts comma-separated values and can
be repeated. Use `--format json` when another tool should consume the registry
listing; the default format is `table`. Use `--registry PATH` to point at a
custom scenario registry.

```bash
trend mc list --tags hedge_fund --format json
trend mc list --tags hedge_fund,example \
  --registry config/scenarios/monte_carlo/index.yml
```

### Validate Scenarios (`trend mc validate`)

Validate all registered scenarios:

```bash
trend mc validate
```

Pass a scenario name or a config path to validate a single scenario. Use
`--tags` to validate a subset of registered scenarios and `--registry PATH` to
override the registry location. If `--tags` matches no registered scenarios,
validate exits with a non-zero status and an error message.

```bash
trend mc validate config/scenarios/monte_carlo/cost_regime_example.yml
trend mc validate cost_regime_example \
  --registry config/scenarios/monte_carlo/index.yml
```

### Run Scenarios (`trend mc run`)

Run a scenario by name or config path with `--scenario`, and optionally choose
the output bundle directory with `--out`. Non-dry-run `trend mc run` requires a
CSV/Parquet price or returns input via `--data` (for example
`--data demo/demo_returns.csv`) unless the scenario or its `base_config`
configures `data.csv_path`; `--dry-run` validates without loading price history.

```bash
trend mc run --scenario cost_regime_example --data demo/demo_returns.csv --out outputs/mc_run_1
```

Runtime overrides include `--data` to supply or override the CSV/Parquet input,
`--formats` for output formats (`csv`, `json`, `parquet`; comma-separated or
repeatable), `--n-paths`, `--jobs`, `--seed`, `--dry-run`, `--no-progress`, and
`--registry`.

`mc run` writes a flat bundle into the output directory. The CLI-managed bundle
contains `manifest.json`, `results.<fmt>`, and `summary.<fmt>` files at the root;
the manifest's `outputs.files` map indexes those CLI exports. Scenario-configured
runner exports may also write optional root-level diagnostics, pooled/cross-fold
summaries, aggregation files such as `path_summary.<fmt>` and
`summary_quantiles.<fmt>`, and `nav_paths.parquet` or
`nav_paths_fold_<id>.parquet`. No separate frozen scenario YAML file is produced.

```bash
trend mc run --scenario cost_regime_example --data demo/demo_returns.csv \
  --n-paths 500 --jobs 4 --seed 123
trend mc run --scenario cost_regime_example \
  --dry-run --n-paths 10
```

### Export Charts (`trend mc viz`)

Render chart artifacts from an existing Monte Carlo bundle. `--bundle` points
to the bundle directory and `--out` points to the export directory.

```bash
trend mc viz \
  --bundle outputs/mc_run_1 \
  --out outputs/mc_run_1_exports \
  --charts fan,path_dist,risk_return \
  --html --json --png
```

`--charts` is comma-separated and defaults to `fan,path_dist,risk_return`.
Choose at least one export format with `--html`, `--json`, or `--png`; PNG
export requires a working Kaleido installation.

For scenario authoring and output interpretation, see
`docs/phase-3/MonteCarlo.md`.
