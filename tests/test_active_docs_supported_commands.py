from __future__ import annotations

import re
from pathlib import Path

ACTIVE_DOCS = (
    Path("README.md"),
    Path("Agents.md"),
    Path("DOCKER_QUICKSTART.md"),
    *Path("docs").rglob("*.md"),
)
# Audit records preserve historical names as evidence and are not usage guides.
EXCLUDED_DOC_ROOTS = (Path("docs/archive"), Path("docs/audits"), Path("docs/keepalive"))
# Split ``trend_analysis/`` literals below so this file does not self-match the
# legacy-surface scanner while still asserting retired runner names.
REMOVED_RUNNERS = (
    "trend_analysis." + "run_analysis",
    "trend_analysis." + "run_multi_analysis",
)
CURRENT_WEIGHTING_GUIDES = (
    Path("docs/config.md"),
    Path("docs/UserGuide.md"),
    Path("docs/phase-2/Agents.md"),
    Path("docs/phase-3/MonteCarlo.md"),
)
CURRENT_SIGNAL_GUIDES = (Path("docs/TrendSignalSettings.md"),)


def _active_doc_texts() -> list[tuple[Path, str]]:
    return [
        (path, path.read_text(encoding="utf-8"))
        for path in ACTIVE_DOCS
        if path.exists() and not any(path.is_relative_to(root) for root in EXCLUDED_DOC_ROOTS)
    ]


def test_active_docs_do_not_reference_removed_runners() -> None:
    offenders: list[str] = []
    for path in ACTIVE_DOCS:
        if not path.exists() or any(path.is_relative_to(root) for root in EXCLUDED_DOC_ROOTS):
            continue
        text = path.read_text(encoding="utf-8")
        for runner in REMOVED_RUNNERS:
            if runner in text:
                offenders.append(f"{path}: {runner}")

    assert not offenders, "Active documentation references removed runner modules:\n" + "\n".join(
        offenders
    )


def test_active_docs_do_not_describe_removed_runner_symbols() -> None:
    semantic_tokens = ("pipeline._run_" + "analysis(", "run_" + "analysis.py")
    offenders = [
        f"{path}: {token}"
        for path, text in _active_doc_texts()
        for token in semantic_tokens
        if token in text
    ]

    assert not offenders, "Active documentation describes removed runner symbols:\n" + "\n".join(
        offenders
    )


def test_active_docs_do_not_advertise_removed_executable_aliases() -> None:
    retired_executable = "trend-" + "model"
    command_pattern = re.compile(rf"(?m)^\s*(?:\$\s*)?{re.escape(retired_executable)}(?:\s|$)")
    offenders = [str(path) for path, text in _active_doc_texts() if command_pattern.search(text)]

    assert (
        not offenders
    ), "Active documentation advertises a retired executable alias:\n" + "\n".join(offenders)


def test_streamlit_page_index_matches_current_pages() -> None:
    index_text = Path("docs/INDEX.md").read_text(encoding="utf-8")
    section = index_text.split("**`streamlit_app/` folder:**", maxsplit=1)[1].split(
        "**`tests/` folder:**", maxsplit=1
    )[0]
    documented = set(re.findall(r"`([1-9][^`]+\.py)`", section))
    actual = {path.name for path in Path("streamlit_app/pages").glob("*.py")}

    assert documented == actual


def test_current_guides_use_canonical_weighting_shape() -> None:
    forbidden = (
        "weighting_" + "scheme:",
        "portfolio.weighting." + "method",
        "weighting:\n    " + "method:",
        "weighting: " + "equal",
    )
    offenders = [
        f"{path}: {token}"
        for path in CURRENT_WEIGHTING_GUIDES
        for token in forbidden
        if token in path.read_text(encoding="utf-8")
    ]

    assert not offenders, "Current guides use removed weighting shapes:\n" + "\n".join(offenders)


def test_current_guides_use_canonical_signal_shape() -> None:
    forbidden = (
        "trend_" + "window",
        "trend_" + "lag",
        "trend_" + "min_periods",
        "trend_" + "zscore",
        "trend_" + "vol_adjust",
        "trend_" + "vol_target",
        "signals:\n  " + "trend:",
    )
    offenders = [
        f"{path}: {token}"
        for path in CURRENT_SIGNAL_GUIDES
        for token in forbidden
        if token in path.read_text(encoding="utf-8")
    ]

    assert not offenders, "Current guides use removed signal shapes:\n" + "\n".join(offenders)


def test_api_md_python_snippets_execute(tmp_path, monkeypatch) -> None:
    """Execute the published examples, including actual pipeline and exporters."""
    import shutil

    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    doc = root / "docs/api.md"
    assert doc.relative_to(root) in {path for path, _ in _active_doc_texts()}
    blocks = re.findall(r"```python\n(.*?)```", doc.read_text(encoding="utf-8"), re.DOTALL)
    assert len(blocks) == 4, "Every Python API example must be exercised"
    for relative in ("config/demo.yml", "demo/demo_returns.csv"):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, destination)
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__api_docs_example__"}
    for index, block in enumerate(blocks):
        exec(compile(block, f"{doc}:python-block-{index + 1}", "exec"), namespace)
    results = namespace["results"]
    assert isinstance(results, pd.DataFrame) and not results.empty
    numeric = results.select_dtypes(include="number")
    assert {"cagr", "vol", "sharpe", "max_drawdown"} <= set(numeric.columns)
    # Average correlations are undefined when not requested by this demo config.
    required = numeric.drop(columns=["is_avg_corr", "os_avg_corr"], errors="ignore")
    assert np.isfinite(required.to_numpy()).all()
    for name in ("sharpe", "max_dd", "annualized"):
        assert np.isfinite(namespace[name]), name
    for name in ("output.xlsx", "output_metrics.csv", "output_metrics.json"):
        artifact = tmp_path / name
        assert artifact.is_file() and artifact.stat().st_size > 0
    assert not pd.read_csv(tmp_path / "output_metrics.csv").empty
    assert not pd.read_json(tmp_path / "output_metrics.json").empty


def _extract_mc_run_shell_commands(doc_path: Path) -> list[str]:
    blocks = re.findall(r"```bash\n(.*?)```", doc_path.read_text(encoding="utf-8"), re.DOTALL)
    commands: list[str] = []
    for block in blocks:
        joined = re.sub(r"\\\n\s*", " ", block)
        for raw_line in joined.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("trend mc run "):
                commands.append(line)
    return commands


def test_documented_mc_run_shell_commands_execute(tmp_path, monkeypatch, capsys) -> None:
    """Every published ``trend mc run`` command executes and docs agree on ``--data``."""
    import json
    import shlex
    import shutil

    from trend import cli

    root = Path(__file__).resolve().parents[1]
    docs = (root / "docs" / "CLI.md", root / "docs" / "phase-3" / "MonteCarlo.md")
    expected_requirement = (
        "Non-dry-run `trend mc run` requires a CSV/Parquet price or returns input via "
        "`--data` (for example `--data demo/demo_returns.csv`) unless the scenario or "
        "its `base_config` configures `data.csv_path`; `--dry-run` validates without "
        "loading price history."
    )
    for doc in docs:
        normalized_text = " ".join(doc.read_text(encoding="utf-8").split())
        assert (
            expected_requirement in normalized_text
        ), f"{doc} does not match the canonical --data requirement text"

    all_commands: list[tuple[Path, str]] = []
    for doc in docs:
        doc_commands = _extract_mc_run_shell_commands(doc)
        assert doc_commands, f"Expected at least one 'trend mc run' command in {doc}"
        all_commands.extend((doc, cmd) for cmd in doc_commands)

    demo_dst = tmp_path / "demo" / "demo_returns.csv"
    demo_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "demo" / "demo_returns.csv", demo_dst)
    monkeypatch.chdir(tmp_path)

    for index, (doc, command) in enumerate(all_commands):
        tokens = shlex.split(command)
        assert tokens[:3] == ["trend", "mc", "run"], f"{doc}: unexpected command {command!r}"
        argv = list(tokens[1:])
        out_dir: Path | None = None
        if "--dry-run" not in argv:
            out_dir = tmp_path / f"mc_doc_out_{index}"
            argv.extend(["--n-paths", "3", "--out", str(out_dir)])
        rc = cli.main(argv)
        captured = capsys.readouterr()
        assert rc == 0, f"{doc}: command failed ({command!r}):\n{captured.err}"
        if out_dir is not None:
            for artifact in ("manifest.json", "results.csv", "summary.csv"):
                assert (out_dir / artifact).is_file(), f"{doc}: missing {artifact} for {command!r}"
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            assert manifest["results"]["errors"] == 0, f"{doc}: errors in manifest for {command!r}"


def _deep_merge_mappings(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    import copy

    merged = copy.deepcopy(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge_mappings(existing, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _extract_readme_configuration_yaml(readme_path: Path) -> dict[str, object]:
    import yaml

    text = readme_path.read_text(encoding="utf-8")
    section_match = re.search(
        r"^## Configuration\s*$(.*?)(?=^##\s|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert section_match is not None, "README.md is missing the '## Configuration' section"
    yaml_match = re.search(r"```yaml\n(.*?)```", section_match.group(1), flags=re.DOTALL)
    assert yaml_match is not None, "README.md '## Configuration' is missing a ```yaml block"
    parsed = yaml.safe_load(yaml_match.group(1))
    assert isinstance(parsed, dict), "README.md Configuration YAML block must parse to a mapping"
    return parsed


def test_readme_configuration_block_loads_and_runs() -> None:
    """Validate and execute the literal README.md Configuration YAML overlay."""
    import copy
    import math

    import yaml

    from trend_analysis import pipeline
    from trend_analysis.config.models import load_config
    from trend_analysis.config_contract import resolve_portfolio_weighting_name

    root = Path(__file__).resolve().parents[1]
    readme_cfg = _extract_readme_configuration_yaml(root / "README.md")
    demo_cfg = yaml.safe_load((root / "config/demo.yml").read_text(encoding="utf-8"))
    assert isinstance(demo_cfg, dict)

    merged = _deep_merge_mappings(demo_cfg, readme_cfg)
    loaded = load_config(merged)

    portfolio_overlay = readme_cfg["portfolio"]
    assert isinstance(portfolio_overlay, dict)
    rank_overlay = portfolio_overlay["rank"]
    weighting_overlay = portfolio_overlay["weighting"]
    assert isinstance(rank_overlay, dict) and isinstance(weighting_overlay, dict)
    assert rank_overlay.get("inclusion_approach") == "top_n"
    documented_n = rank_overlay["n"]
    documented_weighting = weighting_overlay["name"]
    assert isinstance(documented_n, int) and documented_n > 0
    assert isinstance(documented_weighting, str) and documented_weighting != "equal"
    assert (
        Path(str(loaded.data["csv_path"])).resolve() == (root / "demo/demo_returns.csv").resolve()
    )
    assert loaded.portfolio.get("custom_weights") is None
    assert resolve_portfolio_weighting_name(loaded.portfolio) == documented_weighting

    result = pipeline.run_full(loaded)
    assert result.diagnostic is None, f"Pipeline aborted: {result.diagnostic}"
    assert isinstance(result.value, dict)
    selected_funds = result.value["selected_funds"]
    assert len(selected_funds) == documented_n
    assert result.value.get("weight_engine_fallback") is None

    equal_raw = copy.deepcopy(merged)
    equal_portfolio = equal_raw["portfolio"]
    assert isinstance(equal_portfolio, dict)
    equal_portfolio["weighting"] = {"name": "equal"}
    equal_cfg = load_config(equal_raw)
    assert resolve_portfolio_weighting_name(equal_cfg.portfolio) == "equal"

    equal_result = pipeline.run_full(equal_cfg)
    assert equal_result.diagnostic is None, f"Equal control aborted: {equal_result.diagnostic}"
    assert isinstance(equal_result.value, dict)
    assert equal_result.value["selected_funds"] == selected_funds

    readme_weights = result.value["fund_weights"]
    equal_weights = equal_result.value["fund_weights"]
    assert set(readme_weights) == set(selected_funds)
    assert set(equal_weights) == set(selected_funds)
    assert math.isclose(sum(readme_weights.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert all(
        math.isclose(weight, 1.0 / documented_n, rel_tol=1e-6, abs_tol=1e-6)
        for weight in equal_weights.values()
    )
    assert any(
        not math.isclose(readme_weights[fund], equal_weights[fund], rel_tol=1e-4, abs_tol=1e-4)
        for fund in selected_funds
    ), "Documented non-default weighting must differ from equal-weight control"
    assert len({round(weight, 6) for weight in readme_weights.values()}) > 1


def test_readme_configuration_block_overlays_defaults() -> None:
    """Verify the literal README.md Configuration YAML overlays config/defaults.yml."""
    import yaml

    from trend_analysis.config.models import load_config
    from trend_analysis.config_contract import resolve_portfolio_weighting_name

    root = Path(__file__).resolve().parents[1]
    readme_cfg = _extract_readme_configuration_yaml(root / "README.md")
    defaults_cfg = yaml.safe_load((root / "config/defaults.yml").read_text(encoding="utf-8"))
    assert isinstance(defaults_cfg, dict)

    merged = _deep_merge_mappings(defaults_cfg, readme_cfg)
    loaded = load_config(merged)

    portfolio_overlay = readme_cfg["portfolio"]
    assert isinstance(portfolio_overlay, dict)
    rank_overlay = portfolio_overlay["rank"]
    weighting_overlay = portfolio_overlay["weighting"]
    assert isinstance(rank_overlay, dict) and isinstance(weighting_overlay, dict)

    assert (
        Path(str(loaded.data["csv_path"])).resolve() == (root / "demo/demo_returns.csv").resolve()
    )
    assert loaded.portfolio["rank"]["inclusion_approach"] == "top_n"
    assert loaded.portfolio["rank"]["n"] == rank_overlay["n"]
    assert resolve_portfolio_weighting_name(loaded.portfolio) == weighting_overlay["name"]


def _extract_section_bash_commands(doc_path: Path, heading_pattern: str) -> list[str]:
    lines = doc_path.read_text(encoding="utf-8").splitlines()
    level = len(heading_pattern) - len(heading_pattern.lstrip("#"))
    heading_re = re.compile(rf"^{heading_pattern}\s*$")
    stop_re = re.compile(rf"^#{{1,{level}}}\s" if level > 0 else r"^##\s")

    in_section = False
    in_fence = False
    in_bash = False
    current_block: list[str] = []
    blocks: list[str] = []

    for line in lines:
        if not in_section:
            if heading_re.match(line):
                in_section = True
            continue

        stripped = line.strip()
        if not in_fence and stop_re.match(line):
            break
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                in_bash = stripped in {"```bash", "```sh", "```shell"}
                current_block = []
            else:
                if in_bash:
                    blocks.append("\n".join(current_block))
                in_fence = False
                in_bash = False
                current_block = []
            continue
        if in_bash:
            current_block.append(line)

    assert in_section, f"{doc_path} is missing section matching {heading_pattern!r}"
    commands: list[str] = []
    for block in blocks:
        joined = re.sub(r"\\\n\s*", " ", block)
        for raw_line in joined.splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#"):
                commands.append(line)
    return commands


def _parse_trend_cli_invocation(command: str) -> tuple[dict[str, str], list[str]] | None:
    import shlex

    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    env_vars: dict[str, str] = {}
    while tokens and tokens[0] in {"$", "env"}:
        tokens = tokens[1:]
    while tokens and "=" in tokens[0] and not tokens[0].startswith("-"):
        key, value = tokens[0].split("=", maxsplit=1)
        env_vars[key] = value
        tokens = tokens[1:]
    if not tokens:
        return None
    if Path(tokens[0]).name == "trend":
        return env_vars, tokens[1:]
    if (
        len(tokens) >= 4
        and Path(tokens[0]).name in {"python", "python3"}
        and tokens[1] == "-m"
        and tokens[2] == "trend.cli"
    ):
        return env_vars, tokens[3:]
    return None


def _parse_trend_cli_argv(command: str) -> list[str] | None:
    parsed = _parse_trend_cli_invocation(command)
    return parsed[1] if parsed is not None else None


def _extract_cli_option(argv: list[str], flags: tuple[str, ...]) -> str | None:
    for index, token in enumerate(argv[1:], start=1):
        if token in flags:
            return argv[index + 1] if index + 1 < len(argv) else ""
        for flag in flags:
            if flag.startswith("--") and token.startswith(f"{flag}="):
                return token.split("=", maxsplit=1)[1]
            if not flag.startswith("--") and token.startswith(flag) and len(token) > len(flag):
                return token[len(flag) :].removeprefix("=")
    return None


def _extract_shell_commands_from_text(text: str) -> list[str]:
    blocks = re.findall(r"```(?:bash|sh|shell|console)?[ \t]*\n(.*?)```", text, re.DOTALL)
    commands: list[str] = []
    for block in blocks:
        joined = re.sub(r"\\\n\s*", " ", block)
        for raw_line in joined.splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#"):
                commands.append(line)
    # Also inspect inline code spans that include CLI flags (e.g. `trend run -c ...`).
    text_without_fences = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    for span in re.findall(r"`([^`\n]+)`", text_without_fences):
        argv = _parse_trend_cli_argv(span.strip())
        if argv:
            commands.append(span.strip())
    return commands


def _normalize_config_target(cfg_target: str) -> str:
    import posixpath

    normalized = posixpath.normpath(cfg_target.replace("\\", "/"))
    return "" if normalized == "." else normalized


def _find_unsupported_cli_invocations(path: Path, text: str) -> list[str]:
    from trend.cli import SCENARIO_WINDOWS

    offenders: list[str] = []
    for cmd in _extract_shell_commands_from_text(text):
        parsed = _parse_trend_cli_invocation(cmd)
        if not parsed:
            continue
        env_vars, argv = parsed
        if not argv:
            continue
        subcommand = argv[0]
        cfg_target = _extract_cli_option(argv, ("-c", "--config")) or env_vars.get("TREND_CFG")
        cfg_norm = _normalize_config_target(cfg_target) if cfg_target else ""
        if subcommand in {"run", "report", "stress"}:
            if (cfg_norm and cfg_norm.lower().endswith(".toml")) or any(
                "config/trend.toml" in _normalize_config_target(token) for token in argv[1:]
            ):
                offenders.append(f"{path}: TOML passed to 'trend {subcommand}': {cmd}")
            if cfg_norm and (
                cfg_norm.startswith("config/presets/") or "/config/presets/" in cfg_norm
            ):
                offenders.append(f"{path}: preset passed directly as --config: {cmd}")
        if subcommand == "stress":
            scenario = _extract_cli_option(argv, ("--scenario",))
            if not scenario:
                offenders.append(f"{path}: 'trend stress' missing --scenario: {cmd}")
            elif scenario not in SCENARIO_WINDOWS:
                offenders.append(
                    f"{path}: 'trend stress' uses unsupported --scenario {scenario!r}: {cmd}"
                )
    return offenders


def test_active_docs_do_not_advertise_unsupported_cli_invocations() -> None:
    """Guard active docs against the three unsupported CLI patterns (#6370)."""
    offenders = [
        offender
        for path, text in _active_doc_texts()
        for offender in _find_unsupported_cli_invocations(path, text)
    ]

    assert not offenders, "Active documentation contains unsupported CLI commands:\n" + "\n".join(
        offenders
    )


def test_unsupported_cli_invocation_guard_rejects_known_broken_patterns() -> None:
    """Verify the active-doc guard flags all three broken patterns and path spellings."""
    broken_cases = (
        ("```bash\ntrend run -c config/trend.toml\n```", "TOML passed"),
        ("```bash\ntrend run -c ./config/trend.toml\n```", "TOML passed"),
        ("```bash\nTREND_CFG=config/trend.toml trend run\n```", "TOML passed"),
        ("```bash\ntrend run -c config/presets/balanced.yml\n```", "preset passed directly"),
        ("```bash\ntrend run -c ./config/presets/balanced.yml\n```", "preset passed directly"),
        (
            "```bash\ntrend run -c config/../config/presets/balanced.yml\n```",
            "preset passed directly",
        ),
        (
            "```bash\nPYTHONPATH=./src python -m trend.cli run -c ./config/presets/balanced.yml\n```",
            "preset passed directly",
        ),
        ("```bash\ntrend stress -c config/demo.yml\n```", "missing --scenario"),
        ("`trend stress`", "missing --scenario"),
        ("```bash\ntrend run -cconfig/presets/balanced.yml\n```", "preset passed directly"),
        ("```bash\ntrend run -c=config/trend.toml\n```", "TOML passed"),
        (
            "```bash\ntrend stress -c config/demo.yml --scenario config/scenarios/example_scenario.yml\n```",
            "unsupported --scenario",
        ),
    )
    for snippet, expected_reason in broken_cases:
        offenders = _find_unsupported_cli_invocations(Path("docs/sample.md"), snippet)
        assert offenders, f"Expected guard to reject {snippet!r}"
        assert any(
            expected_reason in item for item in offenders
        ), f"Expected {expected_reason!r} in {offenders!r}"

    valid_doc = "\n".join(
        (
            "Use `trend run` for analyses.",
            "```bash",
            "trend run -c config/demo.yml",
            "trend run -c config/single_period.yml",
            "trend run -c config/demo.yml --preset balanced",
            "trend stress -c config/demo.yml --scenario 2020",
            "```",
        )
    )
    assert _find_unsupported_cli_invocations(Path("docs/sample.md"), valid_doc) == []


def test_documented_cli_snippets_execute(tmp_path, monkeypatch, capsys) -> None:
    """Execute documented CLI run/report, preset, and stress snippets and assert exit 0."""
    import shutil

    from trend import cli

    root = Path(__file__).resolve().parents[1]

    cli_doc = root / "docs" / "CLI.md"
    cli_commands = _extract_section_bash_commands(
        cli_doc, r"## Running analyses headlessly \(`trend run`\)"
    )
    cli_invocations: list[tuple[Path, str, list[str]]] = []
    for cmd in cli_commands:
        argv = _parse_trend_cli_argv(cmd)
        if argv and argv[0] in {"run", "report"}:
            cli_invocations.append((cli_doc, cmd, argv))
    assert any(
        argv[0] == "run" for _, _, argv in cli_invocations
    ), f"{cli_doc} must document a runnable 'trend run' command"
    assert any(
        argv[0] == "report" for _, _, argv in cli_invocations
    ), f"{cli_doc} must document a runnable 'trend report' command"

    usage_doc = root / "docs" / "usage.md"
    usage_commands = _extract_section_bash_commands(usage_doc, r"### CLI Tools")
    usage_invocations: list[tuple[Path, str, list[str]]] = []
    for cmd in usage_commands:
        argv = _parse_trend_cli_argv(cmd)
        if argv and argv[0] in {"run", "report"}:
            usage_invocations.append((usage_doc, cmd, argv))
    assert usage_invocations, f"{usage_doc} must document a runnable 'trend run' command"

    user_guide = root / "docs" / "UserGuide.md"
    preset_commands = _extract_section_bash_commands(user_guide, r"## 4\. Configuration presets")
    assert preset_commands, f"{user_guide} must document a runnable preset command"
    preset_invocations: list[tuple[Path, str, list[str]]] = []
    for cmd in preset_commands:
        argv = _parse_trend_cli_argv(cmd)
        assert (
            argv is not None and argv[0] == "run"
        ), f"{user_guide}: unexpected preset command {cmd!r}"
        preset_invocations.append((user_guide, cmd, argv))

    for doc_path, heading in (
        (root / "docs" / "PresetStrategies.md", r"### Aggressive"),
        (root / "docs" / "config.md", r"### Using Presets"),
    ):
        extra_cmds = _extract_section_bash_commands(doc_path, heading)
        assert extra_cmds, f"{doc_path} must document a runnable preset command"
        for cmd in extra_cmds:
            argv = _parse_trend_cli_argv(cmd)
            assert (
                argv is not None and argv[0] == "run"
            ), f"{doc_path}: unexpected preset command {cmd!r}"
            preset_invocations.append((doc_path, cmd, argv))

    readme = root / "README.md"
    readme_invocations: list[tuple[Path, str, list[str]]] = []
    for heading in (
        r"### 3\. Run the Demo",
        r"### Command-Line Examples",
        r"### Single-period analysis",
    ):
        for cmd in _extract_section_bash_commands(readme, heading):
            argv = _parse_trend_cli_argv(cmd)
            if argv and argv[0] in {"run", "report", "stress"}:
                readme_invocations.append((readme, cmd, argv))
    assert any(
        argv[0] == "stress" for _, _, argv in readme_invocations
    ), f"{readme} must document a runnable 'trend stress' command"
    assert any(
        _extract_cli_option(argv, ("-c", "--config")) == "config/single_period.yml"
        for _, _, argv in readme_invocations
    ), f"{readme} must document a runnable 'config/single_period.yml' command"

    shutil.copytree(root / "config", tmp_path / "config")
    demo_dst = tmp_path / "demo" / "demo_returns.csv"
    demo_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "demo" / "demo_returns.csv", demo_dst)
    monkeypatch.chdir(tmp_path)

    preset_doc_set = {
        user_guide,
        root / "docs" / "PresetStrategies.md",
        root / "docs" / "config.md",
    }

    for doc, command, argv in (
        *cli_invocations,
        *usage_invocations,
        *preset_invocations,
        *readme_invocations,
    ):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            captured = capsys.readouterr()
            rc = exc.code if isinstance(exc.code, int) else 1
            assert (
                rc == 0
            ), f"{doc}: documented command exited with {exc.code} ({command!r}):\n{captured.err}"
        else:
            captured = capsys.readouterr()
            assert rc == 0, f"{doc}: documented command failed ({command!r}):\n{captured.err}"
        if doc == cli_doc:
            cfg_opt = _extract_cli_option(argv, ("-c", "--config"))
            assert cfg_opt in {
                "config/demo.yml",
                "config/single_period.yml",
            }, f"{cli_doc}: expected supported YAML config in {command!r}, got {cfg_opt!r}"
        if doc in preset_doc_set:
            assert _extract_cli_option(
                argv, ("--preset",)
            ), f"{doc}: preset example must pass --preset ({command!r})"
        if argv[0] == "run":
            assert captured.out.strip(), f"{doc}: expected summary output for {command!r}"
        if argv[0] == "stress":
            scenario = _extract_cli_option(argv, ("--scenario",))
            assert (
                scenario in cli.SCENARIO_WINDOWS
            ), f"{doc}: stress command missing supported --scenario ({command!r})"
            in_window, out_window = cli.SCENARIO_WINDOWS[scenario]
            assert (
                f"Stress scenario '{scenario}' completed" in captured.out
            ), f"{doc}: expected stress completion message for {command!r}"
            assert (
                in_window[0] in captured.out and out_window[0] in captured.out
            ), f"{doc}: expected stress window {in_window}/{out_window} in output for {command!r}"
        if argv[0] == "report":
            output_opt = _extract_cli_option(argv, ("--output",))
            if output_opt:
                html_path = tmp_path / output_opt
                assert (
                    html_path.is_file() and html_path.stat().st_size > 0
                ), f"{doc}: expected non-empty HTML report at {html_path} for {command!r}"
            out_opt = _extract_cli_option(argv, ("--out",))
            if out_opt and "--formats" in argv:
                out_dir = tmp_path / out_opt
                assert out_dir.is_dir(), f"{doc}: expected artefact dir {out_dir} for {command!r}"
                fmt_idx = argv.index("--formats") + 1
                requested_formats: list[str] = []
                while fmt_idx < len(argv) and not argv[fmt_idx].startswith("-"):
                    requested_formats.append(argv[fmt_idx].lower())
                    fmt_idx += 1
                for ext in requested_formats:
                    matches = [p for p in out_dir.glob(f"*.{ext}") if p.stat().st_size > 0]
                    assert (
                        matches
                    ), f"{doc}: expected non-empty .{ext} artefact in {out_dir} for {command!r}"
