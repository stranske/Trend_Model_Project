from __future__ import annotations

import re
from pathlib import Path

ACTIVE_DOCS = (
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
        if "--dry-run" not in argv:
            argv.extend(["--n-paths", "3", "--out", str(tmp_path / f"mc_doc_out_{index}")])
        rc = cli.main(argv)
        captured = capsys.readouterr()
        assert rc == 0, f"{doc}: command failed ({command!r}):\n{captured.err}"
