from __future__ import annotations

import re
from pathlib import Path

import pytest

from trend import cli


def test_trend_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    captured = capsys.readouterr()
    assert exc.value.code == 0
    assert "usage:" in captured.out
    assert "trend" in captured.out


def test_trend_cli_nl_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["nl", "--help"])
    captured = capsys.readouterr()
    assert exc.value.code == 0
    assert "usage:" in captured.out
    assert "nl" in captured.out
    assert "--in" in captured.out
    assert re.search(r"Example:\s+--in\s+config/base\.yml", captured.out)
    assert re.search(r"Example:\s+--out\s+config/updated\.yml", captured.out)
    assert re.search(r'Example:\s+trend\s+nl\s+"Lower\s+max\s+weight"\s+--diff', captured.out)
    assert re.search(r'Example:\s+trend\s+nl\s+"Lower\s+max\s+weight"\s+--dry-run', captured.out)
    assert re.search(r'Example:\s+trend\s+nl\s+"Add\s+CSV\s+path"\s+--run', captured.out)
    assert "--no-confirm" in captured.out
    assert re.search(
        r'Example:\s+trend\s+nl\s+"Remove\s+constraints"\s+--no-\s*confirm',
        captured.out,
    )
    assert "--provider" in captured.out
    assert re.search(r"Example:\s+--provider\s+openai", captured.out)
    assert "--model" in captured.out
    assert re.search(r"Example:\s+--model\s+gpt-4o-mini", captured.out)
    assert "--temperature" in captured.out
    assert re.search(r"Example:\s+--temperature\s+0\.2", captured.out)
    assert re.search(
        r'Example:\s+trend\s+nl\s+"Lower\s+max\s+weight"\s+--explain\s+--diff',
        captured.out,
    )
    assert "Example:" in captured.out


@pytest.mark.parametrize("command", ["run", "report", "app", "quick-report"])
def test_trend_cli_core_help(
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "--help"])
    captured = capsys.readouterr()
    assert exc.value.code == 0
    assert "usage:" in captured.out
    assert f"trend {command}" in captured.out


def test_cli_quickstart_documents_each_command_on_its_implemented_surface() -> None:
    quickstart = Path("docs/CLI.md").read_text(encoding="utf-8")

    assert "trend report -c config/demo.yml" in quickstart
    assert "trend run -c config/demo.yml -o" not in quickstart
    assert "trend run -c config/trend.toml" not in quickstart
    assert "trend report -c config/trend.toml" not in quickstart
    assert "trend mc list" in quickstart
