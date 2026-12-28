"""Regression checks for the bundled LLM slot pins."""

import json
import subprocess
from pathlib import Path


def _bundled_slots() -> list[dict[str, str]]:
    config_path = Path(__file__).resolve().parents[1] / "config" / "llm_slots.json"
    return json.loads(config_path.read_text(encoding="utf-8"))["slots"]


def test_first_bundled_slot_pins_openai_gpt_5_5() -> None:
    first_slot = _bundled_slots()[0]

    assert first_slot["provider"] == "openai"
    assert first_slot["model"] == "gpt-5.5"


def test_second_bundled_slot_pins_anthropic_sonnet_5_6() -> None:
    """Maint 77: config/llm_slots.json slots[1] (slot2) anthropic pin tracks the catalog."""
    second_slot = _bundled_slots()[1]

    assert second_slot["name"] == "slot2"
    assert second_slot["provider"] == "anthropic"
    assert second_slot["model"] == "claude-sonnet-5-6"


_CURRENT_SONNET = "claude-sonnet-5-6"
_NL_CONFIG_DEMO = Path(__file__).resolve().parents[1] / "examples" / "nl_config_demo.py"


def _demo_line(line_number: int) -> str:
    return _NL_CONFIG_DEMO.read_text(encoding="utf-8").splitlines()[line_number - 1]


def test_nl_config_demo_line_34_default_anthropic_pin_is_sonnet_5_6() -> None:
    """Maint 77: default anthropic model in build_provider_configs must track the catalog pin."""
    line = _demo_line(34)
    assert _CURRENT_SONNET in line
    assert "anthropic" in line.lower() or "TREND_ANTHROPIC_MODEL" in line


def test_nl_config_demo_line_112_fixture_anthropic_pin_is_sonnet_5_6() -> None:
    """Maint 77: repair demo fixture must use the same anthropic catalog pin."""
    line = _demo_line(112)
    assert 'provider="anthropic"' in line.replace(" ", "")
    assert f'model="{_CURRENT_SONNET}"' in line.replace(" ", "")


_STALE_SONNET = "claude-sonnet-5-5"
_NOT_A_PIN_MARKER = "model-pin: not-a-pin"
_PIN_SCOPE_FILES = (
    "config/llm_slots.json",
    "examples/nl_config_demo.py",
)


def test_pin_scope_files_exclude_stale_sonnet_without_not_a_pin_marker() -> None:
    """Matches Maint 77 grep acceptance: stale sonnet only with not-a-pin marker."""
    repo_root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for rel_path in _PIN_SCOPE_FILES:
        for line_no, line in enumerate(
            (repo_root / rel_path).read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if _STALE_SONNET not in line:
                continue
            if _NOT_A_PIN_MARKER in line:
                continue
            offenders.append(f"{rel_path}:{line_no}:{line.strip()}")
    assert not offenders, "stale sonnet without not-a-pin marker:\n" + "\n".join(offenders)


def test_pin_scope_files_match_maint_77_grep_acceptance_command() -> None:
    """Same rule as: grep -nF 'claude-sonnet-5-5' config/llm_slots.json examples/nl_config_demo.py."""
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            "grep",
            "-nF",
            _STALE_SONNET,
            *_PIN_SCOPE_FILES,
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    offenders: list[str] = []
    for line in proc.stdout.splitlines():
        if _NOT_A_PIN_MARKER in line:
            continue
        offenders.append(line)
    assert not offenders, "grep acceptance failure:\n" + "\n".join(offenders)
