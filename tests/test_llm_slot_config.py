"""Regression checks for the bundled LLM slot pins."""

import json
import subprocess
from pathlib import Path

import pytest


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


@pytest.mark.parametrize(
    ("line_number", "required_fragments"),
    [
        (
            34,
            (_CURRENT_SONNET, "TREND_ANTHROPIC_MODEL"),
        ),
        (
            112,
            ('provider="anthropic"', f'model="{_CURRENT_SONNET}"'),
        ),
    ],
    ids=("default_env_fallback", "repair_demo_fixture"),
)
def test_nl_config_demo_anthropic_pins_track_catalog(
    line_number: int, required_fragments: tuple[str, ...]
) -> None:
    """Maint 77: nl_config_demo anthropic pins must track the catalog (lines 34 and 112)."""
    normalized = _demo_line(line_number).replace(" ", "")
    for fragment in required_fragments:
        assert fragment.replace(" ", "") in normalized


_STALE_SONNET = "claude-sonnet-5-5"
_NOT_A_PIN_MARKER = "model-pin: not-a-pin"
_PIN_SCOPE_FILES = (
    "config/llm_slots.json",
    "examples/nl_config_demo.py",
)


def _stale_sonnet_grep_offenders(repo_root: Path) -> list[str]:
    """Lines naming stale sonnet without the model-pin: not-a-pin marker."""
    offenders: list[str] = []
    for rel_path in _PIN_SCOPE_FILES:
        for line_no, line in enumerate(
            (repo_root / rel_path).read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if _STALE_SONNET not in line or _NOT_A_PIN_MARKER in line:
                continue
            offenders.append(f"{rel_path}:{line_no}:{line.strip()}")
    return offenders


def test_pin_scope_files_match_maint_77_grep_acceptance() -> None:
    """grep -nF 'claude-sonnet-5-5' on pin-scope files; only not-a-pin lines allowed."""
    repo_root = Path(__file__).resolve().parents[1]
    offenders = _stale_sonnet_grep_offenders(repo_root)
    proc = subprocess.run(
        ["grep", "-nF", _STALE_SONNET, *_PIN_SCOPE_FILES],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (
        0,
        1,
    ), f"grep failed with exit {proc.returncode}: {proc.stderr.strip()}"
    grep_offenders = [line for line in proc.stdout.splitlines() if _NOT_A_PIN_MARKER not in line]
    assert not offenders, "stale sonnet without not-a-pin marker:\n" + "\n".join(offenders)
    assert not grep_offenders, "grep acceptance failure:\n" + "\n".join(grep_offenders)
