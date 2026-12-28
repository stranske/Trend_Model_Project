"""Regression checks for the bundled LLM slot pins."""

import json
from pathlib import Path


def _bundled_slots() -> list[dict[str, str]]:
    config_path = Path(__file__).resolve().parents[1] / "config" / "llm_slots.json"
    return json.loads(config_path.read_text(encoding="utf-8"))["slots"]


def test_first_bundled_slot_pins_openai_gpt_5_5() -> None:
    first_slot = _bundled_slots()[0]

    assert first_slot["provider"] == "openai"
    assert first_slot["model"] == "gpt-5.5"


def test_second_bundled_slot_pins_anthropic_sonnet_5_6() -> None:
    second_slot = _bundled_slots()[1]

    assert second_slot["provider"] == "anthropic"
    assert second_slot["model"] == "claude-sonnet-5-6"
