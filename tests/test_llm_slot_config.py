"""Regression checks for the bundled LLM slot pins."""

import json
from pathlib import Path


def test_first_bundled_slot_pins_openai_gpt_5_5() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "llm_slots.json"
    first_slot = json.loads(config_path.read_text(encoding="utf-8"))["slots"][0]

    assert first_slot["provider"] == "openai"
    assert first_slot["model"] == "gpt-5.5"
