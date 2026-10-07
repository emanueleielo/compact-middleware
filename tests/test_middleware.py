"""Tests for CompactionMiddleware / CompactionToolMiddleware."""

from __future__ import annotations

from langchain_core.messages import SystemMessage

from compact_middleware import CompactionConfig, CompactionMiddleware
from compact_middleware.config import MicrocompactConfig
from compact_middleware.middleware import COMPACTION_SYSTEM_PROMPT, _append_to_system_message

from .fakes import MemoryBackend, ScriptedModel


def test_append_to_system_message_without_existing() -> None:
    msg = _append_to_system_message(None, COMPACTION_SYSTEM_PROMPT)
    assert "compact_conversation" in msg.text


def test_append_to_system_message_keeps_existing_text() -> None:
    msg = _append_to_system_message(SystemMessage(content="You are helpful."), "EXTRA")
    assert msg.text.startswith("You are helpful.")
    assert msg.text.endswith("EXTRA")


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def test_custom_config_without_trigger_gets_model_aware_default() -> None:
    cfg = CompactionConfig(microcompact=MicrocompactConfig(gap_threshold_minutes=30))
    with_profile = CompactionMiddleware(
        model=ScriptedModel(profile={"max_input_tokens": 200_000}), backend=MemoryBackend(), config=cfg
    )
    assert with_profile.config.trigger == ("fraction", 0.85)
    assert with_profile.config.microcompact.gap_threshold_minutes == 30

    without_profile = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend(), config=cfg)
    assert without_profile.config.trigger == ("tokens", 170_000)
    # The caller's config object is not mutated.
    assert cfg.trigger is None


def test_explicit_trigger_is_kept() -> None:
    cfg = CompactionConfig(trigger=("messages", 42))
    mw = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend(), config=cfg)
    assert mw.config.trigger == ("messages", 42)
