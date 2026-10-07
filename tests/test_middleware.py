"""Tests for CompactionMiddleware / CompactionToolMiddleware."""

from __future__ import annotations

from langchain_core.messages import SystemMessage

from compact_middleware.middleware import COMPACTION_SYSTEM_PROMPT, _append_to_system_message


def test_append_to_system_message_without_existing() -> None:
    msg = _append_to_system_message(None, COMPACTION_SYSTEM_PROMPT)
    assert "compact_conversation" in msg.text


def test_append_to_system_message_keeps_existing_text() -> None:
    msg = _append_to_system_message(SystemMessage(content="You are helpful."), "EXTRA")
    assert msg.text.startswith("You are helpful.")
    assert msg.text.endswith("EXTRA")
