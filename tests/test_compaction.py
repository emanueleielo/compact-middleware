"""Tests for LLM-based compaction (summary generation)."""

from __future__ import annotations

import pytest
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from compact_middleware.compaction import (
    acompact_conversation,
    compact_conversation,
    partial_compact_conversation,
)
from compact_middleware.config import CompactionConfig

from .fakes import ScriptedModel


def _history(n: int) -> list:
    msgs: list = []
    for i in range(n):
        msgs.append(HumanMessage(content=f"user {i}"))
        msgs.append(AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": f"c{i}"}]))
        msgs.append(ToolMessage(content=f"result {i}", tool_call_id=f"c{i}"))
    return msgs


def test_prompt_too_long_retries_with_head_truncation() -> None:
    model = ScriptedModel(calls=[], script=[ContextOverflowError("prompt is too long"), ContextOverflowError("x")])
    msgs = _history(8)
    new_messages, summary, _ = compact_conversation(
        msgs, model, CompactionConfig(ptl_max_retries=3), cutoff_index=len(msgs) - 3
    )
    assert "SUMMARY OF EARLIER WORK" in summary
    assert len(model.calls) == 3
    sizes = [len(c) for c in model.calls]
    assert sizes[0] > sizes[1] > sizes[2]
    # Retried inputs never start with an orphaned tool result.
    for call in model.calls[1:]:
        body = call[2:-1]
        assert not isinstance(body[1], ToolMessage)
    assert new_messages[0].additional_kwargs["lc_source"] == "compaction"


def test_prompt_too_long_gives_up_after_max_retries() -> None:
    model = ScriptedModel(calls=[], script=[ContextOverflowError("too long")] * 5)
    msgs = _history(8)
    with pytest.raises(ContextOverflowError):
        compact_conversation(msgs, model, CompactionConfig(ptl_max_retries=2), cutoff_index=len(msgs))
    assert len(model.calls) == 3


def test_other_errors_are_not_retried() -> None:
    model = ScriptedModel(calls=[], script=[RuntimeError("rate limited")])
    msgs = _history(4)
    with pytest.raises(RuntimeError):
        partial_compact_conversation(
            msgs, model, CompactionConfig(ptl_max_retries=3), cutoff_index=len(msgs), direction="up_to"
        )
    assert len(model.calls) == 1


async def test_async_prompt_too_long_retry() -> None:
    model = ScriptedModel(
        calls=[], script=[Exception("Error code: 400 - prompt is too long: 250000 tokens > 200000 maximum")]
    )
    msgs = _history(6)
    _, summary, _ = await acompact_conversation(
        msgs, model, CompactionConfig(ptl_max_retries=1), cutoff_index=len(msgs)
    )
    assert "SUMMARY OF EARLIER WORK" in summary
    assert len(model.calls) == 2


def test_images_are_not_sent_to_the_summarizer() -> None:
    model = ScriptedModel(calls=[], script=[])
    image = {"type": "image", "base64": "QUJD", "mime_type": "image/png"}
    msgs = [
        HumanMessage(content=[{"type": "text", "text": "what is in this screenshot?"}, image]),
        AIMessage(content="a login form"),
        HumanMessage(content="next"),
    ]
    compact_conversation(msgs, model, CompactionConfig(), cutoff_index=2)

    sent = model.calls[0]
    assert "QUJD" not in str([m.content for m in sent])
    assert "[image]" in str(sent[2].content)
    assert "what is in this screenshot?" in str(sent[2].content)
    # The caller's history keeps the image.
    assert msgs[0].content[1] == image
