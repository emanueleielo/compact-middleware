"""Tests for read/search message collapsing."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from compact_middleware.collapse import collapse_messages, collapse_messages_with_index
from compact_middleware.config import CollapseConfig


def _read_pair(i: int) -> list:
    return [
        AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": f"/f{i}"}, "id": f"r{i}"}]),
        ToolMessage(content=f"content {i}", tool_call_id=f"r{i}"),
    ]


def test_collapse_index_map_points_back_to_source() -> None:
    msgs = [HumanMessage("start"), *_read_pair(0), *_read_pair(1), *_read_pair(2), HumanMessage("end")]
    out, event, sources = collapse_messages_with_index(msgs, CollapseConfig(min_group_size=2))
    assert event is not None
    assert sources is not None and len(sources) == len(out)
    # start, badge (-> first message of the group), last pair, end
    assert sources == [0, 1, 5, 6, 7]
    for i, src in enumerate(sources):
        if not (isinstance(out[i], HumanMessage) and out[i].additional_kwargs.get("lc_source")):
            assert out[i] is msgs[src]


def test_collapse_noop_returns_no_index_map() -> None:
    msgs = [HumanMessage("start"), *_read_pair(0), HumanMessage("end")]
    out, event, sources = collapse_messages_with_index(msgs, CollapseConfig(min_group_size=2))
    assert event is None and sources is None and out is msgs
    assert collapse_messages(msgs, CollapseConfig()) == (msgs, None)
