"""Tests for CompactionMiddleware / CompactionToolMiddleware."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from compact_middleware import CompactionConfig, CompactionMiddleware, CompactionToolMiddleware
from compact_middleware.config import CollapseConfig, MicrocompactConfig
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
    # 200k - 20k reserved for the summary - 13k buffer
    assert with_profile.config.trigger == [("fraction", 0.85), ("tokens", 167_000)]
    assert with_profile.config.microcompact.gap_threshold_minutes == 30

    without_profile = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend(), config=cfg)
    assert without_profile.config.trigger == ("tokens", 170_000)
    # The caller's config object is not mutated.
    assert cfg.trigger is None


def test_default_trigger_honours_summary_headroom_settings() -> None:
    cfg = CompactionConfig(max_output_tokens_for_summary=50_000, autocompact_buffer_tokens=10_000)
    mw = CompactionMiddleware(
        model=ScriptedModel(profile={"max_input_tokens": 1_000_000}), backend=MemoryBackend(), config=cfg
    )
    assert mw.config.trigger == [("fraction", 0.85), ("tokens", 940_000)]

    zero_config = CompactionMiddleware(
        model=ScriptedModel(profile={"max_input_tokens": 200_000}), backend=MemoryBackend()
    )
    assert zero_config.config.trigger == [("fraction", 0.85), ("tokens", 167_000)]


def test_default_trigger_on_window_smaller_than_headroom() -> None:
    mw = CompactionMiddleware(model=ScriptedModel(profile={"max_input_tokens": 30_000}), backend=MemoryBackend())
    assert mw.config.trigger == ("fraction", 0.85)


def test_negative_headroom_settings_rejected() -> None:
    with pytest.raises(ValueError):
        CompactionConfig(autocompact_buffer_tokens=-1)
    with pytest.raises(ValueError):
        CompactionConfig(max_output_tokens_for_summary=-1)


def test_explicit_trigger_is_kept() -> None:
    cfg = CompactionConfig(trigger=("messages", 42))
    mw = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend(), config=cfg)
    assert mw.config.trigger == ("messages", 42)


# ---------------------------------------------------------------------------
# End-to-end helpers
# ---------------------------------------------------------------------------


@tool
def read_file(file_path: str) -> str:
    """Read a file."""
    return f"CONTENT OF {file_path}"


@tool
def execute(cmd: str) -> str:
    """Run a command."""
    return f"ran {cmd}"


def _read(i: int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "read_file", "args": {"file_path": f"/f{i}"}, "id": f"r{i}"}],
    )


def _exec_pair(i: int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "execute", "args": {"cmd": "a"}, "id": f"e{i}a"},
            {"name": "execute", "args": {"cmd": "b"}, "id": f"e{i}b"},
        ],
    )


def _orphans(messages: list[BaseMessage]) -> list[str]:
    """Tool results without a preceding call, and calls without results."""
    issued: set[str] = set()
    answered: set[str] = set()
    problems = []
    for m in messages:
        if isinstance(m, AIMessage):
            issued |= {tc["id"] for tc in m.tool_calls}
        elif isinstance(m, ToolMessage):
            answered.add(m.tool_call_id)
            if m.tool_call_id not in issued:
                problems.append(f"orphan result {m.tool_call_id}")
    return problems


def _run_agent(
    script: list[AIMessage],
    config: CompactionConfig,
    backend: MemoryBackend | None = None,
    thread_id: str | None = "t1",
    summarizer_script: list | None = None,
) -> tuple[CompactionMiddleware, ScriptedModel, ScriptedModel, dict]:
    summarizer = ScriptedModel(calls=[], script=list(summarizer_script or []))
    agent_model = ScriptedModel(calls=[], script=list(script))
    mw = CompactionMiddleware(model=summarizer, backend=backend or MemoryBackend(), config=config)
    agent = create_agent(model=agent_model, tools=[read_file, execute], middleware=[mw])
    run_config = {"configurable": {"thread_id": thread_id}} if thread_id else {}
    result = agent.invoke({"messages": [HumanMessage("go")]}, run_config)
    return mw, agent_model, summarizer, result


# ---------------------------------------------------------------------------
# Cutoff must respect tool-call / tool-result pairing
# ---------------------------------------------------------------------------


def test_compaction_never_orphans_tool_results() -> None:
    script = [_read(i) for i in range(4)] + [_exec_pair(i) for i in range(4)]
    script.append(AIMessage(content="done"))
    cfg = CompactionConfig(
        trigger=("messages", 12), keep=("messages", 4), collapse=CollapseConfig(enabled=False)
    )
    _, agent_model, summarizer, _ = _run_agent(script, cfg)

    assert summarizer.calls, "compaction should have run"
    for call in agent_model.calls:
        assert _orphans(call) == []
    for call in summarizer.calls:
        assert _orphans(call) == []
        # The summarizer must not receive a tool call whose results were cut off.
        body = call[2:-1]
        issued = {tc["id"] for m in body if isinstance(m, AIMessage) for tc in m.tool_calls}
        answered = {m.tool_call_id for m in body if isinstance(m, ToolMessage)}
        assert issued == answered


def test_adjust_cutoff_moves_back_to_tool_call() -> None:
    msgs = [HumanMessage("h"), _exec_pair(0), ToolMessage("a", tool_call_id="e0a"), ToolMessage("b", tool_call_id="e0b")]
    assert CompactionMiddleware._adjust_cutoff_for_tool_pairs(msgs, 3) == 1
    assert CompactionMiddleware._adjust_cutoff_for_tool_pairs(msgs, 2) == 1
    assert CompactionMiddleware._adjust_cutoff_for_tool_pairs(msgs, 1) == 1


def test_adjust_cutoff_moves_forward_when_call_is_first() -> None:
    msgs = [_exec_pair(0), ToolMessage("a", tool_call_id="e0a"), ToolMessage("b", tool_call_id="e0b"), HumanMessage("h")]
    assert CompactionMiddleware._adjust_cutoff_for_tool_pairs(msgs, 1) == 3


# ---------------------------------------------------------------------------
# Cutoff mapping when lightweight levels change the message count
# ---------------------------------------------------------------------------


def _tool_ids(messages: list[BaseMessage]) -> set[str]:
    return {tc["id"] for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls}


def test_collapse_does_not_corrupt_state_cutoff() -> None:
    script = [_read(i) for i in range(4)] + [_exec_pair(i) for i in range(8)]
    script.append(AIMessage(content="done"))
    cfg = CompactionConfig(
        trigger=("messages", 12), keep=("messages", 4), collapse=CollapseConfig(keep_recent=0)
    )
    mw, agent_model, summarizer, result = _run_agent(script, cfg)

    assert len(summarizer.calls) >= 2
    seen: set[str] = set()
    for call in summarizer.calls:
        ids = _tool_ids(call[2:-1])
        # Nothing that was already summarized may be summarized again ...
        assert not (ids & seen), f"re-summarized {ids & seen}"
        seen |= ids
    # ... and the event must point exactly after the last summarized message.
    event = mw._thread_states["t1"].event
    state = result["messages"]
    kept_ids = _tool_ids(state[event["cutoff_index"]:])
    summarized_or_kept = seen | kept_ids
    exec_ids = {f"e{i}{s}" for i in range(8) for s in "ab"}
    assert exec_ids <= summarized_or_kept


def test_transcript_contains_unprocessed_messages() -> None:
    """Collapsed tool results must still reach the offloaded transcript."""
    script = [_read(i) for i in range(4)] + [_exec_pair(i) for i in range(4)]
    script.append(AIMessage(content="done"))
    backend = MemoryBackend()
    cfg = CompactionConfig(
        trigger=("messages", 12), keep=("messages", 4), collapse=CollapseConfig(keep_recent=0)
    )
    _, _, summarizer, _ = _run_agent(script, cfg, backend=backend)

    assert summarizer.calls
    transcript = backend.files["/conversation_history/t1.md"]
    # r0..r2 were collapsed away in the model's view, but the transcript is
    # advertised as the full history.
    for i in range(3):
        assert f"CONTENT OF /f{i}" in transcript


def test_failed_summary_does_not_write_transcript_and_counts_failure() -> None:
    script = [_exec_pair(i) for i in range(5)] + [AIMessage(content="done")]
    backend = MemoryBackend()
    cfg = CompactionConfig(
        trigger=("messages", 8), keep=("messages", 4), max_consecutive_failures=1
    )
    mw, agent_model, summarizer, _ = _run_agent(
        script, cfg, backend=backend, summarizer_script=[RuntimeError("boom")]
    )
    # One failed attempt, then the circuit breaker stops further attempts.
    assert len(summarizer.calls) == 1
    assert mw._thread_states["t1"].failures == 1
    assert mw._thread_states["t1"].event is None
    assert backend.files == {}
    # The agent kept working with the uncompacted history.
    assert agent_model.calls[-1][-1].content.startswith("ran")


# ---------------------------------------------------------------------------
# Compaction state must not leak between conversations
# ---------------------------------------------------------------------------


def test_compaction_state_not_shared_between_conversations_without_thread_id() -> None:
    summarizer = ScriptedModel(calls=[], script=[], default_text="<summary>SECRET OF ALICE</summary>")
    cfg = CompactionConfig(trigger=("messages", 8), keep=("messages", 2))
    mw = CompactionMiddleware(model=summarizer, backend=MemoryBackend(), config=cfg)

    alice_model = ScriptedModel(calls=[], script=[_exec_pair(i) for i in range(5)] + [AIMessage("ok")])
    create_agent(model=alice_model, tools=[execute], middleware=[mw]).invoke(
        {"messages": [HumanMessage("alice: my password is hunter2")]}
    )
    assert summarizer.calls, "first conversation should have been compacted"

    bob_model = ScriptedModel(calls=[], script=[AIMessage("hi bob")])
    create_agent(model=bob_model, tools=[execute], middleware=[mw]).invoke(
        {"messages": [HumanMessage("bob: hello")]}
    )
    seen_by_bob = "\n".join(str(m.content) for m in bob_model.calls[0])
    assert "SECRET OF ALICE" not in seen_by_bob
    assert "bob: hello" in seen_by_bob


def test_event_with_unknown_cutoff_does_not_drop_history() -> None:
    event = {"cutoff_index": 99, "summary_message": HumanMessage("S")}
    msgs = [HumanMessage("a"), HumanMessage("b")]
    assert CompactionMiddleware._apply_event_to_messages(msgs, event) == msgs  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Transcript path handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "thread_id",
    ["../../memory/AGENTS", "/etc/passwd", "a/b", "..", "", "x" * 500, "ünï cödé"],
)
def test_history_path_cannot_escape_prefix(thread_id: str) -> None:
    mw = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend())
    path = mw._get_history_path(thread_id)
    assert path.startswith("/conversation_history/")
    name = path[len("/conversation_history/"):]
    assert "/" not in name and name not in (".md", "..md")
    assert ".." not in path.split("/")


def test_history_path_keeps_plain_ids_and_avoids_collisions() -> None:
    mw = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend())
    assert mw._get_history_path("thread-42_a.b") == "/conversation_history/thread-42_a.b.md"
    assert mw._get_history_path("a/b") != mw._get_history_path("a_b")


def test_history_path_prefix_is_validated() -> None:
    with pytest.raises(ValueError):
        CompactionConfig(history_path_prefix="../outside")
    with pytest.raises(ValueError):
        CompactionConfig(history_path_prefix="/data/../etc")


# ---------------------------------------------------------------------------
# Manual compaction tool
# ---------------------------------------------------------------------------


def _with_usage(msg: AIMessage, input_tokens: int) -> AIMessage:
    msg.usage_metadata = {"input_tokens": input_tokens, "output_tokens": 10, "total_tokens": input_tokens + 10}
    return msg


def _run_tool_agent(script: list[AIMessage], cfg: CompactionConfig) -> tuple[CompactionMiddleware, ScriptedModel, ScriptedModel, dict]:
    summarizer = ScriptedModel(calls=[], script=[])
    agent_model = ScriptedModel(calls=[], script=list(script))
    mw = CompactionMiddleware(model=summarizer, backend=MemoryBackend(), config=cfg)
    agent = create_agent(
        model=agent_model, tools=[execute], middleware=[mw, CompactionToolMiddleware(mw)]
    )
    result = agent.invoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t1"}})
    return mw, agent_model, summarizer, result


def test_manual_compaction_is_not_immediately_repeated() -> None:
    script = [_with_usage(_exec_pair(i), 20_000 * (i + 1)) for i in range(4)]
    script.append(
        _with_usage(
            AIMessage(content="", tool_calls=[{"name": "compact_conversation", "args": {}, "id": "c1"}]),
            100_000,
        )
    )
    script.append(AIMessage(content="done"))
    cfg = CompactionConfig(trigger=("tokens", 100_000), keep=("messages", 2))
    mw, agent_model, summarizer, result = _run_tool_agent(script, cfg)

    tool_reply = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "c1"][0]
    assert "Conversation compacted" in tool_reply.content
    # The AIMessage that called the tool reports the *old* context size;
    # it must not trigger a second (automatic) compaction right away.
    assert len(summarizer.calls) == 1
    last_call = [m for m in agent_model.calls[-1] if not isinstance(m, SystemMessage)]
    assert "SUMMARY OF EARLIER WORK" in str(last_call[0].content)


# ---------------------------------------------------------------------------
# Time-based microcompaction needs response timestamps
# ---------------------------------------------------------------------------


def test_model_responses_are_timestamped_for_microcompaction() -> None:
    from compact_middleware.microcompact import _get_last_assistant_timestamp

    script = [_exec_pair(0), AIMessage(content="done")]
    _, _, _, result = _run_agent(script, CompactionConfig(trigger=("tokens", 10**9)))
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    assert ai_messages
    for m in ai_messages:
        assert "timestamp" in m.response_metadata
    assert _get_last_assistant_timestamp(result["messages"]) is not None


async def test_async_model_responses_are_timestamped() -> None:
    agent_model = ScriptedModel(calls=[], script=[AIMessage(content="done")])
    mw = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend())
    agent = create_agent(model=agent_model, tools=[execute], middleware=[mw])
    result = await agent.ainvoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "a"}})
    assert "timestamp" in result["messages"][-1].response_metadata


def test_microcompacted_results_stay_cleared_on_later_calls() -> None:
    old = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    history = [
        HumanMessage("start"),
        AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "/a"}, "id": "r0"}],
                  response_metadata={"timestamp": old}),
        ToolMessage(content="OLD RESULT 0", tool_call_id="r0"),
        AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "/b"}, "id": "r1"}],
                  response_metadata={"timestamp": old}),
        ToolMessage(content="OLD RESULT 1", tool_call_id="r1"),
        HumanMessage("continue"),
    ]
    cfg = CompactionConfig(
        trigger=("tokens", 10**9),
        collapse=CollapseConfig(enabled=False),
        microcompact=MicrocompactConfig(keep_recent=1, compactable_tools={"read_file"}),
    )
    agent_model = ScriptedModel(calls=[], script=[_exec_pair(0), AIMessage(content="done")])
    mw = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend(), config=cfg)
    agent = create_agent(model=agent_model, tools=[read_file, execute], middleware=[mw])
    agent.invoke({"messages": history}, {"configurable": {"thread_id": "mc"}})

    assert len(agent_model.calls) == 2
    for call in agent_model.calls:
        contents = [m.content for m in call if isinstance(m, ToolMessage)]
        assert "OLD RESULT 0" not in contents
        assert "OLD RESULT 1" in contents


def test_model_sees_its_recent_reads() -> None:
    """Regression: with default settings each read used to hide the previous one."""
    script = [_read(i) for i in range(5)] + [AIMessage(content="done")]
    _, agent_model, _, _ = _run_agent(script, CompactionConfig(trigger=("tokens", 10**9)))
    last_view = agent_model.calls[-1]
    for i in range(5):
        assert any(isinstance(m, ToolMessage) and m.content == f"CONTENT OF /f{i}" for m in last_view)


def test_transcript_path_added_even_if_summary_mentions_a_transcript() -> None:
    summary = HumanMessage(
        content="Summary: the user asked to save the transcript at: /tmp/notes.md",
        additional_kwargs={"lc_source": "compaction"},
    )
    out = CompactionMiddleware._enrich_summary([summary], "", "/conversation_history/t1.md")
    assert "/conversation_history/t1.md" in out[0].content
    assert out[0].additional_kwargs == {"lc_source": "compaction"}


# ---------------------------------------------------------------------------
# Async paths
# ---------------------------------------------------------------------------


async def test_async_auto_compaction_end_to_end() -> None:
    script = [_read(i) for i in range(4)] + [_exec_pair(i) for i in range(6)]
    script.append(AIMessage(content="done"))
    backend = MemoryBackend({f"/f{i}": f"file {i} body" for i in range(4)})
    summarizer = ScriptedModel(calls=[], script=[])
    agent_model = ScriptedModel(calls=[], script=script)
    cfg = CompactionConfig(
        trigger=("messages", 12), keep=("messages", 4), collapse=CollapseConfig(keep_recent=0)
    )
    mw = CompactionMiddleware(model=summarizer, backend=backend, config=cfg)
    agent = create_agent(model=agent_model, tools=[read_file, execute], middleware=[mw])
    await agent.ainvoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "async"}})

    assert len(summarizer.calls) >= 2
    seen: set[str] = set()
    for call in summarizer.calls:
        assert _orphans(call) == []
        ids = _tool_ids(call[2:-1])
        assert not (ids & seen)
        seen |= ids
    for call in agent_model.calls:
        assert _orphans(call) == []
    transcript = backend.files["/conversation_history/async.md"]
    assert "CONTENT OF /f0" in transcript
    first_compacted_view = next(c for c in agent_model.calls if "SUMMARY OF EARLIER WORK" in str(c[0].content))
    assert "file 3 body" in str(first_compacted_view[0].content)  # restored file


async def test_async_manual_compaction_tool() -> None:
    script = [_with_usage(_exec_pair(i), 20_000 * (i + 1)) for i in range(4)]
    script.append(
        _with_usage(
            AIMessage(content="", tool_calls=[{"name": "compact_conversation", "args": {}, "id": "c1"}]),
            100_000,
        )
    )
    script.append(AIMessage(content="done"))
    summarizer = ScriptedModel(calls=[], script=[])
    agent_model = ScriptedModel(calls=[], script=script)
    cfg = CompactionConfig(trigger=("tokens", 100_000), keep=("messages", 2))
    mw = CompactionMiddleware(model=summarizer, backend=MemoryBackend(), config=cfg)
    agent = create_agent(model=agent_model, tools=[execute], middleware=[mw, CompactionToolMiddleware(mw)])
    result = await agent.ainvoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})

    reply = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "c1"][0]
    assert "Conversation compacted" in reply.content
    assert len(summarizer.calls) == 1
    last_call = [m for m in agent_model.calls[-1] if not isinstance(m, SystemMessage)]
    assert "SUMMARY OF EARLIER WORK" in str(last_call[0].content)
    assert _orphans(last_call) == []


def test_context_overflow_triggers_reactive_compaction() -> None:
    from langchain_core.exceptions import ContextOverflowError

    script: list = [_exec_pair(i) for i in range(4)]
    script += [ContextOverflowError("prompt is too long"), AIMessage(content="done")]
    cfg = CompactionConfig(trigger=("tokens", 10**9), keep=("messages", 3))
    mw, agent_model, summarizer, result = _run_agent(script, cfg)

    assert len(summarizer.calls) == 1
    assert result["messages"][-1].content == "done"
    retry_view = agent_model.calls[-1]
    assert "SUMMARY OF EARLIER WORK" in str(retry_view[0].content)
    assert _orphans(retry_view) == []
    assert mw._thread_states["t1"].event["strategy"] == "full"


def test_thread_state_is_bounded() -> None:
    mw = CompactionMiddleware(model=ScriptedModel(), backend=MemoryBackend(), max_tracked_threads=3)
    for i in range(10):
        mw._get_thread_state(f"t{i}")
    assert list(mw._thread_states) == ["t7", "t8", "t9"]
    # Using a thread refreshes it.
    mw._get_thread_state("t7")
    mw._get_thread_state("t10")
    assert list(mw._thread_states) == ["t9", "t7", "t10"]


async def test_async_failed_summary_does_not_write_transcript() -> None:
    script = [_exec_pair(i) for i in range(5)] + [AIMessage(content="done")]
    backend = MemoryBackend()
    summarizer = ScriptedModel(calls=[], script=[RuntimeError("boom"), RuntimeError("boom")])
    agent_model = ScriptedModel(calls=[], script=script)
    cfg = CompactionConfig(trigger=("messages", 8), keep=("messages", 4), max_consecutive_failures=2)
    mw = CompactionMiddleware(model=summarizer, backend=backend, config=cfg)
    agent = create_agent(model=agent_model, tools=[execute], middleware=[mw])
    await agent.ainvoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t1"}})

    assert len(summarizer.calls) == 2
    assert mw._thread_states["t1"].failures == 2
    # Neither failed attempt may leave a transcript section behind.
    assert backend.files == {}


async def test_async_compact_tool_failure_does_not_write_transcript() -> None:
    script = [_with_usage(_exec_pair(i), 20_000 * (i + 1)) for i in range(4)]
    script.append(
        _with_usage(
            AIMessage(content="", tool_calls=[{"name": "compact_conversation", "args": {}, "id": "c1"}]),
            100_000,
        )
    )
    script.append(AIMessage(content="done"))
    backend = MemoryBackend()
    summarizer = ScriptedModel(calls=[], script=[RuntimeError("boom: key sk-secret")])
    agent_model = ScriptedModel(calls=[], script=script)
    cfg = CompactionConfig(trigger=("tokens", 100_000), keep=("messages", 2), max_consecutive_failures=0)
    mw = CompactionMiddleware(model=summarizer, backend=backend, config=cfg)
    agent = create_agent(model=agent_model, tools=[execute], middleware=[mw, CompactionToolMiddleware(mw)])
    result = await agent.ainvoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})

    reply = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "c1"][0]
    assert "Compaction failed (RuntimeError)" in reply.content
    # Raw provider error text is not shown to the model.
    assert "sk-secret" not in reply.content
    assert backend.files == {}


def test_compact_tool_failure_reply_hides_error_text() -> None:
    script = [_with_usage(_exec_pair(i), 20_000 * (i + 1)) for i in range(4)]
    script.append(
        _with_usage(
            AIMessage(content="", tool_calls=[{"name": "compact_conversation", "args": {}, "id": "c1"}]),
            100_000,
        )
    )
    script.append(AIMessage(content="done"))
    summarizer = ScriptedModel(calls=[], script=[RuntimeError("401 for key sk-secret")])
    agent_model = ScriptedModel(calls=[], script=script)
    cfg = CompactionConfig(trigger=("tokens", 100_000), keep=("messages", 2), max_consecutive_failures=0)
    mw = CompactionMiddleware(model=summarizer, backend=MemoryBackend(), config=cfg)
    agent = create_agent(model=agent_model, tools=[execute], middleware=[mw, CompactionToolMiddleware(mw)])
    result = agent.invoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})

    reply = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "c1"][0]
    assert "Compaction failed (RuntimeError)" in reply.content
    assert "sk-secret" not in reply.content
    assert mw._thread_states["t"].event is None


@pytest.mark.parametrize("keep", [("messages", 0), ("tokens", 1)])
def test_compact_tool_keeps_its_own_tool_call(keep: tuple) -> None:
    script = [_with_usage(_exec_pair(i), 20_000 * (i + 1)) for i in range(4)]
    script.append(
        _with_usage(
            AIMessage(content="", tool_calls=[{"name": "compact_conversation", "args": {}, "id": "c1"}]),
            100_000,
        )
    )
    script.append(AIMessage(content="done"))
    summarizer = ScriptedModel(calls=[], script=[])
    agent_model = ScriptedModel(calls=[], script=script)
    cfg = CompactionConfig(trigger=("tokens", 100_000), keep=keep)
    mw = CompactionMiddleware(model=summarizer, backend=MemoryBackend(), config=cfg)
    agent = create_agent(model=agent_model, tools=[execute], middleware=[mw, CompactionToolMiddleware(mw)])
    agent.invoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})

    assert len(summarizer.calls) == 1
    # The summarizer gets no dangling call, the model no orphaned result.
    assert "c1" not in _tool_ids(summarizer.calls[0])
    last_call = [m for m in agent_model.calls[-1] if not isinstance(m, SystemMessage)]
    assert "SUMMARY OF EARLIER WORK" in str(last_call[0].content)
    assert _orphans(last_call) == []


def test_transcript_accumulates_each_message_once_across_compactions() -> None:
    script = [_exec_pair(i) for i in range(10)] + [AIMessage(content="done")]
    backend = MemoryBackend()
    cfg = CompactionConfig(trigger=("messages", 8), keep=("messages", 3), collapse=CollapseConfig(enabled=False))
    mw, _, summarizer, result = _run_agent(script, cfg, backend=backend)

    assert len(summarizer.calls) >= 2
    transcript = backend.files["/conversation_history/t1.md"]
    assert transcript.count("## Compacted at") == len(summarizer.calls)
    # The summary messages themselves are not written back to the transcript.
    assert "SUMMARY OF EARLIER WORK" not in transcript
    # Every summarized tool call appears exactly once, the kept ones not yet.
    event = mw._thread_states["t1"].event
    assert event is not None
    summarized = _tool_ids(result["messages"][: event["cutoff_index"]])
    kept = _tool_ids(result["messages"][event["cutoff_index"] :])
    assert summarized
    for call_id in summarized:
        assert transcript.count(f"'id': '{call_id}'") == 1
    for call_id in kept:
        assert f"'id': '{call_id}'" not in transcript


def test_successful_compaction_resets_the_failure_counter() -> None:
    script = [_exec_pair(i) for i in range(6)] + [AIMessage(content="done")]
    cfg = CompactionConfig(trigger=("messages", 8), keep=("messages", 3), max_consecutive_failures=3)
    mw, _, summarizer, _ = _run_agent(script, cfg, summarizer_script=[RuntimeError("boom")])

    assert len(summarizer.calls) >= 2
    state = mw._thread_states["t1"]
    assert state.failures == 0
    assert state.event is not None
