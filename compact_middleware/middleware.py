"""Main middleware classes for compaction.

``CompactionMiddleware`` — automatic compaction via ``wrap_model_call()``.
``CompactionToolMiddleware`` — exposes ``compact_conversation`` tool for manual use.

These follow the DeepAgents ``AgentMiddleware`` protocol and are drop-in
replacements for the built-in ``SummarizationMiddleware``.

**Compatibility note**: LangChain 1.2.x's agent factory ignores
``Command(update={...})`` returned by middleware, so this implementation
stores compaction state on the middleware *instance* (keyed by thread ID)
rather than relying on LangGraph state updates. The LLM always sees the
compacted message view; the raw state keeps growing but is never sent to
the model.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import re
import threading
import uuid
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from langchain.agents.middleware.types import AgentMiddleware, AgentState
from langchain.tools import ToolRuntime

try:
    from langchain_core.exceptions import ContextOverflowError
except ImportError:

    class ContextOverflowError(Exception):  # type: ignore[no-redef]
        pass


from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    get_buffer_string,
)
from langgraph.config import get_config
from langgraph.types import Command
from pydantic import BaseModel

from compact_middleware.compaction import (
    acompact_conversation,
    apartial_compact_conversation,
    compact_conversation,
    partial_compact_conversation,
)
from compact_middleware.config import CompactionConfig, ContextSize, compute_compaction_defaults
from compact_middleware.decision import (
    CompactionLevel,
    DecisionResult,
    compute_auto_compact_threshold,
    evaluate,
    get_max_input_tokens,
)
from compact_middleware.restoration import (
    abuild_restoration_context,
    build_restoration_context,
)
from compact_middleware.state import CompactionEvent, CompactionState
from compact_middleware.tokens import estimate_tokens, token_count_with_estimation

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from deepagents.backends.protocol import BackendProtocol

    BACKEND_TYPES = BackendProtocol | Callable[[Any], BackendProtocol]
    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain.chat_models import BaseChatModel
    from langchain_core.runnables.config import RunnableConfig
    from langchain_core.tools import BaseTool
    from langgraph.runtime import Runtime

logger = logging.getLogger(__name__)

_UNSAFE_PATH_CHARS = re.compile(r"[^A-Za-z0-9_.-]")


def _resolve_model(model: str) -> BaseChatModel:
    """Resolve a ``"provider:model"`` string to a chat model.

    Uses DeepAgents' resolver when the optional ``deepagents`` extra is
    installed (so model strings behave exactly as in ``create_deep_agent``),
    and LangChain's ``init_chat_model`` otherwise.
    """
    try:
        from deepagents._models import resolve_model
    except ImportError:
        from langchain.chat_models import init_chat_model

        return init_chat_model(model)
    return resolve_model(model)


def _append_to_system_message(
    system_message: SystemMessage | None,
    text: str,
) -> SystemMessage:
    """Return a new system message with ``text`` appended as a text block."""
    blocks: list[Any] = list(system_message.content_blocks) if system_message else []
    if blocks:
        text = f"\n\n{text}"
    blocks.append({"type": "text", "text": text})
    return SystemMessage(content_blocks=blocks)


# ---------------------------------------------------------------------------
# Instance-level compaction state (bypasses broken Command(update={}))
# ---------------------------------------------------------------------------


@dataclass
class _ThreadCompactionState:
    """Per-thread compaction state stored on the middleware instance.

    LangChain 1.2.x does not process ``Command(update={...})`` returned
    from middleware, so we track compaction state here instead of in
    LangGraph's agent state.
    """

    event: CompactionEvent | None = None
    """Last compaction event (cutoff index + summary message)."""

    failures: int = 0
    """Consecutive auto-compaction failures (circuit breaker)."""

    cleared_tool_ids: set[str] = field(default_factory=set)
    """Tool results already cleared by microcompaction (kept cleared)."""


# ---------------------------------------------------------------------------
# System prompt for the compact tool
# ---------------------------------------------------------------------------

COMPACTION_SYSTEM_PROMPT = """\
## Compact Conversation Tool `compact_conversation`

You have access to a `compact_conversation` tool. This tool refreshes your \
context window to reduce context bloat and costs.

You should use the tool when:
- The user asks to move on to a completely new task for which previous \
context is likely irrelevant.
- You have finished extracting or synthesizing a result and previous \
working context is no longer needed.
- The conversation is getting long and you want to free up context window space.
"""


# The exception message is logged but not shown to the model: provider
# errors can carry request details that should not end up in the
# conversation (or be repeated to the user).
_COMPACT_TOOL_FAILED = (
    "Compaction failed ({error}); the conversation was left unchanged. "
    "Continue with the task."
)


class CompactConversationSchema(BaseModel):
    """Input schema for the compact_conversation tool."""


# ---------------------------------------------------------------------------
# CompactionMiddleware — automatic compaction
# ---------------------------------------------------------------------------


class CompactionMiddleware(AgentMiddleware):
    """Advanced compaction middleware with multi-level decision cascade.

    Combines Claude Code's compaction techniques with DeepAgents' composable
    middleware architecture.  Replaces the built-in ``SummarizationMiddleware``.

    **State handling**: compaction metadata (cutoff, summary, failure count)
    is stored on the middleware *instance* rather than in LangGraph state.
    This is necessary because LangChain 1.2.x ignores ``Command(update=…)``
    returned from ``wrap_model_call``.  The raw message list in LangGraph
    state keeps growing, but the middleware always reconstructs the compacted
    "effective" view before passing messages to the LLM.

    Usage::

        mw = CompactionMiddleware(model=model, backend=backend)
        agent = create_deep_agent(middleware=[mw])
    """

    state_schema = CompactionState

    def __init__(
        self,
        model: str | BaseChatModel,
        *,
        backend: BACKEND_TYPES,
        config: CompactionConfig | None = None,
        max_tracked_threads: int = 10_000,
    ) -> None:
        if isinstance(model, str):
            model = _resolve_model(model)
        if max_tracked_threads < 1:
            raise ValueError("max_tracked_threads must be >= 1")

        self._model: BaseChatModel = model
        self._backend = backend

        self._max_input_tokens = get_max_input_tokens(
            getattr(model, "profile", None)
        )

        if config is None:
            config = compute_compaction_defaults(model)
            config = dataclasses.replace(config, trigger=self._default_trigger(model, config))
        elif config.trigger is None:
            # ``trigger=None`` means "model-aware default" (see CompactionConfig).
            # Without this, any custom config that only tweaks a sub-config
            # silently disabled automatic compaction altogether.
            config = dataclasses.replace(config, trigger=self._default_trigger(model, config))
        self._config = config

        # Per-thread compaction state (keyed by thread_id).
        # Protected by a lock for safety across concurrent async tasks.
        self._lock = threading.Lock()
        # Least-recently-used threads are evicted beyond ``max_tracked_threads``
        # so a long-running server does not keep every summary forever. An
        # evicted thread is simply re-compacted when it next needs it.
        self._thread_states: OrderedDict[str, _ThreadCompactionState] = OrderedDict()
        self._max_tracked_threads = max_tracked_threads

        # Stable fallback ID when no thread_id is in the LangGraph config.
        # Generated once at init so every call within the same middleware
        # instance maps to the same compaction state.
        self._fallback_thread_id = f"session_{uuid.uuid4().hex[:8]}"

    def _default_trigger(
        self, model: BaseChatModel, config: CompactionConfig
    ) -> ContextSize | list[ContextSize] | None:
        """Model-aware default trigger, honouring the summary headroom.

        Besides the fractional default, compaction also fires once fewer than
        ``max_output_tokens_for_summary + autocompact_buffer_tokens`` tokens
        of the context window are left (Claude Code's ``autoCompact.ts``
        threshold), so the summary call itself still fits.
        """
        trigger = compute_compaction_defaults(model).trigger
        if self._max_input_tokens is None or trigger is None:
            return trigger
        threshold = compute_auto_compact_threshold(self._max_input_tokens, config)
        if threshold <= 0:
            # Window smaller than the reserved headroom: the fraction alone
            # is the only usable trigger.
            return trigger
        triggers = trigger if isinstance(trigger, list) else [trigger]
        return [*triggers, ("tokens", threshold)]

    @property
    def config(self) -> CompactionConfig:
        return self._config

    # --- Per-thread state helpers ---

    def _get_thread_state(
        self,
        thread_id: str,
        messages: list[AnyMessage] | None = None,
    ) -> _ThreadCompactionState:
        """Return the per-thread state, discarding it if it is stale.

        When ``messages`` is given, a stored compaction event is only kept if
        it still matches that history (see :meth:`_event_matches`). This
        matters most without a ``thread_id``: every invocation then shares
        one fallback key, and a summary of one conversation must never be
        spliced into another (that both corrupts the new conversation and
        leaks the old one's content to whoever sent it).
        """
        with self._lock:
            ts = self._thread_states.get(thread_id)
            if ts is None or (
                messages is not None
                and ts.event is not None
                and not self._event_matches(ts.event, messages)
            ):
                if ts is not None:
                    logger.warning(
                        "Discarding compaction state for thread %s: it does not "
                        "match the current message history",
                        thread_id,
                    )
                ts = _ThreadCompactionState()
                self._thread_states[thread_id] = ts
            self._touch(thread_id)
            return ts

    def _touch(self, thread_id: str) -> None:
        """Mark ``thread_id`` as recently used and evict the oldest (lock held)."""
        self._thread_states.move_to_end(thread_id)
        while len(self._thread_states) > self._max_tracked_threads:
            self._thread_states.popitem(last=False)

    @staticmethod
    def _message_fingerprint(msg: AnyMessage) -> str:
        if msg.id:
            return f"id:{msg.id}"
        digest = hashlib.sha256(
            f"{msg.type}\x00{msg.content!r}".encode("utf-8", "replace")
        ).hexdigest()
        return f"sha256:{digest}"

    @classmethod
    def _event_matches(cls, event: CompactionEvent, messages: list[AnyMessage]) -> bool:
        cutoff = event.get("cutoff_index")
        anchor = event.get("anchor")
        if not isinstance(cutoff, int) or cutoff < 1 or cutoff > len(messages):
            return False
        if anchor is None:
            return True
        return cls._message_fingerprint(messages[cutoff - 1]) == anchor

    def _save_compaction_event(
        self,
        thread_id: str,
        event: CompactionEvent,
        state_messages: list[AnyMessage],
    ) -> None:
        event["history_length"] = len(state_messages)
        cutoff = event["cutoff_index"]
        if 0 < cutoff <= len(state_messages):
            # Remember the last summarized message so the event can later be
            # checked against the history it is applied to.
            event["anchor"] = self._message_fingerprint(state_messages[cutoff - 1])
        with self._lock:
            ts = self._thread_states.setdefault(
                thread_id, _ThreadCompactionState()
            )
            ts.event = event
            ts.failures = 0  # reset on success
            self._touch(thread_id)

    def _increment_failures(self, thread_id: str) -> None:
        with self._lock:
            ts = self._thread_states.setdefault(
                thread_id, _ThreadCompactionState()
            )
            ts.failures += 1
            self._touch(thread_id)

    # --- Backend resolution ---

    def _get_backend(
        self, state: AgentState, runtime: Runtime
    ) -> BackendProtocol:
        if callable(self._backend):
            config = cast("RunnableConfig", getattr(runtime, "config", {}))
            tool_runtime = ToolRuntime(
                state=state,
                context=runtime.context,
                stream_writer=runtime.stream_writer,
                store=runtime.store,
                config=config,
                tool_call_id=None,
            )
            return self._backend(tool_runtime)
        return self._backend

    # --- Thread ID / history path ---

    def _get_thread_id(self) -> str:
        try:
            config = get_config()
            thread_id = config.get("configurable", {}).get("thread_id")
            if thread_id is not None:
                return str(thread_id)
        except RuntimeError:
            pass
        # Stable fallback — same ID for every call on this middleware instance.
        # If users need multi-conversation support they must pass thread_id
        # in the LangGraph configurable.
        return self._fallback_thread_id

    def _get_history_path(self, thread_id: str) -> str:
        """Backend path of the transcript for ``thread_id``.

        ``thread_id`` often comes straight from API callers, so it is reduced
        to a safe file name: without this, an id such as ``../../memory/AGENTS``
        would let a caller append conversation text to arbitrary backend files.
        Ids that had to be changed get a short hash so distinct ids never
        collide.
        """
        safe = _UNSAFE_PATH_CHARS.sub("_", thread_id).strip(".")[:80]
        if not safe or safe != thread_id:
            digest = hashlib.sha256(thread_id.encode("utf-8", "replace")).hexdigest()[:12]
            safe = f"{safe or 'thread'}-{digest}"
        prefix = self._config.history_path_prefix.rstrip("/")
        return f"{prefix}/{safe}.md"

    # --- Message utils ---

    @staticmethod
    def _is_summary_message(msg: AnyMessage) -> bool:
        if not isinstance(msg, HumanMessage):
            return False
        source = msg.additional_kwargs.get("lc_source", "")
        return source in ("compaction", "summarization")

    @staticmethod
    def _apply_event_to_messages(
        messages: list[AnyMessage],
        event: CompactionEvent | None,
    ) -> list[AnyMessage]:
        """Reconstruct effective messages from state + compaction event."""
        if event is None:
            return list(messages)

        try:
            summary_msg = event["summary_message"]
            cutoff_idx = event["cutoff_index"]
        except (KeyError, TypeError) as exc:
            logger.warning("Malformed compaction event: %s", exc)
            return list(messages)

        if cutoff_idx > len(messages):
            # Never replace a history we do not recognise with a summary of
            # some other one; fall back to the raw messages instead.
            logger.warning(
                "Compaction cutoff %d > message count %d; ignoring event",
                cutoff_idx,
                len(messages),
            )
            return list(messages)

        return [summary_msg, *messages[cutoff_idx:]]

    @staticmethod
    def _usage_floor(event: CompactionEvent | None) -> int:
        """First effective-list index whose API usage postdates ``event``.

        Effective list = ``[summary, *state[cutoff:]]``, so state index ``k``
        maps to effective index ``k - cutoff + 1``. Messages that were already
        in the history when compaction ran (e.g. the AIMessage that called
        ``compact_conversation``) report the pre-compaction context size;
        anchoring on them would re-trigger compaction immediately.
        """
        if event is None:
            return 0
        history_length = event.get("history_length")
        cutoff = event.get("cutoff_index")
        if not isinstance(history_length, int) or not isinstance(cutoff, int):
            return 0
        return max(0, history_length - cutoff + 1)

    @staticmethod
    def _compute_state_cutoff(
        event: CompactionEvent | None,
        effective_cutoff: int,
    ) -> int:
        """Translate effective-list cutoff to absolute state index."""
        if event is None:
            return effective_cutoff
        prior_cutoff = event.get("cutoff_index")
        if not isinstance(prior_cutoff, int):
            return effective_cutoff
        return prior_cutoff + effective_cutoff - 1

    # --- Backend offloading ---

    def _offload_to_backend(
        self,
        backend: BackendProtocol,
        messages: list[AnyMessage],
        thread_id: str,
    ) -> str | None:
        path = self._get_history_path(thread_id)
        filtered = [m for m in messages if not self._is_summary_message(m)]

        timestamp = datetime.now(UTC).isoformat()
        new_section = (
            f"## Compacted at {timestamp}\n\n"
            f"{get_buffer_string(filtered)}\n\n"
        )

        existing_content = ""
        try:
            responses = backend.download_files([path])
            if (
                responses
                and responses[0].content is not None
                and getattr(responses[0], "error", None) is None
            ):
                raw = responses[0].content
                existing_content = (
                    raw.decode("utf-8") if isinstance(raw, bytes) else raw
                )
        except Exception:
            logger.debug("No existing history at %s", path, exc_info=True)

        combined = existing_content + new_section
        try:
            result = (
                backend.edit(path, existing_content, combined)
                if existing_content
                else backend.write(path, combined)
            )
            if result is None or getattr(result, "error", None):
                logger.warning("Failed to offload to %s", path)
                return None
        except Exception:
            logger.warning("Exception offloading to %s", path, exc_info=True)
            return None

        logger.debug("Offloaded %d messages to %s", len(filtered), path)
        return path

    async def _aoffload_to_backend(
        self,
        backend: BackendProtocol,
        messages: list[AnyMessage],
        thread_id: str,
    ) -> str | None:
        path = self._get_history_path(thread_id)
        filtered = [m for m in messages if not self._is_summary_message(m)]

        timestamp = datetime.now(UTC).isoformat()
        new_section = (
            f"## Compacted at {timestamp}\n\n"
            f"{get_buffer_string(filtered)}\n\n"
        )

        existing_content = ""
        try:
            responses = await backend.adownload_files([path])
            if (
                responses
                and responses[0].content is not None
                and getattr(responses[0], "error", None) is None
            ):
                raw = responses[0].content
                existing_content = (
                    raw.decode("utf-8") if isinstance(raw, bytes) else raw
                )
        except Exception:
            logger.debug("No existing history at %s", path, exc_info=True)

        combined = existing_content + new_section
        try:
            result = (
                await backend.aedit(path, existing_content, combined)
                if existing_content
                else await backend.awrite(path, combined)
            )
            if result is None or getattr(result, "error", None):
                logger.warning("Failed to offload to %s", path)
                return None
        except Exception:
            logger.warning("Exception offloading to %s", path, exc_info=True)
            return None

        logger.debug("Offloaded %d messages to %s", len(filtered), path)
        return path

    # --- Cutoff determination ---

    def _determine_cutoff_index(self, messages: list[AnyMessage]) -> int:
        cutoff = self._raw_cutoff_index(messages)
        return self._adjust_cutoff_for_tool_pairs(messages, cutoff)

    @staticmethod
    def _adjust_cutoff_for_tool_pairs(messages: list[AnyMessage], cutoff: int) -> int:
        """Move ``cutoff`` so it never separates a tool call from its results.

        If the preserved tail would start with ``ToolMessage`` objects, the
        ``AIMessage`` that issued those calls would be summarized away. The
        model would then receive orphaned tool results, and the summarizer a
        dangling tool call -- both are rejected by the Anthropic and OpenAI
        APIs. Prefer keeping the whole exchange; if that would keep
        everything, summarize the whole exchange instead.
        """
        if cutoff <= 0 or cutoff >= len(messages):
            return cutoff
        if not isinstance(messages[cutoff], ToolMessage):
            return cutoff

        start = cutoff
        while start > 0 and isinstance(messages[start], ToolMessage):
            start -= 1
        issuer = messages[start]
        if start > 0 and isinstance(issuer, AIMessage) and issuer.tool_calls:
            return start

        end = cutoff
        while end < len(messages) and isinstance(messages[end], ToolMessage):
            end += 1
        return end

    def _raw_cutoff_index(self, messages: list[AnyMessage]) -> int:
        keep_type, keep_value = self._config.keep

        if keep_type == "messages":
            n = int(keep_value)
            return max(0, len(messages) - n)

        if keep_type == "fraction":
            if self._max_input_tokens is None:
                return max(0, len(messages) - 20)
            target = int(self._max_input_tokens * keep_value)
            tokens_kept = 0
            for i in range(len(messages) - 1, -1, -1):
                from compact_middleware.tokens import estimate_message_tokens

                if tokens_kept + estimate_message_tokens(messages[i]) > target:
                    return i + 1
                tokens_kept += estimate_message_tokens(messages[i])
            return 0

        if keep_type == "tokens":
            target = int(keep_value)
            tokens_kept = 0
            for i in range(len(messages) - 1, -1, -1):
                from compact_middleware.tokens import estimate_message_tokens

                if tokens_kept + estimate_message_tokens(messages[i]) > target:
                    return i + 1
                tokens_kept += estimate_message_tokens(messages[i])
            return 0

        return len(messages)

    # --- Enrichment helpers ---

    @staticmethod
    def _enrich_summary(
        new_messages: list[AnyMessage],
        restoration: str,
        file_path: str | None,
    ) -> list[AnyMessage]:
        """Append restoration context and transcript path to the summary."""
        if not new_messages or not isinstance(new_messages[0], HumanMessage):
            return new_messages

        content = new_messages[0].content
        kwargs = new_messages[0].additional_kwargs

        if restoration and isinstance(content, str):
            content = content + restoration

        if file_path and isinstance(content, str) and file_path not in content:
            content = content + f"\n\nFull transcript at: {file_path}"

        if content != new_messages[0].content:
            new_messages[0] = HumanMessage(
                content=content, additional_kwargs=kwargs
            )

        return new_messages

    # --- Response timestamps (needed by time-based microcompaction) ---

    @staticmethod
    def _stamp_response(response: Any) -> Any:
        """Record when each AIMessage in ``response`` was produced.

        Time-based microcompaction measures the gap since the last assistant
        message, but chat models do not put a timestamp on their messages,
        so without this the feature could never fire. The timestamp goes in
        ``response_metadata``, which providers never send back to the API.
        """
        now = datetime.now(UTC).isoformat()
        messages = response.result if hasattr(response, "result") else [response]
        for msg in messages:
            if isinstance(msg, AIMessage) and isinstance(msg.response_metadata, dict):
                msg.response_metadata.setdefault("timestamp", now)
        return response

    def _timestamping(
        self, handler: Callable[[ModelRequest], ModelResponse]
    ) -> Callable[[ModelRequest], ModelResponse]:
        def wrapped(request: ModelRequest) -> ModelResponse:
            return cast("ModelResponse", self._stamp_response(handler(request)))

        return wrapped

    def _atimestamping(
        self, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> Callable[[ModelRequest], Awaitable[ModelResponse]]:
        async def wrapped(request: ModelRequest) -> ModelResponse:
            return cast("ModelResponse", self._stamp_response(await handler(request)))

        return wrapped

    # ======================================================================
    # wrap_model_call — SYNC
    # ======================================================================

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Process messages before model call with multi-level compaction.

        1. Reconstruct effective messages from instance-level compaction state
        2. Run lightweight cascade (collapse, truncate, microcompact)
        3. If still over threshold: full/partial LLM compaction
        4. On ContextOverflowError: fallback to compaction
        5. Call handler with the (possibly compacted) messages
        """
        handler = self._timestamping(handler)
        thread_id = self._get_thread_id()
        ts = self._get_thread_state(thread_id, request.messages)

        effective = self._apply_event_to_messages(request.messages, ts.event)

        decision = evaluate(
            effective,
            request.system_message,
            request.tools,
            self._config,
            self._max_input_tokens,
            ts.failures,
            usage_floor=self._usage_floor(ts.event),
            cleared_tool_ids=ts.cleared_tool_ids,
        )
        if decision.microcompact_event is not None:
            with self._lock:
                ts.cleared_tool_ids.update(decision.microcompact_event["cleared_tool_ids"])

        # No full compaction needed — try the call with lightweight fixes
        if not decision.needs_full_compaction and not decision.needs_partial_compaction:
            try:
                return handler(request.override(messages=decision.messages))
            except ContextOverflowError:
                decision = dataclasses.replace(
                    decision,
                    level=CompactionLevel.FULL,
                    needs_full_compaction=True,
                    needs_partial_compaction=False,
                )

        return self._perform_compaction_sync(
            request, handler, decision, ts.event, thread_id, effective
        )

    # ======================================================================
    # awrap_model_call — ASYNC
    # ======================================================================

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Async version of wrap_model_call."""
        handler = self._atimestamping(handler)
        thread_id = self._get_thread_id()
        ts = self._get_thread_state(thread_id, request.messages)

        effective = self._apply_event_to_messages(request.messages, ts.event)

        decision = evaluate(
            effective,
            request.system_message,
            request.tools,
            self._config,
            self._max_input_tokens,
            ts.failures,
            usage_floor=self._usage_floor(ts.event),
            cleared_tool_ids=ts.cleared_tool_ids,
        )
        if decision.microcompact_event is not None:
            with self._lock:
                ts.cleared_tool_ids.update(decision.microcompact_event["cleared_tool_ids"])

        if not decision.needs_full_compaction and not decision.needs_partial_compaction:
            try:
                return await handler(
                    request.override(messages=decision.messages)
                )
            except ContextOverflowError:
                decision = dataclasses.replace(
                    decision,
                    level=CompactionLevel.FULL,
                    needs_full_compaction=True,
                    needs_partial_compaction=False,
                )

        return await self._perform_compaction_async(
            request, handler, decision, ts.event, thread_id, effective
        )

    # ======================================================================
    # Compaction execution
    # ======================================================================

    def _perform_compaction_sync(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
        decision: DecisionResult,
        prior_event: CompactionEvent | None,
        thread_id: str,
        effective: list[AnyMessage],
    ) -> ModelResponse:
        messages = decision.messages
        cutoff = self._determine_cutoff_index(messages)
        # ``cutoff`` indexes the processed (possibly collapsed) list; the
        # persisted cutoff, the transcript and restoration use the raw
        # effective list so nothing collapsed/truncated/cleared is lost.
        effective_cutoff = decision.source_index(cutoff, len(effective))
        original_prefix = effective[:effective_cutoff]

        if cutoff <= 0:
            return handler(request.override(messages=messages))

        backend = self._get_backend(request.state, request.runtime)

        # Generate summary
        try:
            if decision.needs_partial_compaction:
                new_messages, _, _ = partial_compact_conversation(
                    messages,
                    self._model,
                    self._config,
                    cutoff_index=cutoff,
                    direction="up_to",
                )
                strategy = "partial"
            else:
                new_messages, _, _ = compact_conversation(
                    messages,
                    self._model,
                    self._config,
                    cutoff_index=cutoff,
                )
                strategy = "full"
        except Exception:
            logger.exception("Compaction failed")
            self._increment_failures(thread_id)
            return handler(request.override(messages=messages))

        # Offload only once the summary exists: a failed attempt must not
        # append a transcript section that the retry will append again.
        file_path = self._offload_to_backend(backend, original_prefix, thread_id)
        if file_path is None:
            warnings.warn(
                "Backend offload failed — older messages will not be recoverable.",
                stacklevel=2,
            )

        # Post-compaction restoration
        restoration = build_restoration_context(
            backend,
            original_prefix,
            dict(request.state),
            self._config.restoration,
        )
        new_messages = self._enrich_summary(new_messages, restoration, file_path)

        # Save compaction state on the instance
        state_cutoff = self._compute_state_cutoff(prior_event, effective_cutoff)
        self._save_compaction_event(
            thread_id,
            CompactionEvent(
                cutoff_index=state_cutoff,
                summary_message=(
                    cast("HumanMessage", new_messages[0])
                    if new_messages
                    else HumanMessage(content="[compaction failed]")
                ),
                file_path=file_path,
                strategy=strategy,
                tokens_before=decision.tokens_before,
                tokens_after=estimate_tokens(new_messages),
            ),
            request.messages,
        )

        logger.info(
            "[COMPACTION] %s — %d msgs → %d msgs (thread %s)",
            strategy,
            len(messages),
            len(new_messages),
            thread_id,
        )

        return handler(request.override(messages=new_messages))

    async def _perform_compaction_async(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
        decision: DecisionResult,
        prior_event: CompactionEvent | None,
        thread_id: str,
        effective: list[AnyMessage],
    ) -> ModelResponse:
        messages = decision.messages
        cutoff = self._determine_cutoff_index(messages)
        # ``cutoff`` indexes the processed (possibly collapsed) list; the
        # persisted cutoff, the transcript and restoration use the raw
        # effective list so nothing collapsed/truncated/cleared is lost.
        effective_cutoff = decision.source_index(cutoff, len(effective))
        original_prefix = effective[:effective_cutoff]

        if cutoff <= 0:
            return await handler(request.override(messages=messages))

        backend = self._get_backend(request.state, request.runtime)

        # Generate summary
        try:
            if decision.needs_partial_compaction:
                new_messages, _, _ = await apartial_compact_conversation(
                    messages,
                    self._model,
                    self._config,
                    cutoff_index=cutoff,
                    direction="up_to",
                )
                strategy = "partial"
            else:
                new_messages, _, _ = await acompact_conversation(
                    messages,
                    self._model,
                    self._config,
                    cutoff_index=cutoff,
                )
                strategy = "full"
        except Exception:
            logger.exception("Compaction failed")
            self._increment_failures(thread_id)
            return await handler(request.override(messages=messages))

        # Offload only once the summary exists (see the sync path): running
        # both concurrently appended a transcript section for every failed
        # attempt, so each retry duplicated it.
        file_path = await self._aoffload_to_backend(backend, original_prefix, thread_id)
        if file_path is None:
            warnings.warn(
                "Backend offload failed — older messages will not be recoverable.",
                stacklevel=2,
            )

        # Async restoration
        restoration = await abuild_restoration_context(
            backend,
            original_prefix,
            dict(request.state),
            self._config.restoration,
        )
        new_messages = self._enrich_summary(new_messages, restoration, file_path)

        state_cutoff = self._compute_state_cutoff(prior_event, effective_cutoff)
        self._save_compaction_event(
            thread_id,
            CompactionEvent(
                cutoff_index=state_cutoff,
                summary_message=(
                    cast("HumanMessage", new_messages[0])
                    if new_messages
                    else HumanMessage(content="[compaction failed]")
                ),
                file_path=file_path,
                strategy=strategy,
                tokens_before=decision.tokens_before,
                tokens_after=estimate_tokens(new_messages),
            ),
            request.messages,
        )

        logger.info(
            "[COMPACTION] %s — %d msgs → %d msgs (thread %s)",
            strategy,
            len(messages),
            len(new_messages),
            thread_id,
        )

        return await handler(request.override(messages=new_messages))


# ---------------------------------------------------------------------------
# CompactionToolMiddleware — manual compact tool
# ---------------------------------------------------------------------------


class CompactionToolMiddleware(AgentMiddleware):
    """Middleware providing a ``compact_conversation`` tool.

    Composes with a ``CompactionMiddleware`` instance and reuses its
    engine.  Manual compaction is gated by an eligibility check (~50%
    of auto-trigger threshold).

    Usage::

        mw = CompactionMiddleware(model=model, backend=backend)
        tool_mw = CompactionToolMiddleware(mw)
        agent = create_deep_agent(middleware=[mw, tool_mw])
    """

    state_schema = CompactionState

    def __init__(self, compaction: CompactionMiddleware) -> None:
        self._compaction = compaction
        self.tools: list[BaseTool] = [self._create_compact_tool()]

    def _create_compact_tool(self) -> BaseTool:
        from langchain_core.tools import StructuredTool

        mw = self

        def sync_compact(runtime: ToolRuntime) -> Command[Any]:
            return mw._run_compact(runtime)

        async def async_compact(runtime: ToolRuntime) -> Command[Any]:
            return await mw._arun_compact(runtime)

        return StructuredTool.from_function(
            name="compact_conversation",
            description=(
                "Compact the conversation by summarizing older messages "
                "into a concise summary. Use this proactively when the "
                "conversation is getting long to free up context window "
                "space. This tool takes no arguments."
            ),
            func=sync_compact,
            coroutine=async_compact,
        )

    def _is_eligible_for_compaction(
        self, messages: list[AnyMessage], usage_floor: int = 0
    ) -> bool:
        config = self._compaction.config
        trigger = config.trigger
        if trigger is None:
            return False

        conditions = trigger if isinstance(trigger, list) else [trigger]
        total_tokens = token_count_with_estimation(messages, usage_floor=usage_floor)
        max_input = self._compaction._max_input_tokens

        for kind, value in conditions:
            if kind == "tokens":
                if total_tokens >= int(value * 0.5):
                    return True
            elif kind == "fraction" and max_input is not None:
                if total_tokens >= int(max_input * value * 0.5):
                    return True
            elif kind == "messages" and len(messages) >= int(value * 0.5):
                return True
        return False

    def _tool_cutoff(self, effective: list[AnyMessage]) -> int:
        """Cutoff for the tool, never past the message that called the tool.

        While the tool runs, the history ends with the ``AIMessage`` that
        issued the ``compact_conversation`` call, and the tool's own result
        is appended after compaction. Summarizing that ``AIMessage`` (e.g.
        with ``keep=("messages", 0)`` or a small token ``keep``) left the
        tool result orphaned in the next model call and sent the summarizer
        a tool call without results; both are rejected by the APIs.
        """
        cutoff = self._compaction._determine_cutoff_index(effective)
        if effective and isinstance(effective[-1], AIMessage) and effective[-1].tool_calls:
            cutoff = min(cutoff, len(effective) - 1)
        return cutoff

    @staticmethod
    def _tool_message(tool_call_id: str, text: str) -> Command[Any]:
        return Command(
            update={
                "messages": [
                    ToolMessage(content=text, tool_call_id=tool_call_id)
                ],
            }
        )

    def _run_compact(self, runtime: ToolRuntime) -> Command[Any]:
        c = self._compaction
        tool_call_id = runtime.tool_call_id or ""
        thread_id = c._get_thread_id()
        messages = runtime.state.get("messages", [])
        ts = c._get_thread_state(thread_id, messages)
        effective = c._apply_event_to_messages(messages, ts.event)

        if not self._is_eligible_for_compaction(effective, c._usage_floor(ts.event)):
            return self._tool_message(
                tool_call_id,
                "Nothing to compact yet — conversation is within the token budget.",
            )

        cutoff = self._tool_cutoff(effective)
        if cutoff == 0:
            return self._tool_message(
                tool_call_id,
                "Nothing to compact yet — conversation is within the token budget.",
            )

        try:
            to_summarize = effective[:cutoff]

            new_messages, _, _ = compact_conversation(
                effective, c._model, c._config, cutoff_index=cutoff
            )

            # Backend offload
            backend_obj = c._backend
            if callable(backend_obj):
                backend_obj = backend_obj(runtime)
            file_path = c._offload_to_backend(
                backend_obj, to_summarize, thread_id
            )

            # Restoration
            restoration = build_restoration_context(
                backend_obj,
                to_summarize,
                dict(runtime.state),
                c._config.restoration,
            )
            new_messages = c._enrich_summary(
                new_messages, restoration, file_path
            )
        except Exception as exc:
            logger.exception("compact_conversation tool failed")
            return self._tool_message(
                tool_call_id,
                _COMPACT_TOOL_FAILED.format(error=type(exc).__name__),
            )

        # Save on instance state
        state_cutoff = c._compute_state_cutoff(ts.event, cutoff)
        c._save_compaction_event(
            thread_id,
            CompactionEvent(
                cutoff_index=state_cutoff,
                summary_message=cast("HumanMessage", new_messages[0]),
                file_path=file_path,
                strategy="full",
                tokens_before=estimate_tokens(effective),
                tokens_after=estimate_tokens(new_messages),
            ),
            messages,
        )

        return self._tool_message(
            tool_call_id,
            f"Conversation compacted. Summarized {len(to_summarize)} messages.",
        )

    async def _arun_compact(self, runtime: ToolRuntime) -> Command[Any]:
        c = self._compaction
        tool_call_id = runtime.tool_call_id or ""
        thread_id = c._get_thread_id()
        messages = runtime.state.get("messages", [])
        ts = c._get_thread_state(thread_id, messages)
        effective = c._apply_event_to_messages(messages, ts.event)

        if not self._is_eligible_for_compaction(effective, c._usage_floor(ts.event)):
            return self._tool_message(
                tool_call_id,
                "Nothing to compact yet — conversation is within the token budget.",
            )

        cutoff = self._tool_cutoff(effective)
        if cutoff == 0:
            return self._tool_message(
                tool_call_id,
                "Nothing to compact yet — conversation is within the token budget.",
            )

        try:
            to_summarize = effective[:cutoff]

            backend_obj = c._backend
            if callable(backend_obj):
                backend_obj = backend_obj(runtime)

            new_messages, _, _ = await acompact_conversation(
                effective, c._model, c._config, cutoff_index=cutoff
            )
            file_path = await c._aoffload_to_backend(
                backend_obj, to_summarize, thread_id
            )

            restoration = await abuild_restoration_context(
                backend_obj,
                to_summarize,
                dict(runtime.state),
                c._config.restoration,
            )
            new_messages = c._enrich_summary(
                new_messages, restoration, file_path
            )
        except Exception as exc:
            logger.exception("compact_conversation tool failed")
            return self._tool_message(
                tool_call_id,
                _COMPACT_TOOL_FAILED.format(error=type(exc).__name__),
            )

        state_cutoff = c._compute_state_cutoff(ts.event, cutoff)
        c._save_compaction_event(
            thread_id,
            CompactionEvent(
                cutoff_index=state_cutoff,
                summary_message=cast("HumanMessage", new_messages[0]),
                file_path=file_path,
                strategy="full",
                tokens_before=estimate_tokens(effective),
                tokens_after=estimate_tokens(new_messages),
            ),
            messages,
        )

        return self._tool_message(
            tool_call_id,
            f"Conversation compacted. Summarized {len(to_summarize)} messages.",
        )

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Inject compact-tool usage nudge into system prompt."""
        new_sys = _append_to_system_message(
            request.system_message, COMPACTION_SYSTEM_PROMPT
        )
        return handler(request.override(system_message=new_sys))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        new_sys = _append_to_system_message(
            request.system_message, COMPACTION_SYSTEM_PROMPT
        )
        return await handler(request.override(system_message=new_sys))


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def create_compaction_middleware(
    model: BaseChatModel,
    backend: BACKEND_TYPES,
    config: CompactionConfig | None = None,
) -> CompactionMiddleware:
    """Create a ``CompactionMiddleware`` with model-aware defaults."""
    return CompactionMiddleware(model=model, backend=backend, config=config)


def create_compaction_tool_middleware(
    model: str | BaseChatModel,
    backend: BACKEND_TYPES,
    config: CompactionConfig | None = None,
) -> CompactionToolMiddleware:
    """Create both compaction middlewares (auto + tool) in one call.

    Returns the ``CompactionToolMiddleware``.  Access the auto-middleware
    via ``tool_mw._compaction``.

    Example::

        tool_mw = create_compaction_tool_middleware("anthropic:claude-sonnet-4-6", backend)
        agent = create_deep_agent(middleware=[tool_mw._compaction, tool_mw])
    """
    if isinstance(model, str):
        model = _resolve_model(model)

    compaction = create_compaction_middleware(model, backend, config)
    return CompactionToolMiddleware(compaction)
