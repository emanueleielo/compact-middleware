"""Configuration for the Compaction Middleware.

All thresholds, budgets, and feature toggles in one place. Mirrors the
constants from Claude Code's ``autoCompact.ts``, ``microCompact.ts``,
``toolResultStorage.ts``, and ``compact.ts``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain.chat_models import BaseChatModel


# ---------------------------------------------------------------------------
# Context size specification (reuses DeepAgents convention)
# ---------------------------------------------------------------------------
# ("tokens", 170_000) | ("messages", 20) | ("fraction", 0.85)
ContextSize = tuple[str, int | float]

_CONTEXT_SIZE_KINDS = ("tokens", "messages", "fraction")


def validate_context_size(name: str, spec: object, *, allow_zero: bool) -> None:
    """Validate a ``ContextSize`` tuple, raising ``ValueError`` if malformed.

    Unknown kinds and out-of-range values used to be ignored silently (an
    unknown trigger kind simply never fired), which made typos such as
    ``("fractions", 0.8)`` or ``("fraction", 80)`` hard to notice.
    """
    if not isinstance(spec, tuple) or len(spec) != 2:
        raise ValueError(f"{name} must be a (kind, value) tuple, got {spec!r}")
    kind, value = spec
    if kind not in _CONTEXT_SIZE_KINDS:
        raise ValueError(f"{name} kind must be one of {_CONTEXT_SIZE_KINDS}, got {kind!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} value must be a number, got {value!r}")
    if kind == "fraction":
        if not 0 < value <= 1:
            raise ValueError(f"{name} fraction must be in (0, 1], got {value!r}")
    elif value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} {kind} must be {'>= 0' if allow_zero else '> 0'}, got {value!r}")


def _warn_unused_fields(config: object, names: tuple[str, ...]) -> None:
    """Warn when a field that has no effect is set to a non-default value."""
    for f in fields(config):  # type: ignore[arg-type]
        if f.name in names and getattr(config, f.name) != f.default:
            warnings.warn(
                f"{type(config).__name__}.{f.name} has no effect and is deprecated; "
                "it will be removed in a future release.",
                FutureWarning,
                stacklevel=4,
            )


@dataclass
class TokenBudgetConfig:
    """Per-tool and per-message token budgets for result truncation."""

    per_tool_chars: int = 50_000
    """Max characters kept per single tool result (Claude Code default: 50k)."""

    per_message_chars: int = 200_000
    """Max aggregate characters per user message (Claude Code default: 200k)."""

    file_preview_chars: int = 5_000
    """Deprecated, has no effect: large results are truncated, not persisted to disk."""

    warning_token_threshold: int = 20_000
    """Deprecated, has no effect (the middleware has no warning UI)."""

    error_token_threshold: int = 20_000
    """Deprecated, has no effect (the middleware has no warning UI)."""

    blocking_token_threshold: int = 3_000
    """Deprecated, has no effect (the middleware never blocks input)."""

    def __post_init__(self) -> None:
        _warn_unused_fields(
            self,
            ("file_preview_chars", "warning_token_threshold", "error_token_threshold", "blocking_token_threshold"),
        )


@dataclass
class MicrocompactConfig:
    """Settings for time-based microcompaction (tool result clearing)."""

    enabled: bool = True
    """Master switch for microcompaction."""

    gap_threshold_minutes: float = 60.0
    """Clear old results when gap since last assistant msg exceeds this."""

    keep_recent: int = 5
    """Always keep this many most-recent compactable tool results."""

    compactable_tools: set[str] = field(default_factory=lambda: {
        "read_file", "execute", "grep", "glob",
        "web_search", "web_fetch", "edit_file", "write_file",
    })
    """Tool names whose results can be cleared by microcompaction."""

    cleared_message: str = "[Old tool result content cleared]"
    """Replacement text for cleared tool results."""


@dataclass
class CollapseConfig:
    """Settings for read/search message collapsing."""

    enabled: bool = True
    """Master switch for message collapsing."""

    min_group_size: int = 2
    """Minimum consecutive read/search tools to form a collapsible group."""

    collapse_tools: set[str] = field(default_factory=lambda: {
        "read_file", "grep", "glob", "web_search",
    })
    """Tool names eligible for collapse grouping."""

    keep_recent: int = 20
    """Never collapse tool calls within the last N messages.

    Collapsing replaces tool results with a badge, so collapsing the
    current working set made the model lose files it had just read (and
    re-read them in a loop). Set to 0 to collapse everything.
    """

    def __post_init__(self) -> None:
        if self.keep_recent < 0:
            raise ValueError("collapse.keep_recent must be >= 0")
        if self.min_group_size < 1:
            raise ValueError("collapse.min_group_size must be >= 1")


@dataclass
class RestorationConfig:
    """Settings for post-compaction context restoration."""

    enabled: bool = True
    """Master switch for post-compaction restoration."""

    max_files: int = 5
    """Maximum number of recently-read files to restore."""

    file_budget_chars: int = 50_000
    """Total character budget for file restoration."""

    per_file_chars: int = 5_000
    """Max characters per restored file."""

    skill_budget_chars: int = 25_000
    """Deprecated, has no effect: skills are not restored."""

    per_skill_chars: int = 5_000
    """Deprecated, has no effect: skills are not restored."""

    restore_plans: bool = True
    """Whether to restore active plan state after compaction."""

    def __post_init__(self) -> None:
        _warn_unused_fields(self, ("skill_budget_chars", "per_skill_chars"))


@dataclass
class TruncateArgsConfig:
    """Settings for truncating large tool-call arguments before compaction."""

    trigger: ContextSize | None = None
    """Threshold that activates truncation. None disables it."""

    keep: ContextSize = ("messages", 20)
    """How many recent messages to leave untouched."""

    max_length: int = 2_000
    """Character limit per argument value before truncation."""

    truncation_text: str = "...(argument truncated)"
    """Suffix appended to truncated arguments."""

    truncate_all_tools: bool = True
    """If True, truncate args for ALL tools (not just write_file/edit_file)."""

    def __post_init__(self) -> None:
        if self.trigger is not None:
            validate_context_size("truncate_args.trigger", self.trigger, allow_zero=False)
        validate_context_size("truncate_args.keep", self.keep, allow_zero=True)
        if self.max_length < 1:
            raise ValueError(f"truncate_args.max_length must be >= 1, got {self.max_length!r}")


@dataclass
class CompactionConfig:
    """Master configuration for the Compaction Middleware.

    Sensible defaults match Claude Code's production settings.
    """

    # --- Auto-compaction trigger ---
    trigger: ContextSize | list[ContextSize] | None = None
    """Threshold(s) that trigger auto-compaction. None = model-aware defaults."""

    keep: ContextSize = ("messages", 20)
    """Context retention policy after compaction."""

    # --- Buffer constants (from Claude Code autoCompact.ts) ---
    autocompact_buffer_tokens: int = 13_000
    """Buffer between effective context window and auto-compact threshold.

    Only used by the model-aware default trigger (``trigger=None`` and a
    model profile with ``max_input_tokens``): compaction then also fires at
    ``max_input_tokens - max_output_tokens_for_summary - autocompact_buffer_tokens``.
    """

    max_output_tokens_for_summary: int = 20_000
    """Tokens reserved for compaction summary output (see ``autocompact_buffer_tokens``)."""

    # --- Circuit breaker ---
    max_consecutive_failures: int = 3
    """Stop auto-compaction after this many consecutive failures."""

    # --- PTL error recovery ---
    ptl_max_retries: int = 3
    """Max retries on prompt-too-long errors."""

    # --- Sub-configs ---
    token_budget: TokenBudgetConfig = field(default_factory=TokenBudgetConfig)
    microcompact: MicrocompactConfig = field(default_factory=MicrocompactConfig)
    collapse: CollapseConfig = field(default_factory=CollapseConfig)
    restoration: RestorationConfig = field(default_factory=RestorationConfig)
    truncate_args: TruncateArgsConfig = field(default_factory=TruncateArgsConfig)

    # --- Compaction strategy ---
    prefer_partial: bool = True
    """When True, prefer partial compaction over full when applicable."""

    custom_instructions: str | None = None
    """Additional instructions to include in the compaction prompt."""

    suppress_follow_up_questions: bool = True
    """Whether to suppress follow-up questions in the continuation prompt."""

    # --- Backend ---
    history_path_prefix: str = "/conversation_history"
    """Path prefix for storing conversation history on the backend."""

    def __post_init__(self) -> None:
        if self.trigger is not None:
            triggers = self.trigger if isinstance(self.trigger, list) else [self.trigger]
            if not triggers:
                raise ValueError("trigger list must not be empty (use None for defaults)")
            for t in triggers:
                validate_context_size("trigger", t, allow_zero=False)
        validate_context_size("keep", self.keep, allow_zero=True)
        if self.autocompact_buffer_tokens < 0:
            raise ValueError("autocompact_buffer_tokens must be >= 0")
        if self.max_output_tokens_for_summary < 0:
            raise ValueError("max_output_tokens_for_summary must be >= 0")
        if self.max_consecutive_failures < 0:
            raise ValueError("max_consecutive_failures must be >= 0")
        if self.ptl_max_retries < 0:
            raise ValueError("ptl_max_retries must be >= 0")
        prefix = self.history_path_prefix
        if not prefix.startswith("/") or ".." in prefix.split("/"):
            raise ValueError(
                f"history_path_prefix must be an absolute path without '..', got {prefix!r}"
            )


def compute_compaction_defaults(model: BaseChatModel) -> CompactionConfig:
    """Compute default compaction settings based on model profile.

    Args:
        model: A resolved chat model instance.

    Returns:
        CompactionConfig with model-aware defaults.
    """
    has_profile = (
        model.profile is not None
        and isinstance(model.profile, dict)
        and "max_input_tokens" in model.profile
        and isinstance(model.profile["max_input_tokens"], int)
    )

    if has_profile:
        return CompactionConfig(
            trigger=("fraction", 0.85),
            keep=("fraction", 0.10),
            truncate_args=TruncateArgsConfig(
                trigger=("fraction", 0.85),
                keep=("fraction", 0.10),
            ),
        )

    return CompactionConfig(
        trigger=("tokens", 170_000),
        keep=("messages", 6),
        truncate_args=TruncateArgsConfig(
            trigger=("messages", 20),
            keep=("messages", 20),
        ),
    )
