"""Tests for configuration validation."""

from __future__ import annotations

import warnings

import pytest

from compact_middleware.config import CompactionConfig, RestorationConfig, TokenBudgetConfig, TruncateArgsConfig


@pytest.mark.parametrize(
    "trigger",
    [
        ("fractions", 0.8),  # typo in kind
        ("fraction", 80),  # percent instead of fraction
        ("fraction", 0),
        ("tokens", -5),
        ("messages", 0),
        ("tokens", "100"),
        ("tokens",),
        [],
    ],
)
def test_invalid_trigger_rejected(trigger: object) -> None:
    with pytest.raises(ValueError):
        CompactionConfig(trigger=trigger)  # type: ignore[arg-type]


def test_valid_triggers_accepted() -> None:
    CompactionConfig(trigger=("fraction", 0.85))
    CompactionConfig(trigger=[("fraction", 0.85), ("messages", 100)])
    CompactionConfig(trigger=("tokens", 170_000), keep=("messages", 0))


def test_invalid_keep_rejected() -> None:
    with pytest.raises(ValueError):
        CompactionConfig(keep=("message", 10))


def test_truncate_args_validation() -> None:
    with pytest.raises(ValueError):
        TruncateArgsConfig(trigger=("fraction", 1.5))
    with pytest.raises(ValueError):
        TruncateArgsConfig(max_length=0)
    TruncateArgsConfig(trigger=None, keep=("messages", 0))


@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (lambda: TokenBudgetConfig(file_preview_chars=1), "file_preview_chars"),
        (lambda: TokenBudgetConfig(warning_token_threshold=1), "warning_token_threshold"),
        (lambda: TokenBudgetConfig(error_token_threshold=1), "error_token_threshold"),
        (lambda: TokenBudgetConfig(blocking_token_threshold=1), "blocking_token_threshold"),
        (lambda: RestorationConfig(skill_budget_chars=1), "skill_budget_chars"),
        (lambda: RestorationConfig(per_skill_chars=1), "per_skill_chars"),
    ],
)
def test_setting_unused_fields_warns(factory, field: str) -> None:
    with pytest.warns(FutureWarning, match=field) as record:
        factory()
    # The warning points at the caller, not at dataclass internals.
    assert record[0].filename == __file__


def test_defaults_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CompactionConfig()
        TokenBudgetConfig(per_tool_chars=10)
        RestorationConfig(max_files=1)
