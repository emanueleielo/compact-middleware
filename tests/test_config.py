"""Tests for configuration validation."""

from __future__ import annotations

import pytest

from compact_middleware.config import CompactionConfig, TruncateArgsConfig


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
