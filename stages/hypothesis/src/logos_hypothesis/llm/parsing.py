"""Reasoning-tag stripping of model output."""

from __future__ import annotations

import re

# --- reasoning artefacts -------------------------------------------------

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_THINK_STRAY_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_BRACKET_THINKING_RE = re.compile(
    r"\[thinking\].*?(?=\n\n(?!\[thinking\])|\n(?:#{1,3}\s)|\n```|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_PLAN_BLOCK_RE = re.compile(r"\[plan\].*?(?=\n\n|\Z)", re.DOTALL)


def strip_thinking_tags(text: str) -> str:
    """Remove ``<think>`` blocks and bracket-style reasoning markers.

    Clean input is returned byte-for-byte unchanged.
    """
    if not text:
        return text
    result = text
    if "think" in result.lower():
        result = _THINK_BLOCK_RE.sub("", result)
        result = _THINK_UNCLOSED_RE.sub("", result)
        result = _THINK_STRAY_CLOSE_RE.sub("", result)
    if "[thinking]" in result.lower():
        result = _BRACKET_THINKING_RE.sub("", result)
        result = re.sub(r"^\[thinking\].*$", "", result, flags=re.MULTILINE | re.IGNORECASE)
    if "[plan]" in result.lower():
        result = _PLAN_BLOCK_RE.sub("", result)
    if result == text:
        return result
    return re.sub(r"\n{3,}", "\n\n", result).strip()
