"""The errors of the stage's model client."""

from __future__ import annotations


class LLMError(Exception):
    """Base class for provider failures."""


class LLMConfigError(LLMError):
    """Missing or invalid LLM configuration (for example absent credentials)."""
