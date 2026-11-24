"""LLM access: the client of a run's model, built from the model the Platform sent."""

from logos_hypothesis.llm.factory import build_llm
from logos_hypothesis.llm.models import LLMConfigError, LLMError
from logos_hypothesis.llm.parsing import strip_thinking_tags

__all__ = ["LLMConfigError", "LLMError", "build_llm", "strip_thinking_tags"]
