"""Test doubles and a sample engine, so an engine port can test against the real skeleton."""

from .fake_llm import FakeLLM, FakeLLMFactory, tool_reply
from .fake_platform import FakePlatform
from .harness import EngineHarness
from .replay import ReplayLLM, TranscriptLLM
from .sample import SampleHooks, sample_spec

__all__ = [
    "EngineHarness",
    "FakeLLM",
    "FakeLLMFactory",
    "FakePlatform",
    "ReplayLLM",
    "SampleHooks",
    "TranscriptLLM",
    "sample_spec",
    "tool_reply",
]
