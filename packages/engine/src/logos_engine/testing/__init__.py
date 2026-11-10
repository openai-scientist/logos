"""Test doubles and a sample engine, so an engine port can test against the real skeleton."""

from .fake_llm import FakeLLM, FakeLLMFactory, tool_reply
from .fake_platform import FakePlatform
from .harness import EngineHarness
from .probe import ProbeCtx
from .repair_script import RepairScript, task_items
from .replay import ReplayLLM
from .sample import SampleHooks, sample_spec

__all__ = [
    "EngineHarness",
    "FakeLLM",
    "FakeLLMFactory",
    "FakePlatform",
    "ProbeCtx",
    "RepairScript",
    "ReplayLLM",
    "SampleHooks",
    "sample_spec",
    "task_items",
    "tool_reply",
]
