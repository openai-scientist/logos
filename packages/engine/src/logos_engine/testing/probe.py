"""A run context for tests that call ``harness.work`` directly with a scripted model and look at
the messages the model was sent."""

from __future__ import annotations

import json
import threading
from typing import Any

from ..agent import Reply
from ..budget import TokenBudget
from ..context import Answer, AskOption, UsageMeter
from ..harness import HarnessSettings
from ..host import claim


class SentLLM:
    """Answers from a script (the last reply repeats) and keeps every request it was sent."""

    max_tokens = 1

    def __init__(self, replies: list[Reply]):
        self.replies = replies
        self.sent: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.sent.append(json.loads(json.dumps(messages, default=str)))
        return self.replies[min(len(self.sent) - 1, len(self.replies) - 1)]


class ProbeCtx:
    """The part of a run context that ``work`` and the agent loop use."""

    run_id = "probe-run"

    def __init__(self, engine_key: str, replies: list[Reply], budget: int = 100_000):
        self.engine_key = engine_key
        self.language = "en"
        self.params: dict[str, Any] = {}
        self.llm = SentLLM(replies)
        self.budget = TokenBudget(budget, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.settings = HarnessSettings()
        self.events: list[dict[str, Any]] = []
        self._keys: dict[str, int] = {}
        self._lock = threading.Lock()

    def llm_tools(self, role: str) -> SentLLM:
        return self.llm

    def claim_key(self, key: str) -> str:
        return claim(self._keys, self._lock, key)

    def agent_logs(self) -> None:
        return None

    def checkpoint(self) -> None:
        return None

    def write(self, name: str, value: Any) -> None:
        return None

    def emit(
        self,
        activity_type: str,
        payload: dict[str, Any],
        summary: str | None = None,
        *,
        check: bool = True,
    ) -> None:
        self.events.append({"type": activity_type, **payload})

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
    ) -> Answer:
        return Answer(option_id=recommended, label=recommended, text="", by="researcher")
