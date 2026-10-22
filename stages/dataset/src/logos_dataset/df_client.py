"""Data Formulator's model client, backed by this engine's own stage client.

Data Formulator calls ``get_completion_with_tools`` and reads litellm-style stream chunks. This
adapter sends the call through the engine client (keys and token counting stay ours; litellm is
never called) and turns the reply into those chunks. A provider failure raises ``LLMError``; the
agent turns it into an ``error`` event.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from logos_engine import BudgetExhausted, ProviderUnavailable, StageCapReached, TokenBudget


def _chunk(
    *, content: str | None = None, tool_calls: list[Any] | None = None, finish: str | None = None
) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


class ExploreBudgetExceeded(RuntimeError):
    """The explore calls used more tokens than their budget."""


class BudgetedClient:
    """The stage client for explore: it stops calling once the explore calls used their budget.

    ``budget`` is the explore child of the stage budget: its limit is the smaller of
    ``explore_max_tokens`` and what the stage has left. The stage client's usage meter already
    charges the stage root, so the calls are counted here only. A stage or run budget that is
    used up stops the call in the stage client itself.
    ``stop`` keeps a run or stage budget error or a provider outage: DF turns every exception of a
    call into an error event, so the step re-raises ``stop`` itself and the runner pauses or ends
    the stage."""

    def __init__(self, stage_client: Any, budget: TokenBudget):
        self._client = stage_client
        self.budget = budget
        self.used = 0
        self.stop: BudgetExhausted | StageCapReached | ProviderUnavailable | None = None

    @property
    def spent(self) -> bool:
        """True when the explore calls used their budget: no further call goes out."""
        return self.used >= self.budget.limit

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any):
        if self.spent:
            raise ExploreBudgetExceeded(
                f"explore stopped: {self.used} tokens used of {self.budget.limit}"
            )
        try:
            reply = self._client.complete(messages, tools, **kwargs)
        except (BudgetExhausted, StageCapReached, ProviderUnavailable) as exc:
            self.stop = exc
            raise
        usage = reply.usage
        if usage is not None:
            self.used += (usage.input_tokens or 0) + (usage.output_tokens or 0)
        return reply


class StageChatClient:
    """Duck-types the part of ``data_formulator`` ``Client`` that ``AnalystAgent`` uses."""

    def __init__(self, stage_client: Any, model: str):
        self._client = stage_client
        self.model = model

    def get_completion_with_tools(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_options: Any
    ) -> Iterator[SimpleNamespace]:
        """One reply as chunks: the content and tool calls, then a chunk with the finish reason.

        ``stream``, ``reasoning_effort`` and ``parallel_tool_calls`` are accepted and ignored."""
        # A text turn must be allowed. DF sees sample rows, so its calls are never recorded.
        reply = self._client.complete(
            messages, tools, tool_choice="auto" if tools else None, record=False
        )
        calls = [
            SimpleNamespace(
                index=i,
                id=call.id,
                function=SimpleNamespace(
                    name=call.name,
                    arguments=call.arguments
                    if isinstance(call.arguments, str)
                    else json.dumps(call.arguments),
                ),
            )
            for i, call in enumerate(reply.tool_calls)
        ]
        return iter(
            [
                _chunk(content=reply.content or None, tool_calls=calls or None),
                _chunk(finish="tool_calls" if calls else "stop"),
            ]
        )
