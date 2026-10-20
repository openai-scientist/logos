"""Lets the engine's agent harness (``logos_engine.run_agent``) use this engine's LLM client.

``LLMClient.complete`` returns an ``LLMResponse`` and charges the run's usage meter itself; the
harness wants a ``Reply`` and charges it from ``Reply.usage``. The adapter calls the same
``complete`` (so the request, retry and backoff are the client's) unmetered and converts the
result. ``AgentContext`` hands the adapter to ``run_agent`` through ``llm_tools``.
"""

from typing import Any

from logos_engine import Reply, RunContext, ToolCall, Usage

from logos_experiment_design.runtime.llm import LLMClient


class ToolCallingAdapter:
    def __init__(self, client: LLMClient):
        self._client = client
        self.cfg = getattr(
            client, "cfg", None
        )  # the harness charges max_tokens when usage is unknown

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        cfg = self.cfg
        if cfg is not None and hasattr(self._client, "max_attempts"):
            # earlier structured calls may have lowered the shared client's attempt allowance
            self._client.max_attempts = cfg.max_retries + 1
        response = self._client.complete(messages, tools, metered=False)
        return Reply(
            content=response.content or "",
            tool_calls=tuple(ToolCall(c.id, c.name, c.arguments) for c in response.tool_calls),
            usage=Usage(response.tokens_in, response.tokens_out),
        )


class AgentContext:
    """The run context, except that ``llm_tools`` returns the adapter."""

    def __init__(self, ctx: RunContext, llm: LLMClient):
        self._ctx = ctx
        self._tools_llm = ToolCallingAdapter(llm)

    def llm_tools(self, role: Any = "stage") -> ToolCallingAdapter:
        return self._tools_llm

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)
