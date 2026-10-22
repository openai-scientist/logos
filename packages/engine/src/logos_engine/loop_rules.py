"""The rules every tool-calling loop follows, used by ``run_agent``.

- Before a call, project the prompt size; past the budget, or on the last turn, send one final
  turn that offers only the terminal tool.
- A terminal call is checked on any turn, also past the budget.
- Tool results are capped; an identical call is answered with a pointer, not run again.
"""

from __future__ import annotations

import json
from typing import Any

FINAL_NOTICE = "Budget nearly used: call {tool} now with your best answer."
TRUNCATED = "… [truncated: {n} chars; ask for a smaller part]"
MAX_RESULT_CHARS = 12_000


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """A rough prompt size: 4 characters per token. It errs early, which costs one final turn."""
    return len(json.dumps(messages, default=str, ensure_ascii=False)) // 4


def needs_final_turn(
    *,
    used: int,
    messages: list[dict[str, Any]],
    reply_cap: int,
    budget: int,
    turn: int,
    max_turns: int,
    prompt: int | None = None,
) -> bool:
    """True when the next call could pass ``budget`` tokens or is the last allowed turn.
    ``turn`` counts from 1 and is the turn about to be sent. ``prompt`` is a better projection
    of the prompt (the last reported prompt size plus what was added); default: the estimate."""
    size = estimate_tokens(messages) if prompt is None else prompt
    return used + size + reply_cap > budget or turn >= max_turns


def final_notice(tool: str) -> dict[str, str]:
    return {"role": "user", "content": FINAL_NOTICE.format(tool=tool)}


def forced_choice(tool: str) -> dict[str, Any]:
    """The ``tool_choice`` that makes the model call ``tool``."""
    return {"type": "function", "function": {"name": tool}}


def cap_result(text: str, max_chars: int = MAX_RESULT_CHARS) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + TRUNCATED.format(n=len(text))


class CallMemo:
    """Identical tool calls (same name, same canonical arguments) seen in one task."""

    def __init__(self) -> None:
        self._turns: dict[str, int] = {}

    @staticmethod
    def _key(name: str, args: Any) -> str:
        return name + json.dumps(args, sort_keys=True, default=str, ensure_ascii=False)

    def seen(self, name: str, args: Any) -> int | None:
        """The turn that already ran this call, or None."""
        return self._turns.get(self._key(name, args))

    def add(self, name: str, args: Any, turn: int) -> None:
        self._turns.setdefault(self._key(name, args), turn)

    def dump(self) -> dict[str, int]:
        return dict(self._turns)

    def restore(self, data: dict[str, int]) -> None:
        self._turns = dict(data)

    @staticmethod
    def pointer(turn: int) -> dict[str, str]:
        return {"repeated": f"same call as turn {turn}; its result is above"}
