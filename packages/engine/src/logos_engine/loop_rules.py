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
    max_turns: int | None,
    prompt: int | None = None,
) -> bool:
    """True when the next call could pass ``budget`` tokens or is the last allowed turn
    (``max_turns`` None: no turn is the last). ``turn`` counts from 1 and is the turn about to be
    sent. ``prompt`` is a better projection of the prompt (the last reported prompt size plus
    what was added); default: the estimate."""
    size = estimate_tokens(messages) if prompt is None else prompt
    return used + size + reply_cap > budget or (max_turns is not None and turn >= max_turns)


def final_notice(tool: str) -> dict[str, str]:
    return {"role": "user", "content": FINAL_NOTICE.format(tool=tool)}


def forced_choice(tool: str) -> dict[str, Any]:
    """The ``tool_choice`` that makes the model call ``tool``."""
    return {"type": "function", "function": {"name": tool}}


#: Replies in words in a row after which the next turn must call a tool.
MAX_NOTES_IN_A_ROW = 2


def notes_in_a_row(messages: list[dict[str, Any]]) -> int:
    """How many of the last assistant replies, counted back to the last tool call, hold words and
    no tool call: the agent's notes since it last acted."""
    count = 0
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        if message.get("tool_calls"):
            break
        count += 1
    return count


def turn_choice(messages: list[dict[str, Any]]) -> str:
    """The ``tool_choice`` of a turn that is not the last: the agent may think in words before it
    acts (``auto``), until it has written ``MAX_NOTES_IN_A_ROW`` notes in a row; then it acts."""
    return "required" if notes_in_a_row(messages) >= MAX_NOTES_IN_A_ROW else "auto"


def cap_result(text: str, max_chars: int = MAX_RESULT_CHARS) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + TRUNCATED.format(n=len(text))


class CallMemo:
    """Identical tool calls (same name, same canonical arguments) are answered with a pointer."""

    @staticmethod
    def key(name: str, args: Any) -> str:
        return name + json.dumps(args, sort_keys=True, default=str, ensure_ascii=False)

    @staticmethod
    def pointer(turn: int) -> dict[str, str]:
        return {"repeated": f"same call as turn {turn}; its result is above"}

    @staticmethod
    def unchanged(turn: int) -> dict[str, str]:
        return {"unchanged": f"the object is as the reply of turn {turn} showed it; read it there"}
