"""The hard rules of a tool, declared once.

A tool that a model calls has rules code enforces: a name must be a column of the table, a
sentence holds no new number. Each rule is one ``ToolRule``: its words, the function that checks
it and how to fix a violation. The words go into the tool description exactly as written
(``describe``) and the same rule list checks the call (``violations``), so what the model is told
and what code refuses cannot differ. A violation comes back to the model as an observation that
names the broken rule and the fix (``observation``), never as a silent retry. A call that passes
answers with ``accepted``. Both carry a ``check`` field that the ``agent.tool`` event repeats, so
a stage can read from the events how often a rule is broken.

The same list also checks the answer of a plain model call, where no agent is running.

Not to be confused with ``rules.Rule``, which ties a prompt phrase to the name of its check in the
tests of a stage.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

#: The value of ``check`` in the result of a call that broke no rule.
ACCEPTED = "accepted"


class ToolRule(NamedTuple):
    text: str  # the rule in words, printed as it stands
    check: Callable[[Any], str | None]  # the problem found in the subject, or None when it holds
    fix: str  # how to put a violation right, in one sentence


def describe(summary: str, rules: Sequence[ToolRule], examples: Sequence[str] = ()) -> str:
    """The description of a tool: what it does, every hard rule word for word, and one or two
    examples of a call that passes."""
    listed = "\n".join(f"- {rule.text}" for rule in rules)
    head = "Hard rules, all checked; a broken rule is refused with the rule and the fix:"
    shown = "".join(f"\n\nExample: {example}" for example in examples)
    return f"{summary}\n\n{head}\n{listed}{shown}"


def violations(rules: Sequence[ToolRule], subject: Any) -> list[tuple[ToolRule, str]]:
    """Every rule the subject breaks with the problem it found, in the order of the list."""
    found = []
    for rule in rules:
        problem = rule.check(subject)
        if problem:
            found.append((rule, problem))
    return found


def observation(found: Sequence[tuple[ToolRule, str]]) -> dict[str, Any]:
    """The result of a refused call: each problem, the rules it broke and how to fix them."""
    return {
        "error": "; ".join(problem for _, problem in found),
        "check": " | ".join(rule.text for rule, _ in found),
        "next": " ".join(dict.fromkeys(rule.fix for rule, _ in found)),
    }


def accepted(**result: Any) -> dict[str, Any]:
    """The result of a call that broke no rule."""
    return {"ok": True, "check": ACCEPTED, **result}
