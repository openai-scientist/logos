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

``ToolRule`` gives way to ``rules.HarnessRule``, the one rule concept of the harness, which the
functions here take as well; they live in ``rules``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

from .rules import ACCEPTED, accepted, describe, observation, violations


class ToolRule(NamedTuple):
    text: str  # the rule in words, printed as it stands
    check: Callable[[Any], str | None]  # the problem found in the subject, or None when it holds
    fix: str  # how to put a violation right, in one sentence


__all__ = ["ACCEPTED", "ToolRule", "accepted", "describe", "observation", "violations"]
