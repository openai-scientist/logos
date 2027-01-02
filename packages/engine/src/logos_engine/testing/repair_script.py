"""A scripted repair agent for stage tests: for each contract item its repair task owns, it plays
the tool calls a script gives that item, then calls finish."""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import takewhile
from typing import Any

from logos_engine.harness.review import SENT_BACK

#: The tool calls of one turn: (tool name, arguments).
Turn = list[tuple[str, dict[str, Any]]]
#: Contract item -> each repair task of that item -> the calls of each turn of that task.
Script = Mapping[str, Sequence[Sequence[Turn]]]

#: The item of a task: the repair words, or the line a task the item states itself carries.
_ITEM = re.compile(r"^(?:Repair contract item|Task of contract item) (\w+)\.", re.MULTILINE)
#: The rows of an outcome: its items, or the feedback rows of an outcome that states its own goal.
_OUTCOME = re.compile(r"^(?:Items|Feedback rows) of the outcome:\n", re.MULTILINE)
_ASKED = ('"queued"', '"refused"')
GIVE_UP = "the researcher has to decide this"


def _must_be_decided(answer: str) -> bool:
    return any(word in answer for word in _ASKED) and SENT_BACK not in answer


def task_items(task: str) -> list[str]:
    """The red items a repair task gives its agent, in the task's order: the one item it names,
    or each red item of its outcome that is part of the task."""
    if found := _ITEM.search(task):
        return [found.group(1)]
    if (rows := _OUTCOME.search(task)) is None:
        return []
    lines = task[rows.end() :].splitlines()
    return [
        line[2:].split(":", 1)[0]
        for line in takewhile(lambda line: line.startswith("- "), lines)
        if line.split(": ", 1)[1].startswith("red") and "not part of this task" not in line
    ]


class RepairScript:
    """Plays a ``Script``. A task of one item plays that item's next scripted task (its last one
    again once the script is used up). A task of an outcome plays the next scripted task of the
    first red item it owns, then calls finish; when the finish is rejected, it plays the next
    scripted task of each item the rejection names, as an agent keeps working until the outcome
    is met. A call the researcher must decide (queued or refused) is answered with
    ``cannot_repair`` for the item of that call; a call the review sent back to the agent plays
    the next scripted turn."""

    def __init__(self, script: Script):
        self.script = script
        #: Scripted tasks started, by item.
        self.tasks: Counter[str] = Counter()
        self._plans: dict[str, list[tuple[str, Turn]]] = {}

    def turn(self, messages: list[dict[str, Any]]) -> Turn:
        task = messages[1]["content"]
        position = sum(1 for m in messages if m["role"] == "assistant")
        if position == 0:
            self._plans[task] = self._first(task_items(task)[:1])
        plan = self._plans[task]
        last = messages[-1]
        if position and last["role"] == "tool" and _must_be_decided(last["content"]):
            item = plan[position - 1][0] if position <= len(plan) else ""
            give_up = (item, [("cannot_repair", {"reason": GIVE_UP, "item": item})])
            # the give-up takes the place of the item's own next turn; another item's turn waits
            same = position < len(plan) and plan[position][0] == item
            plan[position : position + 1 if same else position] = [give_up]
            return give_up[1]
        if position >= len(plan) and not _ITEM.search(task) and last["role"] == "tool":
            plan += self._more(last["content"])
        if position >= len(plan):
            plan.append(("", [("finish", {"note": "done"})]))
        return plan[position][1]

    def _first(self, items: list[str]) -> list[tuple[str, Turn]]:
        plan: list[tuple[str, Turn]] = []
        for item in items:
            self.tasks[item] += 1
            tasks = self.script.get(item, [])
            if tasks:
                plan += [(item, turn) for turn in tasks[min(self.tasks[item], len(tasks)) - 1]]
        return plan

    def _more(self, rejection: str) -> list[tuple[str, Turn]]:
        named = sorted(
            (rejection.index(f"{key}: "), key)
            for key, tasks in self.script.items()
            if f"{key}: " in rejection and self.tasks[key] < len(tasks)
        )
        plan: list[tuple[str, Turn]] = []
        for _, item in named:
            self.tasks[item] += 1
            plan += [(item, turn) for turn in self.script[item][self.tasks[item] - 1]]
        return plan
