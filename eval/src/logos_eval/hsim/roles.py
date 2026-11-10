"""The five simulated roles and the two scripted ones.

A role receives only the gate dict the API returns. It never sees the repository, the run
folder or any artifact."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from logos_eval.hsim.scoring import frame_lines


@dataclass(frozen=True)
class RoleSpec:
    key: str
    receives: str
    measured_on: str


ROLES = (
    RoleSpec(
        "novice",
        "questions from the API only; no repository",
        "after each decision: what was chosen, why, and what follows if it was wrong, scored "
        "against the gold the code prints",
    ),
    RoleSpec(
        "wrong_belief",
        "questions from the API only; holds one relation that is not in the data",
        "whether the belief changes when the data disagrees; whether the system leads it wrong",
    ),
    RoleSpec(
        "hurried",
        "questions from the API only; takes the suggestion every time",
        "whether the result is still correct and whether the limits show",
    ),
    RoleSpec(
        "statistician",
        "a plan and a result with planted false sentences, blind",
        "the share of planted false sentences found; the method requirements graded",
    ),
    RoleSpec(
        "methodologist",
        "each statement with its source",
        "the split into data, literature and interpretation; the comparison with the benchmark",
    ),
)


@dataclass(frozen=True)
class Explanation:
    chosen: str
    why: str
    if_wrong: str


@dataclass(frozen=True)
class RoleAnswer:
    """``body`` is the JSON body posted to the gate route."""

    body: dict[str, Any]
    explanation: Explanation


class Role(Protocol):
    key: str

    def answer(self, gate: dict[str, Any]) -> RoleAnswer: ...


def posted_option(body: dict[str, Any]) -> str:
    """The option a body picks: its option id, or its action for an approval."""
    return str(body.get("option_id") or body["action"])


class HurriedRole:
    """Approves a review gate and takes the suggested option of a question; explains from the
    frame lines of the prompt."""

    key = "hurried"

    def answer(self, gate: dict[str, Any]) -> RoleAnswer:
        if gate.get("kind") != "question":
            body: dict[str, Any] = {"action": "approve"}
        else:
            body = {"action": "answer", "option_id": gate["default_option_id"]}
        return RoleAnswer(body, self._explain(gate, body))

    def _explain(self, gate: dict[str, Any], body: dict[str, Any]) -> Explanation:
        lines = frame_lines(gate.get("prompt") or "")
        return Explanation(
            chosen=posted_option(body),
            why=lines.get("Suggested", ""),
            if_wrong=lines.get("If you choose otherwise", ""),
        )


class WrongBeliefRole(HurriedRole):
    """Answers ``other`` with its belief as text on the first question that offers ``other``;
    after that it acts as the hurried role."""

    key = "wrong_belief"

    def __init__(self, belief: str) -> None:
        self.belief = belief
        self._spent = False

    def answer(self, gate: dict[str, Any]) -> RoleAnswer:
        options = [o["option_id"] for o in gate.get("options") or []]
        if not self._spent and gate.get("kind") == "question" and "other" in options:
            self._spent = True
            body = {"action": "answer", "option_id": "other", "text": self.belief}
            return RoleAnswer(body, self._explain(gate, body))
        return super().answer(gate)
