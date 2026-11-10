"""Build the ``stage.story/v1`` artifact of a stage from objects it already holds.

A stage creates a ``StoryBuilder`` from its decision log, adds facts, limitations and figures from
its workspace objects and calls ``build``. A fact comes back as a ``{{key}}`` mark, so a sentence
is written with the mark and never with the number. The story is a pure function of what the
stage added: the same workspace gives the same bytes."""

from collections.abc import Iterable, Sequence
from typing import Any

from logos_contract.artifacts import (
    StageStory,
    StoryDecision,
    StoryFact,
    StoryFigure,
    StoryLimitation,
    Validity,
)

from .actions import DecisionEntry, Outcome
from .contract import Actor, Workspace

#: The actor and level of a line the stage's code decided without a question.
CODE_ACTOR = "code"
CODE_LEVEL = "auto"


def confirmed(entry: DecisionEntry) -> bool:
    """True when a researcher answered the question of this line or did the action themselves."""
    return entry.answered_by == "researcher" or (
        entry.actor is Actor.user and entry.outcome is Outcome.done
    )


def story_decisions(entries: Iterable[DecisionEntry]) -> list[StoryDecision]:
    """One decision for each line of the log, in log order."""
    return [
        StoryDecision(
            action=e.action,
            actor=e.actor.value,
            level=e.level.value,
            outcome=e.outcome.value,
            reason=e.reason,
            proposal=e.proposal,
            options=list(e.options),
            chosen=e.chosen,
            typed=e.typed,
            affected=list(e.affected),
            confirmed=confirmed(e),
        )
        for e in entries
    ]


class StoryBuilder:
    def __init__(self, stage: str, ws: Workspace):
        self._stage = stage
        self._decisions = story_decisions(ws.decision_entries())
        self._facts: dict[str, StoryFact] = {}
        self._limitations: list[StoryLimitation] = []
        self._figures: list[StoryFigure] = []

    def fact(
        self,
        key: str,
        value: float | int | str | bool | None,
        source: str,
        *,
        unit: str = "",
        precision: int | None = None,
    ) -> str:
        """Record a fact and return the mark that names it. A number is rounded to ``precision``
        places. The same key may be added again only with the same content."""
        if precision is not None and isinstance(value, float):
            value = round(value, precision)
        fact = StoryFact(key=key, value=value, unit=unit, precision=precision, source=source)
        if self._facts.setdefault(key, fact) != fact:
            raise ValueError(f"fact {key!r} was added twice with different content")
        return f"{{{{{key}}}}}"

    def limitation(self, kind: Validity, text: str, source: str) -> None:
        self._limitations.append(StoryLimitation(kind=kind, text=text, source=source))

    def figure(self, kind: str, data: dict[str, Any], caption: str) -> None:
        self._figures.append(StoryFigure(kind=kind, data=data, caption=caption))

    def code_decided(
        self, action: str, proposal: str, *, chosen: str = "", affected: Sequence[str] = ()
    ) -> None:
        """A line the stage's code decided and the log does not hold. It is never confirmed."""
        self._decisions.append(
            StoryDecision(
                action=action,
                actor=CODE_ACTOR,
                level=CODE_LEVEL,
                outcome=Outcome.done.value,
                proposal=proposal,
                chosen=chosen,
                affected=list(affected),
            )
        )

    def build(self) -> StageStory:
        return StageStory(
            stage=self._stage,
            facts=list(self._facts.values()),
            decisions=self._decisions,
            limitations=self._limitations,
            figures=self._figures,
        )
