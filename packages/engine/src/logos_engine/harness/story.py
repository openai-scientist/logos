"""Build the ``stage.story/v1`` artifact of a stage from objects it already holds.

A stage creates a ``StoryBuilder`` from its decision log, opens each of its steps with ``at``,
adds facts, limitations, figures, tables and code from its workspace objects and calls ``build``.
A fact comes back as a ``{{key}}`` mark, so a sentence is written with the mark and never with the
number; ``build`` fills the shown form of each sentence. The story is a pure function of what the
stage added and of the visuals the agent chose: the same workspace gives the same bytes."""

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from logos_contract.artifacts import (
    StageStory,
    StoryCode,
    StoryDecision,
    StoryEvidence,
    StoryFact,
    StoryFigure,
    StoryLimitation,
    StoryStep,
    StoryTable,
    Validity,
    fill_story_marks,
)
from pydantic import BaseModel, Field

from .actions import DecisionEntry, Outcome
from .contract import Actor, Workspace

#: The actor and level of a line the stage's code decided without a question.
CODE_ACTOR = "code"
CODE_LEVEL = "auto"
#: The workspace object that keeps the visuals the agent chose to carry its steps.
VISUALS = "story_visuals"
#: The description of the optional field a record tool takes for that choice.
VISUALS_HELP = (
    "Optional: the computed visuals that carry the science of this work, each by its id, with "
    "what it shows and why it matters, in the run language, in words and with no number."
)


class VisualChoice(BaseModel):
    visual: str = Field(description="The id of a figure or table of the stage's story.")
    shows: str = Field(min_length=1, max_length=300, description="What it shows.")
    matters: str = Field(min_length=1, max_length=300, description="Why it matters here.")


def keep_visuals(
    ws: Workspace, choices: Sequence[VisualChoice], story: Callable[[Workspace], StageStory]
) -> dict[str, Any]:
    """Keep the agent's choice of visuals and say which were not kept and why, with the ids there
    are. A choice that names no visual, or writes a number, is left out; the call it came with
    goes on. Empty when nothing is to be said."""
    if not choices:
        return {}
    try:
        built = story(ws)
        ids = {item.id for item in [*built.figures, *built.tables] if item.id}
    except Exception:  # noqa: BLE001  # a story that cannot be built yet checks no id
        ids = None
    kept = dict(ws.get(VISUALS) or {})
    left: list[str] = []
    for c in choices:
        if any(ch.isdigit() for ch in c.shows + c.matters) or "{{" in c.shows + c.matters:
            left.append(f"{c.visual}: write what it shows in words, with no number")
        elif ids is not None and c.visual not in ids:
            left.append(f"{c.visual}: no visual has this id; the ids are {', '.join(sorted(ids))}")
        else:
            kept[c.visual] = {"shows": c.shows, "matters": c.matters}
    ws.put(VISUALS, kept, Actor.agent)
    return {"visuals_not_kept": left} if left else {}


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


def analysis_name(analysis_id: object) -> str:
    """An analysis id such as ``H1-fork-trim_exposure`` as a reader says it."""
    hid, _, rest = str(analysis_id or "").partition("-")
    rest = re.sub(r"^fork[-_]", "variant ", rest)
    return f"{hid}, {rest.replace('-', ' ').replace('_', ' ')}" if rest else hid


def cell(value: Any) -> float | int | str | bool | None:
    """A value as a table cell: a list as its items, a code word without underscores."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list | tuple | set):
        return ", ".join(str(cell(v)) for v in value if v is not None)
    if isinstance(value, Mapping):
        return "; ".join(f"{k}: {cell(v)}" for k, v in value.items() if v is not None)
    return str(getattr(value, "value", value))


class StoryBuilder:
    def __init__(
        self,
        stage: str,
        ws: Workspace,
        steps: Sequence[tuple[str, str]] = (),
        decision_steps: Mapping[str, str] | None = None,
    ):
        """``steps`` are the stage's steps in order, each a key and a title. ``decision_steps``
        places a line of the log by a part of its action name; a line no part matches stands in
        the last step."""
        self._stage = stage
        self._ws = ws
        self._steps = [StoryStep(key=k, title=t) for k, t in steps]
        self._decision_steps = dict(decision_steps or {})
        self._decisions = story_decisions(ws.decision_entries())
        self._facts: dict[str, StoryFact] = {}
        self._limitations: list[StoryLimitation] = []
        self._figures: list[StoryFigure] = []
        self._tables: list[StoryTable] = []
        self._code: list[StoryCode] = []
        self._evidence: list[StoryEvidence] = []
        self._step = ""

    def at(self, step: str) -> None:
        """What is added from here on belongs to ``step``."""
        self._step = step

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
        fact = StoryFact(
            key=key, value=value, unit=unit, precision=precision, source=source, step=self._step
        )
        held = self._facts.setdefault(key, fact)
        if held.model_copy(update={"step": fact.step}) != fact:
            raise ValueError(f"fact {key!r} was added twice with different content")
        return f"{{{{{key}}}}}"

    def limitation(self, kind: Validity, text: str, source: str) -> None:
        self._limitations.append(
            StoryLimitation(kind=kind, text=text, source=source, step=self._step)
        )

    def figure(
        self,
        kind: str,
        data: dict[str, Any],
        caption: str,
        *,
        chart: str = "",
        rows: Sequence[Mapping[str, Any]] = (),
        unit: str = "",
        rows_label: str = "",
        sources: Sequence[str] = (),
        id: str = "",
        references: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self._figures.append(
            StoryFigure(
                kind=kind,
                data=data,
                caption=caption,
                step=self._step,
                id=id or self._free_id(kind),
                chart=chart,
                rows=[dict(r) for r in rows],
                unit=unit,
                rows_label=rows_label,
                source_ids=list(sources),
                references=[dict(r) for r in references],
            )
        )

    def table(
        self,
        id: str,
        caption: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
        *,
        rows_label: str = "",
        sources: Sequence[str] = (),
    ) -> None:
        """A table of computed rows; one with no row is not added."""
        if rows:
            self._tables.append(
                StoryTable(
                    step=self._step,
                    id=self._free_id(id),
                    caption=caption,
                    columns=list(columns),
                    rows=[[cell(v) for v in row] for row in rows],
                    rows_label=rows_label,
                    source_ids=list(sources),
                )
            )

    def code(
        self,
        id: str,
        caption: str,
        filename: str,
        code: str,
        reproduces: str,
        *,
        language: str = "python",
    ) -> None:
        if code.strip():
            self._code.append(
                StoryCode(
                    step=self._step,
                    id=self._free_id(id),
                    caption=caption,
                    filename=filename,
                    language=language,
                    code=code,
                    reproduces=reproduces,
                )
            )

    def evidence(self, item: str, record_ids: Sequence[str]) -> None:
        if found := [str(r) for r in record_ids if r]:
            self._evidence.append(StoryEvidence(step=self._step, item=item, record_ids=found))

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
                step=self._step,
            )
        )

    def _free_id(self, base: str) -> str:
        taken = {i.id for i in [*self._figures, *self._tables, *self._code]}
        found, n = base, 1
        while found in taken:
            n += 1
            found = f"{base}.{n}"
        return found

    def _placed(self, decision: StoryDecision) -> StoryDecision:
        if decision.step or not self._steps:
            return decision
        step = next(
            (s for part, s in self._decision_steps.items() if part in decision.action),
            self._steps[-1].key,
        )
        return decision.model_copy(update={"step": step})

    def build(self) -> StageStory:
        facts = self._facts

        def filled(item: Any, text: str, **more: Any) -> Any:
            return item.model_copy(update={"shown": fill_story_marks(text, facts), **more})

        chosen = self._ws.get(VISUALS) or {}
        return StageStory(
            stage=self._stage,
            facts=list(facts.values()),
            decisions=[self._placed(d) for d in self._decisions],
            limitations=[filled(x, x.text) for x in self._limitations],
            figures=[filled(x, x.caption, **chosen.get(x.id, {})) for x in self._figures],
            steps=self._steps,
            tables=[filled(x, x.caption) for x in self._tables],
            code=[filled(x, x.caption) for x in self._code],
            evidence=self._evidence,
        )
