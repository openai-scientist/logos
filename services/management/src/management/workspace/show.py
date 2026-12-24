"""What a person sees beside words: a picture on a question's card, or one shown on its own.

Two tools carry every exchange with the researcher. ``ask_researcher`` stops for an answer, and
may put a ``picture`` beside its options; ``show_researcher`` tells and does not stop. The picture
is data, drawn by the interface: bars that compare, or a range beside the mark that matters. Its
numbers come from one recorded result, which code checks (provenance): a person must not decide
on a bar nobody measured."""

from __future__ import annotations

from typing import Any

from logos_agent import Refused, Result, ToolSpec, tool
from logos_agent.questions import Evidence, Picture
from logos_dataset.numbers import unknown
from sqlalchemy import select

from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import (
    INPUT,
    MARK,
    append_record,
    core_id,
    study_reads,
    study_writes,
)

SHOWN = "researcher.shown"


def _written(value: float) -> str:
    """The number as text the check reads: every digit it was given with."""
    return str(int(value)) if value == int(value) else repr(value)


async def _given_by(app_state, workspace_id, source: str) -> list[Any]:
    """What the record named ``source`` holds, newest first: one of this Workspace, else the
    object of that id in the project (what an earlier Workspace handed on) and, in Execution, its
    results, which are kept by design and not under an id. Empty when there is none."""
    source = source.removeprefix(INPUT).split("@", 1)[0]
    asked = core_id(source)
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord.payload)
            .where(
                StudyRecord.workspace_id == workspace_id,
                (StudyRecord.object_id == source)
                | (StudyRecord.object_id == asked)
                | StudyRecord.object_id.like(f"{asked}{MARK}%"),
            )
            .order_by(StudyRecord.seq.desc())
        )
        found = [p.get("data") for p in rows if (p or {}).get("data")]
        if found:
            return found
        project = select(Workspace.project_id).where(Workspace.id == workspace_id)
        handed = await db.scalars(
            select(StudyRecord.payload)
            .join(Workspace, Workspace.id == StudyRecord.workspace_id)
            .where(
                Workspace.project_id == project.scalar_subquery(), StudyRecord.object_id == source
            )
            .order_by(StudyRecord.seq.desc())
        )
        found = [p for p in handed if p]
        results = await db.scalars(
            select(StudyRecord.payload)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.like("execution.%"),
                # the assistant's own words
                StudyRecord.kind.not_in(("execution.conclusion_drafted", "execution.request")),
            )
            .order_by(StudyRecord.seq.desc())
        )
        # the assistant's own words and code give no number: what the runs and analyses gave does
        found += [{k: v for k, v in p.items() if k not in OWN_WORDS} for p in results if p]
        workspace = await db.get(Workspace, workspace_id)
        if workspace.kind != "execution":
            return found
        # what execution_reading shows before the sealed rows open is worked out, never stored
        from management.workspace.execution import service

        state = await service.state_of(db, workspace)
        plans = state.family.protocols.values() if state.family else ()
        return [*found, *service.lead(state), *({"rule": p.analysis.rule.said()} for p in plans)]


async def picture_problem(app_state, workspace_id, picture: Any) -> str | None:
    """Why the picture may not be shown, with what clears it; None when its numbers are those of
    the result it names. The ``mark`` is the person's or the plan's own number, not a result's."""
    if not picture:
        return None
    drawn = picture if isinstance(picture, Picture) else Picture.model_validate(picture)
    found = await _given_by(app_state, workspace_id, drawn.source)
    if not found:
        return (
            f"the picture's source {drawn.source} is no recorded result of this Workspace: give "
            "the id of the run or finding its numbers come from, or leave the picture out"
        )
    values = [x for i in drawn.items for x in (i.value, i.low, i.high) if x is not None]
    if wrong := unknown(" ".join(_written(v) for v in values), found):
        return (
            f"the picture draws {', '.join(wrong)}, which {drawn.source} does not give: draw the "
            "numbers it gave, or leave the picture out"
        )
    return None


#: the parts of a recorded result the assistant wrote itself
OWN_WORDS = ("purpose", "code", "what", "why", "reason", "summary")


def _follows(number: str, found: list[Any]) -> bool:
    """A number a sentence needs and no record holds: the level of an interval, a small count, a
    power of ten ("100 times"), what is left of a recorded share, or a recorded one in another
    unit (34200 divided by 100)."""
    if number in ("90%", "95%", "99%"):
        return True
    if number.endswith("%"):  # "88% did not" is the recorded 12%
        rest = round(100 - float(number[:-1].replace(",", "")), 6)
        return 0 < rest < 100 and not unknown(f"{_written(rest)}%", found)
    try:
        value = float(number.replace(",", ""))
    except ValueError:
        return False
    if value in (*range(10), 10, 100, 1000):
        return True
    # "57.91 less" is the recorded -57.91, and "1.1 percentage points" the recorded 0.011
    if value > 0 and (not unknown(f"-{number}", found) or not unknown(f"{number}%", found)):
        return True
    return any(not unknown(_written(round(value * 10**k, 6)), found) for k in (1, 2, 3, 6))


async def evidence_problem(app_state, workspace_id, given: Any) -> str | None:
    """Why a reason may not be shown: it says a number its record does not give. A reason without
    a number needs no record, and one that names none (the researcher's own words) shows only
    where it says it comes from: a wrong citation is what misleads."""
    said = given if isinstance(given, Evidence) else Evidence.model_validate(given)
    if not said.ref.strip():
        return None
    found = await _given_by(app_state, workspace_id, said.ref)
    wrong = [n for n in unknown(said.says, found) if not _follows(n, found)]
    if wrong:
        return (
            f"the evidence says {', '.join(wrong)}, which {said.ref} does not give: name in ref "
            "the record that gives it, or say what it gave. For a number of the researcher's own, "
            "leave ref empty and say so in source"
        )
    return None


def toolkit(context) -> list[ToolSpec]:
    """``show_researcher``, for the assistant of every Workspace."""

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Show you: {headline}")
    async def show_researcher(
        headline: str,
        evidence: list[Evidence],
        picture: Picture | None = None,
        unsure: str = "",
        undo: str = "",
    ) -> Result:
        """Show the researcher something without stopping: what you found, or what you did and
        why. ``headline``: the point itself in one short sentence of their own words, the answer
        first ("No sign yet that video pays"). ``evidence``: one to three
        reasons, as on a question's card. ``picture``: the numbers behind it, when there are.
        ``unsure``: what could make it wrong. ``undo``: for a change you made, how they can
        have it back. Say it here instead of a long message, then
        end your turn with one or two sentences of your own: the card is not your reply."""
        if not headline.strip():
            raise Refused("say the point in the headline")
        if problem := await picture_problem(context.app_state, context.workspace_id, picture):
            raise Refused(problem)
        for one in evidence:
            if problem := await evidence_problem(context.app_state, context.workspace_id, one):
                raise Refused(problem)
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=SHOWN, actor_kind="agent",
                actor_user_id=context.user_id, actor_label=f"{context.role}:{context.model}",
                payload={"summary": headline.strip()[:300], "headline": headline.strip(),
                         "picture": picture.model_dump() if picture else None,
                         "evidence": [e.model_dump() for e in evidence],
                         "unsure": unsure.strip(), "undo": undo.strip()},
            )  # fmt: skip
        return Result({"shown": True}, words=["shown"])

    return [show_researcher]
