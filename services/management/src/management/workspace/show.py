"""What a person sees beside words: a picture on a question's card, or one shown on its own.

Two tools carry every exchange with the researcher. ``ask_researcher`` stops for an answer, and
may put a ``picture`` beside its options; ``show_researcher`` tells and does not stop. The picture
is data, drawn by the interface: bars that compare, or a range beside the mark that matters. Its
numbers come from one recorded result, which code checks (provenance): a person must not decide
on a bar nobody measured."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable
from typing import Any

from logos_agent import Refused, Result, ToolSpec, tool
from logos_agent.questions import Evidence, Picture
from logos_dataset.numbers import NUMBER, known, unknown
from sqlalchemy import String, cast, select

from management.workspace import kinds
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
#: beside a sentence, for the person who reads it
NOT_FOUND = "Not found among this study's results: {}. If it is meant as a result, check it."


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
                StudyRecord.kind.not_in(
                    (
                        "execution.conclusion_drafted",
                        "execution.request",
                        "execution.point_answered",
                    )
                ),
            )
            .order_by(StudyRecord.seq.desc())
        )
        # the assistant's own words and code give no number: what the runs and analyses gave does
        found += [{k: v for k, v in p.items() if k not in OWN_WORDS} for p in results if p]
        workspace = await db.get(Workspace, workspace_id)
        worked_out = kinds.kind_of(workspace.kind).worked_out
        return found if worked_out is None else [*found, *await worked_out(db, workspace)]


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


#: the records of a design that hold what code measured on it, kept under no id of their own
MEASURED = (
    "design.compute", "design.dry_run", "design.dry_run_step", "design.aggregates",
)  # fmt: skip
#: how many results are read back, the latest first
READ_BACK = 60
#: the parts of a recorded result the assistant wrote itself
OWN_WORDS = ("purpose", "code", "what", "why", "reason", "summary")


async def _shown(app_state, workspace_id, ref: str) -> list[tuple[list[Any], Any, list[str]]]:
    """What code gave the assistant and no object of that id holds, the latest first: the measures
    of the design ``ref`` names, then the tool results that name ``ref`` (all when it is empty).
    Each with the arguments of its call, whose numbers are the assistant's own, and the ids it
    goes by: the objects it names, then its own."""
    asked = core_id(ref.removeprefix(INPUT).split("@", 1)[0])
    told = StudyRecord.payload["sent_text"].as_string()
    async with study_reads(app_state, workspace_id) as db:
        mine = StudyRecord.workspace_id == workspace_id
        measured = [] if not asked else list(await db.scalars(
            select(StudyRecord.payload)
            .where(mine, StudyRecord.kind.in_(MEASURED),
                   (StudyRecord.object_id == asked.split("/", 1)[0])
                   | cast(StudyRecord.payload, String).contains(asked, autoescape=True))
            .order_by(StudyRecord.seq.desc()).limit(READ_BACK)
        ))  # fmt: skip
        query = select(StudyRecord.id, StudyRecord.payload).where(
            mine, StudyRecord.kind == "tool.finished",
            StudyRecord.payload["status"].as_string() == "ran",
            StudyRecord.payload["role"].as_string() == "assistant",
            StudyRecord.payload["tool"].as_string().not_in(("show_researcher", "ask_researcher")),
        )  # fmt: skip
        if asked:
            query = query.where(told.contains(asked, autoescape=True))
        ran = (await db.execute(query.order_by(StudyRecord.seq.desc()).limit(READ_BACK))).all()
        calls = [p.get("call_id") for _, p in ran]
        started = await db.scalars(
            select(StudyRecord.payload).where(
                mine, StudyRecord.kind == "tool.started",
                StudyRecord.payload["call_id"].as_string().in_(calls),
            )
        )  # fmt: skip
        given = {p.get("call_id"): p.get("arguments") for p in started}
    return [
        *(([{k: v for k, v in p.items() if k not in OWN_WORDS}], None, []) for p in measured),
        *(([p.get("sent_text")], given.get(p.get("call_id")),
           [*(r["id"] for r in p.get("refs") or [] if r.get("id")), str(id_)])
          for id_, p in ran),
    ]  # fmt: skip


#: the records that hold a person's own words
WORDS = ("turn.started", "user.message.queued", "ask.resolved", "approval.decided")


async def persons_words(app_state, workspace_id) -> list[str]:
    """The researcher's own words in the whole study: what they wrote, answered and refused."""
    async with study_reads(app_state, workspace_id) as db:
        study = select(Workspace.project_id).where(Workspace.id == workspace_id)
        rows = await db.scalars(
            select(StudyRecord.payload)
            .where(
                StudyRecord.study_id == study.scalar_subquery(),
                StudyRecord.kind.in_(WORDS),
            )
            .order_by(StudyRecord.created_at)
        )
        return [str(p[k]) for p in rows for k in ("said", "text", "answer", "reason") if p.get(k)]


async def latest_words(app_state, workspace_id) -> list[str]:
    """The last of them, oldest first, for the assistant to see what they asked for elsewhere."""
    return [
        x if len(x) <= 500 else x[:500] + " [cut here: the rest is in the talk]"
        for x in (await persons_words(app_state, workspace_id))[-20:]
    ]


def numbers_not_given(says: str, *found: Any) -> list[str]:
    """The numbers of ``says`` no number of ``found`` gives, each once: the one look-up of a
    sentence, which marks and never refuses. "57.91 less" is the recorded -57.91 and "1.1 points"
    the recorded share 0.011; a number written with its sign has that sign."""
    values = known(*found)
    values += [100 * v for v in values if abs(v) < 1]
    # the dash of "10%-20%" is no sign
    written = NUMBER.findall(re.sub("(?<=%)-", " ", says.replace("\u2212", "-")))
    signed = " ".join(n for n in written if n[0] in "+-")
    bare = " ".join(n for n in written if n[0] not in "+-")
    wrong = {*unknown(signed, values), *unknown(bare, values, [-v for v in values])}
    return [n for n in dict.fromkeys(written) if n in wrong]


async def _traced(app_state, workspace_id, says: str, ref: str) -> tuple[list[str], str]:
    """The numbers of ``says`` nothing gives, and the record to name: ``ref``, or the one that
    gives them when ``ref`` does not. Looked for in the researcher's own words, in the record
    ``ref`` names, then in what the tools showed of it: an agent cites by the id a tool showed it,
    and nearly every number refused in live studies was a true one kept elsewhere."""
    ref = ref.strip()
    if not NUMBER.search(says):
        return [], ref
    named_ = await _given_by(app_state, workspace_id, ref) if ref else []
    wrong = numbers_not_given(says, named_, await persons_words(app_state, workspace_id))
    if not wrong:
        return [], ref

    def back(shown: Iterable[tuple[Any, Any, list[str]]]) -> tuple[list[str], list[str]]:
        left = wrong
        for found, own, names in shown:
            missing, echoed = numbers_not_given(says, found), numbers_not_given(says, own)
            # a number the assistant gave the tool itself proves nothing
            still = [n for n in left if n in missing or (own and n not in echoed)]
            if not still:
                return [], names
            if ref:  # with no record named, one result gives them all
                left = still
        return left, []

    # off the event loop: long results are read
    wrong, names = await asyncio.to_thread(back, await _shown(app_state, workspace_id, ref))
    for name in names[:-1]:  # the object that holds every number of the sentence
        if not numbers_not_given(says, await _given_by(app_state, workspace_id, name)):
            return wrong, name
    return wrong, ref or (names[0] if names else "")


async def marked(app_state, workspace_id, evidence: list[Any]) -> list[Any]:
    """The reasons of a card, each naming the record its numbers come from; those found nowhere
    stand beside the sentence (``not_found``), said to the person (``why``)."""
    out = []
    for e in evidence:
        if isinstance(e, dict) and isinstance(e.get("says"), str):
            wrong, ref = await _traced(app_state, workspace_id, e["says"], e.get("ref") or "")
            e = {**e, "ref": ref}
            if wrong:
                e |= {"not_found": wrong, "why": NOT_FOUND.format(", ".join(wrong))}
        out.append(e)
    return out


def to_correct(evidence: Iterable[Any]) -> list[str]:
    """What the assistant is told of the numbers marked on its card."""
    return [f"{e['says']} ({e['why']})" for e in evidence if isinstance(e, dict) and "why" in e]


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
        have it back. A number of ``says`` its record does not give is marked so on the card and
        told back to you. Say it here instead of a long message, then
        end your turn with one or two sentences of your own: the card is not your reply."""
        if not headline.strip():
            raise Refused("say the point in the headline")
        if problem := await picture_problem(context.app_state, context.workspace_id, picture):
            raise Refused(problem)
        reasons = await marked(
            context.app_state, context.workspace_id, [e.model_dump() for e in evidence]
        )
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=SHOWN, actor_kind="agent",
                actor_user_id=context.user_id, actor_label=f"{context.role}:{context.model}",
                payload={"summary": headline.strip()[:300], "headline": headline.strip(),
                         "picture": picture.model_dump() if picture else None,
                         "evidence": reasons,
                         "unsure": unsure.strip(), "undo": undo.strip()},
            )  # fmt: skip
        wrong = to_correct(reasons)
        return Result({"shown": True, **({"marked_on_the_card": wrong} if wrong else {})},
                      words=["shown", *wrong])  # fmt: skip

    return [show_researcher]
