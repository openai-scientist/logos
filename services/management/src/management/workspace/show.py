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
from itertools import combinations
from typing import Any

from logos_agent import Refused, Result, ToolSpec, tool
from logos_agent.questions import Evidence, Picture
from logos_dataset.numbers import NUMBER, known, unknown
from sqlalchemy import String, cast, select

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


async def _persons(app_state, workspace_id) -> list[str]:
    """The researcher's own words in the whole study: what they wrote, answered and refused."""
    async with study_reads(app_state, workspace_id) as db:
        study = select(Workspace.project_id).where(Workspace.id == workspace_id)
        rows = await db.scalars(
            select(StudyRecord.payload).where(
                StudyRecord.study_id == study.scalar_subquery(),
                StudyRecord.kind.in_(("turn.started", "ask.resolved", "approval.decided")),
            )
        )
        return [str(p[k]) for p in rows for k in ("said", "answer", "reason") if p.get(k)]


#: the words by which a sentence says a number is below another, and those that name the unit a
#: recorded number is written in. Only English is read: in a sentence of another language (one with
#: letters English lacks) nobody can tell, so any of them may be there
BELOW = re.compile(
    r"\b(?:less|lower|fewer|smaller|shorter|cheaper|worse|below|under|minus|negative|down|loss|"
    r"f[ae]ll\w*|drop\w*|decreas\w*|declin\w*|reduc\w*|los[et]\w*)\b", re.IGNORECASE,
)  # fmt: skip
PERCENT = re.compile(r"%|\bper ?cent", re.IGNORECASE)
SCALES = (
    (3, re.compile(r"\bthousands?\b|\d ?k\b", re.IGNORECASE)),
    (6, re.compile(r"\bmillions?\b|\d ?M\b")),
)


def _follows(number: str, values: list[float], says: str) -> bool:
    """A number the sentence ``says`` needs and no record holds: the level of an interval, a small
    count, a power of ten ("100 times"), what is left of a recorded share, a recorded fall without
    its minus, or a recorded one in a unit the sentence names."""
    if number in ("90%", "95%", "99%"):
        return True
    if number.endswith("%"):  # "88% did not" is the recorded 12%
        rest = round(100 - float(number[:-1].replace(",", "")), 6)
        return 0 < rest < 100 and not unknown(f"{_written(rest)}%", values)
    try:
        value = float(number.replace(",", ""))
    except ValueError:
        return False
    if value in (*range(10), 10, 100, 1000):
        return True
    unread = any(c.isalpha() and not c.isascii() for c in says)
    # "57.91 less" is the recorded -57.91, and "1.1 percentage points" the recorded 0.011
    ways = [number, *([f"-{number}"] if value > 0 and (unread or BELOW.search(says)) else [])]
    if unread or PERCENT.search(says):
        ways += [f"{way}%" for way in ways]
    ways += [
        _written(round(float(way.replace(",", "")) * 10**k, 6))
        for way in ways if not way.endswith("%")
        for k, unit in SCALES if unread or unit.search(says)
    ]  # fmt: skip
    return any(not unknown(way, values) for way in ways)


def _left(says: str, wrong: list[str], found: Any, own: Any = None) -> list[str]:
    """The numbers of ``wrong`` that ``found`` does not give, not counting one the assistant gave
    itself (``own``). The sum or the difference of two numbers of the sentence it gives counts."""
    values, own = known(found), known(own)
    given = [n for n in NUMBER.findall(says) if not unknown(n, values) and unknown(n, own)]
    pairs = [
        v for a, b in combinations(given, 2) for x in known(a) for y in known(b)
        for v in (x + y, abs(x - y))
    ]  # fmt: skip
    return [
        n for n in wrong
        if n not in given
        and unknown(n, pairs)
        and not (_follows(n, values, says) and not (own and _follows(n, own, says)))
    ]  # fmt: skip


def numbers_not_given(says: str, found: Any) -> list[str]:
    """The numbers of ``says`` that ``found`` does not give, each once."""
    wrong = _left(says, unknown(says, known(found)), found)
    return list(dict.fromkeys(wrong))


async def _traced(app_state, workspace_id, says: str, ref: str) -> tuple[list[str], str]:
    """The numbers of ``says`` nothing gives, and the record to name: ``ref``, or the one that
    gives them when ``ref`` does not. Looked for in the record ``ref`` names, then in what the tools
    showed of it, then in the researcher's own words: an agent cites by the id a tool showed it,
    and nearly every number refused in live studies was a true one kept elsewhere."""
    ref = ref.strip()
    wrong = NUMBER.findall(says)
    if ref and wrong:
        wrong = _left(says, wrong, await _given_by(app_state, workspace_id, ref))
    if wrong and not ref:
        wrong = _left(says, wrong, await _persons(app_state, workspace_id))
    if not wrong:
        return [], ref

    def back(shown: Iterable[tuple[Any, Any, list[str]]]) -> tuple[list[str], list[str]]:
        left = wrong
        for found, own, names in shown:
            still = _left(says, left, found, own)
            if not still:
                return [], names
            if ref:  # with no record named, one result gives them all
                left = still
        return left, []

    # off the event loop: long results are read
    wrong, names = await asyncio.to_thread(back, await _shown(app_state, workspace_id, ref))
    if wrong and ref:
        wrong = _left(says, wrong, await _persons(app_state, workspace_id))
    for name in names[:-1]:  # the object that holds every number of the sentence
        held = await _given_by(app_state, workspace_id, name)
        if not _left(says, NUMBER.findall(says), held):
            return wrong, name
    return wrong, ref or (names[0] if names else "")


async def evidence_problem(app_state, workspace_id, given: Any) -> str | None:
    """Why a reason may not be shown: it says a number nothing recorded gives, neither a result
    nor the researcher. A reason without a number needs no record."""
    said = given if isinstance(given, Evidence) else Evidence.model_validate(given)
    wrong, _ = await _traced(app_state, workspace_id, said.says, said.ref)
    if wrong:
        return (
            f"the evidence says {', '.join(wrong)}, which "
            f"{said.ref.strip() or 'no result here'} does not give: name in ref "
            "the record that gives it, or say what it gave"
        )
    return None


async def named(app_state, workspace_id, evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The reasons of a card, each naming the record its numbers come from."""
    return [
        {**e, "ref": (await _traced(app_state, workspace_id, e["says"], e.get("ref") or ""))[1]}
        if isinstance(e, dict) and isinstance(e.get("says"), str) else e
        for e in evidence
    ]  # fmt: skip


#: the files of a data run, by the version of the data they hold
READ_FROM = {
    "clean_exploration.csv": "your table after the approved changes",
    "clean.parquet": "your table after the approved changes",
    "exploration.csv": "your file as uploaded, before any change",
    "features.parquet": "your file as uploaded, before any change",
}


def table_read(found: list[Any]) -> str:
    """Which version of the data the run a picture draws read, from the files its code names;
    empty when it does not say."""
    code = str(found[0].get("command") or "") if found and isinstance(found[0], dict) else ""
    read = {
        said for name, said in READ_FROM.items() if re.search(rf"(?<!_){re.escape(name)}", code)
    }
    return " and ".join(sorted(read))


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
        reasons = await named(
            context.app_state, context.workspace_id, [e.model_dump() for e in evidence]
        )
        drawn = picture.model_dump() if picture else None
        if drawn and (
            reads := table_read(
                await _given_by(context.app_state, context.workspace_id, drawn["source"])
            )
        ):
            drawn["reads"] = reads
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=SHOWN, actor_kind="agent",
                actor_user_id=context.user_id, actor_label=f"{context.role}:{context.model}",
                payload={"summary": headline.strip()[:300], "headline": headline.strip(),
                         "picture": drawn,
                         "evidence": reasons,
                         "unsure": unsure.strip(), "undo": undo.strip()},
            )  # fmt: skip
        return Result({"shown": True}, words=["shown"])

    return [show_researcher]
