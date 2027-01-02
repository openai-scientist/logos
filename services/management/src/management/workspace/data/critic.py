"""The independent critic of a data Workspace, run by code: two runs of the SDK on the
critic's own model, each a fresh ``Runner`` run with its own input and its own sandbox.

1. **Blind analysis.** The critic gets the brief (``brief``: what the assistant started from) and
   tools that read only what the library and the researcher made: the columns, the library's
   findings, the documents; and its own sandbox, with the seal's rule on the outcome. No finding
   of the agent, no step, no recipe, no run and no text of the assistant: the tools are chosen
   so, and the runtime's blind mode refuses any result that holds them anyway. Each finding
   it notes cites its own runs or the library's findings; a number of its text they do not give is
   flagged. The analysis is committed as a ``critic.blind_analysis`` object (with its sha256)
   before anything of the assistant is read; it is never changed afterwards.
2. **Comparison.** A second run reads the assistant's work too and records each difference with the
   evidence of both sides. A second reading of the Workspace is given what changed since the last
   and the points nobody closed, with their answers: it closes them or leaves them and adds only
   what is new, so a point keeps its number for good (its place in ``disagreements``).
   Code then judges each new one: with no evidence of the critic's own it is
   refused (a step of the recipe is the assistant's evidence; a number the evidence does not give
   is only flagged); each run it cites is replayed. It is a limitation of the label until the
   researcher decides; a run that did not give its output again is said beside it, and such a
   difference stops no handoff. Nobody is right by default: nothing the critic proposes is
   applied (its steps wait for the researcher, ``proposed_by = agent:critic``).

The critique keeps what it read (``_read``: the data version, the table the recipe gives, the
outcomes, the event, the seal and the timing answers) and is stale once one of those changed, not
for a new revision that leaves them as they were. The verification starts it by itself
(``begin``) only where the study ends at Data (the purpose ``prepare_for_others``); elsewhere it
runs when a person asks for it, and a version nobody reviewed says so. With no critic model, or the
assistant's own, the critique is recorded as "not independently critiqued" (a limitation) and the
verification may be done without it. Every
run of the critic is a ``Run`` and every read of the outcome a ``Look`` of the Workspace, labelled
``critic:<model>``; its turns are traced and booked in the cost ledger like any turn.

``app.state.workspace_replay`` (tests) replaces the replay: a callable taking the run (its
command, tables, statuses and output) and returning the output the replay disclosed, or None."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from logos_agent import (
    Refused,
    Result,
    Role,
    Runtime,
    ToolSpec,
    Withheld,
    tool,
)
from logos_agent.events import NOT_INDEPENDENT
from logos_agent.sandbox import judge
from logos_data.objects import (
    CleanVersion,
    Column,
    Constraint,
    DatasetVersion,
    Document,
    DocumentExtract,
    Finding,
    Limitation,
    Look,
    Seal,
    Verification,
    digest,
)
from logos_data.review import (
    AGAIN,
    ASKED,
    ENDED,
    NOTING,
    PERSON,
    SAID,
    SETTLED,
    Point,
    answerable,
    as_it_stands,
    failures,
    standing,
)
from logos_data.review import open_blockers as unmet_findings
from logos_data.statements import before_outcome, timing
from logos_dataset.cleaning import CleaningError
from logos_dataset.handoff import ENDS_AT_DATA
from logos_dataset.numbers import unknown
from logos_dataset.phases import PLAN
from logos_dataset.seal import SealGate
from logos_dataset.steps import StepRefused
from sqlalchemy import func, or_, select

from management.core.errors import APIError
from management.datasets.personal_columns import NOT_SENT_AGAIN, Personal
from management.workspace import answer_check, exposure, objects, runs, settled, statements
from management.workspace import review as reviews
from management.workspace import sandbox as shared_sandbox
from management.workspace.configuration import critic_of
from management.workspace.data import sandbox as data_sandbox_module
from management.workspace.data import service, told
from management.workspace.data.brief import brief, brief_text
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.lifecycle import (
    core_items,
    latest_revision,
    opening,
    outcomes_of,
    recipe_id,
    recipe_of,
    revision_at,
    seal_suggestion,
)
from management.workspace.data.store import WorkspaceRecord, data_id
from management.workspace.data.tools import data_toolkit
from management.workspace.model_errors import ended
from management.workspace.models import StudyRecord, Workspace
from management.workspace.notebook import CODE_SECONDS
from management.workspace.record import (
    Actor,
    core_id,
    study_reads,
    study_writes,
)
from management.workspace.run_scope import data_floor
from management.workspace.skill_context import skill_source
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    budget_of,
)

BLIND = "critic.blind_analysis"
CRITIQUE = "critic.critique"
#: how a critique that ended in an error was recorded before it was a critique like any other
OLD_FAILED = "critique.failed"
CRITIC_ACTOR = "agent:critic"
OPEN, REJECTED = "open", "rejected"
#: the integrity rules a point about the data may name; only one that does can stop a handoff
RULES = {
    "provenance": "a value or change nobody can trace",
    "no_peeking": "the outcome chose the cleaning, or the sealed rows were read",
    "forbidden_column": "a column known only after the outcome is offered as a predictor",
    "full_denominator": "rows left out and not said",
}

BLIND_INSTRUCTIONS = (
    "You are an independent analyst of a research dataset, on another model than the assistant "
    "who prepared it; you have not seen its work and you will not until your analysis is locked. "
    "From the brief, what is given with it and your tools only, find the problems of this data and "
    "the treatment you think reasonable. The rows sealed for the confirmation show no outcome on "
    "purpose: they are not missing. The columns, the library's findings and the source "
    "documents are given: do not look for them again. Read the documents first (the rest of a "
    "long one with critic_read_document): what they define is no open question. "
    "Investigate with code in your sandbox. Note each problem with "
    "critic_note, citing your run ids or the library's finding ids as evidence; write only "
    "numbers they give. You change no data and decide nothing."
)
COMPARE_INSTRUCTIONS = (
    "You are the independent critic of a research dataset. Your blind analysis is locked; the "
    "assistant's work is given with it: compare. A point is a problem the "
    "assistant missed, a step you disagree with, or a conclusion that changes with the treatment. "
    f"{NOTING} As evidence cite your own run ids or the library's finding ids, and the assistant's "
    "step, finding or run ids the point disputes: one without evidence of your own is rejected, "
    "and every cited run is replayed. Name a rule only when it is broken and the purpose of this "
    f"data cannot be met with it: {'; '.join(f'{k} ({v})' for k, v in RULES.items())}. Only such "
    "a point can stop the handoff: say in clear_when what must be changed or shown to clear it, "
    "naming the tool that does it (a meaning nobody measured: data_describe_columns quoting a "
    "document or the researcher's own message). The rows sealed for the confirmation show no "
    "outcome on purpose: that breaks none. Before you call a code, a unit "
    "or a column's meaning an open question, read the source documents given. "
    "Documents seldom list the errors of their file: their silence speaks "
    "neither for nor against a correction that rests on a measurement. Make the measurement again "
    "and disagree when yours comes out otherwise; that no document confirms it is a limitation, "
    "not a disagreement. You may propose steps (data_propose); none is applied by you."
    " The data stage prepares and documents the data; how it is split, which models and "
    "metrics are used and how they are tuned are decided by the design stage after it, so a "
    "difference about those blocks no purpose here: say it for the design stage. Do not "
    "assume you are right."
)


# ---- the state of the critique ------------------------------------------------------------------


def start(
    app_state, workspace_id: UUID, user_id: UUID, *, after: Awaitable[Any] | None = None,
    asked: bool = False,
) -> bool:  # fmt: skip
    """Run the critique in the background (``review.Background``); False when one is running.
    ``after``: the person's verification it follows, and it then runs unless a current one
    stands. ``asked``: the person asked for this very one (``review.run``, ``retry``)."""

    async def when_due() -> None:
        if after is not None:
            await asyncio.gather(after, return_exceptions=True)
            if await _is_current(app_state, workspace_id):
                return
        by = "person" if asked or after is not None else "code"
        await critique(app_state, workspace_id, user_id, by=by, asked=asked)

    return reviews.background_of(app_state).start(workspace_id, when_due)


#: why a verification starts no critique, as the assistant reads it
LATER = "none starts here: this study is reviewed at its plan and at its conclusion"
UNDECIDED = "steps still wait for a decision: decide them, then verify again to start it"
IN_TREAT = "the recipe is still being decided in Treat: verify again once you leave it"
CURRENT = "it already read this table"
GIVEN_UP = (
    "it was started twice on this table and never completed: the version goes on with that as a "
    "limitation, until the table changes or the researcher asks for the review again"
)


async def ends_here(db, workspace: Workspace) -> bool:
    """Whether the study ends at Data, as the person said when they opened it: its one review is
    then this one. Elsewhere none starts by itself."""
    revision = await latest_revision(db, workspace)
    return revision is not None and revision.purpose == ENDS_AT_DATA


async def current(db, workspace: Workspace) -> bool:
    """Whether the review already reads this table: another round would read the same."""
    found = await latest(db, workspace)
    return found is not None and found["state"] in ENDED


async def _is_current(app_state, workspace_id: UUID) -> bool:
    async with study_reads(app_state, workspace_id) as db:
        return await current(db, await db.get(Workspace, workspace_id))


async def another(app_state, workspace: Workspace, user_id: UUID, by: runs.Starter):
    """A review somebody asked for in the conversation (``kinds.ReviewOf``)."""
    return await critique(app_state, workspace.id, user_id, by=by, asked=True)


async def waits_for(app_state, workspace_id: UUID, user_id: UUID) -> str | None:
    """Why the assistant's verification starts no critique, None when it is due: the critique
    reads a recipe with nothing left to decide. In Verify what is left undecided is handed on so."""
    async with study_reads(app_state, workspace_id) as db:
        if not await ends_here(db, await db.get(Workspace, workspace_id)):
            return LATER
    if await _is_current(app_state, workspace_id):
        return CURRENT

    def undecided(record: WorkspaceRecord) -> str | None:
        phase = PLAN.current(record)
        if phase == "treat":
            return IN_TREAT
        steps = service.cleaning(record).steps() if phase == "explore" else []
        return UNDECIDED if any(s.state == "proposed" for s in steps) else None

    actor = Actor("agent", user_id, CRITIC_ACTOR)
    if why := await jobs_of(app_state).run(app_state, workspace_id, undecided, actor):
        return why
    async with study_reads(app_state, workspace_id) as db:
        read = await _read(db, await db.get(Workspace, workspace_id))
        return GIVEN_UP if await reviews.given_up(db, workspace_id, digest(read)) else None


async def begin(app_state, workspace_id: UUID, user_id: UUID) -> str | None:
    """Start the critique after a verification when it is due; else why it does not start."""
    if reviews.background_of(app_state).running(workspace_id):
        return None
    why = await waits_for(app_state, workspace_id, user_id)
    if why is None:
        start(app_state, workspace_id, user_id)
    return why


def _version_id(record: WorkspaceRecord) -> str | None:
    versions = list(record.items(DatasetVersion))
    return versions[-1].id if versions else None


async def _read(db, workspace: Workspace) -> dict[str, Any]:
    """What a critique rests on, as the record holds it now: the data version, the table the
    recipe gives (the recipe itself where the table could not be made), the outcomes, the event, the
    seal and when each column is known."""
    items = await core_items(db, workspace.id, ("datasetversion", "constraint", "seal"))
    moments = timing(await statements.known(db, workspace.project_id))
    revision = await latest_revision(db, workspace)
    versions = [x for x in items if isinstance(x, DatasetVersion)]
    seals = [x for x in items if isinstance(x, Seal)]
    known: dict[str, Any] = {
        "version": versions[-1].id if versions else None,
        "seal": seals[-1].id if seals else None,
        "timing": {c: s.value for c, s in moments.items() if s.value},
        "event": next(
            (x.value for x in reversed(items)
             if isinstance(x, Constraint) and x.kind == "positive_class"), None),
    }  # fmt: skip
    if revision is None:
        return known
    return {
        **known,
        "revision": revision.number,
        "table": revision.output_sha256 or digest(recipe_of(revision.steps)),
        "outcomes": outcomes_of(items, revision.opened_from_version_id, revision.outcome),
    }


#: the parts of ``_read`` that make another table of it, in words
PARTS = {
    "version": "the data version", "table": "the table the recipe gives",
    "outcomes": "the outcomes", "seal": "the sealed rows", "event": "the event",
}  # fmt: skip


def _changed(read: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """What the critique read that is another now. A column whose timing was open when it
    read is an answer to it, not a change; so is a revision that gives the same table."""
    return [
        # a critique from before the event was kept in what it read does not say which it was
        *(said for k, said in PARTS.items()
          if read.get(k) != now.get(k) and (k != "event" or k in read)),
        # an older critique kept whether it was before the outcome
        *(f"when {c} is known" for c, known in read["timing"].items()
          if (before_outcome(now["timing"].get(c)) if isinstance(known, bool)
              else now["timing"].get(c)) != known),
    ]  # fmt: skip


async def _rows(db, workspace_id: UUID, kind: str) -> list[StudyRecord]:
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == kind)
            .order_by(StudyRecord.seq.asc())
        )
    )


async def latest(db, workspace: Workspace) -> dict[str, Any] | None:
    """The latest critique of the Workspace that ended: its object, version, data, how the review
    stands (``logos_data.review.standing``; ``_changed``: what it read is another now), the points
    of all its readings (``_whole_review``), and the limitations of the label: each reproduced
    difference not yet decided, no critic of its own, and the attempts that failed since."""
    rows = list(await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace.id,
               or_(StudyRecord.object_kind == CRITIQUE, StudyRecord.kind == OLD_FAILED))
        .order_by(StudyRecord.seq.asc())
    ))  # fmt: skip
    held: dict[str, StudyRecord] = {}  # each critique that ended, at its newest version
    ends, why = [], ""
    for r in rows:
        if r.kind == OLD_FAILED:
            ends.append("failed")
            why = r.payload["error"]
        elif r.kind.startswith("object.") and r.kind != "object.stale":
            if r.status not in objects.OFFICIAL:
                continue
            data = r.payload["data"]
            if data["state"] not in ENDED:
                ends.append(data["state"])
                why = data.get("reason") or "its run was cut short"
                continue
            if r.object_id not in held:  # an answer to a point is no review
                ends.append(data["state"])
            held[r.object_id] = r
    row = next(reversed(held.values()), None)
    read = None if row is None else row.payload["data"].get("read")
    if read is not None:
        changed = bool(_changed(read, await _read(db, workspace)))
    else:  # an older critique does not say what it read
        changed = row is not None and any(
            r.kind == "object.stale" and r.object_id == row.object_id for r in rows
        )
    state = standing(ends, changed)
    if state is None:
        return None
    data = {"state": state}
    if row is not None:
        revision = await latest_revision(db, workspace)
        data = _whole_review(
            {k: r.payload["data"] for k, r in held.items()}, revision.purpose if revision else None
        )
    limits = [] if row is None else limitations(data)
    if failures(ends) and state not in ENDED:
        said = f"the independent review did not finish ({why})"
        if state == "unavailable":
            said = f"No independent review of this version: {said} each time it was started"
        limits.insert(0, said)
    return {
        "object_id": None if row is None else row.object_id,
        "version": None if row is None else row.version,
        "state": state,
        "dataset_version": data.get("dataset_version"),
        "limitations": limits,
        "critique": data,
        "points": [p.row() for p in points(data)],
    }


def _whole_review(readings: dict[str, dict[str, Any]], purpose: str | None) -> dict[str, Any]:
    """The review the critiques in ``readings`` (by id, oldest first) make: the last one, with the
    differences of each it went on from (``goes_on``), numbered over all of them, and ``rounds``:
    what each said of those before, and the answers given until the next."""
    chain: list[dict[str, Any]] = []
    at = next(reversed(readings))
    while at in readings:
        chain.insert(0, _of_an_old_one(readings[at], purpose))
        at = readings[at].get("goes_on")
    answers = {n: a for r in chain for n, a in r.get("answers", {}).items()}
    items = [d for r in chain for d in r.get("disagreements", [])]
    return {
        **chain[-1],
        "disagreements": [{**d, "answer": answers.get(str(n))} for n, d in enumerate(items)],
        "rounds": [{k: r.get(k, {}) for k in ("checks", "answers")} for r in chain],
    }


def _of_an_old_one(data: dict[str, Any], purpose: str | None) -> dict[str, Any]:
    """A critique recorded before its points had the one shape of ``logos_data.review``, in it. A
    rule counted for the purposes the critic named; a point confirmed with nothing said of what
    its repair takes was still to repair."""
    items = data.get("disagreements", [])
    if all("important" in d for d in items):
        return data
    said = {"assistant": "disagree", "neither": "disagree", "critic": "limit", "fixed": "fixed"}

    def answer(old: dict[str, Any] | None) -> dict[str, Any] | None:
        if old is None or (old["choice"] == "critic" and not (old.get("needs") or "").strip()):
            return None
        return {**old, "answer": said[old["choice"]], "reason": old.get("needs") or old["reason"]}

    return {**data, "disagreements": [
        {**d, "evidence": [*d["critic_evidence"], *d.get("assistant_evidence", [])],
         "important": d.get("severity") == "high",
         "rule": d.get("rule") if purpose in d.get("blocking_purposes", []) else None}
        for d in items
    ], "answers": {str(n): a for n, d in enumerate(items) if (a := answer(d.get("resolved")))}
        | data.get("answers", {})}  # fmt: skip


def points(data: dict[str, Any]) -> list[Point]:
    """The points of the critique ``data`` whose evidence held, each by its number for good. A rule
    counts only when the critic's own runs gave their output again."""
    found = []
    for index, item in enumerate(data.get("disagreements", [])):
        if item["status"] != OPEN:
            continue
        found.append(Point(id=index, **_said(item)))

    def given(a: dict[str, Any]) -> dict[str, Any]:
        by_agent = str(a.get("by", "agent")).startswith("agent")
        return {"answer": a["answer"], "reason": a["reason"],
                "by": "the assistant" if by_agent else PERSON}  # fmt: skip

    return as_it_stands(found, (
        (r["checks"], [(int(n), given(a)) for n, a in r["answers"].items()])
        for r in data.get("rounds", [])
    ))  # fmt: skip


def _said(item: dict[str, Any]) -> dict[str, Any]:
    """What the critic says of a point, as code judged it."""
    said = {k: item.get(k) or "" for k in SAID}
    return {
        **said, "important": bool(item["important"]), "evidence": item["evidence"],
        "rule": None if "critic" in item.get("unreproduced", []) else item.get("rule"),
    }  # fmt: skip


def limitations(data: dict[str, Any]) -> list[str]:
    items = data.get("disagreements", [])
    return [NOT_INDEPENDENT] * (data["state"] == "not_independent") + [
        f"An independent review sees it another way: {p.text} ({p.stands})"
        + (f" [numbers not in the evidence: {', '.join(unsourced)}]"
           if (unsourced := items[p.id].get("unsourced_numbers")) else "")
        + (f" [{items[p.id]['reason']}]"
           if items[p.id].get("unreproduced") or items[p.id].get("lost") else "")
        for p in points(data)
        if p.travels
    ]  # fmt: skip


def open_blockers(review: dict[str, Any] | None) -> list[dict[str, Any]]:
    """A point that stops the handoff does until its reviewer closes it or it is answered, however
    the last reading ended and whatever changed since."""
    return unmet_findings(points((review or {}).get("critique") or {}))


def publication_review(review: dict[str, Any] | None) -> dict[str, Any]:
    """What the review still asks before the version is handed off, for the screen."""
    waiting = open_blockers(review)
    code = "REVIEW_RUNNING" if (review or {}).get("state") == "running" else (
        "REVIEW_RECHECK_REQUIRED" if waiting else None
    )  # fmt: skip
    return {"code": code, "pending_rechecks": len(waiting), "open_blockers": 0,
            "requires_restatement": False}  # fmt: skip


#: how the assistant of a data Workspace weighs the review
READ_FINDINGS = (
    f"{ASKED} Those of not_supported came without evidence that "
    "holds: nothing to recheck, and no reason to change the work. That no document confirms a "
    "correction is a limitation, not a proof against it. Undo or replace an approved step only on "
    "a new measurement or a fact that goes against it, and say which; otherwise it stands and the "
    "doubt travels as a limitation."
)


async def report(db, workspace: Workspace) -> dict[str, Any] | None:
    """The review as ``review.review_report`` reads it (``kinds.ReviewOf``)."""
    found = await latest(db, workspace)
    if found is None:
        return None
    items = found["critique"].get("disagreements", [])
    return {
        "review_id": found["object_id"],
        "version": found["version"],
        "state": found["state"],
        "points": points(found["critique"]),
        "detail": dict(enumerate(items)),
        # said, never as work: a live agent undid a right repair on one of these
        "not_supported": [
            {"text": item["text"], "why": item.get("reason") or item["status"]}
            for item in items
            if item["status"] != OPEN
        ],
        "how_to_read": READ_FINDINGS,
    }


async def state_of(app_state, workspace: Workspace) -> dict[str, Any] | None:
    """What ``progress`` needs: the state (``running`` while one runs) and the limitations."""
    if reviews.background_of(app_state).running(workspace.id):
        return {"state": "running", "dataset_version": None, "limitations": []}
    async with study_reads(app_state, workspace.id) as db:
        return await latest(db, workspace)


async def still_asks(app_state, workspace: Workspace) -> list[str]:
    """The points of the latest critique the assistant still owes an answer or a repair, a serious
    one tied to no integrity rule included: work before the handoff, never a stop of it."""
    async with study_reads(app_state, workspace.id) as db:
        found = await latest(db, workspace)
    return [f"{p.id}: {p.text}" for p in points(found["critique"] if found else {}) if p.asks]


# ---- the critique -------------------------------------------------------------------------------


@dataclass
class _Work:
    """What the critic wrote in one critique, kept until code checks and records it."""

    notes: list[dict[str, Any]] = field(default_factory=list)
    differences: list[dict[str, Any]] = field(default_factory=list)
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)


async def _refs(app_state, workspace_id: UUID, version: str | None) -> list[dict[str, Any]]:
    """The data version and the recipe the critique rests on; its revision is in ``_read``."""
    refs = []
    async with study_reads(app_state, workspace_id) as db:
        if version is not None:
            held = data_id(version, workspace_id, await data_floor(db, workspace_id))
            refs.append(objects.ref("data.datasetversion", held, 1))
        recipe = await recipe_id(db, workspace_id)
    return refs if recipe is None else [*refs, objects.ref("recipe", recipe, None)]


def _why(error: BaseException | None) -> str:
    """The platform's own words of an error, else its kind: another message may quote data."""
    return error.message if isinstance(error, APIError) else type(error).__name__


async def critique(
    app_state, workspace_id: UUID, user_id: UUID, *, by: runs.Starter, asked: bool = False
) -> dict[str, Any]:
    """Run the critique now; one that ends in an error, or that was given up, is one on the record
    too."""
    try:
        async with study_reads(app_state, workspace_id) as db:
            read = await _read(db, await db.get(Workspace, workspace_id))
        return await reviews.run(
            app_state, workspace_id, user_id, lambda: _critique(app_state, workspace_id, user_id),
            work=digest(read), retry=asked, by=by,
        )  # fmt: skip
    except Exception as error:
        if (code := getattr(error, "code", None)) not in reviews.SKIPPED:
            state = "unavailable" if code == "REVIEW_LIMIT" else "failed"
            async with study_writes(app_state, workspace_id) as db:
                await objects.create_object(
                    db, await db.get(Workspace, workspace_id), object_kind=CRITIQUE,
                    data={"state": state, "reason": _why(error)}, status="committed",
                    actor_kind="platform", actor_user_id=user_id,
                    summary="The independent review did not finish.",
                )  # fmt: skip
        raise


async def _since(db, workspace: Workspace, before: dict[str, Any]) -> dict[str, Any]:
    """What a second reading is told changed since the critique ``before``: which parts of what it
    read, and the steps that came or went."""
    read, now = before.get("read") or {}, await latest_revision(db, workspace)
    then = await revision_at(db, workspace, read["revision"]) if "revision" in read else None

    def steps(revision) -> list[dict[str, Any]]:
        return [] if revision is None else [
            {k: s.get(k) for k in ("id", "kind", "columns", "state")} for s in revision.steps
        ]  # fmt: skip

    old, new = steps(then), steps(now)
    return {
        "what": _changed(read, await _read(db, workspace)) if read else [],
        "steps_now": [s for s in new if s not in old],
        "steps_before": [s for s in old if s not in new],
    }


async def _critique(app_state, workspace_id: UUID, user_id: UUID) -> dict[str, Any]:
    """Run the critique of the Workspace now and record it; returns the critique's data."""
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        study_id = workspace.project_id
        read = await _read(db, workspace)
        found = await latest(db, workspace) or {}
        before, goes_on = found.get("critique") or {}, found.get("object_id")
        left = [p for p in points(before) if not p.closed]
        again = {
            **({"changed": await _since(db, workspace, before),
                "standing": [p.row() for p in left]} if left else {}),
            **({"settled": held} if (held := await settled.points(db, workspace)) else {}),
        }  # fmt: skip
    # what the data's own permission lets the assistant see, the critic sees too: with counts
    # hidden from it alone, it objected to what it could not read
    sees, note = await exposure.may_see(app_state, workspace, user_id)
    reviewer = await critic_of(app_state, workspace_id)
    critic, name, reason = reviewer.model, reviewer.name, reviewer.why
    context = WorkspaceContext(
        app_state=app_state,
        workspace_id=workspace_id,
        study_id=study_id,
        kind="data",
        user_id=user_id,
        role=str(Role.CRITIC),
        model=name or "none",
        **sees,
    )
    actor = Actor("agent", user_id, f"{context.role}:{context.model}")
    version = await jobs_of(app_state).run(app_state, workspace_id, _version_id, actor)
    based_on = await _refs(app_state, workspace_id, version)
    if reason is not None:
        data = {
            "state": "not_independent",
            "reason": reason,
            "limitation": NOT_INDEPENDENT,
            "model": name,
            "dataset_version": version,
            "read": read,
            "goes_on": goes_on,
        }
        await context.create_object(object_kind=CRITIQUE, data=data, based_on=based_on)
        return data

    async with study_reads(app_state, workspace_id) as db:
        unread = (await exposure.personal_now(db, workspace)).unread
    if unread:  # its tables would hold no such column: that is no review
        raise APIError(502, "NAMES_UNREAD", note)
    since = await _last_seq(app_state, workspace_id)
    skills = await _platform_skills(app_state, workspace_id, actor)
    given = await brief(app_state, workspace_id, actor)
    work = _Work()

    # 1. the blind analysis: its own run, its own sandbox, only what the library and the
    #    researcher made, and the runtime's check of every result
    # no table after the recipe: it is the assistant's work
    blind_box = await data_sandbox_module.data_sandbox(context, clean=False)
    held = await _given(context, actor)
    reading = _read_tool(context, actor)
    runtime = _runtime(
        critic,
        context,
        [reading, _note_tool(context, actor, work, since), *_box_tools(blind_box, context)],
        BLIND_INSTRUCTIONS,
        blind_box,
        blind=True,
        settings=reviewer.settings,
        skills=skills,
    )
    blind_out = await runtime.run(f"{brief_text(given)}\n\n{held}")
    content = {
        "model": name,
        "dataset_version": version,
        "brief": given,
        "findings": work.notes,
        "text": blind_out.output,
    }
    blind_ref = await context.create_object(
        object_kind=BLIND, data={**content, "sha256": digest(content)}, based_on=based_on
    )

    # 2. the comparison: a new run, which may now read the assistant's work
    box = await data_sandbox_module.data_sandbox(context)
    propose = next(t for t in data_toolkit(context) if t.name == "data_propose")
    runtime = _runtime(
        critic,
        context,
        [
            reading,
            *reviews.reviewer_tools(work.differences, work.checks, left, _accept(context, actor)),
            propose,
            *_box_tools(box, context),
        ],
        " ".join(
            [
                COMPARE_INSTRUCTIONS,
                *([AGAIN] if left else []),
                *([SETTLED] if "settled" in again else []),
            ]
        ),
        box,
        blind=False,
        settings=reviewer.settings,
        skills=skills,
    )
    locked = json.dumps(
        {"blind_analysis": blind_ref["id"], "sha256": digest(content), "findings": work.notes},
        ensure_ascii=False,
    )
    theirs = await _assistant_work(context, actor)
    compared = await runtime.run(
        f"Your independent analysis is locked:\n{locked}\n\n{held}\n\n{theirs}"
        + (f"\n\n{json.dumps(again, ensure_ascii=False)}" if again else "")
    )

    said_again = {n: c["now"] for n, c in work.checks.items() if "now" in c}
    judged = await _judge(app_state, context, actor, [*work.differences, *said_again.values()])
    judged, again_judged = judged[: len(work.differences)], judged[len(work.differences) :]
    for n, now in zip(said_again, again_judged, strict=True):
        if now["status"] == OPEN:
            work.checks[n]["now"] = _said(now)
        else:  # without evidence of its own the point stands as it was
            del work.checks[n]["now"]
    counts = await _counts(app_state, workspace_id, since)
    data = {
        "state": "done" if ended(blind_out)[0] == ended(compared)[0] == "done" else "failed",
        **({"reason": why} if (why := blind_out.reason or compared.reason) else {}),
        "model": name,
        "dataset_version": version,
        "read": read,
        "blind_analysis": blind_ref,
        "findings": work.notes,
        # its own alone: the points of before are read from the critique it goes on from
        "disagreements": judged,
        "checks": work.checks,
        "goes_on": goes_on,
        "text": compared.output,
        **counts,
    }
    await context.create_object(object_kind=CRITIQUE, data=data, based_on=[blind_ref, *based_on])
    await _pass_on(context, actor, judged)
    return data


async def _pass_on(context, actor, judged) -> None:
    """Tell the researcher each open objection to a change they approved, and whether its evidence
    held up: they decide whether the change stays."""

    def of_theirs(record: WorkspaceRecord) -> list[dict[str, Any]]:
        approved = {core_id(s.id): s for s in service.cleaning(record).steps()
                    if s.state == "approved" and s.approved_by == "researcher"}  # fmt: skip
        return [
            told.objection(
                steps, d,
                data_id(core_id(steps[0].id), context.workspace_id, record.floor),
            )
            for d in judged if d["status"] == OPEN
            if (steps := [approved[i] for i in dict.fromkeys(map(core_id, d["evidence"]))
                          if i in approved])
        ]  # fmt: skip

    given = await _work_on(context, actor, of_theirs)
    async with study_writes(context.app_state, context.workspace_id) as db:
        shown = {x["key"] for x in (await told.held(db, context.workspace_id, None)).shown}
        for card in given:
            if card["key"] not in shown:
                await told.show(db, context.workspace_id, card, context.user_id)


#: what opens the assistant's work, as the comparison reads it
ASSISTANT_WORK = (
    "The assistant's work: its findings (added or rejected); its steps (their state, columns, "
    "what they do and change, and the runs they rest on with what those gave; ``approved_by`` "
    "researcher: they said yes to that change, which stands over what they answered before; "
    "``claim`` is the assistant's own reason: weigh it against the measurement); the constraints "
    "it hands on (a column not known before the outcome is forbidden); the limitations it "
    "carries, an unknown unit among them; its runs, the looks at the outcome and the latest "
    "label:"
)
#: how much of one document's text both runs are given; critic_read_document has the rest
DOCUMENT_GIVEN = 12000


async def _shown(context, specs: list[ToolSpec]) -> str:
    """What each of ``specs`` reads, once, by code, under the disclosure of any result."""
    parts = {}
    for spec in specs:
        try:
            found = await spec.fn()
            parts |= context.disclosure.check(found.data, allowed=frozenset(found.words))
        except (Refused, Withheld) as error:
            parts[spec.name] = f"not given: {error}"
    return json.dumps(parts, ensure_ascii=False)


def _with_rest(got: dict[str, Any]) -> str:
    """A passage of a document, and where the rest of it starts."""
    more = got["total"] - got["end"]
    rest = f"\n[{more} characters more: critic_read_document from {got['end']}]" if more > 0 else ""
    return got["text"] + rest


async def _given(context, actor) -> str:
    """The columns, the library's findings and the documents, given to both runs: each asked for
    them again."""
    read = await _shown(context, _reading_tools(context, actor)[:-1])
    docs = await _work_on(context, actor, lambda r: [
        (d, service.read_document(r, d.sha256, 0, DOCUMENT_GIVEN)) for d in r.items(Document)
    ])  # fmt: skip
    texts = "".join(
        f"\n\nDocument {d.name} (sha256 {d.sha256}):\n{_with_rest(got)}" for d, got in docs
    )
    return f"What the library read of the data:\n{read}{texts}"


async def _assistant_work(context, actor) -> str:
    return f"{ASSISTANT_WORK}\n{await _shown(context, [_assistant_tool(context, actor)])}"


def _runtime(
    model, context, tools, instructions, box, *, blind: bool, settings, skills=None
) -> Runtime:
    """The critic's run. ``skills``: the platform's Skills only (``_platform_skills``)."""
    boxed = box is not None and box.available
    if boxed:
        box_of = data_sandbox_module
        strict = context.scope == exposure.STRICT
        shown = box_of.INSTRUCTIONS if strict else box_of.OPEN_INSTRUCTIONS
        instructions = f"{instructions}\n\n{shown}"
    return Runtime(
        model=model,
        tools=tools,
        instructions=instructions,
        sandbox=box.sandbox() if boxed else None,
        record=StudyRecordPort(context),
        disclosure=context.disclosure,
        role=Role.CRITIC,
        blind=blind,
        skills=skills,
        name="critic",
        model_settings=settings,
        budget=budget_of(context),
    )


async def _platform_skills(app_state, workspace_id: UUID, actor: Actor):
    """The critic reads only the platform's Skills, independent of what the project's users
    wrote."""
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
    if workspace is None:
        return None
    return await skill_source(app_state, workspace, actor, platform_only=True)


def _box_tools(box, context) -> list[ToolSpec]:
    box.context = context
    return box.tools()


async def _last_seq(app_state, workspace_id: UUID) -> int:
    async with study_reads(app_state, workspace_id) as db:
        found = await db.scalar(
            select(func.max(StudyRecord.seq)).where(StudyRecord.workspace_id == workspace_id)
        )
    return int(found or 0)


def _critic_row(row: StudyRecord) -> bool:
    return (row.actor_label or "").startswith(f"{Role.CRITIC}:")


async def _runs(app_state, workspace_id: UUID) -> dict[str, tuple[StudyRecord, dict[str, Any]]]:
    """Every run of the Workspace by its object id, with its record (who ran it)."""
    async with study_reads(app_state, workspace_id) as db:
        rows = await _rows(db, workspace_id, "data.run")
    return {r.object_id: (r, r.payload["data"]) for r in rows if r.kind.startswith("object.")}


async def _counts(app_state, workspace_id: UUID, since: int) -> dict[str, Any]:
    """The critic's runs and looks, and the steps it proposed, in this critique."""
    async with study_reads(app_state, workspace_id) as db:
        rows = list(
            await db.scalars(
                select(StudyRecord)
                .where(StudyRecord.workspace_id == workspace_id, StudyRecord.seq > since)
                .order_by(StudyRecord.seq.asc())
            )
        )
        before = await db.scalar(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.seq <= since,
                StudyRecord.object_kind == "recipe",
                StudyRecord.kind == "object.committed",
            )
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )
    mine = [r for r in rows if _critic_row(r) and r.kind == "object.committed"]
    recipes = [r for r in rows if r.object_kind == "recipe" and r.kind == "object.committed"]

    def critics(row) -> list[str]:  # the steps of a revision the critic proposed
        found = (row.payload or {}).get("data", {}).get("steps", []) if row is not None else []
        return [x["id"] for x in found if x.get("proposed_by") == "agent:critic"]

    known = set(critics(before))
    steps = [i for i in critics(recipes[-1] if recipes else None) if i not in known]
    return {
        "runs": [r.object_id for r in mine if r.object_kind == "data.run"],
        "looks": sum(1 for r in mine if r.object_kind == "data.look"),
        "steps": steps,
    }


async def _work_on(context, actor, work: Callable[[WorkspaceRecord], Any]) -> Any:
    try:
        return await jobs_of(context.app_state).run(
            context.app_state, context.workspace_id, work, actor
        )
    except KNOWN as error:
        raise Refused(str(error)) from error


# ---- the tools ----------------------------------------------------------------------------------


def _library(record: WorkspaceRecord) -> list[Finding]:
    return [
        f
        for f in service.cleaning(record).findings()
        if f.source == "library" and f.kind not in ("clear", "skipped") and not f.reads_outcome
    ]


def _reading_tools(context, actor) -> list[ToolSpec]:
    """What the library and the researcher made: given to the critique (``_given``), and the tools
    of the check of an answer. The last reads one document whole."""

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the column profile")
    async def critic_columns() -> Result:
        """Each column of the data version: its storage type, missing and distinct counts. The
        counts of the outcomes (every column declared one) are a look at them: only on the
        exploration rows after the seal (or on every row when the purpose needs no seal), each
        read a recorded ``Look``. An outcome counts fewer rows than the other columns: the rest
        are the sealed rows, kept unseen for the confirmation, and none of them is missing."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            opened = await opening(db, await db.get(Workspace, context.workspace_id))
        unsealed = opened is not None and seal_suggestion(opened.purpose) is None

        def read(record: WorkspaceRecord) -> dict[str, Any]:
            version = service.latest(record)
            work = service.cleaning(record)
            protected = work.protected
            group = {
                c.name: {"n": version.rows, "missing": c.missing, "distinct": c.distinct,
                         "label": c.storage_type}
                for c in record.items(Column)
                if version.id in c.based_on and c.name not in protected
            }  # fmt: skip
            if protected and (work.seal is not None or unsealed):
                gate = SealGate(work.frame, work.seal, record, allow_unsealed=unsealed)
                read = gate.exploration("critic_columns", protected)
                for name in protected:
                    rows = read[name]
                    kind = next(c.storage_type for c in record.items(Column)
                                if version.id in c.based_on and c.name == name)  # fmt: skip
                    group[name] = {"n": len(rows), "missing": int(rows.isna().sum()),
                                   "distinct": int(rows.nunique()), "label": kind}  # fmt: skip
            return group

        group = await _work_on(context, actor, read)
        words = [*group, *(cell["label"] for cell in group.values())]
        return Result({"columns": group}, words=["columns", *words])

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read the library findings"
    )
    async def critic_library_findings() -> Result:
        """The findings of the library's checks (not of any agent): id, check, kind, first
        column; cite the id as evidence."""

        def read(record: WorkspaceRecord) -> dict[str, Any]:
            return {
                data_id(f.id, context.workspace_id, record.floor): {
                    "n": int(f.counts.get("n", 0) or 0), "label": f.check,
                    "group": f.kind, "column": (f.columns or [""])[0]}
                for f in _library(record)
            }  # fmt: skip

        group = await _work_on(context, actor, read)
        words = {w for k, cell in group.items() for w in (k, cell["label"], cell["group"],
                                                            cell["column"])}  # fmt: skip
        return Result({"source": "library", "findings": group},
                      words=["source", "library", "findings", *words])  # fmt: skip

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read the source documents"
    )
    async def critic_documents() -> Result:
        """The source documents: name and sha256; read each with critic_read_document."""
        docs = await _work_on(context, actor, lambda r: list(r.items(Document)))
        group = {d.sha256: {"n": len(d.text), "label": d.name} for d in docs}
        return Result({"documents": group}, words=["documents", *group, *(d.name for d in docs)])

    return [critic_columns, critic_library_findings, critic_documents, _read_tool(context, actor)]


def _read_tool(context, actor) -> ToolSpec:
    """The whole text of a source document: what a code, a unit or a column means is read there
    before it is called an open question."""

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read a document")
    async def critic_read_document(sha256: str, start: int = 0) -> Result:
        """The text of one source document from ``start`` on, by its sha256 or its name. A line
        that holds a row of the data is withheld."""
        docs = await _work_on(context, actor, lambda r: list(r.items(Document)))
        doc = next((d for d in docs if sha256 in (d.sha256, d.name)), None)
        if doc is None:  # one character copied wrong, and the review went on without the source
            held = "; ".join(f"{d.name}: {d.sha256}" for d in docs)
            raise Refused(f"no document has this sha256 or name. The documents are: {held}")
        got = await _work_on(
            context, actor, lambda r: service.read_document(r, doc.sha256, start, 0)
        )
        text = _with_rest(got)
        return Result({"text": text}, words=["text", text])

    return critic_read_document


def _whole(ids: list[str], known: Iterable[str]) -> list[str]:
    """Each id with the kind the reviewer left off (``5bb9...`` for ``run-5bb9...``)."""
    kinds = {core_id(k).split("-", 1)[-1]: k for k in known}
    return [i if "-" in i else kinds.get(core_id(i), i) for i in ids]


def _evidence(record: WorkspaceRecord, runs, ids: list[str], sides: tuple[str, ...]):
    """The cited objects of ``sides`` (critic, assistant, library) with their numbers; None
    when one is no such object. A step of the recipe is the assistant's: the step is what it
    did, the evidence of the side a difference about that step disputes. A source document
    (by id or sha256) or a passage of one is what both sides read; a limitation or a constraint
    is the assistant's decision, as a step is."""
    work = service.cleaning(record)
    steps = {s.id: s for s in work.steps()}
    sources = {
        key: x
        for x in [*record.items(Document), *record.items(DocumentExtract)]
        for key in (x.id, getattr(x, "sha256", None))
        if key
    }
    decided = {x.id: x for x in [*record.items(Limitation), *record.items(Constraint)]}
    found = []
    for given in _whole(ids, [*_citable(record), *runs]):
        source = sources.get(core_id(given))
        if source is not None:
            found.append({"id": given, "kind": "document", "side": "source",
                          "data": {"source": source.id}})  # fmt: skip
            continue
        made = decided.get(core_id(given))
        if made is not None:
            if "assistant" not in sides:
                return None
            found.append({"id": given, "kind": "decision", "side": "assistant",
                          "data": {"kind": made.kind, "columns": made.columns}})  # fmt: skip
            continue
        step = steps.get(core_id(given))
        if step is not None:
            if "assistant" not in sides:
                return None
            found.append(
                {"id": given, "kind": "step", "side": "assistant",
                 "data": {"kind": step.kind, "columns": step.columns, "params": step.params,
                          "findings": step.findings}}
            )  # fmt: skip
            continue
        run = runs.get(given) or next(
            (v for k, v in runs.items() if core_id(k) == core_id(given)), None
        )
        if run is not None:
            row, data = run
            side = "critic" if _critic_row(row) else "assistant"
            if side not in sides:
                return None
            found.append({"id": row.object_id, "kind": "run", "side": side, "data": data})
            continue
        finding = _finding_of(work, core_id(given))
        if finding is None:
            return None
        side = "library" if finding.source == "library" else "assistant"
        if side not in sides:
            return None
        found.append(
            {"id": given, "kind": "finding", "side": side,
             "data": {"counts": finding.counts, "statistics": finding.statistics}}
        )  # fmt: skip
    return found


def _finding_of(work, given: str) -> Finding | None:
    """The latest version of the finding ``given`` names, an earlier version's id included."""
    try:
        return work.finding(given)
    except CleaningError:
        return None


def _numbers(found: list[dict[str, Any]]) -> list[Any]:
    return [x["data"].get("output") if x["kind"] == "run" else x["data"] for x in found]


def _note_tool(context, actor, work: _Work, since: int) -> ToolSpec:
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["noted"],
        title="Record independent finding {name}",
    )
    async def critic_note(
        name: str, columns: list[str], evidence: list[str], reason: str, treatment: str
    ) -> Result:
        """Note a problem you found and the treatment you think reasonable, citing your run ids
        or the library's finding ids; write only numbers they give (others are flagged)."""
        # its own runs of an earlier critique count too: blind, on the same data, and the critic
        # remembers them; only the assistant's stay out of its evidence (``_evidence`` sides)
        runs = {
            k: v for k, v in (await _runs(context.app_state, context.workspace_id)).items()
            if v[0].seq > since or _critic_row(v[0])
        }  # fmt: skip
        found = await _work_on(
            context, actor, lambda r: _evidence(r, runs, evidence, ("critic", "library"))
        )
        if not found:
            own = [f"{k} ({str(v[1].get('command') or '')[:60]!r})"
                   for k, v in runs.items() if _critic_row(v[0])][-12:]  # fmt: skip
            raise Refused(
                "cite your own run ids or the library's finding ids as evidence. "
                + (f"Your runs, the latest last: {'; '.join(own)}" if own else
                   "You have run nothing yet")
            )  # fmt: skip
        wrong = unknown(f"{reason} {treatment}", _numbers(found))
        work.notes.append(
            {"name": name, "columns": columns, "evidence": [x["id"] for x in found],
             "reason": reason, "treatment": treatment,
             **({"unsourced_numbers": wrong} if wrong else {})}
        )  # fmt: skip
        return Result({"noted": {"n": len(work.notes)}})

    return critic_note


#: how much of one cited run's output the critic is shown with the step; the rest is said
RUN_SHOWN = 3000


def _measured(work, step, runs: dict[str, dict[str, Any]], personal: Personal) -> dict[str, Any]:
    """What a step does, what it changed and the measurements it rests on. Shown a bare "price:
    convert_units", five critics of five called a right repair unproven: the measurement that
    proved it was in a run none of them was pointed to."""
    try:
        effect = work.effect(step.id)
    except (CleaningError, StepRefused):  # it can no longer be applied: its state says so
        effect = None
    evidence = []
    for ref in step.evidence:
        run = runs.get(core_id(str(ref)))
        if run is None:
            evidence.append({"id": ref})
            continue
        if not personal.may_go_again(run.get("columns")):
            evidence.append({"id": ref, "gave": NOT_SENT_AGAIN})
            continue
        text = json.dumps(run.get("output"), ensure_ascii=False, default=str)
        cut = len(text) - RUN_SHOWN
        evidence.append(
            {"id": ref, "gave": text[:RUN_SHOWN] + (f" [{cut} characters more]" if cut > 0 else "")}
        )
    return {"does": step.params, "changed": effect, "rests_on": evidence, "claim": step.reason}


def _assistant_tool(context, actor) -> ToolSpec:
    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read the assistant's work"
    )
    async def critic_assistant_work() -> Result:
        """The assistant's work, given to the comparison (``ASSISTANT_WORK`` says how to read
        it)."""
        runs = await _runs(context.app_state, context.workspace_id)
        given = {core_id(k): data for k, (_, data) in runs.items()}
        # a step's parameters and its runs' output hold values: whole only where the data are open
        shown_whole = context.scope == exposure.OPEN

        def read(record: WorkspaceRecord) -> dict[str, Any]:
            work = service.cleaning(record)
            hidden = service.concealed(record)
            findings = {
                data_id(f.id, context.workspace_id, record.floor): {
                    "n": 1, "label": f.check, "group": f"{f.kind}: {f.status}",
                    "column": ", ".join(f.columns)}
                # the assistant's own findings and the library's it classified or rejected
                for f in work.findings()
                if f.source != "library" or f.status != "unknown" or f.reason
            }  # fmt: skip
            steps = {
                s.id: {"n": 1, "label": s.kind, "group": s.state, "column": ", ".join(s.columns),
                       **({"approved_by": s.approved_by} if s.approved_by else {}),
                       **(_measured(work, s, given, record.personal)
                          if shown_whole and hidden.isdisjoint(s.columns) else {})}
                for s in work.steps()
            }  # fmt: skip
            constraints = {
                c.id: {"n": 1, "label": c.kind, "column": ", ".join(c.columns)}  # type: ignore[attr-defined]
                for c in record.items(Constraint)
            }
            limitations = {
                x.id: {"n": 1, "label": x.kind, "column": ", ".join(x.columns)}  # type: ignore[attr-defined]
                for x in record.items(Limitation)
            }
            labels = [v.label for v in record.items(Verification)]
            return {
                "findings": findings,
                "steps": steps,
                "constraints": constraints,
                "limitations": limitations,
                "label": labels[-1] if labels else "",
                "looks": record.count(Look),
            }

        seen = await _work_on(context, actor, read)
        mine = {
            k: {
                "n": 1,
                "label": data["output_status"]
                if data["execution_status"] == "succeeded"
                else "failed",
            }
            for k, (row, data) in runs.items()
            if not _critic_row(row)
        }
        words = {
            w
            for group in (
                seen["findings"],
                seen["steps"],
                seen["constraints"],
                seen["limitations"],
                mine,
            )
            for k, cell in group.items()
            for w in (k, *(v for v in cell.values() if isinstance(v, str)))
        }
        payload = {
            "findings": seen["findings"],
            "steps": seen["steps"],
            "constraints": seen["constraints"],
            "limitations": seen["limitations"],
            "runs": mine,
            "looks": {"n": seen["looks"]},
            "verification": seen["label"],
        }
        return Result(
            payload,
            words=[
                "findings",
                "steps",
                "constraints",
                "limitations",
                "runs",
                "looks",
                "verification",
                seen["label"],
                *words,
            ],
        )

    return critic_assistant_work


def _citable(record: WorkspaceRecord) -> set[str]:
    """The ids of the assistant's work, the library's findings and the sources a difference may
    cite, each version of a finding included."""
    work = service.cleaning(record)
    return {
        *(s.id for s in work.steps()),
        *(f.id for f in record.items(Finding)),
        *(f.id for f in work.findings()),
        *(x.id for kind in (Limitation, Constraint, Document, DocumentExtract)
          for x in record.items(kind)),
        *(x.sha256 for x in record.items(Document) if getattr(x, "sha256", None)),
    }  # fmt: skip


def _accept(context, actor) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """A point the critic makes (``review.reviewer_tools``), its ids looked up in the record."""

    async def accept(note: dict[str, Any]) -> dict[str, Any]:
        known = await _work_on(context, actor, _citable)
        known |= set(await _runs(context.app_state, context.workspace_id))
        cited = _whole(note["evidence"], known)
        held = set(map(core_id, known))
        if wrong := [x for x in cited if core_id(x) not in held]:
            steps = await _work_on(
                context, actor, lambda r: [s.id for s in service.cleaning(r).steps()]
            )
            raise Refused(
                f"no object of this Workspace has the id {', '.join(wrong)}: copy the ids "
                f"the work is given with. Its steps: {', '.join(steps) or 'none'}. A problem the "
                "assistant missed needs none of its ids"
            )
        if (rule := note["rule"]) and not (rule in RULES and note["clear_when"]):
            raise Refused(
                f"rule is one of {', '.join(RULES)}, with clear_when: say both, or leave rule out "
                "and it travels as a limitation"
            )
        return {**note, "evidence": cited}

    return accept


# ---- judging the differences --------------------------------------------------------------------


def _settled_steps(record: WorkspaceRecord) -> set[str]:
    """The steps whose change is traced already: the record keeps what they change and that the
    researcher approved them. A doubt about one names no break of provenance; it travels as a
    limitation."""
    return {
        core_id(s.id) for s in service.cleaning(record).steps()
        if s.state == "approved" and s.approved_by == "researcher"
    }  # fmt: skip


async def _judge(app_state, context, actor, differences) -> list[dict[str, Any]]:
    """Each difference with its status: ``rejected`` (the critic cites no evidence of its own) or
    ``open``: the researcher decides. ``unreproduced`` names the sides one of whose runs did not
    give its output again. A number the evidence does not give is flagged."""
    runs = await _runs(app_state, context.workspace_id)
    traced = await _work_on(context, actor, _settled_steps)
    out = []
    for given in differences:
        if given["rule"] == "provenance" and traced & set(map(core_id, given["evidence"])):
            given = {**given, "rule": None}
        each = await _work_on(
            context, actor,
            lambda r, g=given: {e: _evidence(r, runs, [e], ("critic", "library", "assistant"))
                                for e in g["evidence"]},
        )  # fmt: skip
        found = [x for held in each.values() for x in held or []]
        lost = [e for e, held in each.items() if held is None]
        assistant = [x for x in found if x["side"] == "assistant"]
        critic = [x for x in found if x not in assistant]
        judged = {**given, **({"lost": lost} if lost else {})}
        if not critic:
            judged.update(status=REJECTED, reason="the critic cites no evidence of its own")
            out.append(judged)
            continue
        wrong = unknown(given["text"], _numbers(critic) + _numbers(assistant))
        if wrong:
            judged["unsourced_numbers"] = wrong
        replays = {}
        for x in [*critic, *assistant]:
            if x["kind"] == "run":
                replays[x["id"]] = await replay(app_state, context, actor, x["data"])
        unreproduced = [
            side
            for side, found in (("critic", critic), ("assistant", assistant))
            if any(replays.get(x["id"]) != "reproduced" for x in found if x["kind"] == "run")
        ]
        failed = [
            _not_repeated(side, {replays.get(x["id"]) for x in found if x["kind"] == "run"})
            for side, found in (("critic", critic), ("assistant", assistant))
            if side in unreproduced
        ] + ([f"no longer on the record: {', '.join(lost)}"] if lost else [])
        judged.update(
            status=OPEN,
            replays=replays,
            reason="; ".join(failed) or "its evidence holds: you decide",
            **({"unreproduced": unreproduced} if unreproduced else {}),
        )
        out.append(judged)
    return out


def _not_repeated(side: str, ended: set[str | None]) -> str:
    """Why a side's runs do not count as reproduced, from how each ended (``replay``)."""
    if "differs" in ended:
        return f"the {side}'s run did not repeat"
    if "table_changed" in ended:
        return f"the {side}'s run was not compared: the table it read has changed since"
    return f"the {side}'s run could not be run again"


async def _settled(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def replay(app_state, context, actor, run: dict[str, Any]) -> str:
    """Run a recorded run again on the same tables: ``reproduced`` when it ends ok with the same
    disclosed output, ``differs`` when not, ``table_changed`` when its tables are not there any
    more as it read them, ``unavailable`` with no sandbox."""
    if run.get("execution_status") != "succeeded" or run.get("output_status") == "withheld":
        return "differs"
    hook = getattr(app_state, "workspace_replay", None)
    if hook is not None:
        output = await _settled(hook(run))
    else:
        output = await _replay_in_sandbox(app_state, context, actor, run)
        if output in ("unavailable", "table_changed"):
            return output
    if output is None:
        return "differs"
    return "reproduced" if digest(output) == run.get("output_sha256") else "differs"


async def _replay_in_sandbox(app_state, context, actor, run: dict[str, Any]) -> Any:
    """The SDK's sandbox, started with the tables the run held (by their sha256): the outcome's
    rows are read through the seal's gate again, a new ``Look``."""
    found = shared_sandbox.client_and_options(app_state)
    if found is None:
        return "unavailable"
    tables = run.get("tables") or {}

    def read(record: WorkspaceRecord) -> dict[str, bytes]:
        loaded = data_sandbox_module.features(record)
        files = dict(loaded["files"])
        if data_sandbox_module.EXPLORATION in tables:
            work = service.cleaning(record)
            gate = SealGate(work.frame, work.seal, record)
            buffer = io.BytesIO()
            rows = gate.exploration("critic_replay", work.protected)
            data_sandbox_module.without_personal(record, rows, []).to_csv(buffer, index=False)
            files[data_sandbox_module.EXPLORATION] = buffer.getvalue()
            wanted = tables.get(data_sandbox_module.CLEAN_EXPLORATION)
            # the clean version the run read: the recipe may have moved on since
            for version in reversed(list(record.items(CleanVersion)) if wanted else []):
                made = data_sandbox_module.clean_rows(record, version, rows)
                if digest_bytes(made) == wanted:
                    files[data_sandbox_module.CLEAN_EXPLORATION] = made
                    break
        return files

    files = await _work_on(context, actor, read)
    if any(digest_bytes(files.get(n, b"")) != sha for n, sha in tables.items()):
        return "table_changed"
    async with shared_sandbox.opened(found, files) as session:
        done = await session.exec(run["command"], timeout=CODE_SECONDS)
    # the two streams joined as the sandbox's own tool joins them, a warning included
    out, err = (x.decode("utf-8", "replace") for x in (done.stdout, done.stderr))
    joined = out + ("" if not out or not err or out.endswith("\n") else "\n") + err
    text = f"Process exited with code {done.exit_code}\nOutput:\n{joined}"
    now = await _work_on(context, actor, data_sandbox_module.features)
    # the policy the run was shown under: without it no run of an open Workspace gave its output
    # again, and every difference of eight studies read as unreproduced
    policy = shared_sandbox.disclosure(now["min_cell"], open_=context.scope == exposure.OPEN)
    shown = judge(text, run["command"], policy, frozenset(now["columns"]))
    usable = shown.execution_status == "succeeded" and shown.output_status != "withheld"
    return shown.output if usable else None


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---- the answer to a point ----------------------------------------------------------------------


async def resolve(
    app_state,
    workspace: Workspace,
    user_id: UUID,
    index: int,
    answer: str,
    reason: str,
    *,
    evidence: list[str] | None = None,
    by_agent: str | None = None,
) -> dict[str, Any]:
    """The answer (``logos_data.review.Answer``) of the researcher, or of the assistant
    (``by_agent``: its label), to a point that takes one (``logos_data.review.answerable``): a new
    version of the last critique that ended adds it to its ``answers``."""
    async with study_writes(app_state, workspace.id) as db:
        found = await latest(db, workspace)
        if found is None or found["object_id"] is None:
            raise APIError(409, "NO_CRITIQUE", "There is no current critique to decide on")
        try:
            answerable(points(found["critique"]), index, answer, by_agent=by_agent is not None)
        except ValueError as error:
            raise APIError(409, "POINT_NOT_OPEN", str(error)) from error
        row = await objects.creation(db, workspace.project_id, found["object_id"], found["version"])
        data = row.payload["data"]
        given = {
            "answer": answer,
            "reason": reason,
            "by": f"agent:{by_agent.split(':')[0]}" if by_agent else str(user_id),
            **({"evidence": evidence} if evidence else {}),
        }
        made = await objects.create_object(
            db,
            workspace,
            object_kind=CRITIQUE,
            data={**data, "answers": {**data.get("answers", {}), str(index): given}},
            status="committed",
            actor_kind="agent" if by_agent else "user",
            actor_user_id=user_id,
            actor_label=by_agent,
            based_on=row.based_on,
            object_id=found["object_id"],
            summary="The assistant answered a point of the independent review."
            if by_agent
            else "You answered a point of the independent review.",
        )
        return {**(await latest(db, workspace))["critique"], "version": made.version}


async def answer(context, actor: Actor, workspace: Workspace, given, on: str) -> dict[str, Any]:
    """The assistant's answer to one point (``kinds.ReviewOf``), on evidence of this Workspace."""
    app_state, evidence = context.app_state, given.evidence
    if not evidence:
        raise Refused("cite the evidence you looked at")
    rows = await _runs(app_state, context.workspace_id)

    def unfit(record: WorkspaceRecord) -> list[str]:
        sides = ("assistant", "library")
        return [i for i in evidence if not _evidence(record, rows, [i], sides)]

    if wrong := await _work_on(context, actor, unfit):
        raise Refused(
            f"not usable as evidence: {', '.join(wrong)}. A run of the reviewer is its own side "
            "of the point: run the check yourself, or cite a finding, a step or a "
            "source of this Workspace"
        )
    await resolve(
        app_state, workspace, context.user_id, int(given.point), given.answer, given.reason,
        evidence=evidence, by_agent=actor.label,
    )  # fmt: skip
    return {}


# ---- the researcher's answer, checked (``answer_check``) -----------------------------------------


async def _answer_holds(context, actor, items: list[Any]) -> None:
    """Evidence against an answer holds when it is a library finding of this Workspace or a
    quote found word for word in a source document."""

    def read(record: WorkspaceRecord) -> tuple[set[str], dict[str, str]]:
        library = {data_id(f.id, context.workspace_id, record.floor) for f in _library(record)}
        return library, {d.sha256: d.text for d in record.items(Document)}

    library, docs = await _work_on(context, actor, read)
    for item in items:
        target, quote = item["ref"], answer_check.plain(item["quote"])
        if target not in library and not (
            quote and quote in answer_check.plain(docs.get(target, ""))
        ):
            raise Refused(f"evidence that does not hold: {target}")


#: What the critic of a data Workspace reads to check an answer of fact.
ANSWER_CHECK = answer_check.Checker(
    against="the source documents (critic_documents, critic_read_document) and the library's "
    "findings and columns",
    evidence='{"ref": <library finding id>, "quote": ""} or '
    '{"ref": <document sha256>, "quote": <word for '
    "word>}",
    tools=_reading_tools,
    holds=_answer_holds,
)
