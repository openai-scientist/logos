"""The Execution Workspace: a family of locked designs, carried out as it was locked.

Its state is the Study Record, folded (nothing else holds it):

- the family is the ``design.handed`` object an accepted link pinned (``family_of``);
- ``execution.run_started`` / ``execution.run_done``: each run of one design on one part of the
  rows, the second holding the frozen result with its hash, the code check, the environment and
  the hashes of every file the sandbox ran. A run started with no end is interrupted once its
  task is gone from the process that started it, or, seen from another process, once its
  deadline passed (``_lost``): it may be started again, and nothing it began is kept;
- ``execution.seal_opened``: the sealed rows opened once for the family, with the reason, also
  read by every other Workspace of the project (a seal opened here is spent for a later design);
- ``execution.deviation``: a change from a locked Protocol, with what, why and when;
- ``execution.read``: the family read together, frozen; ``execution.conclusion``: the
  researcher's own words for one hypothesis;
- ``execution.package``: the research package, a committed object with its files.

The runs go through the sandbox the dry run uses (the data stage's image, network off, the
platform's harness and scorer, ``design.run._sandbox``). At most ``SLOTS`` run at once; the
designs of a family run in parallel, and nothing is read until every result is in, so no
conclusion depends on the order the runs finished in."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import tempfile
import zipfile
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import IO, Any
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_data.cells import main_unit, unit_codes, unit_columns
from logos_data.review import MENTIONED, Point, as_it_stands
from logos_dataset.layers import frame_sha256
from logos_design import check
from logos_design.critique import STAYS
from logos_design.lifecycle import lock_hash
from logos_design.model import Protocol
from logos_design.parts import AS_RECORDED
from logos_design.standard import coverage, standard_of
from logos_execution import cleanings as others
from logos_execution import contents, package, page, recount, report
from logos_execution.cleanings import CLEANINGS
from logos_execution.family import (
    Member,
    Reading,
    after_reading,
    before_seal,
    no_room,
    read_family,
)
from logos_execution.forks import ForkReading, checked_as, plan_of, read_forks, source_of, variants
from logos_execution.label import Deviation, label
from logos_execution.measured import CURVES
from logos_execution.measured import describe as describe_rows
from logos_execution.phases import Progress
from logos_execution.plan import Part, run_plan
from logos_execution.results import STOPPED, Arm, Result, read
from logos_question.handoff import HandoffRefused, read_snapshot
from logos_question.objects import Handed
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import lock_project_scope
from management.core import ablation
from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.datasets.personal_columns import personal_of, said_of
from management.infra.file_store import discard, iter_file
from management.workspace import objects, plain, products, requests, runs, settled
from management.workspace.configuration import in_use
from management.workspace.continuity import stoppable
from management.workspace.data.tables import ParentUnreadable
from management.workspace.data_use import Use, usable, use_of
from management.workspace.design.facts import handoff_row
from management.workspace.design.hand_on import HANDED
from management.workspace.design.intake import newer_note
from management.workspace.models import StudyRecord, Workspace
from management.workspace.opened import (
    CONFIRMED,
    NOT_READ_HERE,
    READ,
    Opened,
    may_be_read,
    rows_opened,
)
from management.workspace.opened import RUN_DONE as DONE
from management.workspace.record import (
    CAUSATION,
    CONCLUSION,
    INITIAL,
    Actor,
    append_record,
    caused_by,
    study_reads,
    study_writes,
    work_of,
)
from management.workspace.show import WORDS, numbers_not_given, persons_words

logger = logging.getLogger("management.workspace.execution")

STARTED = "execution.run_started"
#: a run a restart of the server cut off: it gave nothing and may start again (``continuity.JOBS``)
LOST = "execution.run_lost"
CUT_OFF = "the server stopped while it ran"
#: the records that say a person wrote or decided something
HEARD = (*WORDS, "user.message.delivered")
DEVIATION = "execution.deviation"
PACKAGE = "execution.package"
#: an analysis the assistant wrote beside the locked one (``analyse``)
ANALYSIS = "execution.analysis"
#: an analysis found invalid after it ran (fitted on rows it should not have read): it stays in
#: the record, its results are not reported, and the reason travels with it
WITHDRAWN = "execution.analysis_withdrawn"
#: the assistant's draft of a conclusion, for the researcher; a request to an earlier Workspace
DRAFTED = "execution.conclusion_drafted"
REQUEST = "execution.request"
#: the researcher's approval of the draft of a second round for an open answer
ROUND_TWO = "execution.round_two_approved"
#: the independent reviewer's reading of the work, before the package (``critic``); the assistant's
#: answer to one of its points
CRITIQUE = "execution.critique"
ANSWERED = "execution.point_answered"
#: a turn the platform asked of the assistant, with what for (``initiative``)
TURN_ASKED = "execution.turn_asked"
#: the assistant was shown a result of the runs before the family was read (a figure, a table, a
#: frozen estimate): what it analyses afterwards has seen the results (no peeking)
SEEN = "execution.results_seen"
#: the platform's own check of an analysis that waited for its frozen run (``analyse``)
CHECKED = "execution.analysis_checked"
#: the sandbox slots the runs of every Workspace share in one process
SLOTS = 4
#: past a run's time budget, what a run may still take to write its end (reading, scoring, writing)
GRACE_SECONDS = 300
#: this process: a run it started and no longer runs was cut short by a crash
WORKER = uuid4().hex
_tasks: dict[str, asyncio.Task] = {}
#: the stage each run of this process is at (``rows``, ``sandbox``, ``harness``, ``scorer``), for
#: whoever watches: no part of the Study Record, and gone with the run
_stages: dict[str, str] = {}


def stage_of(job_id: str | None) -> str | None:
    """The stage a run at work is at; None when it has not reported one, or runs elsewhere."""
    return _stages.get(job_id or "")


def held(app_state) -> set[str]:
    """The runs of locked plans this process runs, by id."""
    return set(_tasks)


#: how much of the runs' predictions this process keeps, over every Workspace
PREDICTIONS_BYTES = 256 * 1024 * 1024


def _predictions(app_state) -> OrderedDict[tuple[str, str, str], dict[str, bytes]]:
    found = getattr(app_state, "execution_predictions", None)
    if found is None:
        found = app_state.execution_predictions = OrderedDict()
    return found


def predictions_key(table_sha256: str, plan: dict, run_source: str) -> tuple[str, str, str]:
    """What a run's predictions depend on: the rows, the plan and the code."""
    return (
        table_sha256,
        plan_sha256(plan),
        check.sha256(run_source),
    )


def keep_predictions(app_state, key: tuple[str, str, str], files: dict[str, bytes]) -> None:
    """Hold what a run predicted for the analyses beside it, so none fits the models again. In
    this process only, the oldest dropped first: an analysis that finds none runs the harness."""
    held = _predictions(app_state)
    held[key] = files
    while len(held) > 1 and sum(len(b) for f in held.values() for b in f.values()) > (
        PREDICTIONS_BYTES
    ):
        held.popitem(last=False)


def predictions_of(app_state, key: tuple[str, str, str]) -> dict[str, bytes]:
    return _predictions(app_state).get(key) or {}


def _semaphore(app_state) -> asyncio.Semaphore:
    """The app's sandbox slots, made in its own event loop."""
    slots = getattr(app_state, "execution_slots", None)
    if slots is None:
        slots = app_state.execution_slots = asyncio.Semaphore(SLOTS)
    return slots


def ensure_execution(workspace: Workspace) -> None:
    if workspace.kind != "execution":
        raise APIError(409, "WRONG_WORKSPACE_KIND", "This route is for an Execution Workspace")


# ---- the family --------------------------------------------------------------------------------


@dataclass
class Family:
    object_id: str
    version: int
    source_workspace_id: str
    key: str
    combine: str | None
    #: the data version every member was locked on
    data: dict[str, Any]
    members: list[dict[str, Any]]
    protocols: dict[str, Protocol]

    @property
    def ref(self) -> dict[str, Any]:
        return {"object_id": self.object_id, "version": self.version}

    def member(self, design: str) -> dict[str, Any]:
        found = next((m for m in self.members if m["design_id"] == design), None)
        if found is None:
            raise APIError(404, "NOT_FOUND", "This plan is not among those handed to Execution")
        return found

    def name(self, design: str) -> str:
        """The plan as a person knows it: its title, never its id."""
        return next(
            (str(m["title"]) for m in self.members if m["design_id"] == design and m.get("title")),
            "a plan",
        )

    def hypothesis(self, member: str) -> str:
        return next(
            (str(m["title"]) for m in self.members if m["member"] == member and m.get("title")),
            member,
        )

    @property
    def main(self) -> tuple[str, ...]:
        """The hypotheses the researcher concludes on: the primary ones, or all when none is."""
        primary = tuple(m["member"] for m in self.members if m.get("primary", True))
        return primary or tuple(m["member"] for m in self.members)

    @property
    def confirms(self) -> list[str]:
        """The designs that confirm on the sealed rows (their Protocol says so)."""
        return [
            d
            for d, p in self.protocols.items()
            if p.level == "confirmation"
            and p.validation.sealed
            and p.ceiling.basis == "sealed_part"
        ]

    def parts(self, design: str) -> list[Part]:
        return ["development", "sealed"] if design in self.confirms else ["development"]


async def _pinned(db: AsyncSession, workspace: Workspace) -> list[tuple[str, int | None]]:
    """What the selected Run started from; with no Run, what is pinned now."""
    run = await runs.open_run(db, workspace.id)
    if run is not None:
        return [(i["object_id"], i["version"]) for i in run.data.get("inputs") or []]
    return [(p.object_id, p.version) for p in await objects.active_inputs(db, workspace.id)]


async def family_of(db: AsyncSession, workspace: Workspace) -> Family | None:
    """The family of the selected Run (with no Run: the one the latest accepted link pinned), or
    None."""
    for object_id, version in reversed(await _pinned(db, workspace)):
        if version is None:
            continue
        row = await objects.creation(db, workspace.project_id, object_id, version)
        if row is None or row.object_kind != HANDED:
            continue
        data = row.payload["data"]
        return Family(
            object_id=row.object_id,
            version=int(row.version or 1),
            source_workspace_id=str(row.workspace_id),
            key=data["family_key"],
            combine=data.get("combine"),
            data=data["data"],
            members=list(data["members"]),
            protocols={
                m["design_id"]: Protocol.model_validate(m["protocol"]) for m in data["members"]
            },
        )
    return None


async def run_binding(
    db: AsyncSession, workspace: Workspace, inputs: list[dict], earlier: list, link_id: str | None
) -> tuple[list[dict], dict[str, Any]]:
    """What a new Run works on: one family, the one link ``link_id`` handed on (the latest
    accepted when none is named). Returns the Run's inputs and its lineage. A family has one Run
    at a time, and none after a completed one: its results are frozen and its seal opens once."""
    from management.workspace import links

    handed = [i for i in inputs if i.get("object_kind") == HANDED]
    lineage: dict[str, Any] = {}
    if link_id is not None:
        handed, lineage = await links.handed_by(
            db, workspace, handed, link_id,
            "Select an accepted link from Experimental Design whose family is still pinned",
        )  # fmt: skip
    if not handed:
        return inputs, lineage
    chosen = handed[-1]
    for run in earlier:
        same = any(i["object_id"] == chosen["object_id"] and i["version"] == chosen["version"]
                   for i in run.data.get("inputs") or [])  # fmt: skip
        if same and run.status in ("running", "completed"):
            raise APIError(
                409, "FAMILY_HAS_RUN",
                f"Run #{run.number:03d} already works on this family: open that Run",
            )  # fmt: skip
    return [chosen], lineage


# ---- the state, folded from the record ---------------------------------------------------------


@dataclass
class State:
    family: Family | None
    done: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    #: what was run and analysed here for other versions of the plan, by their version
    earlier: dict[tuple[str, int], dict[str, dict]] = field(default_factory=dict)
    running: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    interrupted: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    #: the runs of the forks the code carries out, by (design, part, fork)
    forks: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    #: the locked code run on the other cleanings, beside the main run of a design's last part
    #: (``cleanings``), by the same key
    cleanings: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    #: the assistant's analyses, in the order they ran
    analyses: list[dict[str, Any]] = field(default_factory=list)
    drafts: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: the words of every draft, by its record
    drafted: dict[int, str] = field(default_factory=dict)
    requests: list[dict[str, Any]] = field(default_factory=list)
    #: what became of each request, by its id
    asked_state: dict[str, str] = field(default_factory=dict)
    #: every independent review, in order, each with the ids of the points it made
    reviews: list[dict[str, Any]] = field(default_factory=list)
    #: every point of the reviews as it stands, by id
    points: dict[str, Point] = field(default_factory=dict)
    #: the call the one opening came from: the cause of each run on the opened rows
    opened_by: UUID | None = None
    #: the turns the platform asked of the assistant
    asked: list[dict[str, Any]] = field(default_factory=list)
    #: the first record after which the assistant had seen a result, before the reading
    seen: int | None = None
    #: what changed the main part of the work, each with its record: a run, the seal, a deviation,
    #: the reading, a first conclusion with the sealed rows closed, an analysis found to have seen
    #: the results
    changes: list[tuple[int, str]] = field(default_factory=list)

    @property
    def main(self) -> int:
        """The last record that changed the main part: a review reads the work up to it."""
        return self.changes[-1][0] if self.changes else 0

    def reviewed(self) -> dict[str, Any] | None:
        """The last review that read the work as it is in its main part."""
        found = [x for x in self.reviews if x["read_to"] >= self.main]
        return found[-1] if found else None

    def rewritten(self, said: dict[str, dict[str, Any]]) -> list[str]:
        """The conclusions of ``said`` the last review of this work did not read: neither as they
        stand nor word for word as a draft. One approved from a draft corrected after the review
        is of these. An older review kept no versions, and read what was written before it
        ended."""
        if (last := self.reviewed()) is None:
            return []
        read = last.get("conclusions")
        if read is None:
            return [k for k, v in said.items() if v["seq"] > last["seq"]]
        drafts = last.get("drafts") or {}
        return [k for k, v in said.items() if read.get(k) != v["seq"]
                and v["text"].strip() != self.drafted.get(drafts.get(k))]  # fmt: skip

    #: this family's own opening of the sealed rows
    seal: dict[str, Any] | None = None
    #: whether a person stopped a turn of the assistant here, and did nothing here since
    stopped: bool = False
    halted: bool = False
    #: the assistant's call that starts the final check, made on this first look: the last one, and
    #: the one that stands, as its own turn ended done and they wrote nothing in it since
    called: StudyRecord | None = None
    starts: StudyRecord | None = None
    #: how the data version of the plan stands now (``data_use``)
    data: Use = "in_use"
    #: by plan, that its question was handed on again since, and what changed
    newer: dict[str, str] = field(default_factory=dict)
    #: what the project opened of them, by whichever Workspace
    opened: Opened | None = None
    deviations: list[Deviation] = field(default_factory=list)
    reading: dict[str, Any] | None = None
    conclusions: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: by hypothesis, what the researcher concluded with the sealed rows closed (``INITIAL``)
    initial: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: the second rounds the researcher approved, by hypothesis
    rounds: dict[str, dict[str, Any]] = field(default_factory=dict)
    package: dict[str, Any] | None = None

    @property
    def rows_opened(self) -> bool:
        """Whether anybody read the sealed rows: before the lock, or opened since."""
        locked_on = (self.family.data if self.family else {}).get("sealed") or {}
        return bool(locked_on.get("spent")) or self.opened is not None

    @property
    def opened_before(self) -> bool:
        """Whether they were opened before this family opened them: its final check is a lead."""
        return bool(self.seal.get("opened_before")) if self.seal else self.rows_opened

    @property
    def rows_said(self) -> str:
        """How the rows kept aside stand until this family opens them."""
        return (
            f"are no longer unseen ({self.how_opened}): a final check on them is a second look, "
            "not a confirmation" if self.opened_before else "are still closed"
        )  # fmt: skip

    @property
    def goes_on(self) -> str:
        """What the assistant is told of the final check, before it."""
        if why := self.asks_first:
            return (
                "The researcher decides whether to open the sealed rows, once, with the reason, "
                f"because {why}. Until "
                "then the study has no confirmed answer: say so, and what the sealed rows could "
                f"change in the answer, before they decide. The sealed rows {self.rows_said}. "
                "If they stop here, their conclusion on this screen "
                "is kept as an initial one and they can still assemble the "
                "package: a first answer, marked as not confirmed."
                + (" Tell them first what seal_warnings says." if self.seal_warnings() else "")
            )  # fmt: skip
        if self.stopped:
            return "They pressed Stop on you: go on to the final check only if they asked since."
        if self.called:
            return ("The final check you started did not begin: the turn was cut off, or they "
                    "wrote first. Unless they asked to stop or to wait, call "
                    "execution_final_check again.")  # fmt: skip
        return "Go on to the final check approved with the plan: execution_final_check says when."

    @property
    def asks_first(self) -> str | None:
        """Why the approval of the plan does not cover opening the rows kept aside as things stand
        now, so the researcher is asked; None when it does."""
        f = self.family
        assert f is not None
        first = [self.done.get((d, "development")) or {} for d in f.protocols]
        if not all(m.get("final_check") for m in f.members if m["design_id"] in f.confirms):
            return "your approval does not show that you saw this check"
        if self.data != "in_use":
            return ("the data it was planned on were withdrawn" if self.data == "withdrawn" else
                    "newer data were published since the plan was made")  # fmt: skip
        if self.initial:
            return "you already concluded on the first answer"
        if self.opened_before:
            return f"the rows for it are no longer unseen ({self.how_opened})"
        if any(d.changes_test for d in self.deviations):
            return "how the answer is computed was changed after you approved the plan"
        if any(not (x.get("result") or {}).get("items") or x["result"].get("not_computed")
               or (x.get("check") or {}).get("status") != "passed"
               or (x.get("recount") or {}).get("state") == "mismatch" for x in first):  # fmt: skip
            return "the first look did not end as planned"
        if self.seal_warnings():
            return "the first look showed that this check may be unable to settle the question"
        # done: the plan was made before what an earlier step then changed
        asked = {self.asked_state.get(str(q.get("request_id"))) for q in self.requests}
        if asked & {"waiting", "done"}:
            return ("what was asked of an earlier step has no answer yet" if "waiting" in asked
                    else "an earlier step changed something for this study since then")  # fmt: skip
        return None

    @property
    def how_opened(self) -> str | None:
        """What happened to them, None while nobody read any."""
        if not self.rows_opened:
            return None
        return (self.opened or Opened(None, same_split=True)).text

    def result(self, design: str, part: str) -> Result | None:
        found = self.done.get((design, part))
        if found is None or "result" not in found:
            return None
        return Result.model_validate(found["result"])

    def unmet(self) -> list[dict[str, Any]]:
        """The requests no other Workspace did, so not part of this result."""
        return [q for q in self.requests if self.asked_state.get(q.get("request_id")) != "done"]

    def needed(self) -> list[tuple[str, str]]:
        f = self.family
        return [] if f is None else [(d, p) for d in f.protocols for p in f.parts(d)]

    def seal_warnings(self) -> list[dict[str, Any]]:
        """What the development rows already say the sealed rows cannot show, by design.
        ``from_scores``: the warning quotes a model's score (seeing it is seeing a result); the
        others count the sealed units."""
        f = self.family
        out = []
        for design in f.confirms if f is not None else []:
            result = self.result(design, "development")
            if f is not None and result is not None:
                units = self.done[(design, "development")].get("sealed_units")
                scored = set(no_room(f.protocols[design], result).values())
                out += [
                    {"design": design, "text": x, "from_scores": x in scored}
                    for x in before_seal(f.protocols[design], result, units)
                ]
        return out

    def forks_needed(self) -> list[tuple[str, str, str]]:
        """The fork runs code carries out: on the design's last part (the sealed rows of a
        confirmation, else the development rows), beside its main run."""
        f = self.family
        if f is None:
            return []
        return [
            (d, f.parts(d)[-1], v.id)
            for d, p in f.protocols.items()
            for v in variants(p)
            if v.kind == "run"
        ]

    def cleanings_needed(self) -> list[tuple[str, str]]:
        """The designs whose main number is frozen and not yet set beside the other cleanings, on
        their last part. None before that number: they say how far it holds, and may steer no
        choice. A table never published keeps no recipe apart from its Workspace: none there."""
        f = self.family
        return [] if f is None else [
            (d, part)
            for d, p in f.protocols.items()
            if p.data.publication_id is not None
            and others.usable(self.done.get((d, part := f.parts(d)[-1]), {}))
            and (self.cleanings.get((d, part, CLEANINGS)) or {}).get("status")
            in (None, "interrupted")
        ]  # fmt: skip


def _point(id: str, held: dict[str, Any]) -> Point:
    """A point of the review as the record holds it. An older one says what it is ``on`` and
    whether it asks for a correction (the oldest not even that), never what harm it does."""
    if "on" in held:
        held = {"where": held["on"], "text": held["text"], "evidence": held.get("evidence") or [],
                "important": held.get("asks", "correct") == "correct"}  # fmt: skip
    return Point(id=id, **held)


def _mine(payload: dict[str, Any], family: Family) -> bool:
    return (payload.get("family") or {}) == family.ref


def _count_earlier(state: State, row: StudyRecord) -> None:
    body = row.payload
    plan = body.get("family") or {}
    held = state.earlier.setdefault(
        (str(plan.get("object_id")), plan.get("version") or 0), {"runs": {}, "analyses": {}}
    )
    if row.kind == ANALYSIS:
        status = "finished" if body.get("result") else "failed"
    elif row.kind == DONE:
        status = "finished" if "result" in body else "failed"
    else:
        status = "running" if row.kind == STARTED else "interrupted"
    kind, key = ("analyses", row.seq) if row.kind == ANALYSIS else ("runs", body.get("job_id"))
    named = {k: body[k] for k in ("design", "part", "fork", "purpose") if body.get(k)}
    held[kind][key] = {**held[kind].get(key, {}), **named, "status": status, "record_seq": row.seq}


def earlier_work(state: State) -> list[dict[str, Any]]:
    """Each other version of the plan worked on here, with every run and analysis made for it."""
    return [
        {"plan": object_id, "version": version, **{k: list(v.values()) for k, v in held.items()}}
        for (object_id, version), held in sorted(state.earlier.items())
    ]


async def package_of(db: AsyncSession, workspace: Workspace, holds) -> dict[str, Any] | None:
    """The last package assembled here among those ``holds(record)`` is true of."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace.id,
            StudyRecord.kind == "object.committed",
            StudyRecord.object_kind == PACKAGE,
        )
        .order_by(StudyRecord.seq.desc())
    )
    row = next((r for r in rows if holds(r)), None)
    return row and {**row.payload["data"], "object_id": row.object_id, "version": row.version}


async def state_of(db: AsyncSession, workspace: Workspace) -> State:
    family = await family_of(db, workspace)
    state = State(family)
    if family is None:
        return state
    if publication := family.data.get("publication_id"):
        state.data = use_of(await db.get(DatasetVersion, UUID(str(publication))))
    if family.data.get("sealed"):
        read = next((p.data.outcome for p in family.protocols.values()), None)
        state.opened = await rows_opened(db, workspace.project_id, _seal_id(family), read)
    state.newer = {
        i: said for i, p in family.protocols.items() if (said := await newer_note(db, p.question))
    }
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace.id,
            or_(StudyRecord.kind.like("execution.%"), StudyRecord.object_kind == PACKAGE,
                StudyRecord.kind.in_(("turn.finished", *HEARD)), StudyRecord.actor_kind == "user",
                (StudyRecord.kind == "tool.finished")
                & (StudyRecord.payload["tool"].as_string() == "execution_final_check")),
        )
        .order_by(StudyRecord.seq)
    )  # fmt: skip
    asked = await requests.sent_by(db, workspace.id)
    state.asked_state = {k: q.state for k, q in asked.items()}
    deviation_seqs: list[int] = []
    withdrawn: dict[int, str] = {}  # by analysis, why it was withdrawn
    call, spoke = None, 0

    said: list[Point] = []
    #: each review's word on the points before it, and the answers given since
    rounds: list[tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]] = [({}, [])]

    def mentioned(named: list[str] | str | None) -> None:
        """An older draft or analysis named the points it took up, and said no more."""
        for i in [named] if isinstance(named, str) else named or []:
            rounds[-1][1].append((i, {"answer": MENTIONED}))

    for row in rows:
        body = row.payload or {}
        state.halted &= row.actor_kind != "user"
        if row.kind == runs.STARTED and body["data"]["trigger"] == "link":
            state.stopped = False  # a stop in the work before is no word on a newer plan
        if row.kind == "turn.finished":
            if body.get("role") == "assistant":
                state.halted = body["status"] == "cancelled"
                state.stopped |= state.halted
                mine = call and call.payload["turn_id"] == body["turn_id"] and call.seq > spoke
                state.starts = call if mine and body["status"] == "done" else None
                state.called = call
            continue
        if row.kind in HEARD and body.get("role") != "tutor":
            spoke = row.seq
            continue
        if row.kind == "tool.finished":
            call = row if body["status"] == "ran" else call
            continue
        if row.object_kind == PACKAGE:
            data = body.get("data") or {}
            if _mine(data, family):
                state.package = {**data, "object_id": row.object_id, "version": row.version}
            continue
        if not _mine(body, family):
            if row.kind in (STARTED, DONE, LOST, ANALYSIS):
                _count_earlier(state, row)
            continue
        if row.kind == CRITIQUE:
            rounds.append((body.get("checks") or {}, []))
            made = [
                _point(f"{row.seq}.{i}", p) for i, p in enumerate(body.get("points") or [], start=1)
            ]
            said += made
            state.reviews.append(
                {"read_to": row.seq, **body, "points": [p.id for p in made], "seq": row.seq}
            )
            continue
        if row.kind == ANSWERED:
            rounds[-1][1].append(
                (body["point"], {"answer": body["answer"], "reason": body["reason"]})
            )
            continue
        if row.kind == SEEN:
            state.seen = row.seq if state.seen is None else state.seen
            continue
        if row.kind == TURN_ASKED:
            state.asked.append({**body, "seq": row.seq})
            continue
        if row.kind == DRAFTED:
            state.drafts[body["member"]] = {**body, "seq": row.seq}
            state.drafted[row.seq] = str(body.get("text")).strip()
            mentioned(body.get("answers"))
            continue
        if row.kind == REQUEST:
            state.requests.append({**body, "seq": row.seq, "at": row.created_at.isoformat()})
            continue
        if row.kind == WITHDRAWN:
            withdrawn[int(body["analysis"])] = str(body["reason"])
            continue
        if row.kind == ANALYSIS:
            state.analyses.append({**body, "seq": row.seq, "at": row.created_at.isoformat()})
            if (body.get("independent_check") or {}).get("unmarked"):
                state.changes.append((row.seq, body.get("summary") or row.kind))
            if body.get("result"):
                mentioned(body.get("answers"))
            continue
        if row.kind == CHECKED:
            for a in state.analyses:
                waiting = (a.get("independent_check") or {}).get("status") == "pending"
                if a["seq"] == body.get("analysis") and waiting:
                    a["independent_check"] = body.get("independent_check")
                    a["findings"] = [*(a.get("findings") or []), *(body.get("findings") or [])]
                    if (a["independent_check"] or {}).get("unmarked"):
                        state.changes.append((row.seq, body.get("summary") or row.kind))
            continue
        if body.get("fork"):
            fork_key = (body.get("design"), body.get("part"), body["fork"])
            beside = state.cleanings if body["fork"] == CLEANINGS else state.forks
            if row.kind == STARTED:
                beside[fork_key] = {**body, "status": "running"}
            elif row.kind == DONE:
                beside[fork_key] = {
                    **body, "status": "done", "at": row.created_at.isoformat(), "seq": row.seq,
                }  # fmt: skip
            elif row.kind == LOST:
                if (beside.get(fork_key) or {}).get("job_id") == body.get("job_id"):
                    beside[fork_key]["status"] = "interrupted"
            continue
        key = (body.get("design"), body.get("part"))
        if row.kind in (DONE, CONFIRMED, DEVIATION, READ) or (
            row.kind == INITIAL and body["member"] in set(family.main) - set(state.initial)
        ):
            state.changes.append((row.seq, body.get("summary") or row.kind))
        if row.kind == STARTED:
            state.running[key] = {**body, "seq": row.seq, "since": row.created_at}
            state.done.pop(key, None)
            state.interrupted.pop(key, None)
        elif row.kind == LOST:
            if (state.running.get(key) or {}).get("job_id") == body.get("job_id"):
                state.interrupted[key] = state.running.pop(key)
        elif row.kind == DONE:
            if (state.running.get(key) or {}).get("job_id") == body.get("job_id"):
                state.running.pop(key, None)
            state.done[key] = {**body, "seq": row.seq, "at": row.created_at.isoformat()}
        elif row.kind == CONFIRMED:
            state.seal = {**body, "seq": row.seq, "at": row.created_at.isoformat()}
            state.opened_by = row.causation_id
        elif row.kind == DEVIATION:
            deviation = Deviation.model_validate(body["deviation"])
            if n := body.get("revises"):  # reworded: it stands where the first one was made
                state.deviations[int(n) - 1] = deviation
            else:
                state.deviations.append(deviation)
                deviation_seqs.append(row.seq)
        elif row.kind == READ:
            state.reading = {**body, "seq": row.seq}
        elif row.kind == CONCLUSION:
            state.conclusions[body["member"]] = {**body, "seq": row.seq}
        elif row.kind == INITIAL:
            state.initial[body["member"]] = {**body, "seq": row.seq}
        elif row.kind == ROUND_TWO:
            state.rounds[body["member"]] = {**body, "seq": row.seq}
    state.points = {str(p.id): p for p in as_it_stands(said, rounds)}
    for a in state.analyses:
        if a["seq"] in withdrawn:
            a["withdrawn"] = withdrawn[a["seq"]]
    # an analysis the platform found to report the runs' numbers unmarked had seen a result: a
    # deviation of its design after it was decided after results (no peeking)
    found = {}
    for a in state.analyses:
        if (a.get("independent_check") or {}).get("unmarked"):
            found.setdefault(a["design"], a["seq"])
    state.deviations = [
        d.model_copy(update={"after_results": True})
        if not d.after_results and d.design in found and seq > found[d.design]
        else d
        for d, seq in zip(state.deviations, deviation_seqs, strict=True)
    ]
    # assembled with the sealed rows closed, it is not the package of a family opened and read since
    if state.reading is not None and (state.package or {}).get("unopened"):
        state.package = None
    if state.reading is not None and state.deviations:
        # a test changed after the reading: the numbers stay as read, the claim comes down
        was = [Reading.model_validate(r) for r in state.reading["readings"]]
        now_read = after_reading(was, state.deviations)
        state.reading["readings"] = [r.model_dump(mode="json") for r in now_read]
    now = datetime.now(UTC)
    for key, started in list(state.running.items()):
        if _lost(started, now):
            state.interrupted[key] = state.running.pop(key)
    beside_main = [*state.forks.values(), *state.cleanings.values()]
    for body in beside_main:
        if body["status"] == "running" and _lost(body, now):
            body["status"] = "interrupted"
    lost = [f for f in beside_main if f["status"] == "interrupted"]
    if (state.interrupted or lost) and await runs.ended_run(db, workspace.id):
        # nothing starts them again by itself once the Run is over: they ended with no result
        for key in list(state.interrupted):
            state.done[key] = {**state.interrupted.pop(key), "failure": CUT_OFF}
        for body in lost:
            body |= {"status": "done", "failure": CUT_OFF}
    if state.called and state.called.seq < state.main:  # made on an earlier plan or first look
        state.called = state.starts = None
    return state


def plan_sha256(plan: dict[str, Any]) -> str:
    """The digest a run and an analysis name the plan of the sandbox by."""
    return check.sha256(json.dumps(plan, sort_keys=True))


def _lost(started: dict[str, Any], now: datetime) -> bool:
    """Whether a run with no end in the record will never write one. A run of this process is
    lost once its task is gone; a run of another process (another worker, or this server before
    a restart) once its deadline passed: its time budget for each wave of runs ahead of it in its
    process's slots, and the grace to write its end."""
    if started.get("worker") == WORKER:
        task = _tasks.get(started["job_id"])
        return task is None or task.done()
    deadline = started.get("deadline")
    return deadline is None or now > datetime.fromisoformat(deadline)


def progress(state: State, *, data_usable: bool | None = None) -> Progress:
    f = state.family
    if f is None:
        return Progress()
    broken = tuple(
        m["member"] for m in f.members if lock_hash(f.protocols[m["design_id"]]) != m["lock_hash"]
    )
    developed, confirmed, code_failed, failed, missing = set(), set(), [], [], []
    for (design, part), done in state.done.items():
        if "failure" in done:
            failed.append(f"{design} ({part})")
            continue
        (developed if part == "development" else confirmed).add(design)
        if done["check"]["status"] != "passed":
            code_failed.append(f"{design} ({part})")
        missing += done["result"].get("not_computed") or []
    tried = {(a["design"], a.get("fork")) for a in state.analyses if a.get("result")}
    left = [
        f"{v.id} of {design}"
        for design, p in f.protocols.items()
        for v in variants(p)
        if v.kind == "agent" and (design, v.id) not in tried
    ]
    runs = {
        part: [x["seq"] for (_, at), x in state.done.items() if at == part and "result" in x]
        for part in ("development", "sealed")
    }
    held = {
        "handed": {"family": [f"{f.object_id}:{f.version}"]},
        "locks": {"lock_hashes": [m["lock_hash"] for m in f.members]},
        "data": {"versions": sorted({p.data.clean_sha256 for p in f.protocols.values()})},
        "developed": {"records": runs["development"]},
        "code": {"records": sorted(runs["development"] + runs["sealed"])},
        "computed": {"records": sorted(runs["development"] + runs["sealed"])},
        "opened_once": {"records": [state.seal["seq"]] if state.seal else []},
        "confirmed": {"records": runs["sealed"]},
        "read": {"records": [state.reading["seq"]] if state.reading else []},
        "planned": {"records": [a["seq"] for a in state.analyses
                                if a.get("fork") and a.get("result")]},
        "reviewed": {"records": [x["seq"] for x in state.reviews]},
        "answered": {"points": [k for k, p in state.points.items() if p.answer]},
        "concluded": {"records": [x["seq"] for x in state.conclusions.values()]},
        "packaged": {"package": [f"{state.package['object_id']}:{state.package['version']}"]
                     if state.package else []},
    }  # fmt: skip
    return Progress(
        reviewed=state.reviews[-1]["state"] if state.reviews else None,
        open_points=tuple(k for k, p in state.points.items() if p.asks),
        not_carried_out=tuple(left),
        evidence={k: {n: x for n, x in v.items() if x} for k, v in held.items()},
        received=True,
        broken_locks=broken,
        data_readable=data_usable,
        designs=tuple(f.protocols),
        developed=frozenset(developed),
        code_failed=tuple(code_failed),
        failed_runs=tuple(failed),
        not_computed=tuple(missing),
        confirms=tuple(f.confirms),
        seal_opened=state.seal is not None,
        seal_opened_before=state.opened_before,
        confirmed=frozenset(confirmed),
        read=state.reading is not None,
        members=f.main,
        concluded=frozenset(state.conclusions),
        deviations=len(state.deviations),
        packaged=state.package is not None,
        stale=tuple((state.package or {}).get("stale") or ()),
    )


def run_coverage(state: State) -> list[dict[str, Any]]:
    """The locked run slots and what the record establishes about each one."""
    if state.family is None:
        return []
    members = {m["design_id"]: m["member"] for m in state.family.members}
    rows = []
    for design, part in state.needed():
        key = (design, part)
        if key in state.done:
            record = state.done[key]
            status = "finished" if "result" in record else "failed"
        elif key in state.running:
            status, record = "running", state.running[key]
        elif key in state.interrupted:
            status, record = "interrupted", state.interrupted[key]
        else:
            status, record = "not_run", {}
        data = record.get("data") or {}
        development, sealed = data.get("development_rows"), data.get("sealed_rows")
        result, plan = record.get("result"), record.get("plan") or {}
        rows.append({
            "design": design, "member": members[design], "part": part, "status": status,
            "record_seq": record.get("seq"), "result_sha256": record.get("result_sha256"),
            "development_rows": development, "sealed_rows": sealed,
            "version_rows": development + sealed if development is not None and sealed is not None
            else None,
            "scope_rows": data.get(f"{part}_rows"), "sandbox_rows": data.get("rows"),
            "code_check": (record.get("check") or {}).get("status"),
            "result_items": len(result.get("items") or []) if result is not None else None,
            # what the models of the run were given, as its sandbox was told
            "columns": [] if result is None else sorted({
                *(plan.get("features") or []), *(plan.get("adjust_for") or []),
                *(x for c in plan.get("configs") or [] for x in c.get("columns") or [])}),
            "not_computed": (result or {}).get("not_computed") or [],
            **({"recount": record["recount"]} if record.get("recount") else {}),
        })  # fmt: skip
    return rows


# ---- the rows a run reads ----------------------------------------------------------------------


async def _rows(
    app_state, protocol: Protocol, data_workspace_id: UUID, actor: Actor,
    as_recorded: str | None = None,
):  # fmt: skip
    """Every row of the version the family was locked on, and its development rows (the
    exploration part, or every row with no seal), read on the data host. ``as_recorded``: a column
    read as it was before the data stage changed its unit on some rows."""
    from management.workspace.data import lifecycle
    from management.workspace.data import service as data_service
    from management.workspace.data.jobs import jobs_of
    from management.workspace.design import facts as input_facts

    if protocol.data.publication_id is not None:
        async with study_reads(app_state, data_workspace_id) as db:
            whole, development = await input_facts.publication_rows(app_state, db, protocol.data)
            if as_recorded is not None:
                version = await db.get(DatasetVersion, UUID(protocol.data.publication_id))
                whole = await lifecycle.as_recorded(app_state, db, version, as_recorded)
                development = whole.loc[development.index]
            return whole, development

    def split(record):
        work = data_service.cleaning(record)
        version = work.clean_version(protocol.data.clean_version_id)
        whole = work.tier2(version)
        return whole, work.exploration(whole)

    return await jobs_of(app_state).run(app_state, data_workspace_id, split, actor)


async def concealed(
    app_state, protocol: Protocol, data_workspace_id: UUID, actor: Actor
) -> frozenset[str]:
    """The columns of the locked version no model is sent a value of."""
    from management.workspace.data import service as data_service
    from management.workspace.data.jobs import jobs_of

    if protocol.data.publication_id is not None:
        async with study_reads(app_state, data_workspace_id) as db:
            version = await db.get(DatasetVersion, UUID(protocol.data.publication_id))
            workspace = await db.get(Workspace, data_workspace_id)
            return (await personal_of(db, workspace.project_id, [version])).withheld

    def of(record):
        version = data_service.cleaning(record).clean_version(protocol.data.clean_version_id)
        return data_service.concealed(record, version.recipe)

    return await jobs_of(app_state).run(app_state, data_workspace_id, of, actor)


def _table(
    protocol: Protocol,
    part: Part,
    whole: pd.DataFrame,
    development: pd.DataFrame,
    more: Sequence[str] = (),
) -> tuple[bytes, int | None, dict[str, Any]]:
    """The table a run reads, as parquet, the number of development rows before the sealed ones
    (a confirmation), and what was read (counts and names only). ``more``: columns read beside
    those of the plan."""
    wanted = list(dict.fromkeys([*check.columns(protocol), *more]))
    missing = [c for c in wanted if c not in whole.columns]
    if missing:
        raise KeyError(missing[0])
    train_rows = None
    if part == "development":
        table = development
    else:
        sealed = whole.drop(index=development.index)
        if len(sealed) == 0:
            raise ValueError("the version has no sealed rows")
        if protocol.question_type in ("describe", "compare_groups"):
            table = sealed
        else:
            table = pd.concat([development, sealed])
            train_rows = len(development)
    table = table[wanted].reset_index(drop=True)
    buffer = io.BytesIO()
    table.to_parquet(buffer)
    body = buffer.getvalue()
    return (
        body,
        train_rows,
        {
            "part": part,
            "rows": int(len(table)),
            "development_rows": int(len(development)),
            "sealed_rows": int(len(whole) - len(development)),
            "columns": wanted,
            "table_sha256": check.sha256(body),
        },
    )


# ---- one run -----------------------------------------------------------------------------------


async def _write(
    app_state, workspace_id: UUID, kind: str, payload: dict[str, Any], user_id: UUID | None
) -> StudyRecord:
    async with study_writes(app_state, workspace_id) as db:
        return await append_record(
            db,
            workspace_id,
            kind=kind,
            payload=payload,
            actor_kind="platform",  # a run that ends is nobody going on after a stop
            actor_user_id=user_id,
        )


def _split(whole: pd.DataFrame, development: pd.DataFrame) -> dict[str, Any]:
    """Which rows of the version are sealed, by position: one bit a row, never a value."""
    sealed = ~whole.index.isin(development.index)
    return {
        "rows": int(len(whole)),
        "sealed": base64.b64encode(np.packbits(sealed).tobytes()).decode("ascii"),
    }


def converted_cells(
    protocol: Protocol, column: str, read: list[str], clean: pd.DataFrame, raw: pd.DataFrame,
    used: np.ndarray,
) -> list[dict[str, Any]] | None:  # fmt: skip
    """The cells of ``column`` a run read in another unit than the clean table, one bit a row for
    each factor: with them the package's table gives the run's values again. None where it cannot,
    as for a cell emptied once it was converted, or another column of ``read`` computed from this
    one. ``used``: the rows the run read, as no mark tells of another."""
    if any(not clean[c][used].equals(raw[c][used]) for c in read if c != column):
        return None
    was, now = (pd.to_numeric(x[column], errors="coerce").to_numpy(float, na_value=np.nan)
                for x in (raw, clean))  # fmt: skip
    left = used & ~(np.isclose(was, now) | (raw[column].isna() & clean[column].isna()).to_numpy())
    found = []
    for factor in dict.fromkeys(c.factor for c in protocol.data.converted if c.column == column):
        at = left & np.isclose(was * factor, now)
        left &= ~at
        if at.any():
            rows = base64.b64encode(np.packbits(at).tobytes()).decode("ascii")
            found.append({"factor": factor, "rows": rows})
    return None if left.any() else found


def _sealed_units(protocol: Protocol, whole: pd.DataFrame, development: pd.DataFrame) -> int:
    """How many independent units the sealed rows hold: a count, read before they are opened."""
    sealed = whole.drop(index=development.index)
    by = [c for c in protocol.validation.group_by if c in sealed.columns]
    if not by:
        return -(-len(sealed) // check.ahead(protocol))
    held = unit_columns(sealed, by, protocol.validation.group_together)
    codes = unit_codes(held, list(held))
    return len(np.unique(codes[main_unit(codes)]))


def _files(
    sent: dict[str, bytes], run_source: str, plan: dict[str, Any], table: bytes
) -> dict[str, bytes]:
    """What the sandbox of one run holds: the platform's harness and scorer (``sent``), the run
    function, what it is told to do and the table."""
    return {
        **sent,
        "runfn.py": run_source.encode("utf-8"),
        "plan.json": json.dumps(plan).encode("utf-8"),
        "table.parquet": table,
    }


async def _execute(
    app_state,
    workspace_id: UUID,
    family: Family,
    design: str,
    part: Part,
    job_id: str,
    user_id: UUID,
    fork: str | None = None,
) -> None:
    from management.workspace.design.run import UNAVAILABLE, _sandbox

    member = family.member(design)
    named = member.get("title") or "The plan"
    protocol = family.protocols[design]
    base = {"family": family.ref, "design": design, "part": part, "job_id": job_id}
    variant = None
    run_source = member["run_source"]
    if fork is not None:
        variant = next(v for v in variants(protocol) if v.id == fork)
        base["fork"] = fork
        run_source = source_of(protocol, variant, run_source) or run_source
    started = datetime.now(UTC)
    from management.workspace.data.jobs import min_cell_of

    async def step(kind: str, _summary: str, _detail: dict[str, Any]) -> None:
        _stages[job_id] = kind

    try:
        async with _semaphore(app_state):
            actor = Actor("user", user_id, "execution")
            whole, development = await _rows(
                app_state,
                protocol,
                UUID(member["data_workspace_id"]),
                actor,
                variant.as_recorded if variant else None,
            )
            async with study_reads(app_state, UUID(member["data_workspace_id"])) as db:
                min_cell = await min_cell_of(app_state, db, UUID(member["data_workspace_id"]))
            table, train_rows, read_facts = await run_in_threadpool(
                _table, protocol, part, whole, development, variant.reads if variant else ()
            )
            _stages[job_id] = "rows"
            split = _split(whole, development)
            split, recorded = _split(whole, development), None
            if variant is not None and (column := variant.as_recorded):
                source = UUID(member["data_workspace_id"])
                clean, _ = await _rows(app_state, protocol, source, actor)
                known = whole.index.isin(development.index)
                used = known if part == "development" else ~known | (train_rows is not None)
                read_too = read_facts["columns"]
                recorded = converted_cells(protocol, column, read_too, clean, whole, used)
            s = standard_of(protocol)
            plan = run_plan(protocol, part, train_rows=train_rows, standard=s)
            if variant is not None:
                plan = plan_of(protocol, variant, plan)
            sent = check.sandbox_files()
            files = _files(sent, run_source, plan, table)
            more: dict[str, Any] = {}
            if plan["returns"] != "platform_method":
                files |= {
                    "curves.py": CURVES.read_bytes(),
                    "curves_plan.json": json.dumps({"min_rows": min_cell}).encode(),
                }
                more = {"curves.py": "curves.json"}
            # the Platform's technical limit, not the time the design was estimated to need
            timeout = await run_seconds_limit(app_state, workspace_id)
            kept: dict[str, bytes | None] = {
                f"pred_{c['id']}.parquet": None for c in plan.get("configs") or []
            }
            got = await _sandbox(app_state, files, timeout, step, more=more, kept=kept)
            if not isinstance(got, str) and fork is None:
                keep_predictions(
                    app_state,
                    predictions_key(read_facts["table_sha256"], plan, run_source),
                    {name: body for name, body in kept.items() if body is not None},
                )
            scored = whole.drop(index=development.index) if part == "sealed" else development
            rows = await run_in_threadpool(
                describe_rows, protocol, scored, rows_total=len(whole),
                rows_sealed=len(whole) - len(development), min_rows=min_cell, part=part,
            )  # fmt: skip
            again = scored.reset_index(drop=True)
    except Exception as error:  # noqa: BLE001 - a run that cannot start is recorded, not raised
        logger.warning(
            "execution run %s failed before the sandbox: %s", job_id, type(error).__name__,
            exc_info=True,
        )  # fmt: skip
        said = isinstance(error, (APIError, ParentUnreadable))  # words written for a person
        got = f"the rows could not be read ({error if said else type(error).__name__})"
        read_facts, plan, files, more, rows = {}, {}, {}, {}, None
    if isinstance(got, str):
        failure = (
            "No sandbox is available: start Docker with the data stage's image, then run again."
            if got == UNAVAILABLE
            else f"The run stopped: {got}."
        )
        await _write(
            app_state,
            workspace_id,
            DONE,
            {
                **base,
                "summary": f"The run of {named} on {plain.PART[part]} did not finish.",
                "failure": failure,
                "data": read_facts,
            },
            user_id,
        )
        return
    try:
        facts, scores = got
        result = read(
            protocol, design=design, member=member["member"], part=part, facts=facts, scores=scores
        )
        # the real outcome, not the dry run's shuffled twin: no chance comparison of own methods
        checked = check.report(
            protocol, facts, scores, run_source=run_source, sent=sent, attempt=1, twin=False
        )
        # before anyone reads the result: computed again by other code, a check beside the plan
        # too, as it may bring the claim down
        locked = protocol.model_dump(mode="json")
        if variant is not None:
            locked = checked_as(protocol, variant, plan)
        second = await run_in_threadpool(_second, again, locked, result, plan.get("only"))
        payload = {
            **base,
            "summary": f"{named} ran on {plain.PART[part]}. Its results are fixed now.",
            "result": result.model_dump(mode="json"),
            "result_sha256": result.digest(),
            **({"recount": second} if second else {}),
            "check": {
                "status": checked.status,
                "problems": [p.model_dump(mode="json") for p in checked.problems],
                "leakage": [i.model_dump(mode="json") for i in checked.leakage],
            },
            "environment": scores.get("environment"),
            "code": {
                name: check.sha256(body) for name, body in files.items() if name != "table.parquet"
            },
            "plan_sha256": plan_sha256(plan),
            # what the sandbox was told to do, so the run can be done again from the data
            "plan": plan,
            "split": split,
            **({"recorded": recorded} if recorded is not None else {}),
            "sealed_units": _sealed_units(protocol, whole, development),
            # what the figures and tables the plan promised are drawn from: aggregates only
            "shown": {
                "rows": rows,
                "folds": {
                    config: [_fold(fold) for fold in folds or []]
                    for config, folds in (scores.get("configs") or {}).items()
                },
                "curves": more.get("curves.py"),
            },
            "data": read_facts,
            "seconds": round((datetime.now(UTC) - started).total_seconds(), 2),
        }
        await _write(app_state, workspace_id, DONE, payload, user_id)
    except Exception as error:  # noqa: BLE001 - a run with no record is started again without end
        logger.warning("execution run %s could not be recorded", job_id, exc_info=True)
        await _write(
            app_state,
            workspace_id,
            DONE,
            {
                **base,
                "summary": f"{named} ran on {plain.PART[part]}, but its result could not be read.",
                "failure": "The run ended, and its result could not be read or kept "
                f"({type(error).__name__}): look at what the estimator returns.",
                "data": read_facts,
            },
            user_id,
        )
        return
    if fork is None:
        from management.workspace.execution import analyse

        try:
            # the analyses that waited for this run: the platform's own check of their numbers
            await analyse.check_pending(app_state, workspace_id, design, part)
        except Exception:  # noqa: BLE001 - a check that fails leaves them pending, said so
            logger.warning("execution check after run %s failed", job_id, exc_info=True)


def _second(
    table: pd.DataFrame, locked: dict[str, Any], result: Result, only: list[dict] | None = None
) -> dict[str, Any]:
    """The second computation of a result (``logos_execution.recount``), which imports nothing of
    the harness. ``only``: the conditions a check beside the plan keeps rows by. One that stops
    proves nothing either way."""
    try:
        if only:
            table = table[recount.side_of(table, only)].reset_index(drop=True)
        return recount.check(table, locked, result.model_dump(mode="json"))
    except Exception as error:  # noqa: BLE001 - the result stands, not computed a second time
        logger.warning("the second computation stopped: %s", type(error).__name__, exc_info=True)
        return {"state": "unproven", "why": f"it stopped ({type(error).__name__})"}


async def run_seconds_limit(app_state, workspace_id: UUID) -> int:
    """How long a run may work in the sandbox before it is stopped
    (``execution.run_minutes_limit``)."""
    async with study_reads(app_state, workspace_id) as db:
        used = await in_use(db, await db.get(Workspace, workspace_id))
    return int(used["execution.run_minutes_limit"]) * 60


async def start_runs(
    app_state, workspace: Workspace, part: Part, designs: list[str] | None, *, user_id: UUID,
    by_code: bool = False, by_agent: str | None = None, cleanings: bool = False,
) -> list[dict[str, Any]]:  # fmt: skip
    """Start the runs of ``part`` for ``designs`` (every design that has one, when None). A run
    already frozen is not run again: a correction is a deviation, then a new family. ``by_code``:
    the platform started them, for ``user_id`` who accepted the family. ``cleanings``: only the
    comparison with the other cleanings, of the designs whose main number is frozen."""
    from management.workspace.execution import initiative
    from management.workspace.execution.cleanings import compare_cleanings

    limit = await run_seconds_limit(app_state, workspace.id)
    async with study_writes(app_state, workspace.id) as db:
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        state = await state_of(db, held)
        family = state.family
        if family is None:
            raise APIError(409, "NO_FAMILY", "Accept a link from Experimental Design first")
        wanted = designs or [d for d in family.protocols if part in family.parts(d)]
        if part == "sealed":
            if state.seal is None:
                raise APIError(409, "SEAL_CLOSED", "Open the sealed rows first, with the reason")
            refused = [d for d in wanted if d not in family.confirms]
            if refused:
                raise APIError(
                    409,
                    "NOT_A_CONFIRMATION",
                    f"{', '.join(map(family.name, refused))}: not planned to be checked on the "
                    "rows kept aside",
                )
        by = "code" if by_code or by_agent else "person"
        await runs.ensure_open(db, app_state, held, actor_user_id=user_id, title="Execution", by=by)
        started = []
        now = datetime.now(UTC)
        jobs: list[tuple[str, str | None]] = []
        if cleanings:
            needed = state.cleanings_needed()
            jobs = [(d, CLEANINGS) for d, p in needed if d in wanted and p == part]
        for design in () if cleanings else wanted:
            family.member(design)
            done = state.done.get((design, part))
            # a development run whose code check did not pass runs again once the code is
            # fixed: it reads no sealed row, and the seal opens only on passed checks (I16: a
            # check misapplied to the real outcome left the seal closed for good)
            unchecked = (
                part == "development"
                and done is not None
                and (done.get("check") or {}).get("status") != "passed"
            )
            if (design, part) not in state.running and (
                done is None or "failure" in done or unchecked
            ):
                jobs.append((design, None))
        for design, at, fork in () if cleanings else state.forks_needed():
            if design in wanted and at == part:
                had = state.forks.get((design, part, fork))
                # a fork one of whose configurations stopped with an error has no result for
                # it: it runs again, as a failed run does, once the code is fixed (I16: the
                # untuned fork lost the declared method's class, a platform fault; the rerun
                # stays in the record after the first, and its deviation says why)
                if (
                    had is None
                    or had["status"] == "interrupted"
                    or "failure" in had
                    or (config_stopped(had))
                ):
                    jobs.append((design, fork))
        for design, fork in jobs:
            job_id = str(uuid4())
            # the comparison starts no other table once the limit of one run has passed
            budget = limit * 2 if cleanings else limit
            waves = (len(_tasks) + len(started)) // SLOTS + 1
            deadline = now + timedelta(seconds=waves * budget + GRACE_SECONDS)
            what = f"{family.name(design)} on {plain.PART[part]}" + (
                " (the same plan on other ways to clean the data)" if cleanings
                else " (an extra check)" if fork else ""
            )  # fmt: skip
            with caused_by(state.opened_by if part == "sealed" else None):
                await append_record(
                    db,
                    workspace.id,
                    kind=STARTED,
                    actor_kind="platform" if by_code else "agent" if by_agent else "user",
                    actor_label=by_agent,
                    actor_user_id=user_id,
                    payload={
                        "family": family.ref,
                        "design": design,
                        "part": part,
                        "job_id": job_id,
                        "worker": WORKER,
                        "deadline": deadline.isoformat(),
                        **({"fork": fork} if fork else {}),
                        "summary": f"Started {what}.",
                    },
                )
            started.append({"design": design, "part": part, "job_id": job_id, "fork": fork})
    # what a run is followed by (its reading, the next turn, a review) was not asked for by the call
    # that started it: each finds its own cause
    after = copy_context()
    after.run(CAUSATION.set, None)
    for job in started:
        asked = (app_state, workspace.id, family, job["design"], job["part"], job["job_id"],
                 user_id)  # fmt: skip
        task = asyncio.create_task(
            compare_cleanings(*asked) if cleanings else _execute(*asked, job["fork"]),
            # a copy for each: the runs go on side by side, and each keeps the Run it works in
            name=work_of(workspace.id), context=after.copy(),
        )  # fmt: skip
        _tasks[job["job_id"]] = task

        def ended(done: asyncio.Task, job_id: str = job["job_id"]) -> None:
            _tasks.pop(job_id, None)
            _stages.pop(job_id, None)
            if not done.cancelled():
                initiative.go_on(app_state, workspace.id, user_id)

        task.add_done_callback(ended, context=after)
    return started


def config_stopped(run: dict[str, Any] | None) -> bool:
    """Whether a run's result says one of its configurations stopped with an error."""
    missing = ((run or {}).get("result") or {}).get("not_computed") or []
    return any(str(m).endswith(STOPPED) for m in missing)


async def settle() -> None:
    """Wait for every run started in this process, and for what followed (tests, shutdown)."""
    from management.workspace.execution import initiative

    while _tasks or initiative.tasks:
        await asyncio.gather(*_tasks.values(), *initiative.tasks, return_exceptions=True)


# ---- the seal, the deviations, the reading -----------------------------------------------------


def _seal_id(family: Family) -> str:
    sealed = family.data.get("sealed") or {}
    return sealed.get("id") or f"sha256:{family.data['clean_sha256']}"


async def ensure_data(db: AsyncSession, family: Family, *, lock: bool = False) -> None:
    """The data version the family was locked on may still be used (``data_use.usable``), or an
    APIError with why not."""
    source = await db.get(Workspace, UUID(family.data["workspace_id"]))
    if source is None:
        raise APIError(409, "HANDOFF_STALE", "The data of this study no longer exist")
    if (publication := family.data.get("publication_id")) is not None:
        await usable(db, source.project_id, publication, "design", family.data["clean_sha256"],
                     lock=lock)  # fmt: skip


async def heard(db: AsyncSession, call: StudyRecord) -> bool:
    """Whether the person wrote, or decided a card, anywhere in the study since the call: what
    they ask a tutor is no word to the work."""
    since = await db.scalars(
        select(StudyRecord).where(StudyRecord.study_id == call.study_id,
                                  StudyRecord.kind.in_(HEARD),
                                  StudyRecord.created_at > call.created_at)
    )  # fmt: skip
    # a turn the platform started holds nobody's words
    return any(r.payload.get("role") != "tutor"
               and (r.kind != "turn.started" or r.payload.get("said")) for r in since)  # fmt: skip


async def open_seal(
    app_state, workspace: Workspace, reason: str, *, user_id: UUID, by_agent: bool = False
) -> dict[str, Any]:
    """Open the sealed rows once for the family, then run every design that confirms on them.
    ``by_agent``: on the approval of the plan, as the assistant started it (``State.starts``);
    nothing opens where that approval does not cover it any more (``asks_first``) or the person
    wrote or decided anything since. All is judged here, under the lock.
    Refused before every such design ran on its development rows with its code checked: a seal
    is not spent on a plan that cannot run."""
    async with study_writes(app_state, workspace.id) as db:
        # one opening of the project at a time: another Workspace's may hold the same rows
        await lock_project_scope(db, workspace.project_id)
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        await runs.may_work(db, held.id, "code" if by_agent else "person")
        state = await state_of(db, held)
        family = state.family
        if family is None:
            raise APIError(409, "NO_FAMILY", "Accept a link from Experimental Design first")
        if not family.confirms:
            raise APIError(409, "NOTHING_TO_CONFIRM", "No design of this family confirms")
        if state.seal is not None:
            return state.seal
        call = state.starts if by_agent else None
        if by_agent and (call is None or state.asks_first or await heard(db, call)):
            return {}
        unready = [
            d
            for d in family.confirms
            if "result" not in state.done.get((d, "development"), {})
            or state.done[(d, "development")]["check"]["status"] != "passed"
        ]
        if unready:
            raise APIError(
                409,
                "NOT_READY",
                "The rows kept aside open once, so first run on the rows already open, with its "
                f"check passed: {', '.join(map(state.family.name, unready))}. If one cannot pass, "
                "a conclusion on what is known now ends the study without them",
            )
        await ensure_data(db, family, lock=True)  # the one opening is not spent on withdrawn data
        seal_id = _seal_id(family)
        opened = state.opened
        # it opens after the turn that asked: the call is the cause of the opening
        with caused_by(call and call.id):
            await append_record(
                db,
                workspace.id,
                kind=CONFIRMED,
                actor_kind="agent" if by_agent else "user",
                actor_label=call and call.actor_label,
                actor_user_id=user_id,
                payload={
                    "family": family.ref,
                    "seal_id": seal_id,
                    "designs": family.confirms,
                    "reason": reason.strip(),
                    # who approved it with the plan, when, and which plan
                    "approved": [
                        {"design": m["design_id"], "version": m["version"], **m["final_check"]}
                        for m in family.members if m.get("final_check")
                    ],
                    "opened_before": state.rows_opened,
                    "summary": "The rows kept aside were opened, once, for the final check."
                    + (f" Before it, {opened.text}." if opened else ""),
                },
            )  # fmt: skip
    await start_runs(app_state, workspace, "sealed", None, user_id=user_id,
                     by_agent=call and call.actor_label)  # fmt: skip
    async with study_reads(app_state, workspace.id) as db:
        return (await state_of(db, workspace)).seal or {}


async def add_deviation(
    app_state,
    workspace: Workspace,
    design: str,
    what: str,
    why: str,
    changes_test: bool,
    *,
    user_id: UUID,
    revises: int | None = None,
) -> Deviation:
    """Record a deviation; with ``revises`` (its number, 1 for the first recorded), reword an
    earlier one of the same design. A reworded deviation keeps when it was declared and whether a
    result had been seen then: only its words change, and the record keeps the first ones."""
    async with study_writes(app_state, workspace.id) as db:
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        state = await state_of(db, held)
        if state.family is None:
            raise APIError(409, "NO_FAMILY", "Accept a link from Experimental Design first")
        state.family.member(design)
        await runs.ensure_open(db, app_state, held, actor_user_id=user_id, title="Execution")
        now = datetime.now(UTC).isoformat()
        if revises is not None:
            if revises > len(state.deviations):
                raise APIError(404, "NOT_FOUND", f"No deviation {revises} in this Workspace")
            earlier = state.deviations[revises - 1]
            if earlier.design != design:
                raise APIError(
                    409, "OTHER_DESIGN", f"Deviation {revises} is of design {earlier.design}"
                )
            deviation = earlier.model_copy(
                update={"what": what, "why": why, "by": str(user_id), "revised_at": now,
                        "changes_test": changes_test or earlier.changes_test}
            )  # fmt: skip
        else:
            seen = any(k[0] == design and "result" in v for k, v in state.done.items())
            deviation = Deviation(
                design=design,
                what=what,
                why=why,
                after_results=seen,
                changes_test=changes_test,
                by=str(user_id),
                at=now,
            )
        await append_record(
            db,
            workspace.id,
            kind=DEVIATION,
            actor_kind="user",
            actor_user_id=user_id,
            payload={
                "family": state.family.ref,
                "deviation": deviation.model_dump(mode="json"),
                **({"revises": revises} if revises is not None else {}),
                "summary": (
                    f"Departure {revises} from the locked plan, reworded: {what}"
                    if revises is not None
                    else f"Departed from the locked plan: {what}"
                ),
            },
        )
        return deviation


async def withdraw_analysis(
    app_state, workspace: Workspace, analysis: int, reason: str, *, user_id: UUID
) -> dict[str, Any]:
    """Withdraw an analysis found invalid after it ran: nothing is deleted, the record says it
    was withdrawn and why, and its results are not reported (I05: a sealed analysis fitted a
    recalibration on the sealed rows by mistake, and its numbers would have reached the paper)."""
    async with study_writes(app_state, workspace.id) as db:
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        state = await state_of(db, held)
        found = next((a for a in state.analyses if a["seq"] == analysis), None)
        if found is None:
            raise APIError(404, "NOT_FOUND", f"No analysis {analysis} in this Workspace")
        # again on a withdrawn analysis: the researcher rewords why (I16: a why named the
        # assistant's own labels for its checks, which the paper cannot resolve); the record keeps
        # the earlier words, the package the last
        again = bool(found.get("withdrawn"))
        body = {
            "family": state.family.ref if state.family else None,
            "analysis": analysis,
            "reason": reason,
            **({"revises": True} if again else {}),
            "summary": (
                f"Why analysis {analysis} was withdrawn, reworded: {reason[:120]}"
                if again
                else f"Analysis {analysis} withdrawn: {reason[:120]}"
            ),
        }
        await append_record(
            db, workspace.id, kind=WITHDRAWN, actor_kind="user", actor_user_id=user_id,
            payload=body,
        )  # fmt: skip
        return body


def first_ended(state: State) -> bool:
    """Whether every development run ended, with a number or with why it gave none, while the
    sealed rows of a family that confirms stay closed."""
    f = state.family
    if f is None or not f.confirms or state.seal is not None or state.reading is not None:
        return False
    return all((d, "development") in state.done for d in f.protocols)


def lead(state: State) -> list[dict[str, Any]]:
    """What the development rows say by the locked rules while the sealed rows stay closed: each
    reading, labelled exploration by the same code. Empty once the family is read, when no design
    confirms, or before every development run ended. It is not the family's reading."""
    if not first_ended(state):
        return []
    keys = [(d, "development") for d in state.family.protocols]
    return [r.model_dump(mode="json") for r in read_family(members_of(state, keys)[0])]


async def worked_out(db: AsyncSession, workspace: Workspace) -> list[dict[str, Any]]:
    """What execution_read shows before the sealed rows open: it is worked out, never stored."""
    state = await state_of(db, workspace)
    plans = state.family.protocols.values() if state.family else ()
    return [*lead(state), *({"rule": p.analysis.rule.said()} for p in plans)]


def standing(state: State) -> dict[str, Any] | None:
    """What a report rests on now: the family's reading, or, while the researcher keeps the sealed
    rows closed, what the development rows say (``lead``), or why they say nothing. None: a run
    is still to come."""
    if not first_ended(state):
        return state.reading
    keys = [(d, "development") for d in state.family.protocols]
    return {
        "readings": lead(state),
        "not_computed": [
            *members_of(state, keys)[1],
            "the check on the rows kept aside: they were not read here",
        ],
        "forks": [],
    }


def members_of(
    state: State, keys: list[tuple[str, str]] | None = None
) -> tuple[list[Member], list[str]]:
    """Every frozen result with its label, and what could not be computed; ``keys``: of these
    runs alone."""
    f = state.family
    assert f is not None
    found, missing = [], []
    for design, part in keys or state.needed():
        done = state.done.get((design, part))
        protocol = f.protocols[design]
        if done is None or "failure" in done:
            missing.append(
                f"{design} on the {part} rows: {(done or {}).get('failure') or 'not run'}"
            )
            continue
        result = Result.model_validate(done["result"])
        missing += [f"{design}: {m}" for m in result.not_computed]
        found.append(
            Member(
                design=design,
                protocol=protocol,
                result=result,
                label=label(
                    protocol,
                    part,
                    deviations=[d for d in state.deviations if d.design == design],
                    code_check=done["check"]["status"],
                    seal_opened_before=part == "sealed" and state.opened_before,
                ),
                second=done.get("recount"),
                rows=(done.get("shown") or {}).get("rows"),
            )
        )
    return found, missing


async def _check_waiting(app_state, workspace_id: UUID) -> None:
    """The platform's own check of every analysis still waiting for a frozen run that is there
    now (``analyse.check_pending``): one the run's end missed is not left pending."""
    from management.workspace.execution import analyse

    try:
        await analyse.check_pending(app_state, workspace_id)
    except Exception:  # noqa: BLE001 - left pending, said so; the reading goes on
        logger.warning("execution check of waiting analyses failed", exc_info=True)


async def read_results(
    app_state, workspace: Workspace, *, user_id: UUID, by_code: bool = False
) -> dict[str, Any]:
    """Read the family together, once every run it needs has ended: frozen. The rules were
    locked before any result, so it reads the same whoever asks, the platform (``by_code``) or
    the researcher."""
    await _check_waiting(app_state, workspace.id)
    async with study_writes(app_state, workspace.id) as db:
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        await runs.may_work(db, held.id, "code" if by_code else "person")
        state = await state_of(db, held)
        if state.family is None:
            raise APIError(409, "NO_FAMILY", "Accept a link from Experimental Design first")
        if state.reading is not None:
            return state.reading
        # a person reads this: what is missing by what it is, not by its id
        parts = [p for d, p in state.needed() if (d, p) not in state.done]
        extra = sum(
            (state.forks.get(key) or {}).get("status") != "done" for key in state.forks_needed()
        )
        open_ = ["the final check on the rows kept aside"] * ("sealed" in parts)
        open_ += ["the main run on the rows already open"] * any(p != "sealed" for p in parts)
        open_ += [f"{extra} extra check{'s' * (extra > 1)} of the result"] * bool(extra)
        if open_:
            raise APIError(
                409,
                "RUNS_OPEN",
                f"The results are read once all are in. Not done yet: {', '.join(open_)}"
                + (
                    f". The rows kept aside {state.rows_said}. Open them once, with why, or write "
                    "an initial conclusion on what is known now"
                    if state.family.confirms and state.seal is None
                    else ""
                ),
            )
        members, missing = members_of(state)
        readings = read_family(members)
        forks = _fork_readings(state, members, readings)
        readings = after_reading(readings, state.deviations)
        body = {
            "family": state.family.ref,
            "readings": [r.model_dump(mode="json") for r in readings],
            "forks": [f.model_dump(mode="json") for f in forks],
            "not_computed": missing,
            "results": {
                f"{m.design}/{m.result.part}": state.done[(m.design, m.result.part)][
                    "result_sha256"
                ]
                for m in members
            },
            "summary": "The results were read together, by the rules locked before: "
            f"{len(readings)}.",
        }
        await append_record(
            db, workspace.id, kind=READ, payload=body, actor_user_id=user_id,
            actor_kind="platform" if by_code else "user",
        )  # fmt: skip
        return body


def _fork_readings(state: State, members: list[Member], readings) -> list:
    """Every fork of each design on each part it runs, beside the main conclusion."""
    from logos_execution.family import _alpha

    out = []
    for m in members:
        main = {
            r.key.rsplit("/", 1)[1]: r.decision
            for r in readings
            if r.design == m.design and r.part == m.result.part
        }
        runs = {
            k: Result.model_validate(body["result"])
            for (d, part, k), body in state.forks.items()
            if d == m.design and part == m.result.part and "result" in body
        }
        found = read_forks(
            m.protocol, design=m.design, member=m.result.member, part=m.result.part,
            main=m.result, main_decisions=main, runs=runs, alpha=_alpha(m.protocol),
        )  # fmt: skip
        for i, f in enumerate(found):
            run = state.forks.get((m.design, m.result.part, f.fork)) or {}
            if "failure" in run and f.decision is None:
                found[i] = f.model_copy(update={"why": run["failure"]})
            second = run.get("recount") or {}
            if second.get("state") == "mismatch":  # it speaks for nothing until that is cleared
                found[i] = f.model_copy(update={
                    "holds": None, "unrecorded": None,
                    "why": f"Two computations of it disagree: {second['why']}."
                })  # fmt: skip
        # a run fork runs on the design's last part, the Bayesian t reads the development
        # folds, and a fork code does not run is listed once, on the last part
        last = state.family.parts(m.design)[-1]
        out += [
            f for f in found
            if (f.kind == "computed" and m.result.part == "development")
            or (f.kind != "computed" and m.result.part == last)
        ]  # fmt: skip
    return out


def _carried_out(state: State) -> list[ForkReading]:
    """The forks as read, each one the assistant carried out pointing to its analysis."""
    done_by = {
        (a["design"], a["fork"]): a for a in state.analyses if a.get("fork") and a.get("result")
    }
    # a fork run again after the family was read (its code stopped on a platform fault: I16)
    # is read from its own new run, by the same locked rules; the main readings stay frozen
    read_at = int((state.reading or {}).get("seq") or 0)
    rerun = {
        (d, part, k)
        for (d, part, k), body in (getattr(state, "forks", None) or {}).items()
        if body.get("status") == "done" and int(body.get("seq") or 0) > read_at
    }
    fresh: dict[tuple[str, str, str], list[ForkReading]] = {}
    if rerun and state.reading is not None:
        members, _ = members_of(state)
        frozen = [Reading.model_validate(r) for r in state.reading.get("readings") or []]
        designs = {d for d, _, _ in rerun}
        for f in _fork_readings(state, [m for m in members if m.design in designs], frozen):
            if (f.design, f.part, f.fork) in rerun:
                fresh.setdefault((f.design, f.part, f.fork), []).append(f)
    raws: list[ForkReading] = []
    replaced: set[tuple[str, str, str]] = set()
    for raw in (state.reading or {}).get("forks") or []:
        f = ForkReading.model_validate(raw)
        at = (f.design, f.part, f.fork)
        if f.kind != "agent" and at in fresh:
            if at not in replaced:
                raws += fresh[at]
                replaced.add(at)
        else:
            raws.append(f)
    out = []
    for f in raws:
        done = done_by.get((f.design, f.fork))
        if f.kind == "agent" and done is not None:
            # the rows it read, not those of the main result it stands beside
            f = f.model_copy(update={
                "part": done["part"],
                "why": f"Carried out by the assistant: analysis #{done['seq']}, an exploration "
                       "(see below).",
            })  # fmt: skip
        elif f.kind == "agent":
            tried = [
                f"#{a['seq']}"
                for a in state.analyses
                if a["design"] == f.design and a.get("fork") == f.fork
            ]
            why = f"**Not carried out**: {', '.join(tried)} gave no result." if tried else (
                "**Not carried out**: locked beside the main analysis and never run."
            )  # fmt: skip
            f = f.model_copy(update={"why": why})
        out.append(f)
    return out


def _levels(reading: dict[str, Any]) -> list[str]:
    """The levels its ranges are printed at: alone, and widened for those read together."""
    read = [d for r in reading["readings"] if (d := r.get("decision"))]
    return [coverage(d["alpha"] / k) for d in read for k in (1, len(d["read_with"]) + 1)]


def numbers_not_shown(state: State, text: str, said: list[str]) -> list[str]:
    """The numbers of a conclusion, or of a draft of one, that no result here gives, nor the
    locked plan or the researcher's own words (``said``)."""
    now = standing(state) or {"readings": []}
    plans = state.family.protocols.values()
    return numbers_not_given(text, said, [
        _levels(now), now, *state.done.values(), *state.forks.values(),
        *(c.get("cleanings") for c in state.cleanings.values()),
        *({"items": (a.get("result") or {}).get("items")} for a in state.analyses),
        *(x for p in plans for x in (p.analysis.rule.said(), p.model_dump(mode="json"))),
    ])  # fmt: skip


async def conclude(
    app_state, workspace: Workspace, member: str, text: str, *, user_id: UUID,
    from_draft: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """``from_draft``: the text is the assistant's draft as the researcher read it, unchanged."""
    said = await persons_words(app_state, workspace.id)
    async with study_reads(app_state, workspace.id) as db:
        state = await state_of(db, workspace)
    if state.family and member not in {m["member"] for m in state.family.members}:
        raise APIError(404, "NOT_FOUND", "This hypothesis is not among those handed to Execution")
    if standing(state) is None and any("failure" in b for b in state.done.values()):
        # a run that gave no number ended too: what there is is read, whoever was told of it
        await read_results(app_state, workspace, user_id=user_id)
    async with study_writes(app_state, workspace.id) as db:
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        state = await state_of(db, held)
        kept = {"from_draft": True} if from_draft and member in state.drafts else {}
        first = lead(state)
        if standing(state) is None:
            raise APIError(409, "NOT_READ", "Read the results before writing a conclusion")
        unmatched = numbers_not_shown(state, text, said)
        body = {
            "family": state.family.ref, "member": member, "text": text.strip(), "by": str(user_id),
            # said beside their words, never a reason to refuse them
            **({"numbers_not_in_results": unmatched} if unmatched else {}),
            "summary": f"The researcher's conclusion on {state.family.hypothesis(member)}.",
        }  # fmt: skip
        if state.reading is None:
            # the researcher stops with the sealed rows closed: their words are kept beside what
            # the development rows say, and the family's reading is still to come if they open
            own = {m["design_id"] for m in state.family.members if m["member"] == member}
            body |= {
                "level": "exploration", "limitation": NOT_READ_HERE,
                "readings": [r for r in first if r["design"] in own],
                **kept,
                "summary": "The researcher's initial conclusion on "
                f"{state.family.hypothesis(member)}. The rows kept aside were not read here.",
            }  # fmt: skip
        await append_record(
            db, workspace.id, kind=INITIAL if state.reading is None else CONCLUSION, payload=body,
            actor_kind="user", actor_user_id=user_id,
        )  # fmt: skip
        return body


async def approve_round_two(
    app_state, workspace: Workspace, member: str, note: str, *, user_id: UUID
) -> dict[str, Any]:
    """The researcher approves the draft of a second round: it is recorded as drafted from the
    frozen reading, and listed in the package. It runs nothing here; the next plan is a new
    design, locked like any other."""
    async with study_writes(app_state, workspace.id) as db:
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        state = await state_of(db, held)
        found = contents.answers_section(work(state)) if state.family else []
        draft = next((a["round_two"] for a in found if a["member"] == member), None)
        if draft is None:
            raise APIError(404, "NOT_FOUND", "No second round is drafted for this hypothesis")
        body = {
            "family": state.family.ref,
            "member": member,
            "draft": draft,
            "note": note.strip(),
            "by": str(user_id),
            "summary": f"A second round for {state.family.hypothesis(member)} is approved.",
        }
        await append_record(
            db,
            workspace.id,
            kind=ROUND_TWO,
            payload=body,
            actor_kind="user",
            actor_user_id=user_id,
        )
        return body


# ---- the package -------------------------------------------------------------------------------


async def _products(db: AsyncSession, workspace: Workspace, state: State) -> list[package.Product]:
    """Every product of the four Workspaces the family rests on, by the hash it was handed on
    with, and its hash now."""
    from management.workspace.data.lifecycle import replacement

    f = state.family
    assert f is not None
    newer = None
    if read := f.data.get("publication_id"):  # a table corrected since, as Data published it
        newer = await replacement(db, await db.get(DatasetVersion, UUID(read)))
    found = [
        package.Product(
            stage="data",
            kind="data.version",
            title=f"Data version {f.data['clean_version_id']}",
            sha256=f.data["clean_sha256"],
            current_sha256=newer and newer.sha256,
            ref={
                "workspace_id": f.data["workspace_id"],
                "publication_id": f.data.get("publication_id"),
            },
        )
    ]
    seen_questions: set[str] = set()
    for m in f.members:
        protocol = f.protocols[m["design_id"]]
        q = protocol.question
        if q.object_id not in seen_questions and not q.object_id.startswith("input:"):
            seen_questions.add(q.object_id)
            row = await objects.creation(db, workspace.project_id, q.object_id, q.version)
            if row is not None:
                handed = (row.payload or {}).get("data") or {}
                digest = handed.get("document_sha256") or check.sha256(
                    json.dumps(handed, sort_keys=True)
                )
                found.append(
                    package.Product(
                        stage="question",
                        kind=str(row.object_kind),
                        title=q.text,
                        sha256=digest,
                        ref={"object_id": q.object_id, "version": q.version},
                    )
                )
        latest = await objects.latest_version(db, workspace.project_id, m["design_id"])
        now = None
        if latest is not None and latest != m["version"]:
            row = await objects.creation(db, workspace.project_id, m["design_id"], latest)
            now = ((row.payload or {}).get("data") or {}).get("lock_hash") if row else None
            now = now or f"draft-v{latest}"
        found.append(
            package.Product(
                stage="design",
                kind="design.protocol",
                title=m["title"]
                if m["title"].startswith(f"{m['member']}:")
                else f"{m['member']}: {m['title']}",
                sha256=m["lock_hash"],
                current_sha256=now,
                ref={"object_id": m["design_id"], "version": m["version"]},
            )
        )
    for (design, part), done in state.done.items():
        if "result_sha256" in done:
            found.append(
                package.Product(
                    stage="execution",
                    kind="execution.result",
                    title=f"{f.member(design)['member']} on the {part} rows",
                    sha256=done["result_sha256"],
                    ref={"job_id": done["job_id"]},
                )
            )
    return found


def render(
    state: State, products: list[package.Product], held: dict[str, Any], first_page: str
) -> str:
    """The report: what the reviewer reads, and with its points, what the package holds.
    ``held``: ``contents_of``."""
    f = state.family
    now_read = standing(state)
    assert f is not None and now_read is not None
    unopened = state.reading is None
    text = report.render(
        held=held,
        products=products,
        protocols=f.protocols,
        readings=[Reading.model_validate(r) for r in now_read["readings"]],
        deviations=state.deviations,
        conclusions={
            k: v["text"] for k, v in (state.initial if unopened else state.conclusions).items()
        },
        not_computed=now_read["not_computed"],
        forks=_carried_out(state),
        analyses=state.analyses,
        run_coverage=run_coverage(state),
        first_page=first_page,
        arms=[
            (str(done["result"]["member"]), part, Arm.model_validate(a))
            for (_, part), done in sorted(state.done.items())
            for a in (done.get("result") or {}).get("arms") or []
        ],
    )
    # the words of the assistant's draft, kept as they were, are not the researcher's own
    for member, body in (state.initial if unopened else state.conclusions).items():
        draft = ((state.drafts.get(member) or {}).get("text") or "").strip()
        if body.get("from_draft") or (draft and draft == body["text"].strip()):
            text = text.replace(
                f"**{member}** (the researcher's own words): ",
                f"**{member}** (the assistant's draft, accepted by the researcher unchanged): ",
                1,
            )
    if unopened:  # the first thing read of it
        head, rest = text.split("\n", 1)
        text = f"{head}\n\n> **A first answer, not confirmed.** {NOT_READ_HERE}\n{rest}"
    return text


def _splits(state: State) -> dict[str, Any] | None:
    """``splits.json``: the rows each run read, for ``rerun.py``; None for runs made before the
    split was kept."""
    f = state.family
    runs = {k: d for k, d in state.done.items() if "result" in d}
    if f is None or not runs or any("split" not in d for d in runs.values()):
        return None
    first = next(iter(runs.values()))["split"]
    if any(d["split"] != first for d in runs.values()):
        return None

    def rows(design: str, part: str, d: dict[str, Any]) -> dict[str, Any]:
        return {
            "design": design,
            "part": part,
            "columns": d["data"]["columns"],
            # a registered method reads the sealed rows alone, a model the development ones too
            "sealed_only": "train_rows" not in d["plan"],
        }

    forks = {}
    for (design, part, fork), d in state.forks.items():
        if "result" in d and d.get("plan") and d.get("split") == first:
            column = fork.removeprefix(AS_RECORDED) if fork.startswith(AS_RECORDED) else None
            forks[_fork_file(design, part, fork)] = {
                **rows(design, part, d),
                **({"as_recorded": column} if column else {}),
                **({"cells": d["recorded"]} if d.get("recorded") is not None else {}),
                **({"code": f"{design}-{fork}"} if _fork_code(f, design, fork) else {}),
            }
    return {
        "clean_version_id": f.data["clean_version_id"],
        "clean_sha256": f.data["clean_sha256"],
        **first,
        "runs": {f"{design}-{part}": rows(design, part, d) for (design, part), d in runs.items()},
        "forks": forks,
    }


def _fork_file(design: str, part: str, fork: str) -> str:
    return f"{design}-{part}-{fork.replace(':', '-')}"


def _fork_code(f: Family, design: str, fork: str) -> str | None:
    """The run function of a check that builds other models; None when it runs the main one."""
    protocol = f.protocols[design]
    variant = next(v for v in variants(protocol) if v.id == fork)
    return source_of(protocol, variant, f.member(design)["run_source"])


async def _enclosed(app_state, workspace: Workspace, state: State, actor: Actor):
    """The cleaned table the plan pins, for the package: what is said of it (``data.table`` of the
    contents), where it is kept, and the type of each column left blank: those that say the outcome
    are, in the rows kept aside, unless they ``may_be_read``. The package is made without a
    table that cannot be read, and says why."""
    from management.workspace.data.lifecycle import core_items, line_recipe, outcomes, whole_line
    from management.workspace.design.service import tells_outcome
    from management.workspace.exposure import versions_now

    f = state.family
    assert f is not None
    protocol, source = f.protocols[f.members[0]["design_id"]], f.members[0]["data_workspace_id"]
    data, source = protocol.data, UUID(source)
    try:
        whole, development = await _rows(app_state, protocol, source, actor)
        async with study_reads(app_state, source) as db:
            opened = await may_be_read(db, workspace.project_id, _seal_id(f))
            versions = (
                [await db.get(DatasetVersion, UUID(data.publication_id))]
                if data.publication_id
                else await versions_now(db, source)
            )
            version, columns = versions[0], [str(c) for c in whole.columns]
            spoken = await said_of(db, versions)
            personal = [c for c in columns if c in spoken.hidden]
            # one a step made in a version never published was read by nobody
            kept = spoken.kept_of(columns) - spoken.hidden
            unread = [c for c in columns if c in kept]
            recipe = line_recipe(await whole_line(db, version))
            held = await core_items(db, source, ["cleanversion"])  # one never published
            recipe += next((x.recipe for x in held if x.id == data.clean_version_id), [])
            telling = await tells_outcome(
                db, workspace.project_id, str(source), columns,
                await outcomes(db, source, version.id, data.outcome), recipe,
            )  # fmt: skip
        # a published table was read against its hash just now; one never published is pinned by
        # the hash of its cells
        if not data.publication_id and (
            await run_in_threadpool(frame_sha256, whole) != data.clean_sha256
        ):
            raise ValueError("the table is not the one the plan was locked on")
        closed = ~whole.index.isin(development.index) & (not opened)
        held_back = int(closed.sum())
        types = {c: str(whole[c].dtype) for c in columns if held_back and c in telling}
        if data.publication_id and not held_back:
            kept = {"storage_key": version.storage_key, "sha256": version.sha256,
                    "size_bytes": version.size_bytes}  # fmt: skip
        else:
            shown = whole.assign(**{c: whole[c].where(~closed) for c in types})
            key = f"projects/{workspace.project_id}/packages/{uuid4()}.parquet"
            with tempfile.TemporaryFile() as held:
                await run_in_threadpool(shown.to_parquet, held, index=False)
                held.seek(0)
                stored = await app_state.file_store.put(key, iter_file(held))
            kept = {"storage_key": key, "sha256": stored.sha256, "size_bytes": stored.size_bytes}
    except Exception as error:  # noqa: BLE001 - the rest of the package is still made
        logger.warning("the package is made without its table", exc_info=True)
        why = f"it could not be read when the package was made ({type(error).__name__})"
        return {"file": None, "why": why}, None, {}
    said = {
        "file": package.TABLE, "sha256": kept["sha256"], "rows": len(whole),
        "columns": len(columns), "personal": personal, "unread": unread,
        "blank": {
            "columns": list(types), "rows": held_back,
            "timing_open": [c.name for c in data.columns if c.timing_open and c.name not in types],
        } if held_back else None,
    }  # fmt: skip
    return said, {"name": package.TABLE, **kept}, types


@asynccontextmanager
async def _recorded(store, table: dict[str, Any] | None):
    """The file written for a package goes when no record of the package is kept."""
    try:
        yield
    except BaseException:
        if table and "/packages/" in table["storage_key"]:
            await asyncio.shield(discard(store, table["storage_key"]))
        raise


async def assemble(app_state, workspace: Workspace, title: str, *, user_id: UUID):
    """The research package, as a committed object holding its files as text, and where its table
    is kept (``_enclosed``).
    The independent reviewer reads the work first, unless a review did since its main part last
    changed (``critic``)."""
    from management.workspace.execution import critic, initiative, report_words

    # a review the platform started for this work is waited for, not run a second time
    await initiative.quiet(app_state, workspace.id)
    await _check_waiting(app_state, workspace.id)
    async with study_reads(app_state, workspace.id) as db:
        state = await state_of(db, workspace)
    last = state.reviewed()
    if standing(state) is not None and (last is None or last["state"] == "failed"):
        await stoppable(workspace.id, critic.review(app_state, workspace, user_id=user_id))
        async with study_reads(app_state, workspace.id) as db:  # the seal may be open since
            state = await state_of(db, workspace)
    if standing(state) is None:
        raise APIError(409, "NOT_READ", "Read the results before assembling the package")
    said, table, blank = await _enclosed(
        app_state, workspace, state, Actor("user", user_id, "execution")
    )
    async with _recorded(app_state.file_store, table), study_writes(app_state, workspace.id) as db:
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        state = await state_of(db, held)
        f = state.family
        now_read = standing(state)
        if f is None or now_read is None:
            raise APIError(409, "NOT_READ", "Read the results before assembling the package")
        products = await _products(db, held, state)
        held_in = await contents_of(db, held, state, title)
        held_in["data"]["table"] = said
        for x in held_in["data"].get("findings") or []:
            if x["part"] != "exploration" and set(blank) & set(x["columns"] or []):
                x["statistics"] = None  # counted on the unopened rows too
        first, drawn = page.first_page(held_in)
        text = render(state, products, held_in, first)
        text = report_words.readable(
            text,
            members=f.members,
            questions={k: p.question.text for k, p in f.protocols.items()},
            items={r["key"]: r["item"] for r in now_read["readings"]},
            columns={c for p in f.protocols.values() for c in p.roles},
        )
        # a bench arm: its label heads the report, and the check it lacked is a limitation
        held_in, text = ablation.marked(held_in, text)
        arm = ablation.label()
        files: dict[str, bytes] = {
            **contents.exported(held_in),
            **drawn,
            "report.md": text.encode("utf-8"),
            report.LIMITS_FILE: report.limits_file(held_in),
            "readings.json": json.dumps(now_read["readings"], indent=2).encode("utf-8"),
            "deviations.json": json.dumps(
                [d.model_dump(mode="json") for d in state.deviations], indent=2
            ).encode("utf-8"),
        }
        for (design, part), done in state.done.items():
            if "plan" in done:
                files[f"plans/{design}-{part}.json"] = json.dumps(done["plan"], indent=2).encode()
        splits = _splits(state)
        if splits is not None:
            splits |= {"table": table["name"], "blank": blank} if table else {}
            files["splits.json"] = json.dumps(splits, indent=2).encode("utf-8")
        if state.analyses:  # the names every analysis starts with
            from management.workspace.execution.analyse import PRELUDE

            files["code/platform/analysis_prelude.py"] = PRELUDE.encode("utf-8")
        for a in state.analyses:
            files[f"analyses/{a['seq']}.json"] = json.dumps(
                {k: a.get(k) for k in ("design", "member", "part", "fork", "purpose", "result",
                 "failure", "reproduced", "level", "code_sha256", "table_sha256",
                 "at", "withdrawn")},
                indent=2,
            ).encode("utf-8")  # fmt: skip
            files[f"analyses/{a['seq']}.py"] = str(a.get("code") or "").encode("utf-8")
        for (design, part, fork), done in state.forks.items():
            if "result" in done:
                if own := _fork_code(state.family, design, fork):
                    files[f"code/{design}-{fork}.py"] = own.encode("utf-8")
                files[f"forks/{_fork_file(design, part, fork)}.json"] = json.dumps(
                    {"result": done["result"], "plan": done.get("plan")}, indent=2
                ).encode("utf-8")
        for (design, part, _), done in state.cleanings.items():
            files[f"cleanings/{design}-{part}.json"] = json.dumps(
                {k: done.get(k) for k in ("cleanings", "ways", "failure")}, indent=2
            ).encode("utf-8")
        if state.seal is not None:  # the one opening of the sealed rows, as the record holds it
            files["seal.json"] = json.dumps(
                {k: state.seal.get(k) for k in
                 ("seal_id", "designs", "reason", "approved", "opened_before", "seq", "at")},
                indent=2,
            ).encode("utf-8")  # fmt: skip
        actions = []
        for (design, part), done in sorted(state.done.items()):
            if "result" not in done:
                continue
            name = f"results/{design}-{part}.json"
            files[name] = json.dumps(done["result"], indent=2).encode("utf-8")
            actions.append(
                package.Action(
                    id=f"run-{design}-{part}",
                    name=f"{design} on the {part} rows",
                    reads=[f"#data-{f.data['clean_sha256'][:16]}", f"protocols/{design}.json"],
                    ran_with=done["code"],
                    made=[name],
                    ended_at=done.get("at", ""),
                    environment=(done.get("environment") or {}).get("id"),
                )
            )
        for m in f.members:
            files[f"protocols/{m['design_id']}.json"] = json.dumps(
                m["protocol"], indent=2, sort_keys=True
            ).encode("utf-8")
            files[f"code/{m['design_id']}.py"] = m["run_source"].encode("utf-8")
        # the platform's harness and scorer, when they are still the bytes every run used
        used = [done.get("code") or {} for done in state.done.values() if "result" in done]
        for name, body in check.sandbox_files().items():
            if used and all(u.get(name) == check.sha256(body) for u in used):
                files[f"code/platform/{name}"] = body
        assembled = package.assemble(
            title=title,
            description="The research package of one family: four Workspaces, by hash.",
            created_at=datetime.now(UTC).isoformat(),
            files=files,
            products=products,
            actions=actions,
            apart={table["name"]: (table["sha256"], table["size_bytes"])} if table else None,
        )
        stale = [p.title for p in products if p.stale]
        row = await objects.create_object(
            db,
            held,
            object_kind=PACKAGE,
            status="committed",
            actor_kind="user",
            actor_user_id=user_id,
            object_id=(state.package or {}).get("object_id"),
            data={
                "family": f.ref,
                "title": title,
                "stale": stale,
                "files": {k: v.decode("utf-8") for k, v in assembled.items()},
                **({"table": table} if table else {}),
                "sha256": package.sha256(assembled["SHA256SUMS"]),
                **({"unopened": True} if state.reading is None else {}),
                **({"ablation": arm} if arm else {}),
            },
            summary=f"Research package: {len(assembled) + bool(table)} files"
            + (f", {len(stale)} stale product(s)" if stale else "")
            + (f" ({arm})" if arm else "")
            + ".",
        )
        return row


async def sources(db: AsyncSession, workspace: Workspace, state: State) -> contents.Sources:
    """The documents the question and data Workspaces handed on, each checked against the hash
    it was handed on with; a missing or changed one is named, never filled in."""
    f = state.family
    assert f is not None
    out = contents.Sources(person=await settled.person_said(db, workspace))
    q = next(iter(f.protocols.values())).question
    if q.external or q.object_id.startswith("input:"):
        out.question_why = "typed_in"
    else:
        row = await objects.creation(db, workspace.project_id, q.object_id, q.version)
        try:
            handed = Handed.model_validate((row.payload or {}).get("data") or {}) if row else None
            out.question = read_snapshot(handed) if handed is not None else None
            out.question_why = None if handed is not None else "not_found"
        except (HandoffRefused, ValueError) as error:
            out.question_why = "changed" if "match" in str(error) else "not_stored"
    version_id = f.data.get("clean_version_id")
    row = await handoff_row(db, next(iter(f.protocols.values())).data)
    if row is not None:
        version_id = row.payload["data"]["dataset_version_id"]
    if row is None:
        out.data_why = "not_published"
    else:
        try:
            products.verified(row)
            out.data = row.payload["data"]
        except APIError:
            out.data_why = "changed"
    try:
        version = await db.get(DatasetVersion, UUID(str(version_id)))
    except ValueError:
        version = None
    out.recipe = list(((version.source_details or {}) if version else {}).get("recipe") or [])
    if row is not None:
        out.changes = await _changes(db, row.workspace_id, [s.get("id") for s in out.recipe])
    return out


async def _changes(db: AsyncSession, data_id: UUID, recipe: list) -> dict[str, dict[str, Any]]:
    """What each step of a recipe did to the whole table, as the last verification of that same
    recipe counted it; empty when none did."""
    rows = await db.scalars(
        select(StudyRecord.payload)
        .where(
            StudyRecord.workspace_id == data_id,
            StudyRecord.kind == "object.committed",
            StudyRecord.object_kind == "data.verification",
        )
        .order_by(StudyRecord.seq.desc())
    )
    for payload in rows:
        found = {
            c["step"]: c
            for x in (payload.get("data") or {}).get("conditions") or []
            for c in x.get("changes") or []
        }
        if found and set(found) == set(recipe):
            return found
    return {}


def first_seen(state: State) -> int | None:
    """The first record from which the results were seen: the reading, or earlier, a figure, a
    table or a frozen estimate shown to the assistant, or an analysis the platform found to
    report the runs' numbers unmarked (``analyse.independent_check``). An analysis after it is
    not blind."""
    unmarked = [
        a["seq"] for a in state.analyses if (a.get("independent_check") or {}).get("unmarked")
    ]
    found = [x for x in (state.seen, (state.reading or {}).get("seq"), *unmarked) if x is not None]
    return min(found) if found else None


#: the parts of the research package's contents that hold numbers read from a run's result
RESULT_PARTS = (
    "results", "answers", "cleanings", "figures", "tables", "literature", "conclusions", "drafts",
)  # fmt: skip
#: figures and tables drawn from the rows a run read, not from what it scored
OF_THE_ROWS = frozenset(
    {
        "flow",
        "groups",
        "describe",
        "balance",
        "characteristics_all",
        "characteristics_groups",
    }
)


def shows_results(part: str, shown: Any) -> bool:
    """Whether ``shown``, read from the part ``part`` of the contents, holds a number derived from
    a run's result. The question, the data, the plan, the rows a run read and what the plan
    promised do not; a figure or table drawn from the scores does."""
    if part not in RESULT_PARTS or not shown:
        return False
    if part not in ("figures", "tables"):
        return True
    found = shown if isinstance(shown, list) else [shown]
    return any(isinstance(x, dict) and x.get("state") == "delivered" and x.get("rows")
               and x.get("key") not in OF_THE_ROWS for x in found)  # fmt: skip


def _fold(fold: dict[str, Any]) -> dict[str, Any]:
    """One fold's scores as shown, with why a score is missing (``errors``, by metric)."""
    errors = {k.removesuffix(".error"): v for k, v in fold.items() if k.endswith(".error")}
    kept = {k: v for k, v in fold.items() if not k.endswith(".error")}
    return {**kept, "errors": errors} if errors else kept


async def results_seen(app_state, workspace_id: UUID, state: State, tool: str, actor) -> None:
    """Note, once, that the assistant saw a result before the family was read."""
    if state.family is None or state.reading is not None or state.seen is not None:
        return
    async with study_writes(app_state, workspace_id) as db:
        await append_record(
            db, workspace_id, kind=SEEN, actor_kind=actor.kind, actor_user_id=actor.user_id,
            actor_label=actor.label,
            payload={"family": state.family.ref, "tool": tool,
                     "summary": "The assistant was shown results of the runs before the "
                     "family was read: what it analyses from now on has seen them."},
        )  # fmt: skip


def _cleanings(state: State) -> dict[str, dict[str, Any]]:
    """By design, its comparison with the other cleanings, or why there is none
    (``State.cleanings_needed``)."""
    held = {d: body for (d, _, _), body in state.cleanings.items() if body["status"] == "done"}
    f = state.family
    assert f is not None

    def why(design: str, protocol: Protocol) -> str:
        if protocol.data.publication_id is None:
            return "the table was never published, so no recipe of it is kept apart"
        if not others.usable(state.done.get((design, f.parts(design)[-1]), {})):
            return "the main run gave no number that can be used"
        return "it had not run when the results were read"

    return {d: held.get(d) or {"failure": why(d, p)} for d, p in f.protocols.items()}


def work(state: State, now_read: dict[str, Any] | None = None) -> contents.Work:
    """What Execution recorded, as ``contents`` reads it. ``now_read``: what a report rests on
    now (``standing``), when it may be the development rows alone."""
    f = state.family
    assert f is not None
    reading = state.reading or now_read or {}
    said = state.initial if state.reading is None else state.conclusions
    readings = [Reading.model_validate(r) for r in reading.get("readings") or []]
    return contents.Work(
        protocols=f.protocols,
        members={m["design_id"]: m["member"] for m in f.members},
        runs={
            key: contents.Run(Result.model_validate(done["result"]), done.get("shown") or {})
            for key, done in state.done.items()
            if "result" in done
        },
        readings=readings,
        forks=_carried_out(state) if state.reading is not None else [],
        cleanings=_cleanings(state) if state.reading is not None else {},
        deviations=state.deviations,
        analyses=state.analyses,
        conclusions={k: v["text"] for k, v in said.items()},
        unmatched={k: x for k, v in said.items() if (x := v.get("numbers_not_in_results"))},
        drafts={k: v.get("text", "") for k, v in state.drafts.items()},
        reviews=state.reviews,
        main=state.main,
        rewritten=state.rewritten(said),
        points=state.points,
        rounds=state.rounds,
        literature=[
            {"member": member, **x}
            for member, draft in state.drafts.items()
            for x in draft.get("papers") or []
        ],
        requests=state.unmet(),
        not_computed=list(reading.get("not_computed") or []),
        seen_at=first_seen(state),
        seal=state.seal,
        how_opened=state.how_opened,
        limits=[
            {
                "source": "plan",
                "member": m["member"],
                "kind": "own_approval",
                "text": objects.OWN_APPROVAL,
            }
            for m in f.members
            if m.get("self_approved")
        ]  # fmt: skip
        + [
            {"source": "plan", "member": m["member"], "kind": "newer_question", "text": said}
            for m in f.members
            if (said := state.newer.get(m["design_id"]))
            and said not in f.protocols[m["design_id"]].limits
        ]
        + [
            {
                "source": "data",
                "kind": "newer_data",
                "text": "Data published a corrected table in place of the one this plan reads. The "
                "results here are of the table the plan was locked on: to use the corrected one, "
                "make the plan again on it in Design.",
            }
            for _ in [state.data]
            if state.data == "superseded"
            and not any(x.startswith(STAYS) for p in f.protocols.values() for x in p.limits)
        ]
        + [
            {
                "source": "plan",
                "kind": "earlier_plan",
                "text": f"Version {x['version']} of the plan was worked on here too: "
                f"{len(x['runs'])} run(s) and {len(x['analyses'])} analysis(es) were made for it. "
                "They are listed in the coverage of this package and are no part of its results.",
            }
            for x in earlier_work(state)
        ],  # fmt: skip
        run_coverage=run_coverage(state),
        earlier=earlier_work(state),
    )


def data_versions(protocols: Any) -> list[dict[str, Any]]:
    """The data versions the locked plans name, which is what their runs load (``_rows``).
    ``dataset_sha256``: the hash Dataset knows the clean version by; publishing writes the table
    again, so the published file has its own (``sha256``)."""
    found = {}
    for p in protocols:
        d = p.data
        found[d.clean_version_id, d.clean_sha256] = {
            "id": d.clean_version_id,
            "sha256": d.clean_sha256,
            "dataset_sha256": d.source_clean_sha256 or d.clean_sha256,
            "original_id": d.data_version_id,
        }
    return [found[k] for k in sorted(found)]


async def contents_of(
    db: AsyncSession, workspace: Workspace, state: State, title: str
) -> dict[str, Any]:
    """The contents of the package as they stand: before it is assembled, what exists so far."""
    products = await _products(db, workspace, state)
    trace = {
        "family": state.family.ref,
        "data_versions": data_versions(state.family.protocols.values()),
        "products": [p.model_dump(mode="json") for p in products],
        "runs": {
            f"{design}/{part}": {k: done.get(k) for k in ("job_id", "result_sha256", "at")}
            for (design, part), done in sorted(state.done.items())
            if "result" in done
        },
        # when the family was read (not ``Work.seen_at``, when a result was first seen)
        "read_at": (state.reading or {}).get("at"),
        "package": None
        if state.package is None
        else {k: state.package.get(k) for k in ("object_id", "version", "sha256")},
    }
    found = await sources(db, workspace, state)
    now = work(state, standing(state))
    return await run_in_threadpool(contents.build, now, found, title=title, trace=trace)


def package_names(made: dict[str, Any]) -> list[str]:
    """Every file of an assembled package; one made before the table was put in it has none."""
    return sorted([*made["files"], *([made["table"]["name"]] if made.get("table") else [])])


def handed_on(made: dict[str, Any]) -> dict[str, Any]:
    """What a manager reads of a package before it is handed on (``links.preview``)."""
    held_in = json.loads(made["files"]["contents.json"])
    return {
        "title": made["title"],
        "package_sha256": made["sha256"],
        "stale": made["stale"],
        "answers": [{k: a.get(k) for k in ("member", "answer", "level", "why_no_result")}
                    for a in held_in.get("answers") or []],
        "limitations": [str(x["text"]) for x in held_in.get("limitations") or []][:20],
    }  # fmt: skip


async def withdrawn_note(db: AsyncSession, made: dict[str, Any]) -> str | None:
    """What a reader of an assembled package is told first when the data version it rests on was
    withdrawn since; None while that version stands. The package itself is never rewritten."""
    products = json.loads(made["files"].get("products.json", "[]"))
    ids = [p["ref"].get("publication_id") for p in products if p["stage"] == "data"]
    if not ids or not ids[0]:
        return None
    version = await db.get(DatasetVersion, UUID(str(ids[0])))
    if use_of(version) != "withdrawn":
        return None
    why = version.status_reason if version is not None and version.status_reason else "not said"
    return (
        "The data version this package was made from was withdrawn after it was made. "
        f"Reason given: {why}. Do not rely on its results before asking who withdrew it."
    )


async def zipped(store, made: dict[str, Any], withdrawn: str | None) -> IO[bytes]:
    """The assembled package as a zip, on disk past a few megabytes; the caller closes it.
    ``withdrawn``: ``withdrawn_note``, put beside the files its hashes cover."""
    spool = tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024)  # noqa: SIM115
    try:
        with zipfile.ZipFile(spool, "w") as archive:
            if withdrawn:
                archive.writestr("research-package/DATA-WITHDRAWN.txt", withdrawn + "\n")
            for name in package_names(made):
                info = zipfile.ZipInfo(f"research-package/{name}", date_time=(2026, 1, 1, 0, 0, 0))
                if name in made["files"]:
                    archive.writestr(info, made["files"][name])
                else:
                    with archive.open(info, "w", force_zip64=True) as entry:
                        async for chunk in store.open(made["table"]["storage_key"]):
                            await asyncio.to_thread(entry.write, chunk)
        spool.seek(0)
    except BaseException:
        spool.close()
        raise
    return spool
