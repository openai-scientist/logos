"""The Runs of a Workspace: its persistent, immutable history, the same for every kind.

A Workspace is where a project's data, documents and current results live; a Run is one piece of
work in it. A Run is a bounded part of the Workspace's Study Record: the records between its
``run.started`` and its ``run.finished``, which are the two versions of one ``workspace.run``
object. Each record carries its owning Run id, including when Runs overlap. The Study Record is
only added to (a trigger refuses any change on Postgres), so a
finished Run is never changed; a correction is a new Run.

``run.started`` holds what the Run starts from: the inputs pinned then, each with the version it
pins and, for another Workspace's object, the Run that made it (the lineage); the dataset versions
it reads (``datasets``: each with its dataset, kind, number, file and table hashes and its role,
the version a data Workspace was opened from with the recipe revision it stands at); the environment
(the models and their settings, the versions of the code and its libraries, the check suite);
who started it and why (``trigger``: the user, a turn of the agent, an accepted link). The
``run.finished`` holds how it ended (completed, failed, stopped or abandoned, with the reason),
what it made (the objects and their versions, the published dataset versions) and what it cost
(turns, tokens and credits from the cost ledger, time, errors), and the dataset versions as they
stood at its end (a data Workspace opened during the Run is read from there). Failed, stopped and
abandoned Runs are kept like completed ones.

Who may read a Run is who may read its Workspace; no row of data is copied into a Run: its
records are the Study Record's, already disclosed by the agent's rules."""

from __future__ import annotations

import json
import os
import platform
import uuid as uuid_module
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import wraps
from importlib import metadata
from typing import Any, Literal
from uuid import UUID, uuid4

from logos_agent.events import TURN_FINISHED, VERSION
from logos_question.data_view import ROW_ORDER
from logos_question.handoff import REQUEST_BACK
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core import ablation
from management.core.clock import as_utc
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.datasets.models import Dataset, DatasetVersion
from management.notifications.service import notify_project_members, tell_project_changed
from management.projects.models import Project
from management.projects.project_status import refresh_project_status
from management.research.models import CostEntry
from management.workspace import configuration, kinds
from management.workspace.kinds import MAKING
from management.workspace.models import AgentMemoryItem, AgentSession, StudyRecord, Workspace
from management.workspace.objects import active_inputs, creation, ref
from management.workspace.pending import STAGE_KINDS
from management.workspace.record import append_record, record_item
from management.workspace.run_scope import requested_run, run_key, selected_run_id
from management.workspace.study_credit import pay_for_study

RUN = "workspace.run"
#: The object a link between Workspaces is (``links``); an accepted one binds the Runs that read
#: what it pinned.
LINK = "link.request"
STARTED, FINISHED = "run.started", "run.finished"
#: Documents the researcher chose for a Question Run after it opened.
DOCUMENTS_ADDED = "run.documents_added"
#: How a Run ends: its work done; a failure it could not get past; the researcher stopped it on
#: purpose; or left with nothing to keep.
ENDS = ("completed", "failed", "stopped", "abandoned")
#: what is said where a person gave none
NO_REASON = "no reason given"
#: Who opened a Run: the user, a turn of the agent, an accepted link, or a publication made with
#: no Run open (that Run holds the publication alone and ends with it).
TRIGGERS = ("user", "turn", "link", "publish")
#: Sessions in one of these states are inside a turn: their Run cannot end under them.
BUSY = ("running", "waiting_approval")
#: The packages whose versions say which code a Run ran on.
PACKAGES = (
    "management",
    "logos-agent",
    "logos-data",
    "logos-dataset",
    "logos-contract",
    "openai-agents",
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
)
#: The most records one read of a Run's timeline returns; the reader asks again after the last.
PAGE = 200


def work_since(starts: Iterable[Any]) -> dict[int, tuple[int, int]]:
    """For the Run each of ``starts`` (in order) opened, by its sequence: where the data version
    it reads was given, and after which sequence the records of the Workspace count for it. A Run
    a turn opened goes on with the work of the one before; one a new Data link opened carries the
    work before it on; one a person started begins at its own start."""
    out: dict[int, tuple[int, int]] = {}
    last = None
    for row in starts:
        data = (row.payload or {}).get("data") or {}
        carried = (data.get("lineage") or {}).get("carries_after")
        if carried is not None:
            out[row.seq] = row.seq, out.get(carried, (0, carried))[1]
        else:
            goes_on = last is not None and data.get("trigger") == "turn"
            out[row.seq] = out[last] if goes_on else (row.seq, row.seq)
        last = row.seq
    return out


#: The decisions that do not go on to a new version of the data: they are about the one before.
#: Every other goes on, and ``EARLIER_DATA`` is said beside the words of all of them.
OF_ONE_VERSION = (REQUEST_BACK, ROW_ORDER)
EARLIER_DATA = (
    "Said before this version of the data; it stands, except the order of the rows and what was "
    "asked of the Data stage."
)


#: the audit record of a literature survey, whose calls are paid beside the turns of the Run
SURVEY_STARTED = "survey.started"


@dataclass
class Run:
    """A Run as its two records tell it."""

    id: str
    workspace_id: UUID
    number: int
    started: StudyRecord
    finished: StudyRecord | None = None
    data: dict[str, Any] = field(default_factory=dict)
    revised_goal: str | None = None
    #: where its data version was given, and after what its work counts (``work_since``)
    began: int = 0
    since: int = 0

    @property
    def status(self) -> str:
        return "running" if self.finished is None else str(self.finished.status)

    @property
    def start_seq(self) -> int:
        return self.started.seq

    @property
    def end_seq(self) -> int | None:
        return None if self.finished is None else self.finished.seq

    @property
    def chosen_documents(self) -> list[dict[str, Any]]:
        """The documents the researcher chose for a Question Run, those added later too."""
        return [*((self.data.get("question_intake") or {}).get("documents") or []),
                *self.data.get("chosen_documents", [])]  # fmt: skip

    def holds(self, record: StudyRecord) -> bool:
        """Whether a record of the Workspace is this Run's: by its Run, as others may be open at
        the same time; one written outside any Run, by when it was written."""
        if record.run_id is not None:
            return record.run_id == self.id
        seq = record.seq
        return seq > self.start_seq and (self.end_seq is None or seq < self.end_seq)

    def item(self) -> dict[str, Any]:
        """The Run as the API lists it."""
        started = self.started.payload.get("data") or {}
        ended = (self.finished.payload.get("data") or {}) if self.finished else {}
        return {
            "id": self.id,
            "workspace_id": str(self.workspace_id),
            "number": self.number,
            "title": started.get("title"),
            "purpose": self.revised_goal or started.get("purpose"),
            "trigger": started.get("trigger"),
            "status": self.status,
            "started_at": self.started.created_at.isoformat(),
            "started_by": None if self.started.actor_user_id is None
            else str(self.started.actor_user_id),
            "finished_at": None if self.finished is None
            else self.finished.created_at.isoformat(),
            "finished_by": None if self.finished is None or self.finished.actor_user_id is None
            else str(self.finished.actor_user_id),
            "reason": ended.get("reason"),
            "inputs": started.get("inputs", []),
            # a data Workspace opened during the Run is known from the Run's end
            "datasets": started.get("datasets") or ended.get("datasets") or [],
            "datasets_at_end": ended.get("datasets"),
            "plan": started.get("plan"),
            **({"question_intake": started["question_intake"],
                "question_data": started.get("question_data")}
               if "question_intake" in started else {}),
            "lineage": started.get("lineage", {}),
            "conditions": started.get("conditions", []),
            "configuration": started.get("configuration"),
            "requested": ended.get("requested"),
            "environment": started.get("environment", {}),
            "ablation": started.get("ablation"),
            "outputs": ended.get("outputs"),
            "metrics": ended.get("metrics"),
            "seq": {"from": self.start_seq, "to": self.end_seq},
        }  # fmt: skip


def _runs_of(rows: list[StudyRecord]) -> list[Run]:
    """The Runs the records of ``workspace.run`` objects tell, in their order."""
    runs: dict[str, Run] = {}
    work = work_since(r for r in rows if r.kind == STARTED)
    for row in rows:
        if row.kind == STARTED:
            data = row.payload.get("data") or {}
            began, since = work[row.seq]
            runs[str(row.object_id)] = Run(
                str(row.object_id), row.workspace_id, int(data["number"]), row, data=data,
                began=began, since=since,
            )  # fmt: skip
        elif row.kind == DOCUMENTS_ADDED and str(row.object_id) in runs:
            held, more = runs[str(row.object_id)], row.payload["documents"]
            selection = held.data.get("question_intake")
            if selection:
                held.data = {**held.data, "question_intake": {
                    **selection, "documents": [*selection["documents"], *more]}}  # fmt: skip
            else:  # a Run that reads every document of the project
                held.data = {**held.data, "chosen_documents": [
                    *held.data.get("chosen_documents", []), *more]}  # fmt: skip
        elif row.kind == "run.goal_updated" and row.run_id in runs:
            runs[row.run_id].revised_goal = row.payload["purpose"]
        elif row.kind == FINISHED and str(row.object_id) in runs:
            runs[str(row.object_id)].finished = row
    return sorted(runs.values(), key=lambda r: r.number)


async def runs_of(db: AsyncSession, workspace_id: UUID) -> list[Run]:
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == RUN)
        .execution_options(include_all_runs=True)
        .order_by(StudyRecord.seq.asc())
    )
    return _runs_of(list(rows))


async def run_of(db: AsyncSession, workspace_id: UUID, run_id: str) -> Run:
    found = next((r for r in await runs_of(db, workspace_id) if r.id == run_id), None)
    if found is None:
        raise APIError(404, "NOT_FOUND", "Run was not found")
    return found


async def open_run(db: AsyncSession, workspace_id: UUID) -> Run | None:
    selected = await selected_run_id(db, workspace_id)
    return None if selected is None else await run_of(db, workspace_id, selected)


async def ended_run(db: AsyncSession, workspace_id: UUID) -> Run | None:
    """The Run asked for, when it is over; with none asked for, the last one when none is open."""
    runs, asked = await runs_of(db, workspace_id), run_key(workspace_id)[1]
    if asked:
        return next((r for r in runs if r.id == asked and r.finished is not None), None)
    return runs[-1] if runs and all(r.finished is not None for r in runs) else None


async def run_holding(db: AsyncSession, workspace_id: UUID, seq: int) -> Run | None:
    """The Run of ``workspace_id`` during which its record ``seq`` was written, or None."""
    row = await db.scalar(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.seq == seq)
        .execution_options(include_all_runs=True)
    )
    if row is None or row.run_id is None:
        return None
    return next((r for r in await runs_of(db, workspace_id) if r.id == row.run_id), None)


# ---- what a Run starts from --------------------------------------------------------------------


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_of(app_state, settings: dict[str, Any]) -> dict[str, Any]:
    """What a Run runs on: the models of the assistant and the critic with their efforts, as its
    configuration (``settings``) fixes them, the versions of the code and its libraries, the
    check suite and the build. Never a key."""
    from logos_data.params import SUITE_VERSION

    models: dict[str, Any]
    if getattr(app_state, "workspace_models", None) is not None:
        models = {"source": "app.state.workspace_models (tests)"}
    elif settings["agent.model"] is None:
        models = {"source": "not configured"}
    else:
        models = {
            "source": "platform",
            "assistant": settings["agent.model"],
            "assistant_reasoning_effort": settings["agent.effort"],
            "critic": settings["critic.model"],
            "critic_reasoning_effort": settings["critic.effort"],
        }
    return {
        "models": models,
        "packages": {name: _version(name) for name in PACKAGES},
        "python": platform.python_version(),
        "suite_version": SUITE_VERSION,
        "build": os.environ.get("IMAGE_TAG") or os.environ.get("LOGOS_BUILD"),
    }


async def _inputs(db: AsyncSession, workspace: Workspace) -> tuple[list[dict], list[dict]]:
    """The inputs pinned now, each with its version, and the Runs they came from."""
    inputs, sources = [], []
    for pin in await active_inputs(db, workspace.id):
        entry: dict[str, Any] = {
            "input_id": str(pin.id),
            "object_id": pin.object_id,
            "version": pin.version,
            "external": pin.external,
            "source_workspace_id": None if pin.source_workspace_id is None
            else str(pin.source_workspace_id),
        }  # fmt: skip
        made = await creation(db, workspace.project_id, pin.object_id, pin.version)
        if made is not None and pin.source_workspace_id is not None:
            entry["object_kind"] = made.object_kind
            source = await run_holding(db, made.workspace_id, made.seq)
            if source is not None:
                entry["source_run"] = {"id": source.id, "number": source.number}
                sources.append(
                    {"workspace_id": str(made.workspace_id), "run_id": source.id,
                     "number": source.number, "object_id": pin.object_id,
                     "version": pin.version,
                     "run_version": 1 if source.finished is None else 2}
                )  # fmt: skip
        inputs.append(entry)
    return inputs, sources


async def describe_version(
    db: AsyncSession, version_id: str | UUID, role: str, **extra: Any
) -> dict[str, Any] | None:
    """A dataset version as a Run names it: enough to find it again and to check it is the same
    data (the file's and the table's hashes)."""
    try:
        version = await db.get(DatasetVersion, UUID(str(version_id)))
    except ValueError:
        return None
    if version is None:
        return None
    dataset = await db.get(Dataset, version.dataset_id)
    return {
        "dataset_id": str(version.dataset_id),
        "dataset_name": None if dataset is None else dataset.name,
        "version_id": str(version.id),
        "kind": version.kind,
        "number": version.version_number,
        "status": version.status,
        "sha256": version.sha256,
        "output_sha256": version.output_sha256,
        "layout": version.layout,
        "package_sha256": version.package_sha256,
        "rows": version.row_count,
        "role": role,
        **extra,
    }


async def datasets_of(
    db: AsyncSession, workspace: Workspace, inputs: list[dict]
) -> list[dict[str, Any]]:
    """The dataset versions ``workspace`` reads now: for a data Workspace, the version it was
    opened from (``primary``) with the recipe revision it stands at, and the files its line
    stacks or joins (``stack``, ``lookup``); for any Workspace, the
    version each pinned object names (``linked``: a data handoff names the version it hands
    on)."""
    found: list[dict[str, Any]] = []
    if (own := kinds.kind_of(workspace.kind).datasets) is not None:
        found += await own(db, workspace)
    for pin in inputs:
        made = await creation(db, workspace.project_id, pin["object_id"], pin["version"])
        named = ((made.payload or {}).get("data") or {}).get("dataset_version_id") if made else None
        if named:
            entry = await describe_version(
                db, named, "linked", via={"object_id": pin["object_id"], "version": pin["version"]}
            )
            if entry is not None:
                found.append(entry)
    return found


async def _binding_links(
    db: AsyncSession, workspace: Workspace, inputs: list[dict]
) -> tuple[list[str], list[str]]:
    """The conditions of the accepted links whose pins this Workspace still holds, and those
    links: a manager's conditions bind every Run that reads what the link pinned, not only the
    first one."""
    held = {i["input_id"] for i in inputs}
    if not held:
        return [], []
    conditions: list[str] = []
    bound: list[str] = []
    for row in await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.study_id == workspace.project_id,
            StudyRecord.object_kind == LINK,
            StudyRecord.status == "accepted",
        )
        .execution_options(include_all_runs=True)
    ):
        data = row.payload.get("data") or {}
        if data.get("target", {}).get("workspace_id") != str(workspace.id):
            continue
        if held & set((data.get("response") or {}).get("pins") or []):
            conditions += list((data.get("decision") or {}).get("conditions") or [])
            bound.append(str(row.object_id))
    return list(dict.fromkeys(conditions)), bound


async def start_run(
    db: AsyncSession,
    app_state,
    workspace: Workspace,
    *,
    actor_user_id: UUID | None,
    title: str,
    purpose: str | None = None,
    trigger: str = "user",
    lineage: dict[str, Any] | None = None,
    conditions: list[str] | None = None,
    datasets: list[dict[str, Any]] | None = None,
    plan: dict[str, Any] | None = None,
    question_intake: dict[str, Any] | None = None,
    question_data: dict[str, Any] | None = None,
    handoff_link_id: str | None = None,
) -> Run:
    """Open the next Run of ``workspace``, in ``db``'s transaction (under the Workspace's write
    lock). Runs can overlap in the same Workspace.
    ``datasets``: the versions the researcher chose for it (the Run then names those, before the
    Workspace is opened on them); ``plan``: what the researcher asked of it (``until``, the
    phase the work stops after, the aim and the outcome)."""
    if trigger not in TRIGGERS:
        raise ValueError(f"no trigger {trigger}")
    project = await db.get(Project, workspace.project_id)
    if workspace.kind in STAGE_KINDS and project is not None and project.status == "completed":
        # what was open may still be finished
        raise APIError(
            409,
            "PROJECT_COMPLETED",
            "This project is completed. A Project Manager can reopen it to start a new run",
        )
    # Serialize run numbering across processes with the Workspace row lock.
    await db.scalar(select(Workspace).where(Workspace.id == workspace.id).with_for_update())
    runs = await runs_of(db, workspace.id)
    title = " ".join(str(title).split())[:120] or "Run"
    inputs, sources = await _inputs(db, workspace)
    if question_intake is not None:
        # the intake selects the data; a finding of Explore came through its own approved link
        inputs = [
            i
            for i in inputs
            if i["input_id"] == (question_data or {}).get("input_id")
            or i.get("object_kind") == "explore.nomination"
        ]
        sources = [
            s
            for s in sources
            if any(
                s["object_id"] == i["object_id"] and s["version"] == i["version"] for i in inputs
            )
        ]
    if (binds_run := kinds.kind_of(workspace.kind).binds_run) is not None:
        inputs, handed_by = await binds_run(db, workspace, inputs, runs, handoff_link_id)
        lineage = {**(lineage or {}), **handed_by}
        sources = [s for s in sources if any(s["object_id"] == i["object_id"]
                   and s["version"] == i["version"] for i in inputs)]  # fmt: skip
    if conditions is None:
        conditions, bound = await _binding_links(db, workspace, inputs)
        if bound:
            lineage = {**(lineage or {}), "bound_by_links": bound}
    number = max((run.number for run in runs), default=0) + 1
    settings = await configuration.opening(db, app_state, workspace)
    environment = environment_of(app_state, settings["values"])
    data = {
        "number": number,
        "title": title,
        "purpose": purpose,
        "trigger": trigger,
        "inputs": inputs,
        "datasets": datasets if datasets is not None else await datasets_of(db, workspace, inputs),
        "lineage": {**(lineage or {}), "from_runs": sources},
        "conditions": list(dict.fromkeys(conditions or [])),
        "configuration": settings,
        "environment": environment,
        # the bench's switch, and the hashes that show two arms differ by it alone
        "ablation": ablation.record(settings["values"], environment),
        **({"plan": plan} if plan else {}),
        **(
            {"chosen_documents": chosen}
            if question_intake is None and runs and (chosen := runs[-1].chosen_documents)
            else {}
        ),
        **(
            {"question_intake": question_intake, "question_data": question_data}
            if question_intake is not None
            else {}
        ),
    }
    run_id = str(uuid4())
    await pay_for_study(db, workspace, run_id, first=not runs, user_id=actor_user_id, title=title)
    token = requested_run.set((workspace.id, run_id))
    try:
        await append_record(
            db,
            workspace.id,
            kind=STARTED,
            payload={
                "summary": f"Started Run #{number:03d}: {title}."
                + (f" ({label})" if (label := ablation.label()) else ""),
                "data": data,
            },
            actor_kind="user",
            actor_user_id=actor_user_id,
            object_id=run_id,
            object_kind=RUN,
            version=1,
            status="running",
            refs=[
                ref(s.get("object_kind"), s["object_id"], s["version"])
                for s in inputs
                if s.get("source_workspace_id")
            ],  # fmt: skip
            based_on=[
                {"kind": RUN, "id": s["run_id"], "version": s["run_version"]} for s in sources
            ],
        )
        opened = kinds.kind_of(workspace.kind).run_opened
        if opened is not None:
            # the Run before; None for the first, or one opened before Runs kept their configuration
            before = (
                ((runs[-1].data.get("configuration") or {}).get("values") or {}) if runs else None
            )
            await opened(db, app_state, workspace, before, settings["values"], run_id)
    finally:
        requested_run.reset(token)
    await refresh_status(db, workspace)
    return await run_of(db, workspace.id, run_id)


async def add_documents(
    db: AsyncSession, workspace: Workspace, run: Run, documents: list[dict[str, Any]],
    *, actor_user_id: UUID,
) -> StudyRecord:  # fmt: skip
    return await append_record(
        db, workspace.id, kind=DOCUMENTS_ADDED, actor_kind="user", actor_user_id=actor_user_id,
        object_id=run.id, object_kind=RUN,
        payload={"summary": f"Added to Run #{run.number:03d}: "
                 + ", ".join(d["name"] for d in documents) + ".", "documents": documents},
    )  # fmt: skip


#: Who starts work: a person; the platform by itself; the platform for another Workspace's request.
Starter = Literal["person", "code", "request"]


async def may_work(db: AsyncSession, workspace_id: UUID, by: Starter) -> Run | None:
    """The one gate of work: the open Run this work belongs to, or None outside one. What code or
    another Workspace's request starts goes on only in an open Run (409 ``RUN_FINISHED``). Asked
    under the Workspace's lock, in the transaction of the act, so nothing starts beside a
    person's stop."""
    if by != "person" and (over := await ended_run(db, workspace_id)) is not None:
        reason = str(over.item()["reason"] or over.status).rstrip(".")
        raise APIError(
            409, "RUN_FINISHED", f"The work here was ended ({reason}): a person starts it again"
        )
    return await open_run(db, workspace_id)


async def refresh_status(db: AsyncSession, workspace: Workspace) -> None:
    """A Run opening or ending, or a step of a handoff or a design, moves the project's own
    status; the members' open pages follow."""
    project = await db.get(Project, workspace.project_id)
    if project is not None:
        await refresh_project_status(db, project)
        await tell_project_changed(db, project.id)


async def ensure_open(
    db: AsyncSession, app_state, workspace: Workspace, *, actor_user_id: UUID | None, title: str,
    by: Starter = "person",
) -> Run:  # fmt: skip
    """The open Run this work belongs to (``may_work``). In a research stage a person starts each
    Run; elsewhere a turn of the agent opens one: no work goes outside a Run."""
    found = await may_work(db, workspace.id, by)
    if found is not None:
        requested_run.set((workspace.id, found.id))  # what follows here is this Run's
        return found
    if workspace.kind in ("data", "question", "design", "execution"):
        raise APIError(409, "RUN_ID_REQUIRED", "Start and select a Run before starting work")
    made = await start_run(
        db, app_state, workspace, actor_user_id=actor_user_id, title=title, trigger="turn"
    )
    requested_run.set((workspace.id, made.id))
    return made


def conditions_text(run: Run | None) -> str | None:
    """The conditions a Run was approved with, for every agent that works in it."""
    conditions = [] if run is None else run.data.get("conditions") or []
    if not conditions:
        return None
    return (
        "The Project Manager approved it with these conditions. Every step keeps them; one "
        "you cannot keep you say to the researcher, never work around:\n"
        + "\n".join(f"- {c}" for c in conditions)
    )


def instructions_for(run: Run | None) -> str | None:
    """What the agent of a Workspace is told of the Run it works in: its number and title and,
    for a Run an accepted link started, where its inputs came from and the conditions the
    Project Manager approved it with, which bind every step. None when there is nothing to say
    beyond the Run itself."""
    if run is None:
        return None
    title = run.data.get("title")
    lines = [
        f"## The current Run\n\nThis work is Run #{run.number:03d} of this Workspace, titled "
        f'"{title}" (the title of the Run, not the name of the Workspace).'
    ]
    if run.revised_goal:
        lines.append(
            "The researcher corrected the goal for the pinned dataset. This replaces earlier "
            "goals and requests to switch datasets. Keep the existing seal and outcome. "
            f"Current research goal: {run.revised_goal}"
        )
    selection = run.data.get("question_intake")
    if selection:
        if selection["mode"] == "literature_only":
            lines.append(
                "This is a literature-only Run. There is no pinned dataset. Use the selected "
                "documents and permitted literature to frame the question."
            )
        elif not run.data.get("question_data"):
            lines.append(
                "The Run expects an input from a Data Workspace and has no accepted data "
                "publication. Record the "
                "integrity limit. Use the selected sources for research you can support."
            )
        public_sources = {
            "selected_only": "Use only the sources selected in the intake.",
            "search_allowed": "You may search public literature.",
            "propose_first": "Ask for approval before admitting proposed public papers.",
        }
        if policy := public_sources.get(selection.get("public_sources")):
            lines.append(policy)
    link = (run.data.get("lineage") or {}).get("link")
    if link:
        lines.append(
            f"It starts from an approved link: Run #{int(link['source_run_number']):03d} of "
            "another Workspace handed on what is pinned as this Workspace's inputs (read them "
            "with read_input); nothing else of that Workspace is yours to use."
        )
    settings = run.data.get("configuration") or {}
    if expected := configuration.expectations_text(settings.get("values") or {}):
        lines.append(expected)
    if conditions := conditions_text(run):
        lines.append(conditions)
    until = (run.data.get("plan") or {}).get("until")
    if until:
        lines.append(
            f'The researcher started this Run to work up to the phase "{until}". Go phase by '
            "phase from the current one, through the work each phase lists; every decision that is "
            f'theirs is asked on a card. Once the phase "{until}" is done, do not propose the '
            "next one: say what was done and what is left, and end the turn."
        )
    given = selection or link or conditions or until or run.revised_goal
    return "\n\n".join(lines) if given else None


# ---- what a Run made and cost ------------------------------------------------------------------


def turn_key(turn_id: str) -> UUID:
    """The id the cost ledger books a turn under (a turn id that is no UUID gets a stable one)."""
    try:
        return UUID(str(turn_id))
    except ValueError:
        return uuid_module.uuid5(uuid_module.NAMESPACE_URL, f"logos-turn:{turn_id}")


async def _records_between(
    db: AsyncSession, workspace_id: UUID, run_id: str, start: int, end: int | None
) -> list[StudyRecord]:
    query = select(StudyRecord).where(
        StudyRecord.workspace_id == workspace_id,
        StudyRecord.run_id == run_id,
        StudyRecord.seq > start,
    )
    if end is not None:
        query = query.where(StudyRecord.seq < end)
    return list(await db.scalars(query.order_by(StudyRecord.seq.asc())))


def outputs_of(rows: list[StudyRecord]) -> dict[str, Any]:
    """What a Run made: the objects written during it, each at its last version and state (the
    data core's own objects counted by kind, the others listed), and the dataset versions it
    published."""
    # each object at the highest version written during the Run, with the last state that
    # version reached in it: a newer version supersedes the older in a later record, and that
    # record must not stand for the object
    latest: dict[str, StudyRecord] = {}
    for row in rows:
        if not (row.object_id and row.object_kind and row.object_kind != RUN):
            continue
        seen = latest.get(row.object_id)
        if seen is None or (row.version or 0) >= (seen.version or 0):
            latest[row.object_id] = row
    core = Counter(r.object_kind for r in latest.values() if "core" in (r.payload or {}))
    listed = [
        {"id": r.object_id, "kind": r.object_kind, "version": r.version, "status": r.status}
        for r in latest.values()
        if "core" not in (r.payload or {})
    ]
    published = [
        str((r.payload or {}).get("dataset_version_id"))
        for r in rows
        if r.kind == "dataset.published" and (r.payload or {}).get("dataset_version_id")
    ]
    products = [
        {
            "id": row.object_id,
            "kind": row.object_kind,
            "version": row.version,
            "sha256": row.payload["product"]["sha256"],
        }
        for row in latest.values()
        if row.status == "committed" and row.payload.get("product")
    ]
    return {
        "objects": listed,
        "core_objects": dict(core),
        "published_versions": published,
        "products": products,
    }


async def described_outputs(db: AsyncSession, rows: list[StudyRecord]) -> dict[str, Any]:
    """``outputs_of``, each published dataset version described as a Run names it."""
    outputs = outputs_of(rows)
    described = [await describe_version(db, v, "published") for v in outputs["published_versions"]]
    outputs["published_datasets"] = [d for d in described if d is not None]
    return outputs


async def metrics_of(
    db: AsyncSession, rows: list[StudyRecord], started: datetime, ended: datetime | None
) -> dict[str, Any]:
    """What a Run cost: its turns and how they ended, the tokens and credits the cost ledger
    booked for them by role, the model and tool time the turns reported, the tool calls and the
    ones that failed or were refused, and the wall time. The tutor's answers are not work of the
    Run and are left out."""
    rows = [r for r in rows if (r.payload or {}).get("role") != "tutor"]
    turns = [str(r.payload.get("turn_id")) for r in rows if r.kind == "turn.started"]
    paid = [*turns, *(str(t) for r in rows if r.kind == SURVEY_STARTED
                      for t in r.payload.get("turns") or [r.payload.get("turn_id")]),
            # a paper is booked under its own id, however many jobs wrote it
            *{str(r.payload["manuscript"]) for r in rows
              if r.kind == "writing.started" and r.payload.get("manuscript")}]  # fmt: skip
    ends = Counter(str(r.payload.get("status")) for r in rows if r.kind == "turn.finished")
    tools = Counter(str(r.payload.get("status")) for r in rows if r.kind == "tool.finished")
    # a turn that waited for an approval goes on in a new trace: each usage event times its own
    # part, so the parts are added
    timings = [r.payload.get("timing") or {} for r in rows if r.kind == "usage"]
    tokens: dict[str, dict[str, int]] = {}
    credits = 0.0
    if paid:
        booked = await db.execute(
            select(
                CostEntry.role,
                func.sum(CostEntry.input_tokens),
                func.sum(CostEntry.output_tokens),
                func.sum(CostEntry.credits),
            )
            .where(
                CostEntry.source == "workspace",
                CostEntry.source_id.in_([turn_key(t) for t in paid]),
            )
            .group_by(CostEntry.role)
        )
        for role, tokens_in, tokens_out, spent in booked.all():
            tokens[str(role)] = {"input": int(tokens_in or 0), "output": int(tokens_out or 0)}
            credits += float(spent or 0)
    started = as_utc(started)
    return {
        "turns": len(turns),
        "turn_ends": dict(ends),
        "tool_calls": sum(tools.values()),
        "tool_failures": tools.get("failed", 0),
        "tool_refusals": tools.get("refused", 0),
        "errors": tools.get("failed", 0) + ends.get("failed", 0),
        "tokens": tokens,
        "credits": round(credits, 4),
        "model_ms": sum(int(t.get("model_ms") or 0) for t in timings),
        "tool_ms": sum(int(t.get("tool_ms") or 0) for t in timings),
        "records": len(rows),
        "wall_seconds": None
        if ended is None
        else round((as_utc(ended) - started).total_seconds(), 1),
    }


async def requested_of(
    db: AsyncSession, workspace: Workspace, run: Run, rows: list[StudyRecord]
) -> list[dict[str, Any]]:
    """The work the researcher said they expect of this Run beside what code counted in it and
    the agent's reason for less; empty when they left the amounts to the agent."""
    values = (run.data.get("configuration") or {}).get("values") or {}
    if not configuration.asked(values):
        return []
    counted = kinds.kind_of(workspace.kind).counted
    reasons = {
        str(r.payload["setting"]): str(r.payload["reason"])
        for r in rows
        if r.kind == configuration.EXPLAINED
    }
    return configuration.requested(
        values, {} if counted is None else await counted(db, workspace), reasons
    )


async def ensure_finishable(
    app_state, db: AsyncSession, workspace: Workspace, run: Run, status: str = "completed"
) -> None:
    """Refuse a Run already finished, or one a turn works in. A turn a failure left marked
    ``running`` works in none, and a card that waits for an answer never keeps the person from
    stopping the study."""
    from management.workspace.turns import turns_of

    if run.finished is not None:
        raise APIError(409, "RUN_FINISHED", "This Run is finished; a correction is a new Run")
    sessions = await db.scalars(
        select(AgentSession).where(
            AgentSession.workspace_id == workspace.id,
            AgentSession.run_id == run.id,
            AgentSession.status.in_(BUSY),
            AgentSession.role != "tutor",  # a question to the tutor is not work of the Run
            AgentSession.design_id.is_(None),  # an older conversation about one plan: read only
        )
    )
    busy = BUSY if status == "completed" else ("running",)
    if any(turns_of(app_state).status_of(s) in busy for s in sessions):
        raise APIError(
            409, "RUN_BUSY",
            "The assistant works or waits for your answer in this Run: answer it or stop its turn, "
            "then finish the Run",
        )  # fmt: skip


class Outdated(Exception):
    """What was assessed before the Workspace's lock is no longer how its record stands."""


def until_current(make: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """``make`` assesses, then writes under the lock: made again from its start, its writes undone,
    each time what it assessed is ``Outdated``."""

    @wraps(make)
    async def again(*args: Any, **more: Any) -> Any:
        while True:
            try:
                return await make(*args, **more)
            except Outdated:
                continue

    return again


@dataclass(frozen=True)
class PreparedCompletion:
    """``publish`` returns True when what is handed on stands, made now or before this Run."""

    publish: Callable[..., Awaitable[bool | None]]
    dataset_id: UUID | None = None


async def put_down_questions(
    app_state, db, workspace: Workspace, run: Run, user_id, *, session_id: UUID | None = None
) -> int:
    """The Run ends over a card nobody answered: its turn ends with it, and the session is free. The
    record says the Run closed the card; the person declined nothing. ``session_id``: only that
    conversation's. How many were closed."""
    from management.workspace.turns import turns_of

    taken = 0
    for s in await db.scalars(
        select(AgentSession).where(
            AgentSession.workspace_id == workspace.id, AgentSession.role != "tutor",
            AgentSession.run_id == run.id, AgentSession.run_state.is_not(None),
            *([AgentSession.id == session_id] if session_id is not None else []),
        ).with_for_update()
    ):  # fmt: skip
        if turns_of(app_state).status_of(s) != "waiting_approval":
            continue
        # a message it had not read yet stays in the conversation
        db.add_all(
            AgentMemoryItem(session_id=str(s.id),
                            message_data=json.dumps({"role": "user", "content": text}))
            for text in json.loads(s.run_state).get("inbox") or []
        )  # fmt: skip
        s.status, s.run_state = "idle", None
        taken += 1
        await append_record(
            db, workspace.id, kind=TURN_FINISHED, actor_kind="platform", actor_user_id=user_id,
            payload={"v": VERSION, "type": TURN_FINISHED, "turn_id": s.turn_id,
                     "session_id": str(s.id), "role": s.role, "status": "cancelled",
                     "reason": "run_ended",
                     "summary": f"Run #{run.number:03d} ended, which closed the open card."},
        )  # fmt: skip
    await db.flush()
    return taken


async def finish_run(
    app_state,
    db: AsyncSession,
    workspace: Workspace,
    run_id: str,
    *,
    status: str,
    reason: str | None,
    actor_user_id: UUID | None,
    data_revision: int | None = None,
    handoff: bool = False,
) -> Run:
    """End the open Run ``run_id`` with ``status``: its outputs and metrics are computed from
    its records and frozen with it. Refused while a turn of the Workspace is part of it
    (``ensure_finishable``), and for a Run already finished: history is not rewritten."""
    if status not in ENDS:
        raise APIError(422, "INVALID_STATUS", f"A Run ends as one of: {', '.join(ENDS)}")
    run = await run_of(db, workspace.id, run_id)
    await ensure_finishable(app_state, db, workspace, run, status)
    if status != "completed":
        await put_down_questions(app_state, db, workspace, run, actor_user_id)
    rows = await _records_between(db, workspace.id, run.id, run.start_seq, None)
    finished_at = datetime.now(UTC)
    inputs, _ = await _inputs(db, workspace)
    data = {
        "status": status,
        **({"handoff": True} if handoff else {}),
        **({"data_revision": data_revision} if data_revision is not None else {}),
        "reason": (reason or "").strip() or None,
        "datasets": (run.data.get("datasets") or [])
        if workspace.kind == "data" and (run.data.get("plan") or {}).get("fresh_data")
        else await datasets_of(db, workspace, inputs),
        "outputs": await described_outputs(db, rows),
        "metrics": await metrics_of(db, rows, run.started.created_at, finished_at),
        "requested": await requested_of(db, workspace, run, rows),
    }
    title = run.data.get("title")
    run.finished = await append_record(
        db,
        workspace.id,
        kind=FINISHED,
        payload={"summary": f"Run #{run.number:03d} ({title}) {status}.",
                 "data": data},
        actor_kind="user",
        actor_user_id=actor_user_id,
        object_id=run.id,
        object_kind=RUN,
        version=2,
        status=status,
    )  # fmt: skip
    await refresh_status(db, workspace)
    from management.workspace.attention import drop_notice

    await drop_notice(db, run.id)
    starter = run.started.actor_user_id
    studied = workspace.kind == "execution" and status == "completed"
    if starter is not None and starter != actor_user_id:
        await notify_project_members(
            db,
            workspace.project_id,
            "run_finished",
            actor_user_id=actor_user_id,
            only_user_id=starter,
            # a manager hears of the finished study below
            roles=(ProjectRole.RESEARCHER,) if studied else None,
            note=f"{status}: {title}",
            workspace_id=workspace.id,
            subject_id=run.id,
        )
    if studied:
        # the last stage is done: whoever decides what the project does next hears of it
        await notify_project_members(
            db,
            workspace.project_id,
            "study_finished",
            actor_user_id=actor_user_id,
            roles=(ProjectRole.MANAGER,),
            exclude_user_id=actor_user_id,
            note=title,
            workspace_id=workspace.id,
            subject_id=run.id,
        )
    return run


def goal_review(rows: list[StudyRecord]) -> dict[str, Any] | None:
    """Only a completed assistant turn can leave a goal decision for the researcher."""
    end = next(
        (
            r
            for r in reversed(rows)
            if r.kind in ("turn.started", "turn.finished") and r.payload.get("role") == "assistant"
        ),
        None,
    )
    if end is None or end.kind != "turn.finished" or end.payload.get("status") != "done":
        return None
    last_reply = None
    for row in reversed(rows):
        if row.kind in ("run.goal_updated", "phase.entered", "run.finished"):
            break
        if row.kind == "data.goal_review":
            return {
                "seq": row.seq,
                "reason": row.payload["reason"],
                "suggestion": row.payload["suggestion"],
            }
        if row.kind == "turn.started" and row.payload.get("role") == "assistant":
            break
        if (
            row.kind == "message.done"
            and row.payload.get("role") == "assistant"
            and row.payload.get("turn_id") == end.payload.get("turn_id")
            and not last_reply
        ):
            last_reply = row
    # Older turns had no structured review. Only offer a choice for an explicit
    # replacement request alongside a conflicting dataset. Never act on prose.
    if last_reply:
        text = str(last_reply.payload.get("text", "")).lower()
        if (
            "dataset" in text
            and "upload or connect" in text
            and any(x in text for x in ("still contains", "do not match", "remains blocked"))
        ):
            why = "The selected dataset does not match the research goal."
            return {"seq": last_reply.seq, "reason": why, "suggestion": None}
    return None


async def detail(
    db: AsyncSession, workspace: Workspace, run_id: str, *, after: int = 0, limit: int = PAGE
) -> dict[str, Any]:
    """A Run with its records, ``limit`` at a time after the record ``after``; an open Run's
    outputs and metrics are computed as they stand."""
    run = await run_of(db, workspace.id, run_id)
    rows = await _records_between(db, workspace.id, run.id, run.start_seq, run.end_seq)
    item = run.item()
    if run.finished is None:
        if workspace.kind == "data":
            item["goal_review"] = goal_review(rows)
        item["outputs"] = await described_outputs(db, rows)
        item["metrics"] = await metrics_of(db, rows, run.started.created_at, None)
        item["requested"] = await requested_of(db, workspace, run, rows)
    page = [r for r in rows if r.seq > after][: max(1, min(limit, PAGE))]
    return {
        **item,
        "workspace": {"id": str(workspace.id), "kind": workspace.kind, "name": workspace.name},
        "records": [record_item(r) for r in page],
        "next_after": page[-1].seq if len(page) == min(limit, PAGE) else None,
    }


def whole_title(title: Any, texts: Iterable[str]) -> Any:
    """A title stored cut ("Adding sleep to…") as the text it was cut from, when that is among
    ``texts``."""
    if not isinstance(title, str) or not title.endswith(("…", "...")):
        return title
    start = title.rstrip("….").rstrip()
    return next((t for t in texts if len(start) >= 20 and t.startswith(start)), title)


async def project_history(db: AsyncSession, project_id: UUID) -> list[dict[str, Any]]:
    """Every Run of every Workspace of the project, the latest first."""
    workspaces = {
        w.id: w
        for w in await db.scalars(
            select(Workspace)
            .where(Workspace.project_id == project_id)
            .order_by(Workspace.created_at, Workspace.id)
        )
    }
    # Run numbers count per Workspace, so only the first of each stage may name a Run by number.
    primary: dict[str, UUID] = {}
    for w in workspaces.values():
        primary.setdefault(w.kind, w.id)
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.study_id == project_id, StudyRecord.object_kind == RUN)
        .execution_options(include_all_runs=True)
        .order_by(StudyRecord.seq.asc())
    )
    by_workspace: dict[UUID, list[StudyRecord]] = {}
    for row in rows:
        by_workspace.setdefault(row.workspace_id, []).append(row)
    items = []
    for workspace_id, own in by_workspace.items():
        w = workspaces.get(workspace_id)
        for run in _runs_of(own):
            items.append(
                {**run.item(), "workspace": {"id": str(workspace_id),
                                             "kind": None if w is None else w.kind,
                                             "name": None if w is None else w.name,
                                             "primary": w is not None
                                             and primary[w.kind] == workspace_id}}
            )  # fmt: skip
    if any(str(i.get("title") or "").endswith(("…", "...")) for i in items):
        # runs of a design were once named by the first words of its hypothesis
        question = StudyRecord.payload["data"]["question"]["text"].as_string()
        texts = [
            t
            for t in await db.scalars(
                select(question)
                .where(
                    StudyRecord.study_id == project_id,
                    StudyRecord.object_kind == "design.protocol",
                    question.is_not(None),
                )
                .distinct()
                .execution_options(include_all_runs=True)
            )
            if t
        ]
        items = [{**i, "title": whole_title(i.get("title"), texts)} for i in items]
    return sorted(items, key=lambda i: i["started_at"], reverse=True)


def summary(item: dict[str, Any]) -> dict[str, Any]:
    """A Run as a list shows it: what it read and what it made, without its environment and
    metrics (``detail`` has them)."""
    outputs = item.get("outputs") or {}
    return {
        **{
            k: item.get(k)
            for k in (
                "id",
                "number",
                "title",
                "status",
                "trigger",
                "started_at",
                "finished_at",
                "reason",
            )
        },  # fmt: skip
        "reads": [
            {k: d.get(k) for k in ("dataset_name", "kind", "number", "role", "version_id")}
            for d in item.get("datasets") or []
        ],
        "made": [
            {k: d.get(k) for k in ("dataset_name", "kind", "number", "version_id")}
            for d in outputs.get("published_datasets") or []
        ],
        "objects_made": len(outputs.get("objects") or []),
        "until": (item.get("plan") or {}).get("until"),
    }


async def modules(db: AsyncSession, project_id: UUID) -> list[dict[str, Any]]:
    """The project by module: each module with its Workspaces (research lines), each with how
    many Runs it has, its open Run and its latest Runs (``summary``, the latest first)."""
    history = await project_history(db, project_id)
    by_workspace: dict[str, list[dict[str, Any]]] = {}
    for item in history:
        by_workspace.setdefault(item["workspace"]["id"], []).append(item)
    workspaces = await db.scalars(
        select(Workspace).where(Workspace.project_id == project_id).order_by(Workspace.name)
    )
    lines: dict[str, list[dict[str, Any]]] = {kind: [] for kind in MAKING}
    for w in workspaces:
        own = by_workspace.get(str(w.id), [])
        active = [r for r in own if r["status"] == "running"]
        open_run = active[0] if len(active) == 1 else None
        lines.setdefault(w.kind, []).append(
            {
                "workspace": {"id": str(w.id), "kind": w.kind, "name": w.name},
                "runs": len(own),
                "open_run": None if open_run is None else summary(open_run),
                "open_runs": [summary(run) for run in active],
                "latest": [summary(r) for r in own[:5]],
            }
        )
    return [{"kind": kind, "lines": found} for kind, found in lines.items()]
