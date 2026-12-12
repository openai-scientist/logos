"""The independent critic of a data Workspace, run by code at the verification: two runs of the
SDK on the critic's own model, each a fresh ``Runner`` run with its own input and its own sandbox.

1. **Blind analysis.** The critic gets the brief (``brief``: what the assistant started from) and
   tools that read only what the library and the researcher made: the columns, the library's
   findings, the documents; and its own sandbox, with the seal's rule on the outcome. No finding
   of the agent, no step, no recipe, no run and no text of the assistant: the tools are chosen
   so, and the runtime's blind guardrail refuses any result that holds them anyway. Each finding
   it notes cites its own runs or the library's findings; a number of its text they do not give is
   flagged. The analysis is committed as a ``critic.blind_analysis`` object (with its sha256)
   before anything of the assistant is read; it is never changed afterwards.
2. **Comparison.** A second run reads the assistant's work too and records each difference with the
   evidence of both sides. Code then judges each one: a side with no evidence refuses it (a problem
   the assistant missed needs none of its; a step of the recipe is the assistant's evidence; a
   number the evidence does not give is only flagged); each run it cites is replayed and must give
   the same output again. Both sides reproduced: a real difference of treatment, a limitation of
   the label until the researcher decides. One side not reproduced: kept, saying whose evidence did
   not hold. Nobody is right by default: nothing the critic proposes is applied (its steps wait for
   the researcher, ``proposed_by = agent:critic``) and only a reproduced difference lowers the
   label.

Both objects are based on the data version and the recipe's revision, so a new revision marks them
stale (``objects``) and the verification is not done again until the critique runs again. With no
critic model, or the assistant's own, the critique is recorded as "not independently critiqued" (a
limitation) and the verification may be done without it. Every run of the critic is a ``Run`` and
every read of the outcome a ``Look`` of the Workspace, labelled ``critic:<model>``; its turns are
traced and booked in the cost ledger like any turn.

``app.state.workspace_replay`` (tests) replaces the replay: a callable taking the run (its
command, tables, statuses and output) and returning the output the replay disclosed, or None."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID, uuid4

from agents.sandbox import Manifest
from agents.sandbox.entries import File
from logos_agent import (
    CellDisclosure,
    Mode,
    Refused,
    Result,
    Role,
    Runtime,
    ToolSpec,
    tool,
)
from logos_agent.events import NOT_INDEPENDENT
from logos_agent.sandbox import judge
from logos_data.objects import (
    Column,
    Constraint,
    DatasetVersion,
    Document,
    Finding,
    Limitation,
    Look,
    Verification,
    digest,
)
from logos_data.review import ReviewFinding, Severity
from logos_data.review import open_blockers as unmet_findings
from logos_dataset.numbers import unknown
from logos_dataset.seal import SealGate
from sqlalchemy import func, select

from management.core.errors import APIError
from management.workspace import objects
from management.workspace.ask import RESOLVED
from management.workspace.data import sandbox as data_sandbox_module
from management.workspace.data import service
from management.workspace.data.brief import brief, brief_text
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.lifecycle import opening, recipe_id, seal_suggestion
from management.workspace.data.store import WorkspaceRecord
from management.workspace.data.tools import data_toolkit
from management.workspace.evidence import (  # noqa: F401 (the critic's records, kept here too)
    ANSWER_CHECK_FAILED,
    ANSWER_CHECKED,
    ANSWER_CHECKING,
    ANSWER_CONTRADICTION,
    ANSWER_UNCHECKED,
)
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import (
    Actor,
    append_record,
    core_id,
    object_id,
    study_reads,
    study_writes,
)
from management.workspace.skill_context import skill_source
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    check_api,
    critic_for,
    independent_critic,
    model_name,
    settings_for,
)

logger = logging.getLogger("management.workspace.data")

BLIND = "critic.blind_analysis"
CRITIQUE = "critic.critique"
BY = "agent:critic"
KINDS = ("missed", "step", "conclusion")
OPEN, UNREPRODUCED, REJECTED = "open", "unreproduced", "rejected"
SIDES = {"critic": "critic", "assistant": "assistant"}

BLIND_INSTRUCTIONS = (
    "You are an independent analyst of a research dataset, on another model than the assistant "
    "who prepared it; you have not seen its work and you will not until your analysis is locked. "
    "From the brief and your tools only, find the problems of this data and the treatment you "
    "think reasonable. Read the source documents first (critic_documents, "
    "critic_read_document): what they define is no open question. Investigate with code in "
    "your sandbox. Note each problem with "
    "critic_note, citing your run ids or the library's finding ids as evidence; write only "
    "numbers they give. You change no data and decide nothing. Answer in the researcher's "
    "language."
)
COMPARE_INSTRUCTIONS = (
    "You are the independent critic of a research dataset. Your blind analysis is locked; now "
    "read the assistant's work (critic_assistant_work) and compare. Record each difference with "
    "critic_disagree: a problem the assistant missed, a step you disagree with, or a conclusion "
    "that changes with the treatment, citing your run or finding ids and the assistant's step, "
    "finding or run ids (a problem it missed needs none of its ids). A difference without the "
    "evidence it needs is rejected; every cited run is replayed. Before you call a code, a unit "
    "or a column's meaning an open question, read the source documents (critic_documents, "
    "critic_read_document). You may propose a step (data_propose_step); the researcher reviews "
    "it. Do not assume you are right. Answer in the researcher's language."
)


# ---- the state of the critique ------------------------------------------------------------------


@dataclass
class Critics:
    """The critiques running in this process, by Workspace."""

    tasks: dict[UUID, asyncio.Task] = field(default_factory=dict)
    #: the last critique of a Workspace that ended in an error, with its kind, until a new one
    #: starts: its state reads ``failed`` and a verification starts it again
    failed: dict[UUID, str] = field(default_factory=dict)
    #: how many critiques of a Workspace failed one after another
    failures: dict[UUID, int] = field(default_factory=dict)

    def running(self, workspace_id: UUID) -> bool:
        return workspace_id in self.tasks

    def start(
        self,
        app_state,
        workspace_id: UUID,
        user_id: UUID,
        *,
        after: Awaitable[Any] | None = None,
        only_if_needed: bool = False,
    ) -> bool:
        """Start the critique in the background (after ``after``, a job it must follow); False
        when one is already running. ``only_if_needed``: skip it when a current one exists."""
        if self.running(workspace_id):
            return False
        self.failed.pop(workspace_id, None)

        async def go() -> None:
            from management.workspace import final_review

            if after is not None:
                await asyncio.gather(after, return_exceptions=True)
            if only_if_needed:
                async with study_reads(app_state, workspace_id) as db:
                    if not await final_review.rounds_available(app_state, db, workspace_id):
                        return
                    workspace = await db.get(Workspace, workspace_id)
                    found = await latest(db, workspace)
                # a newer revision marks the critique stale: one still done or not independent
                # is of the current revision, and stands while its data version is the current one
                if found is not None and found["state"] in ("done", "not_independent"):
                    version = await jobs_of(app_state).run(
                        app_state, workspace_id, _version_id, Actor("agent", user_id, BY)
                    )
                    if found["dataset_version"] == version:
                        return
            await critique(app_state, workspace_id, user_id)

        task = asyncio.create_task(go())
        self.tasks[workspace_id] = task
        # the data jobs' settle waits for it too, so a test or a shutdown sees it end
        jobs = jobs_of(app_state)
        key = f"critique:{workspace_id}"
        jobs.tasks[key] = task

        def done(t: asyncio.Task) -> None:
            self.tasks.pop(workspace_id, None)
            jobs.tasks.pop(key, None)
            if t.cancelled():
                return
            if t.exception() is None:
                self.failures.pop(workspace_id, None)
                return
            self.failed[workspace_id] = type(t.exception()).__name__
            self.failures[workspace_id] = self.failures.get(workspace_id, 0) + 1
            logger.warning("critique failed: %s", type(t.exception()).__name__)

        task.add_done_callback(done)
        return True

    async def settle(self) -> None:
        while self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)


def critics_of(app_state) -> Critics:
    critics = getattr(app_state, "workspace_critics", None)
    if critics is None:
        critics = app_state.workspace_critics = Critics()
    return critics


def _version_id(record: WorkspaceRecord) -> str | None:
    versions = list(record.items(DatasetVersion))
    return versions[-1].id if versions else None


async def _rows(db, workspace_id: UUID, kind: str) -> list[StudyRecord]:
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == kind)
            .order_by(StudyRecord.seq.asc())
        )
    )


async def latest(db, workspace: Workspace) -> dict[str, Any] | None:
    """The latest critique of the Workspace: its object, version, data, and its state ("done",
    "not_independent", "stale" once a newer revision marked it so), with the limitations it puts
    on the label (each reproduced difference not yet decided; "not independently critiqued")."""
    rows = [r for r in await _rows(db, workspace.id, CRITIQUE) if r.kind.startswith("object.")]
    created = [r for r in rows if r.kind != "object.stale" and r.status in objects.OFFICIAL]
    if not created:
        return None
    row = created[-1]  # the newest critique, at its newest version
    data = row.payload["data"]
    stale = any(r.kind == "object.stale" and r.object_id == row.object_id for r in rows)
    state = "stale" if stale else data["state"]
    return {
        "object_id": row.object_id,
        "version": row.version,
        "state": state,
        "dataset_version": data.get("dataset_version"),
        "limitations": limitations(data),
        "critique": data,
    }


def limitations(data: dict[str, Any]) -> list[str]:
    if data["state"] == "not_independent":
        return [NOT_INDEPENDENT]
    return [
        f"critique: {d['text']} (both sides reproduced; waiting for your decision)"
        + (
            f" [numbers not in the evidence: {', '.join(d['unsourced_numbers'])}]"
            if d.get("unsourced_numbers")
            else ""
        )
        for d in data.get("disagreements", [])
        if d["status"] == OPEN and not d.get("resolved")
    ]


def open_blockers(
    review: dict[str, Any] | None,
    purpose: str,
    *,
    include_stale: bool = False,
) -> list[dict[str, Any]]:
    if not review:
        return []
    report = review.get("critique") or {}
    if report.get("state") != "done" or (not include_stale and review["state"] != "done"):
        return []
    return unmet_findings(
        ReviewFinding(
            index=index,
            severity=item.get("severity", "medium"),
            purpose=purpose,
            text=item["text"],
            evidence=item["critic_evidence"],
            clear_when=item.get("clear_when", ""),
            blocking=purpose in item.get("blocking_purposes", []) and bool(item.get("clear_when")),
            resolved=(item.get("resolved") or {}).get("choice")
            in {"assistant", "neither", "fixed"},
            rechecked=bool(item.get("resolved")),
        )
        for index, item in enumerate(report.get("disagreements", []))
        if item["status"] == OPEN
    )


async def state_of(app_state, workspace: Workspace) -> dict[str, Any] | None:
    """What ``progress`` needs: the state (``running`` while one runs) and the limitations."""
    async with study_reads(app_state, workspace.id) as db:
        found = await latest(db, workspace)
    critics = critics_of(app_state)
    if critics.running(workspace.id):
        return {"state": "running", "dataset_version": None, "limitations": []}
    if workspace.id in critics.failed:
        return {
            # failed again after a new start: the study goes on, and its label says so
            "state": "failed" if critics.failures.get(workspace.id, 1) < 2 else "unavailable",
            "dataset_version": None,
            "limitations": [f"the critique failed ({critics.failed[workspace.id]})"],
        }
    return found


# ---- the critique -------------------------------------------------------------------------------


@dataclass
class _Work:
    """What the critic wrote in one critique, kept until code checks and records it."""

    notes: list[dict[str, Any]] = field(default_factory=list)
    differences: list[dict[str, Any]] = field(default_factory=list)


async def _refs(app_state, workspace_id: UUID, version: str | None) -> list[dict[str, Any]]:
    """The data version and the recipe's revision the critique rests on."""
    refs = []
    if version is not None:
        refs.append(objects.ref("data.datasetversion", object_id(version, workspace_id), 1))
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        recipe = await recipe_id(db, workspace.id)
        if recipe is not None:
            number = await objects.latest_version(db, workspace.project_id, recipe)
            refs.append(objects.ref("recipe", recipe, number))
    return refs


async def _create(context: WorkspaceContext, kind: str, data, based_on) -> dict:
    made = await context.create_object(object_kind=kind, data=data, based_on=based_on)
    if kind == CRITIQUE:
        await _stale_if_behind(context.app_state, context.workspace_id, based_on)
    return made


async def _stale_if_behind(app_state, workspace_id: UUID, based_on) -> None:
    """A critique resting on a revision or a data version replaced while it ran (by anyone but
    the critic's own proposals) is marked stale at once, by the Study Record's own mechanism
    (``object.stale``): nothing compares later."""
    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        recipe = await recipe_id(db, workspace.id)
        newest = await db.scalar(
            select(StudyRecord.object_id)
            .where(
                StudyRecord.workspace_id == workspace.id,
                StudyRecord.object_kind == "data.datasetversion",
            )
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )
        for b in based_on:
            cause = None
            if b.get("kind") == "recipe" and recipe is not None:
                number = await objects.latest_version(db, workspace.project_id, recipe)
                later = await db.scalars(
                    select(StudyRecord).where(
                        StudyRecord.workspace_id == workspace.id,
                        StudyRecord.object_id == recipe,
                        StudyRecord.kind == "object.committed",
                        StudyRecord.version > b["version"],
                    )
                )
                # the critic's own proposals make a newer revision: that is what it saw
                if not all(_critic_row(r) for r in later):
                    cause = objects.ref("recipe", recipe, number)
            elif b.get("kind") == "data.datasetversion" and newest not in (None, b["id"]):
                cause = objects.ref("data.datasetversion", newest, 1)
            if cause is not None:
                await objects._mark_stale(
                    db, workspace.project_id, [(b["id"], b["version"])], cause
                )


async def critique(app_state, workspace_id: UUID, user_id: UUID) -> dict[str, Any]:
    from management.workspace import final_review

    return await final_review.review(
        app_state, workspace_id, user_id, lambda: _critique(app_state, workspace_id, user_id)
    )


async def _critique(app_state, workspace_id: UUID, user_id: UUID) -> dict[str, Any]:
    """Run the critique of the Workspace now and record it; returns the critique's data."""
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        study_id = workspace.project_id
    await check_api(app_state, Role.CRITIC)
    critic, name, reason = independent_critic(app_state)
    context = WorkspaceContext(
        app_state=app_state,
        workspace_id=workspace_id,
        study_id=study_id,
        kind="data",
        user_id=user_id,
        role=str(Role.CRITIC),
        model=name or "none",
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
        }
        await _create(context, CRITIQUE, data, based_on)
        return data

    since = await _last_seq(app_state, workspace_id)
    skills = await _platform_skills(app_state, workspace_id, actor)
    given = await brief(app_state, workspace_id, actor)
    work = _Work()

    # 1. the blind analysis: its own run, its own sandbox, only what the library and the
    #    researcher made, and the blind guardrail on every result
    blind_box = await data_sandbox_module.data_sandbox(context)
    reading = _reading_tools(context, actor)
    runtime = _runtime(
        critic,
        context,
        [*reading, _note_tool(context, actor, work, since), *_box_tools(blind_box, context)],
        BLIND_INSTRUCTIONS,
        blind_box,
        blind=True,
        skills=skills,
    )
    blind_out = await runtime.run(brief_text(given))
    content = {
        "model": name,
        "dataset_version": version,
        "brief": given,
        "findings": work.notes,
        "text": blind_out.output,
    }
    blind_ref = await _create(context, BLIND, {**content, "sha256": digest(content)}, based_on)

    # 2. the comparison: a new run, which may now read the assistant's work
    box = await data_sandbox_module.data_sandbox(context)
    propose = next(t for t in data_toolkit(context) if t.name == "data_propose_step")
    runtime = _runtime(
        critic,
        context,
        [
            *reading,
            _assistant_tool(context, actor),
            _disagree_tool(work),
            propose,
            *_box_tools(box, context),
        ],
        COMPARE_INSTRUCTIONS,
        box,
        blind=False,
        skills=skills,
    )
    locked = json.dumps(
        {"blind_analysis": blind_ref["id"], "sha256": digest(content), "findings": work.notes},
        ensure_ascii=False,
    )
    compared = await runtime.run(f"Your independent analysis is locked:\n{locked}")

    judged = await _judge(app_state, context, actor, work.differences)
    counts = await _counts(app_state, workspace_id, since)
    data = {
        "state": "done" if blind_out.status == compared.status == "done" else "failed",
        "model": name,
        "dataset_version": version,
        "blind_analysis": blind_ref,
        "findings": work.notes,
        "disagreements": judged,
        "text": compared.output,
        **counts,
    }
    await _create(context, CRITIQUE, data, [blind_ref, *based_on])
    return data


def _runtime(model, context, tools, instructions, box, *, blind: bool, skills=None) -> Runtime:
    """The critic's run. ``skills``: the platform's Skills only (``_platform_skills``)."""
    if box.available:
        instructions = f"{instructions}\n\n{data_sandbox_module.INSTRUCTIONS}"
    return Runtime(
        model=model,
        tools=tools,
        instructions=instructions,
        sandbox=box.sandbox() if box.available else None,
        record=StudyRecordPort(context),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
        role=Role.CRITIC,
        blind=blind,
        skills=skills,
        name="critic",
        model_settings=settings_for(context.app_state, Role.CRITIC),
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
    """What the library and the researcher made: the same in both runs."""

    def oid(core: str) -> str:
        return object_id(core, context.workspace_id)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the column profile")
    async def critic_columns() -> Result:
        """Each column of the data version: its storage type, missing and distinct counts. The
        counts of the outcomes (every column declared one) are a look at them: only on the
        exploration rows after the seal (or on every row when the purpose needs no seal), each
        read a recorded ``Look``."""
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
                oid(f.id): {"n": int(f.counts.get("n", 0) or 0), "label": f.check,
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

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read document {sha256}")
    async def critic_read_document(sha256: str) -> Result:
        """The whole text of one source document, by its sha256."""
        docs = await _work_on(context, actor, lambda r: list(r.items(Document)))
        doc = next((d for d in docs if d.sha256 == sha256), None)
        if doc is None:
            raise Refused("no document has this sha256")
        return Result({"text": doc.text}, words=["text", doc.text])

    return critic_read_document


def _evidence(record: WorkspaceRecord, runs, ids: list[str], sides: tuple[str, ...]):
    """The cited objects of ``sides`` (critic, assistant, library) with their numbers; None
    when one is no such object. A step of the recipe is the assistant's: the step is what it
    did, the evidence of the side a difference about that step disputes."""
    work = service.cleaning(record)
    findings = {f.id: f for f in work.findings()}
    steps = {s.id: s for s in work.steps()}
    found = []
    for given in ids:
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
        finding = findings.get(core_id(given))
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
            raise Refused("cite your own run ids or the library's finding ids as evidence")
        wrong = unknown(f"{reason} {treatment}", _numbers(found))
        work.notes.append(
            {"name": name, "columns": columns, "evidence": [x["id"] for x in found],
             "reason": reason, "treatment": treatment,
             **({"unsourced_numbers": wrong} if wrong else {})}
        )  # fmt: skip
        return Result({"noted": {"n": len(work.notes)}})

    return critic_note


def _assistant_tool(context, actor) -> ToolSpec:
    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read the assistant's work"
    )
    async def critic_assistant_work() -> Result:
        """The assistant's work, after your analysis is locked: its findings (added or
        rejected), its steps (with their state and every column they change), the constraints it
        hands on (a column not known before the outcome is forbidden), the limitations it
        carries (an unknown unit among them), its runs, the looks at the outcome and the latest
        verification label."""
        runs = await _runs(context.app_state, context.workspace_id)

        def read(record: WorkspaceRecord) -> dict[str, Any]:
            work = service.cleaning(record)
            findings = {
                object_id(f.id, context.workspace_id): {"n": 1, "label": f.check,
                                                        "group": f"{f.kind}: {f.status}",
                                                        "column": ", ".join(f.columns)}
                # the assistant's own findings and the library's it classified or rejected
                for f in work.findings()
                if f.source != "library" or f.status != "unknown" or f.reason
            }  # fmt: skip
            steps = {
                s.id: {"n": 1, "label": s.kind, "group": s.state, "column": ", ".join(s.columns)}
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


def _disagree_tool(work: _Work) -> ToolSpec:
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["recorded"],
        title="Record a difference ({kind})",
    )
    async def critic_disagree(
        kind: Literal["missed", "step", "conclusion"],
        text: str,
        critic_evidence: list[str],
        assistant_evidence: list[str],
        severity: Severity = "medium",
        blocking_purposes: list[
            Literal["explore", "predict_or_test", "describe", "prepare_for_others"]
        ]
        | None = None,
        clear_when: str = "",
    ) -> Result:
        """Record a difference: a problem the assistant missed, a step you disagree with, or a
        conclusion that changes with the treatment; cite your run or finding ids, and the
        assistant's step, finding or run ids (none for a problem it missed). Rate the impact.
        List only purposes that cannot be met with this issue present. For a blocker, specify
        exactly what a researcher must change or demonstrate to clear it."""
        work.differences.append(
            {"kind": kind, "text": text, "critic_evidence": list(critic_evidence),
             "assistant_evidence": list(assistant_evidence), "severity": severity,
             "blocking_purposes": list(blocking_purposes or []) if clear_when.strip() else [],
             "clear_when": clear_when.strip()}
        )  # fmt: skip
        return Result({"recorded": {"n": len(work.differences)}})

    return critic_disagree


# ---- judging the differences --------------------------------------------------------------------


async def _judge(app_state, context, actor, differences) -> list[dict[str, Any]]:
    """Each difference with its status: ``rejected`` (no evidence of a side, though a problem
    the assistant missed needs none of its, or an id that is no such object), ``unreproduced`` (a
    side's runs did not give their output again) or ``open`` (both sides reproduced: the
    researcher decides). A number the evidence does not give is flagged."""
    runs = await _runs(app_state, context.workspace_id)
    out = []
    for given in differences:
        critic = await _work_on(
            context, actor,
            lambda r, g=given: _evidence(r, runs, g["critic_evidence"], ("critic", "library")),
        )  # fmt: skip
        assistant = await _work_on(
            context, actor,
            lambda r, g=given: _evidence(r, runs, g["assistant_evidence"],
                                         ("assistant", "library")),
        )  # fmt: skip
        judged = {**given}
        # a problem the assistant missed has nothing of theirs to cite; an id that is no such
        # object still refuses the difference
        missing = [
            s
            for s, found in (("critic", critic), ("assistant", assistant))
            if found is None or (not found and not (s == "assistant" and given["kind"] == "missed"))
        ]
        if missing:
            judged.update(
                status=REJECTED,
                reason="no evidence from the " + ", ".join(SIDES[s] for s in missing),
            )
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
        judged["replays"] = replays
        if unreproduced:
            judged.update(
                status=UNREPRODUCED,
                unreproduced=unreproduced,
                reason="; ".join(
                    f"the {SIDES[s]}'s evidence did not reproduce" for s in unreproduced
                ),
            )
        else:
            judged.update(status=OPEN, reason="both sides reproduced: you decide")
        out.append(judged)
    return out


async def _settled(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def replay(app_state, context, actor, run: dict[str, Any]) -> str:
    """Run a recorded run again on the same tables: ``reproduced`` when it ends ok with the same
    disclosed output, ``differs`` when not, ``unavailable`` with no sandbox."""
    if run.get("execution_status") != "succeeded" or run.get("output_status") == "withheld":
        return "differs"
    hook = getattr(app_state, "workspace_replay", None)
    if hook is not None:
        output = await _settled(hook(run))
    else:
        output = await _replay_in_sandbox(app_state, context, actor, run)
        if output == "unavailable":
            return "unavailable"
    if output is None:
        return "differs"
    return "reproduced" if digest(output) == run.get("output_sha256") else "differs"


async def _replay_in_sandbox(app_state, context, actor, run: dict[str, Any]) -> Any:
    """The SDK's sandbox, started with the tables the run held (by their sha256): the outcome's
    rows are read through the seal's gate again, a new ``Look``."""
    found = data_sandbox_module.client_and_options(app_state)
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
            gate.exploration("critic_replay", work.protected).to_csv(buffer, index=False)
            files[data_sandbox_module.EXPLORATION] = buffer.getvalue()
        return files

    files = await _work_on(context, actor, read)
    if any(digest_bytes(files.get(n, b"")) != sha for n, sha in tables.items()):
        return None  # the tables are not the ones it ran on
    client, options = found
    session = await client.create(
        manifest=Manifest(entries={n: File(content=d) for n, d in files.items()}), options=options
    )
    try:
        async with session:
            done = await session.exec(run["command"], timeout=300)
    finally:
        await client.delete(session)
    text = f"Process exited with code {done.exit_code}\nOutput:\n" + done.stdout.decode(
        "utf-8", "replace"
    )
    columns = await _work_on(context, actor, lambda r: data_sandbox_module.features(r)["columns"])
    shown = judge(text, run["command"], data_sandbox_module.disclosure(), frozenset(columns))
    usable = shown.execution_status == "succeeded" and shown.output_status != "withheld"
    return shown.output if usable else None


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---- the researcher's decision ------------------------------------------------------------------


async def resolve(
    app_state,
    workspace: Workspace,
    user_id: UUID,
    index: int,
    choice: str,
    reason: str,
    *,
    evidence: list[str] | None = None,
    expected: tuple[str, int] | None = None,
) -> dict[str, Any]:
    """The researcher decides an open difference: a new version of the critique says so, and the
    difference leaves the label."""
    async with study_writes(app_state, workspace.id) as db:
        found = await latest(db, workspace)
        if found is None or found["critique"]["state"] != "done":
            raise APIError(409, "NO_CRITIQUE", "There is no current critique to decide on")
        if expected is not None and expected != (found["object_id"], found["version"]):
            raise APIError(
                409, "REVIEW_MOVED", "Read the current review before recording a recheck"
            )
        data = found["critique"]
        items = data.get("disagreements", [])
        if not 0 <= index < len(items) or items[index]["status"] != OPEN:
            raise APIError(404, "NOT_FOUND", "No open difference has this number")
        if (items[index].get("resolved") or {}).get("choice") not in (None, "critic"):
            raise APIError(409, "ALREADY_DECIDED", "This difference is already decided")
        row = await objects.creation(db, workspace.project_id, found["object_id"], found["version"])
        items = [dict(d) for d in items]
        items[index]["resolved"] = {
            "choice": choice,
            "reason": reason,
            "by": str(user_id),
            **({"evidence": evidence} if evidence else {}),
        }
        made = await objects.create_object(
            db,
            workspace,
            object_kind=CRITIQUE,
            data={**data, "disagreements": items},
            status="committed",
            actor_kind="user",
            actor_user_id=user_id,
            based_on=row.based_on,
            object_id=found["object_id"],
            summary=f"You decided difference {index + 1} of the critique.",
        )
        return {**made.payload["data"], "version": made.version}


# ---- the researcher's answer, checked -----------------------------------------------------------

ANSWER_ENDS = (ANSWER_CHECKED, ANSWER_CONTRADICTION, ANSWER_CHECK_FAILED)
ANSWER_INSTRUCTIONS = (
    "You are the independent critic of a research dataset, on another model than the assistant. "
    "The researcher answered a question of fact about the data. Check the answer against the "
    "source documents (critic_documents, critic_read_document) and the library's findings and "
    "columns. When they contradict it, report it once with critic_report_contradiction: what "
    "contradicts the answer and the evidence (a library finding id, or a document's sha256 with a "
    "word-for-word quote). When nothing contradicts it, say so in one sentence. You never change "
    "the answer."
)


def _plain(text: str) -> str:
    return " ".join(str(text).split()).casefold()


async def check_answer(
    context: WorkspaceContext,
    *,
    question: str,
    answer: str,
    seen: str,
    check_id: str | None = None,
) -> dict[str, Any] | None:
    """The independent critic checks the researcher's answer of fact against the documents and
    the data. A contradiction it reports with evidence that holds (a library finding of this
    Workspace, a quote found word for word in a document) is recorded (``critic.answer_
    contradiction``) and returned: ``text``, ``evidence`` and the ``words`` they hold. The answer
    itself is never changed. With no critic model, or the assistant's own, nothing is checked
    and the record says so."""
    model = critic_for(context.app_state)
    name = None if model is None else model_name(model)
    if model is None or name == context.model:
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=ANSWER_UNCHECKED,
                payload={"summary": f"The answer was not checked: {NOT_INDEPENDENT}.",
                         "question": question, "limitation": NOT_INDEPENDENT},
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        return None
    mine = WorkspaceContext(
        app_state=context.app_state, workspace_id=context.workspace_id,
        study_id=context.study_id, kind=context.kind, user_id=context.user_id,
        role=str(Role.CRITIC), model=name,
    )  # fmt: skip
    actor = Actor("agent", context.user_id, f"critic:{name}")
    found: dict[str, Any] = {}

    @tool(
        reads_outcome=False, changes_data=False, decision=False, words=["recorded"],
        title="Report a contradicting answer",
    )  # fmt: skip
    async def critic_report_contradiction(text: str, evidence_json: str) -> Result:
        """Report what contradicts the researcher's answer, with evidence: a JSON list of
        {"ref": <library finding id>} or {"ref": <document sha256>, "quote": <word for word>}."""
        try:
            items = json.loads(evidence_json or "[]")
        except ValueError as error:
            raise Refused("evidence_json is JSON") from error
        if not isinstance(items, list) or not items:
            raise Refused("a contradiction needs evidence")

        def read(record: WorkspaceRecord) -> tuple[set[str], dict[str, str]]:
            library = {object_id(f.id, context.workspace_id) for f in _library(record)}
            return library, {d.sha256: d.text for d in record.items(Document)}

        library, docs = await _work_on(mine, actor, read)
        words: list[str] = []
        for item in items:
            target = str((item or {}).get("ref") or "") if isinstance(item, dict) else ""
            if target in library:
                words.append(target)
            elif (
                target in docs
                and _plain(item.get("quote") or "")
                and _plain(item["quote"]) in _plain(docs[target])
            ):
                words += [target, str(item["quote"])]
            else:
                raise Refused(f"evidence that does not hold: {target or item}")
        found.update(text=text, evidence=items, words=[text, *words])
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=ANSWER_CONTRADICTION,
                payload={"summary": f"Critic: your answer contradicts the documents or the "
                                    f"data: {text}",
                         "question": question, "answer": answer, "text": text,
                         "evidence": items, "check_id": check_id},
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"critic:{name}",
            )  # fmt: skip
        return Result({"recorded": {"n": 1}})

    runtime = Runtime(
        model=model,
        tools=[*_reading_tools(mine, actor), critic_report_contradiction],
        instructions=ANSWER_INSTRUCTIONS,
        record=StudyRecordPort(mine),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
        role=Role.CRITIC,
        name="critic",
        model_settings=settings_for(context.app_state, Role.CRITIC),
    )
    await runtime.run(
        f"The question asked to the researcher: {question}\n"
        f"What the assistant saw: {seen}\n"
        f"The researcher's answer: {answer}"
    )
    return found or None


# ---- the check of an answer, in the background --------------------------------------------------


def checks_of(app_state) -> set[asyncio.Task]:
    """The checks of answers running in this process."""
    tasks = getattr(app_state, "answer_checks", None)
    if tasks is None:
        tasks = app_state.answer_checks = set()
    return tasks


async def settle_checks(app_state) -> None:
    """Wait for every check of an answer running in this process (tests)."""
    tasks = checks_of(app_state)
    while tasks:
        await asyncio.gather(*list(tasks), return_exceptions=True)


async def _note(context: WorkspaceContext, kind: str, summary: str, **data: Any) -> None:
    async with study_writes(context.app_state, context.workspace_id) as db:
        await append_record(
            db, context.workspace_id, kind=kind, payload={"summary": summary, **data},
            actor_kind="agent", actor_user_id=context.user_id,
            actor_label=f"critic:{data.get('critic') or context.model}",
        )  # fmt: skip


async def start_answer_check(
    context: WorkspaceContext, *, question: str, answer: str, seen: str
) -> str:
    """Check the researcher's answer of fact without making the turn wait: ``checking`` once the
    check is recorded as started (``critic.answer_checking``) and runs in the background, which
    then records its end (``critic.answer_checked``, ``critic.answer_contradiction`` or
    ``critic.answer_check_failed``); ``unchecked`` when no independent critic can check it (the
    record says so at once). The researcher sees each state in the Workspace's stream; the
    agent reads what is still open in its instructions before its next model call
    (``answer_checks_text``)."""
    model = critic_for(context.app_state)
    if model is None or model_name(model) == context.model:
        await check_answer(context, question=question, answer=answer, seen=seen)
        return "unchecked"
    check_id = str(uuid4())
    await _note(
        context, ANSWER_CHECKING, f"The critic is checking your answer: {question}",
        question=question, answer=answer, check_id=check_id, critic=model_name(model),
    )  # fmt: skip

    async def work() -> None:
        try:
            found = await check_answer(
                context, question=question, answer=answer, seen=seen, check_id=check_id
            )
        except Exception as error:  # the message may quote data: only its type is kept
            logger.warning("answer check failed: %s", type(error).__name__)
            await _note(
                context, ANSWER_CHECK_FAILED,
                f"The critic could not finish checking your answer: {question}. The answer "
                "stands; it is not independently critiqued.",
                question=question, check_id=check_id, error=type(error).__name__,
                limitation=NOT_INDEPENDENT,
            )  # fmt: skip
            return
        if found is None:
            await _note(
                context, ANSWER_CHECKED,
                f"The critic checked your answer and found no contradiction: {question}",
                question=question, check_id=check_id,
            )  # fmt: skip

    task = asyncio.create_task(work())
    tasks = checks_of(context.app_state)
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return "checking"


async def answer_checks_text(app_state, workspace_id: UUID) -> str | None:
    """What the agent is told of the checks of the researcher's answers, read by code from the
    record before each model call: the checks still running, and each contradiction the
    researcher was not asked about again since (an answered question that ``follows_check`` it
    closes it). None when nothing is open."""
    async with study_reads(app_state, workspace_id) as db:
        rows = list(
            await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == workspace_id,
                    StudyRecord.kind.in_([ANSWER_CHECKING, *ANSWER_ENDS, RESOLVED]),
                )
                .order_by(StudyRecord.seq.asc())
            )
        )
    ended = {(r.payload or {}).get("check_id") for r in rows if r.kind in ANSWER_ENDS}
    running = [
        r.payload
        for r in rows
        if r.kind == ANSWER_CHECKING and (r.payload or {}).get("check_id") not in ended
    ]
    followed = {(r.payload or {}).get("follows_check") for r in rows if r.kind == RESOLVED}
    open_ones = [
        r.payload
        for r in rows
        if r.kind == ANSWER_CONTRADICTION and (r.payload or {}).get("check_id") not in followed
    ]
    if not running and not open_ones:
        return None
    lines = ["## The critic's checks of the researcher's answers (read by code from the record)"]
    lines += [f'- still checking: "{p.get("question")}"' for p in running]
    for p in open_ones:
        evidence = "; ".join(
            str(e.get("ref")) + (f' ("{e["quote"]}")' if e.get("quote") else "")
            for e in p.get("evidence") or []
        )
        lines.append(
            f'- contradiction on "{p.get("question")}" '
            f'(the researcher answered "{p.get("answer")}"): {p.get("text")}.'
            f" Evidence: {evidence}. Ask the researcher again about the context, in plain words, "
            f'showing this evidence, with follows_check="{p.get("check_id")}"; never change '
            "their answer yourself."
        )
    return "\n".join(lines)
