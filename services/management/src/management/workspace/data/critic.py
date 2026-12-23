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
from uuid import UUID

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
    CleanVersion,
    Column,
    Constraint,
    DatasetVersion,
    Document,
    DocumentExtract,
    Finding,
    Limitation,
    Look,
    Verification,
    digest,
)
from logos_data.review import ReviewFinding, Severity, split_review_work
from logos_data.review import open_blockers as unmet_findings
from logos_dataset.cleaning import CleaningError
from logos_dataset.numbers import unknown
from logos_dataset.seal import SealGate
from sqlalchemy import func, select

from management.core.errors import APIError
from management.workspace import answer_check, objects
from management.workspace import sandbox as shared_sandbox
from management.workspace.configuration import critic_of
from management.workspace.data import sandbox as data_sandbox_module
from management.workspace.data import service
from management.workspace.data.brief import brief, brief_text
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.lifecycle import opening, recipe_id, seal_suggestion
from management.workspace.data.store import WorkspaceRecord, data_id
from management.workspace.data.tools import data_toolkit
from management.workspace.model_errors import ended
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import (
    Actor,
    core_id,
    study_reads,
    study_writes,
)
from management.workspace.run_scope import data_floor, expected_data_floor, requested_run
from management.workspace.skill_context import skill_source
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    budget_of,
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
    "numbers they give. You change no data and decide nothing. Write concise English: a finding "
    "title is 3-8 words, its explanation and recommendation 1-2 sentences each, and each "
    "limitation 1-2 sentences. Preserve all evidence, uncertainty and rationale."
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
    "it. The data stage prepares and documents the data; how it is split, which models and "
    "metrics are used and how they are tuned are decided by the design stage after it, so a "
    "difference about those blocks no purpose here: leave blocking_purposes empty and say it "
    "for the design stage. Do not assume you are right. Write each critique in up to 2 English "
    "sentences and each limitation in 1-2 sentences. These are wording guides: retain all "
    "evidence, dissent, alternatives, rationale and uncertainty."
)


# ---- the state of the critique ------------------------------------------------------------------


@dataclass
class Critics:
    """The critiques running in this process, by Workspace."""

    tasks: dict[tuple[UUID, str, int], asyncio.Task] = field(default_factory=dict)
    #: the last critique of a Workspace that ended in an error, with its kind, until a new one
    #: starts: its state reads ``failed`` and a verification starts it again
    failed: dict[tuple[UUID, str, int], str] = field(default_factory=dict)
    #: how many critiques of a Workspace failed one after another
    failures: dict[tuple[UUID, str, int], int] = field(default_factory=dict)

    async def key_in(self, db, workspace_id: UUID) -> tuple[UUID, str, int]:
        from management.workspace.runs import open_run

        run = await open_run(db, workspace_id)
        return workspace_id, "" if run is None else run.id, await data_floor(db, workspace_id)

    async def key(self, app_state, workspace_id: UUID) -> tuple[UUID, str, int]:
        async with study_reads(app_state, workspace_id) as db:
            return await self.key_in(db, workspace_id)

    async def task_for(self, app_state, workspace_id: UUID) -> asyncio.Task | None:
        return self.tasks.get(await self.key(app_state, workspace_id))

    async def start(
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
        scope = await self.key(app_state, workspace_id)
        if scope in self.tasks:
            return False
        self.failed.pop(scope, None)

        async def go() -> None:
            from management.workspace import final_review

            run_token = requested_run.set((workspace_id, scope[1]))
            floor_token = expected_data_floor.set((workspace_id, scope[2]))
            try:
                await perform(final_review)
            finally:
                expected_data_floor.reset(floor_token)
                requested_run.reset(run_token)

        async def perform(final_review) -> None:
            if after is not None:
                await asyncio.gather(after, return_exceptions=True)
            if await self.key(app_state, workspace_id) != scope:
                return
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
                        app_state, workspace_id, _version_id, Actor("agent", user_id, BY),
                        expected_floor=scope[2],
                    )
                    if found["dataset_version"] == version:
                        return
            await critique(app_state, workspace_id, user_id)

        task = asyncio.create_task(go())
        self.tasks[scope] = task
        # the data jobs' settle waits for it too, so a test or a shutdown sees it end
        jobs = jobs_of(app_state)
        key = f"critique:{workspace_id}:{scope[1]}:{scope[2]}"
        jobs.tasks[key] = task

        def done(t: asyncio.Task) -> None:
            if self.tasks.get(scope) is t:
                self.tasks.pop(scope, None)
            jobs.tasks.pop(key, None)
            if t.cancelled():
                return
            error = t.exception()
            if error is None:
                self.failures.pop(scope, None)
                return
            if isinstance(error, APIError) and error.code in ("RUN_MISMATCH", "DATA_RUN_CHANGED"):
                return
            self.failed[scope] = type(error).__name__
            self.failures[scope] = self.failures.get(scope, 0) + 1
            logger.warning("critique failed: %s", type(error).__name__)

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
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == kind,
                   StudyRecord.seq > await data_floor(db, workspace_id))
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


def publication_review(review: dict | None, purpose: str) -> dict[str, Any]:
    """A completed critique can still require evidence before a handoff."""
    from management.workspace import final_review

    report = (review or {}).get("critique") or {}
    work = split_review_work(open_blockers(review, purpose, include_stale=True))
    stale = (review or {}).get("state") == "stale"
    repaired = any(
        (decision := item.get("resolved") or {}).get("choice") == "fixed"
        and decision.get("evidence")
        for item in report.get("disagreements", [])
    )
    if (review or {}).get("state") == "running":
        code = "REVIEW_RUNNING"
    elif report.get("state") not in final_review.REVIEWED:
        code = "REVIEW_REQUIRED"
    elif work["pending_rechecks"]:
        code = "REVIEW_RECHECK_REQUIRED"
    elif work["open_blockers"]:
        code = "REVIEW_BLOCKED"
    elif stale and not repaired:
        code = "REPAIRS_REQUIRED"
    else:
        code = None
    return {
        "code": code,
        "pending_rechecks": len(work["pending_rechecks"]),
        "open_blockers": len(work["open_blockers"]),
        "requires_restatement": stale,
    }


async def current_review(app_state, db, workspace: Workspace) -> dict | None:
    """Read the run's review without reacquiring the caller's workspace lock."""
    critics = critics_of(app_state)
    scope = await critics.key_in(db, workspace.id)
    if scope in critics.tasks:
        return {"state": "running", "dataset_version": None, "limitations": []}
    if scope in critics.failed:
        return {
            "state": "failed" if critics.failures.get(scope, 1) < 2 else "unavailable",
            "dataset_version": None,
            "limitations": [f"the critique failed ({critics.failed[scope]})"],
        }
    return await latest(db, workspace)


async def state_of(app_state, workspace: Workspace) -> dict[str, Any] | None:
    """What ``progress`` needs: the state (``running`` while one runs) and the limitations."""
    async with study_reads(app_state, workspace.id) as db:
        return await current_review(app_state, db, workspace)


# ---- the critique -------------------------------------------------------------------------------


@dataclass
class _Work:
    """What the critic wrote in one critique, kept until code checks and records it."""

    notes: list[dict[str, Any]] = field(default_factory=list)
    differences: list[dict[str, Any]] = field(default_factory=list)


async def _refs(app_state, workspace_id: UUID, version: str | None) -> list[dict[str, Any]]:
    """The data version and the recipe's revision the critique rests on."""
    refs = []
    async with study_reads(app_state, workspace_id) as db:
        if version is not None:
            floor = await data_floor(db, workspace_id)
            dataset_id = data_id(version, workspace_id, floor)
            refs.append(objects.ref("data.datasetversion", dataset_id, 1))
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
                StudyRecord.seq > await data_floor(db, workspace_id),
                StudyRecord.object_kind == "data.datasetversion",
            )
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )
        for b in based_on:
            cause = None
            if b.get("kind") == "recipe" and recipe is not None and b["id"] != recipe:
                cause = objects.ref("recipe", recipe,
                                    await objects.latest_version(db, workspace.project_id, recipe))
            elif b.get("kind") == "recipe" and recipe is not None:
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

    if requested_run.get() is not None:
        return await final_review.review(
            app_state, workspace_id, user_id, lambda: _critique(app_state, workspace_id, user_id)
        )
    scope = await critics_of(app_state).key(app_state, workspace_id)
    run_token = requested_run.set((workspace_id, scope[1]))
    floor_token = expected_data_floor.set((workspace_id, scope[2]))
    try:
        return await final_review.review(
            app_state, workspace_id, user_id, lambda: _critique(app_state, workspace_id, user_id)
        )
    finally:
        expected_data_floor.reset(floor_token)
        requested_run.reset(run_token)


async def _critique(app_state, workspace_id: UUID, user_id: UUID) -> dict[str, Any]:
    """Run the critique of the Workspace now and record it; returns the critique's data."""
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        study_id = workspace.project_id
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
    # no table after the recipe: it is the assistant's work
    blind_box = await data_sandbox_module.data_sandbox(context, clean=False)
    reading = _reading_tools(context, actor)
    runtime = _runtime(
        critic,
        context,
        [*reading, _note_tool(context, actor, work, since), *_box_tools(blind_box, context)],
        BLIND_INSTRUCTIONS,
        blind_box,
        blind=True,
        settings=reviewer.settings,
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
        settings=reviewer.settings,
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
        "state": "done" if ended(blind_out)[0] == ended(compared)[0] == "done" else "failed",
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


def _runtime(
    model, context, tools, instructions, box, *, blind: bool, settings, skills=None
) -> Runtime:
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
                .where(StudyRecord.workspace_id == workspace_id,
                       StudyRecord.seq > max(since, await data_floor(db, workspace_id)))
                .order_by(StudyRecord.seq.asc())
            )
        )
        before = await db.scalar(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.seq > await data_floor(db, workspace_id),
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
                data_id(f.id, context.workspace_id, record.floor): {
                    "n": int(f.counts.get("n", 0) or 0),
                    "label": f.check, "group": f.kind, "column": (f.columns or [""])[0],
                }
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
    did, the evidence of the side a difference about that step disputes. A source document
    (by id or sha256) or a passage of one is what both sides read; a limitation or a constraint
    is the assistant's decision, as a step is."""
    work = service.cleaning(record)
    findings = {f.id: f for f in work.findings()}
    steps = {s.id: s for s in work.steps()}
    sources = {
        key: x
        for x in [*record.items(Document), *record.items(DocumentExtract)]
        for key in (x.id, getattr(x, "sha256", None))
        if key
    }
    decided = {x.id: x for x in [*record.items(Limitation), *record.items(Constraint)]}
    found = []
    for given in ids:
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
        finding = findings.get(core_id(given)) or _finding_of(work, core_id(given))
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
            raise Refused("cite your own run ids or the library's finding ids as evidence")
        wrong = unknown(f"{reason} {treatment}", _numbers(found))
        work.notes.append(
            {"name": name, "columns": columns, "evidence": [x["id"] for x in found],
             "reason": reason, "treatment": treatment,
             **({"unsourced_numbers": wrong} if wrong else {})}
        )  # fmt: skip
        return Result({"noted": {"n": len(work.notes)}})

    return critic_note


def _role_constraints(cleaning, stored) -> dict[str, dict[str, Any]]:
    """The constraints the column roles hand on (an identifier or a unit is a forbidden
    predictor), as the handoff document does, which the record holds no object for. Without
    them the critic sees an identifier as still usable. ``confirmed`` false when only an agent
    proposed the role."""
    from logos_dataset.dictionary import role_meanings
    from logos_dataset.handoff import _from_roles

    have = {(cell["label"], cell["column"]) for cell in stored}
    meant = role_meanings(cleaning.record, cleaning.version.id)
    out: dict[str, dict[str, Any]] = {}
    for kind, columns, _value, _based_on in _from_roles(cleaning):
        column = ", ".join(columns)
        if (kind, column) in have:
            continue
        confirmed = all(meant[c].confirmed_by for c in columns if c in meant)
        out[f"role:{kind}:{column}"] = {
            "n": 1,
            "label": kind,
            "column": column,
            "group": "from role" + ("" if confirmed else " (proposed by agent)"),
        }
    return out


def _assistant_tool(context, actor) -> ToolSpec:
    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read the assistant's work"
    )
    async def critic_assistant_work() -> Result:
        """The assistant's work, after your analysis is locked: its findings (added or
        rejected), its steps (with their state and every column they change), the constraints it
        hands on (a column not known before the outcome is forbidden, and so is one whose role is
        identifier or unit: its group says "from role"), the limitations it
        carries (an unknown unit among them), its runs, the looks at the outcome and the latest
        verification label."""
        runs = await _runs(context.app_state, context.workspace_id)

        def read(record: WorkspaceRecord) -> dict[str, Any]:
            work = service.cleaning(record)
            findings = {
                data_id(f.id, context.workspace_id, record.floor): {"n": 1, "label": f.check,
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
            constraints.update(_role_constraints(work, constraints.values()))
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
        List only purposes that cannot be met with this issue present: the data's own, never the
        split, models, metrics or tuning the design stage decides. For a blocker, specify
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
            rows.to_csv(buffer, index=False)
            files[data_sandbox_module.EXPLORATION] = buffer.getvalue()
            wanted = tables.get(data_sandbox_module.CLEAN_EXPLORATION)
            # the clean version the run read: the recipe may have moved on since
            for version in reversed(list(record.items(CleanVersion)) if wanted else []):
                made = data_sandbox_module.clean_rows(work, version, rows)
                if digest_bytes(made) == wanted:
                    files[data_sandbox_module.CLEAN_EXPLORATION] = made
                    break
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
    now = await _work_on(context, actor, data_sandbox_module.features)
    policy = shared_sandbox.disclosure(now["min_cell"])
    shown = judge(text, run["command"], policy, frozenset(now["columns"]))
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


# ---- the researcher's answer, checked (``answer_check``) -----------------------------------------


async def _answer_holds(context, actor, items: list[Any]) -> None:
    """Evidence against an answer holds when it is a library finding of this Workspace or a
    quote found word for word in a source document."""

    def read(record: WorkspaceRecord) -> tuple[set[str], dict[str, str]]:
        library = {data_id(f.id, context.workspace_id, record.floor) for f in _library(record)}
        return library, {d.sha256: d.text for d in record.items(Document)}

    library, docs = await _work_on(context, actor, read)
    for item in items:
        target = str((item or {}).get("ref") or "") if isinstance(item, dict) else ""
        quote = answer_check.plain(item.get("quote") or "") if target in docs else ""
        if target not in library and not (quote and quote in answer_check.plain(docs[target])):
            raise Refused(f"evidence that does not hold: {target or item}")


#: What the critic of a data Workspace reads to check an answer of fact.
ANSWER_CHECK = answer_check.Checker(
    against="the source documents (critic_documents, critic_read_document) and the library's "
    "findings and columns",
    evidence='{"ref": <library finding id>} or {"ref": <document sha256>, "quote": <word for '
    "word>}",
    tools=_reading_tools,
    holds=_answer_holds,
)
