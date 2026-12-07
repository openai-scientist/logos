"""What the Study Record and the Working Revision say, gathered for the deliverables of the data
core (cards, notebook, Methods, instructor's zip). Read at export; nothing of it is stored."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from logos_data import cards, explain, handoff, notebook, review_pack
from logos_data.cleaning import Cleaning, current
from logos_data.objects import (
    Branch,
    ColumnMeaning,
    Constraint,
    DatasetVersion,
    Finding,
    Limitation,
    Look,
    Multiverse,
    Step,
    Stored,
    TimingAnswer,
)
from logos_data.params import Params
from logos_data.rebuild import table_from_bytes
from logos_data.steps import StepRefused, apply_recipe, apply_step
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion as PlatformVersion
from management.identity.models import User
from management.workspace.data import lifecycle, service
from management.workspace.data.store import object_id, object_kind
from management.workspace.data.tables import ParentUnreadable, cached_parent
from management.workspace.models import StudyRecord, Workspace

UNIT_KINDS = ("key_candidate", "unit_candidate", "repeated_configuration")
NO_UNIT = "No finding names a key or a repeated unit and nothing states it: ask the data's source."
HOW = {
    "upload": "uploaded",
    "connection": "read from a database connection",
    "public": "found in a public catalogue",
}


def _unreadable(error: ParentUnreadable) -> APIError:
    return APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code)


async def parent_frame(app_state, db: AsyncSession, revision: lifecycle.Revision):
    parent = await db.get(PlatformVersion, revision.opened_from_version_id)
    try:
        return table_from_bytes(await cached_parent(app_state, db, parent))
    except ParentUnreadable as error:
        raise _unreadable(error) from error


async def _rows(db: AsyncSession, workspace_id: UUID) -> list[StudyRecord]:
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace_id)
            .order_by(StudyRecord.seq.asc())
        )
    )


async def _names(db: AsyncSession, ids: Iterable[str | None]) -> dict[str, str]:
    """The display name of each user id; an id with none keeps itself."""
    out: dict[str, str] = {}
    for raw in {i for i in ids if i}:
        try:
            user = await db.get(User, UUID(raw))
        except ValueError:
            user = None
        out[raw] = (user.display_name if user else None) or f"user {raw}"
    return out


def _approval_times(rows: list[StudyRecord], recipe_object: str) -> dict[str, str]:
    """When each step was first committed as approved, from the revisions of a recipe."""
    times: dict[str, str] = {}
    for row in rows:
        if row.object_id != recipe_object or row.kind != "object.committed":
            continue
        for step in row.payload["data"]["steps"]:
            if step["state"] == "approved":
                times.setdefault(step["id"], row.created_at.isoformat())
    return times


async def steps_with_people(
    db: AsyncSession, steps: list[dict[str, Any]], times: dict[str, str]
) -> list[dict[str, Any]]:
    """The steps of a revision with names for ids and when each was approved."""
    names = await _names(db, [s[k] for s in steps for k in ("proposed_by", "reviewer")])
    return [
        {
            **s,
            "proposed_by": names.get(s["proposed_by"], s["proposed_by"]),
            "reviewer": names.get(s["reviewer"], s["reviewer"]),
            "approved_at": times.get(s["id"]),
        }
        for s in steps
    ]


async def revision_steps(
    db: AsyncSession, workspace: Workspace, revision: lifecycle.Revision
) -> list[dict[str, Any]]:
    rows = await _rows(db, workspace.id)
    return await steps_with_people(db, revision.steps, _approval_times(rows, revision.object_id))


# ---- the cards ------------------------------------------------------------------------------


def forbidden_constraints(items: list[Stored]) -> list[Constraint]:
    """The forbidden columns that the latest answer on each column still forbids."""
    latest = {a.column: a for a in items if isinstance(a, TimingAnswer)}
    return [
        c
        for c in items
        if isinstance(c, Constraint)
        and c.kind == "forbidden_column"
        and (answer := latest.get(c.columns[0])) is not None
        and not answer.known_before
        and answer.id in c.based_on
    ]


def _measure(before, entry: dict, outcome: str | None, p: Params):
    """The measured effect of one step on ``before``, or why it cannot be measured."""
    try:
        after = apply_step(before, entry, outcome)
        return cards.measured(before, after, entry["columns"], outcome, p.min_cell), None
    except StepRefused as refused:
        return None, str(refused)
    except KeyError as error:
        return None, f"the table has no column {error.args[0]} now"


def core_cards(record) -> dict[str, Any]:
    """Finding and proposal cards of the Study Record's latest data version. A column's relation
    to the outcome is shown only once the chart of the outcome was opened, as ``findings``."""
    if not list(record.items(DatasetVersion)):
        return {"findings": [], "proposals": [], "missing": "no checks have run yet"}
    work: Cleaning = service.cleaning(record)
    opened = handoff.outcome_open(work)
    findings = {f.id: f for f in work.findings() if opened or f.kind != "outcome_association"}
    meanings = [m for m in current(list(record.items(ColumnMeaning)))]
    forbidden = [c for x in forbidden_constraints(list(record.items())) for c in x.columns]
    steps = work.steps()
    described = [s.model_dump(mode="json") for s in steps]
    proposals = []
    for step, entry in zip(steps, described, strict=True):
        recipe = work.recipe(step.branch)
        ids = [e["step"] for e in recipe]
        if step.id in ids:
            recipe = recipe[: ids.index(step.id)]
        before = work.exploration(apply_recipe(work.frame, recipe, work.outcome))
        impact, why_not = _measure(before, entry, work.outcome, work.p)
        proposals.append(
            cards.proposal_card(
                entry,
                source="study_record",
                outcome=work.outcome,
                findings=[findings[i] for i in step.findings if i in findings],
                others=described,
                forbidden=forbidden,
                impact=impact,
                impact_missing=why_not,
            )
        )
    return {
        "findings": [cards.finding_card(f, meanings) for f in findings.values()],
        "proposals": proposals,
        "missing": None,
    }


async def revision_proposals(
    app_state, db: AsyncSession, workspace: Workspace
) -> list[dict[str, Any]]:
    """Proposal cards of the latest Working Revision; steps removed on the way are among the
    alternatives."""
    revision = await lifecycle.latest_revision(db, workspace)
    if revision is None or not revision.steps:
        return []
    now = {s["id"] for s in revision.steps}
    removed: dict[str, dict] = {}
    for row in await _rows(db, workspace.id):
        if row.object_id == revision.object_id and row.kind == "object.committed":
            for step in row.payload["data"]["steps"]:
                if step["id"] not in now:
                    removed[step["id"]] = {**step, "state": "removed"}
    forbidden = [
        c
        for x in forbidden_constraints(await lifecycle.core_items(db, workspace.id))
        for c in x.columns
    ]
    frame = await parent_frame(app_state, db, revision)
    p = Params()

    def build() -> list[dict[str, Any]]:
        before, out = frame, []
        for step in revision.steps:
            impact, why_not = _measure(before, step, revision.outcome, p)
            out.append(
                cards.proposal_card(
                    step,
                    source="working_revision",
                    outcome=revision.outcome,
                    others=[*revision.steps, *removed.values()],
                    forbidden=forbidden,
                    impact=impact,
                    impact_missing=why_not,
                )
            )
            before = apply_step(before, step, revision.outcome)
        return out

    return await run_in_threadpool(build)


# ---- the study: origin, lineage, recipe and the records ---------------------------------------


async def _lineage(db: AsyncSession, version_id: UUID) -> list[PlatformVersion]:
    """The version and its ancestors, the raw file first."""
    chain = []
    version = await db.get(PlatformVersion, version_id)
    while version is not None:
        chain.append(version)
        parent = version.parent_version_id
        version = None if parent is None else await db.get(PlatformVersion, parent)
    return chain[::-1]


def _version_ref(version: PlatformVersion) -> dict[str, Any]:
    return {"kind": "dataset_version", "id": str(version.id), "version": version.version_number}


async def _origin(
    db: AsyncSession, raw: PlatformVersion, rows: list[StudyRecord]
) -> notebook.Origin:
    details = raw.source_details or {}
    how = HOW[raw.source_type]
    refs = [_version_ref(raw)]
    creator = str(raw.created_by_user_id)
    key = f"{details.get('source')}:{details.get('record_id')}"
    choices = [
        r
        for r in rows
        if r.object_kind == "data.choice" and (r.payload.get("data") or {}).get("chosen") == key
    ]
    chosen_by = (await _names(db, [creator]))[creator]
    shown = {
        k: details.get(k)
        for k in ("source", "record_id", "version", "file_url", "fetched_at", "license")
    }
    if choices:
        how = "found by the agent in a public catalogue"
        shown["why this dataset"] = choices[-1].payload["data"].get("reason")
        chosen_by = f"the assistant, approved by {chosen_by}"
        refs.append({"kind": "data.choice", "id": choices[-1].object_id, "version": 1})
    return notebook.Origin(
        how=how,
        file_name=raw.original_filename,
        stored_name=raw.storage_key.rsplit("/", 1)[-1],
        version=f"raw v{raw.version_number}",
        chosen_by=chosen_by,
        raw_sha256=raw.sha256,
        details=shown,
        refs=refs,
    )


def _core_ref(item: Stored, workspace_id: UUID) -> dict[str, Any]:
    return {"kind": object_kind(item), "id": object_id(item.id, workspace_id), "version": 1}


def _row_meaning(items: list[Stored], workspace_id: UUID) -> notebook.RowMeaning:
    findings = [
        f
        for f in current([i for i in items if isinstance(i, Finding)])
        if f.kind in UNIT_KINDS and f.source != "rejected"
    ]
    if not findings:
        return notebook.RowMeaning(None, [], NO_UNIT)
    meanings = {
        m.column: m
        for m in current([i for i in items if isinstance(i, ColumnMeaning)])
        if m.sourced
    }
    parts, refs = [], []
    for f in findings:
        prefix = "" if f.status != "unknown" else "From the data, not confirmed by a person: "
        parts.append(prefix + explain.finding(f).see)
        refs.append(_core_ref(f, workspace_id))
        for column in f.columns:
            if column in meanings:
                parts.append(f"{column} means: {meanings[column].meaning}.")
                refs.append(_core_ref(meanings[column], workspace_id))
    return notebook.RowMeaning(" ".join(parts), refs)


def _folds(items: list[Stored], workspace_id: UUID) -> list[dict[str, Any]]:
    """The ``learn_in_fold`` constraints whose step, if they name one, is still as they saw it."""
    steps = [i for i in items if isinstance(i, Step)]
    replaced = {s.id for s in steps} - {s.id for s in current(steps)}
    return [
        {
            "columns": list(c.columns),
            "step": str((c.value or {}).get("step")),
            "params": (c.value or {}).get("params", {}),
            "ref": _core_ref(c, workspace_id),
        }
        for c in items
        if isinstance(c, Constraint)
        and c.kind == "learn_in_fold"
        and not replaced & set(c.based_on)
    ]


async def study(
    app_state, db: AsyncSession, workspace: Workspace, revision: lifecycle.Revision
) -> tuple[notebook.Study, review_pack.Records]:
    chain = await _lineage(db, revision.opened_from_version_id)
    raw = chain[0]
    store = app_state.file_store
    if raw.storage_key is None or not await store.exists(raw.storage_key):
        raise _unreadable(ParentUnreadable("parent_unreadable", "the raw file cannot be read"))
    data = b"".join([chunk async for chunk in store.open(raw.storage_key)])
    rows = await _rows(db, workspace.id)
    items = await lifecycle.core_items(db, workspace.id)
    recipe_ref = {"kind": "recipe", "id": revision.object_id, "version": revision.number}

    stages = []
    for version in chain:
        if version.kind != "published":
            continue
        source = version.source_details
        made_in = await _rows(db, UUID(source["workspace_id"]))
        times = _approval_times(made_in, source["recipe_object_id"])
        stages.append(
            notebook.Stage(
                f"published v{version.version_number}",
                await steps_with_people(db, source["recipe"], times),
                version.output_sha256,
                _version_ref(version),
            )
        )
    output = revision.output_sha256 or await lifecycle.revision_output(
        app_state, db, revision.opened_from_version_id, revision.steps, revision.outcome
    )
    if output is None:
        raise _unreadable(ParentUnreadable("parent_unreadable", "the parent cannot be read"))
    steps = await steps_with_people(db, revision.steps, _approval_times(rows, revision.object_id))
    stages.append(notebook.Stage(f"revision {revision.number}", steps, output, recipe_ref))
    published = [
        v
        for v in await db.scalars(
            select(PlatformVersion).where(
                PlatformVersion.parent_version_id == revision.opened_from_version_id,
                PlatformVersion.kind == "published",
            )
        )
        if (v.source_details or {}).get("recipe_object_id") == revision.object_id
        and v.source_details.get("revision") == revision.number
    ]
    made = notebook.Study(
        title=f"{raw.original_filename}: revision {revision.number}",
        origin=await _origin(db, raw, rows),
        row=_row_meaning(items, workspace.id),
        outcome=revision.outcome,
        stages=stages,
        published=bool(published),
        folds=_folds(items, workspace.id),
    )
    await run_in_threadpool(notebook.replay, data, made, min_cell=Params().min_cell)

    assessment = await lifecycle.assess(db, store, workspace, revision, rebuild=False)
    limits = [
        {"code": x["code"], "text": x["text"], "ref": recipe_ref} for x in assessment.limitations
    ]
    limits += [
        {"code": x.kind, "text": x.text, "ref": _core_ref(x, workspace.id)}
        for x in items
        if isinstance(x, Limitation)
    ]
    defaults = {
        r.payload.get("question"): r.payload.get("safe_default")
        for r in rows
        if r.kind == "ask.safe_default"
    }
    records = review_pack.Records(
        limitations=limits,
        forbidden=[
            {
                "columns": list(c.columns),
                "reason": c.value["reason"],
                "ref": _core_ref(c, workspace.id),
            }
            for c in forbidden_constraints(items)
        ],
        looks=[
            {
                "check": x.check,
                "columns": x.columns,
                "rows_read": x.rows_read,
                "comparisons": x.comparisons,
                "ref": _core_ref(x, workspace.id),
            }
            for x in items
            if isinstance(x, Look)
        ],
        unknown_questions=[
            {
                "question": r.payload.get("question"),
                "safe_default": defaults.get(r.payload.get("question")),
                "ref": {"kind": r.kind, "id": str(r.id), "version": None},
            }
            for r in rows
            if r.kind == "ask.instructor"
        ],
        fast_approvals=[
            {**r.payload, "ref": {"kind": r.kind, "id": str(r.id), "version": None}}
            for r in rows
            if r.kind == "nudge.fast_approval"
        ],
        alternatives=[
            {"ref": _core_ref(x, workspace.id)} for x in items if isinstance(x, Multiverse | Branch)
        ]
        + [
            {"ref": {"kind": "recipe", "id": revision.object_id, "version": r.version}}
            for r in rows
            if r.object_id == revision.object_id
            and r.kind == "object.committed"
            and r.version < revision.number
            and _removed_since(r, revision)
        ],
    )
    return made, records


def _removed_since(row: StudyRecord, revision: lifecycle.Revision) -> bool:
    """Whether an earlier revision held a step this one does not: another way of cleaning."""
    now = {s["id"] for s in revision.steps}
    return any(s["id"] not in now for s in row.payload["data"]["steps"])
