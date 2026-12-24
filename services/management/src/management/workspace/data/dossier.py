"""What the Study Record and the Working Revision say, gathered for the deliverables of the data
core (cards, notebook, Methods, instructor's zip). Read at export; nothing of it is stored."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from logos_data.kinds import by_attention
from logos_data.objects import (
    ColumnMeaning,
    Constraint,
    DatasetVersion,
    Finding,
    Limitation,
    Look,
    Multiverse,
    Stored,
    TimingAnswer,
)
from logos_data.params import Params
from logos_dataset import cards, explain, handoff, notebook, review_pack
from logos_dataset.cleaning import Cleaning, current
from logos_dataset.rebuild import table_from_bytes
from logos_dataset.steps import StepRefused, apply_recipe, apply_step
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.intake import decimal_comma_of, int_decimal_comma_of
from management.datasets.models import Dataset
from management.datasets.models import DatasetVersion as PlatformVersion
from management.identity.models import User
from management.workspace.data import lifecycle, service
from management.workspace.data.jobs import min_cell_of
from management.workspace.data.store import data_id, object_kind
from management.workspace.data.tables import (
    ParentUnreadable,
    label_of,
    line_parts,
    line_table,
)
from management.workspace.models import StudyRecord, Workspace
from management.workspace.run_scope import data_floor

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
        return table_from_bytes(await line_table(app_state, db, parent, revision.inputs))
    except ParentUnreadable as error:
        raise _unreadable(error) from error


async def _rows(
    db: AsyncSession, workspace_id: UUID, *, all_runs: bool = False
) -> list[StudyRecord]:
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace_id)
            .execution_options(include_all_runs=all_runs)
            .order_by(StudyRecord.seq.asc())
        )
    )


async def _names(db: AsyncSession, ids: Iterable[str | None]) -> dict[str, str]:
    """The display name of each user id; an agent (``agent:<role>``) or an id with none keeps
    itself."""
    out: dict[str, str] = {}
    for raw in {i for i in ids if i}:
        try:
            user = await db.get(User, UUID(raw))
        except ValueError:
            user = None
        name = user.display_name if user else None
        out[raw] = name or (raw if raw.startswith("agent:") else f"user {raw}")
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


def _measure(before, entry: dict, outcome: list[str], p: Params):
    """The measured effect of one step on ``before``, or why it cannot be measured."""
    try:
        after = apply_step(before, entry, outcome)
        return cards.measured(before, after, entry["columns"], outcome, p.min_cell), None
    except StepRefused as refused:
        return None, str(refused)
    except KeyError as error:
        return None, f"the table has no column {error.args[0]} now"


def core_cards(record, removed: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Finding cards of the Study Record's latest data version and proposal cards of the steps of
    the Working Revision, each measured on the exploration rows of the table it applies to;
    ``removed``: the steps taken out on the way, among the alternatives. A column's relation to
    the outcome is shown only once the chart of the outcome was opened, as ``findings``."""
    if not list(record.items(DatasetVersion)):
        # the steps of the Working Revision are still shown: unmeasured until the checks run
        steps = record.steps or []
        unmeasured = [
            cards.proposal_card(
                step,
                source="working_revision",
                outcome=record.outcome,
                others=[*steps, *(removed or [])],
                impact_missing="no checks have run yet",
            )
            for step in steps
        ]
        return {"findings": [], "proposals": unmeasured, "missing": "no checks have run yet"}
    work: Cleaning = service.cleaning(record)
    findings = {f.id: f for f in handoff.open_findings(work)}
    meanings = [m for m in current(list(record.items(ColumnMeaning)))]
    forbidden = [c for x in forbidden_constraints(list(record.items())) for c in x.columns]
    steps = work.steps()
    described = work.step_dicts()
    proposals = []
    for step, entry in zip(steps, described, strict=True):
        recipe = work.recipe_before(step)
        before = work.exploration(apply_recipe(work.frame, recipe, work.protected))
        impact, why_not = _measure(before, entry, work.protected, work.p)
        proposals.append(
            cards.proposal_card(
                entry,
                source="working_revision",
                outcome=work.protected,
                findings=[findings[i] for i in step.findings if i in findings],
                others=[*described, *(removed or [])],
                forbidden=forbidden,
                impact=impact,
                impact_missing=why_not,
            )
        )
    return {
        "findings": [
            cards.finding_card(f, meanings) for f in sorted(findings.values(), key=by_attention)
        ],
        "proposals": proposals,
        # a step proposed before any check reads the table, not its findings
        "missing": None if list(record.items(Finding)) else "no checks have run yet",
    }


async def removed_steps(db: AsyncSession, workspace: Workspace) -> list[dict[str, Any]]:
    """The steps earlier revisions held that the latest one does not."""
    revision = await lifecycle.latest_revision(db, workspace)
    if revision is None:
        return []
    now = {s["id"] for s in revision.steps}
    removed: dict[str, dict] = {}
    for row in await _rows(db, workspace.id):
        if row.object_id == revision.object_id and row.kind == "object.committed":
            for step in row.payload["data"]["steps"]:
                if step["id"] not in now:
                    removed[step["id"]] = {**step, "state": "removed"}
    return list(removed.values())


# ---- the study: origin, lineage, recipe and the records ---------------------------------------


async def _lineage(db: AsyncSession, version_id: UUID) -> list[PlatformVersion]:
    """The version and its ancestors, the original file first."""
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
    db: AsyncSession, original: PlatformVersion, rows: list[StudyRecord]
) -> notebook.Origin:
    details = original.source_details or {}
    how = HOW[original.source_type]
    refs = [_version_ref(original)]
    creator = str(original.created_by_user_id)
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
        file_name=original.original_filename,
        stored_name=original.storage_key.rsplit("/", 1)[-1],
        version=f"original v{original.version_number}",
        chosen_by=chosen_by,
        raw_sha256=original.sha256,
        details=shown,
        refs=refs,
    )


def _core_ref(item: Stored, workspace_id: UUID, floor: int = 0) -> dict[str, Any]:
    return {"kind": object_kind(item), "id": data_id(item.id, workspace_id, floor), "version": 1}


def _row_meaning(items: list[Stored], workspace_id: UUID, floor: int = 0) -> notebook.RowMeaning:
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
        refs.append(_core_ref(f, workspace_id, floor))
        for column in f.columns:
            if column in meanings:
                parts.append(f"{column} means: {meanings[column].meaning}.")
                refs.append(_core_ref(meanings[column], workspace_id, floor))
    return notebook.RowMeaning(" ".join(parts), refs)


def _folds(
    items: list[Stored], workspace_id: UUID, steps: list[dict[str, Any]], floor: int = 0
) -> list[dict[str, Any]]:
    """The ``learn_in_fold`` constraints whose step, if they name one, the revision still hands
    on to the fold."""
    folded = {s["id"] for s in steps if s["state"] == "in_fold"}
    return [
        {
            "columns": list(c.columns),
            "step": str((c.value or {}).get("step")),
            "params": (c.value or {}).get("params", {}),
            "ref": _core_ref(c, workspace_id, floor),
        }
        for c in items
        if isinstance(c, Constraint)
        and c.kind == "learn_in_fold"
        and ("step" not in (c.value or {}) or folded & set(c.based_on))
    ]


async def _file_parts(db: AsyncSession, inputs: list[dict[str, Any]]) -> list[notebook.FilePart]:
    """The line's other files as the notebook reads them: an intake from its original file, a
    published version from its stored table."""
    parts = []
    for spec in inputs:
        version = await db.get(PlatformVersion, UUID(str(spec["version_id"])))
        if version is None:
            raise _unreadable(ParentUnreadable("parent_unreadable", f"{spec['label']} is gone"))
        source = await db.get(PlatformVersion, version.parent_version_id) if (
            version.kind == "intake") else version  # fmt: skip
        if source is None or source.storage_key is None:
            raise _unreadable(
                ParentUnreadable("parent_unreadable", f"the file of {spec['label']} is gone")
            )
        parts.append(
            notebook.FilePart(
                role=spec["role"], label=spec["label"], key=spec.get("key"),
                file_name=source.original_filename,
                stored_name=source.storage_key.rsplit("/", 1)[-1], file_sha256=source.sha256,
                kind=version.kind, output_sha256=version.output_sha256,
                decimal_comma=version.kind == "intake" and decimal_comma_of(version),
                int_decimal_comma=version.kind == "intake" and int_decimal_comma_of(version),
            )
        )  # fmt: skip
    return parts


async def study(
    app_state, db: AsyncSession, workspace: Workspace, revision: lifecycle.Revision
) -> tuple[notebook.Study, review_pack.Records]:
    chain = await _lineage(db, revision.opened_from_version_id)
    original = chain[0]
    store = app_state.file_store
    if original.storage_key is None or not await store.exists(original.storage_key):
        raise _unreadable(ParentUnreadable("parent_unreadable", "the original file cannot be read"))
    data = b"".join([chunk async for chunk in store.open(original.storage_key)])
    floor = await data_floor(db, workspace.id)
    rows = [row for row in await _rows(db, workspace.id) if row.seq > floor]
    items = await lifecycle.core_items(db, workspace.id)
    recipe_ref = {"kind": "recipe", "id": revision.object_id, "version": revision.number}

    stages = []
    for version in chain:
        if version.kind != "published":
            continue
        source = version.source_details
        made_in = await _rows(db, UUID(source["workspace_id"]), all_runs=True)
        times = _approval_times(made_in, source["recipe_object_id"])
        stages.append(
            notebook.Stage(
                f"published v{version.version_number}",
                await steps_with_people(db, source["recipe"], times),
                version.output_sha256,
                _version_ref(version),
            )
        )
    outcomes = lifecycle.outcomes_of(items, revision.opened_from_version_id, revision.outcome)
    output = revision.output_sha256 or await lifecycle.revision_output(
        app_state, db, revision.opened_from_version_id, revision.steps, outcomes, revision.inputs
    )
    if output is None:
        raise _unreadable(ParentUnreadable("parent_unreadable", "the parent cannot be read"))
    approved = [s for s in revision.steps if s["state"] == "approved"]
    steps = await steps_with_people(db, approved, _approval_times(rows, revision.object_id))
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
    origin = await _origin(db, original, rows)
    first = next((v for v in chain if v.kind == "intake"), None)
    origin.decimal_comma = first is not None and decimal_comma_of(first)
    origin.int_decimal_comma = first is not None and int_decimal_comma_of(first)
    made = notebook.Study(
        title=f"{original.original_filename}: revision {revision.number}",
        origin=origin,
        row=_row_meaning(items, workspace.id, floor),
        outcome=revision.outcome,
        outcomes=outcomes,
        stages=stages,
        published=bool(published),
        folds=_folds(items, workspace.id, revision.steps, floor),
    )
    tables = []
    if revision.inputs:
        made.parts = await _file_parts(db, revision.inputs)
        primary = chain[-1]
        made.line_label = label_of(await db.get(Dataset, primary.dataset_id), primary)
        try:
            tables = [p.frame for p in await line_parts(app_state, db, revision.inputs)]
        except ParentUnreadable as error:
            raise _unreadable(error) from error
    min_cell = await min_cell_of(app_state, db, workspace.id)
    await run_in_threadpool(lambda: notebook.replay(data, made, min_cell=min_cell, parts=tables))

    assessment = await lifecycle.assess(db, app_state, workspace, revision, rebuild=False)
    limits = [
        {"code": x["code"], "text": x["text"], "ref": recipe_ref} for x in assessment.limitations
    ]
    limits += [
        {"code": x.kind, "text": x.text, "ref": _core_ref(x, workspace.id, floor)}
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
                "ref": _core_ref(c, workspace.id, floor),
            }
            for c in forbidden_constraints(items)
        ],
        looks=[
            {
                "check": x.check,
                "columns": x.columns,
                "rows_read": x.rows_read,
                "comparisons": x.comparisons,
                "ref": _core_ref(x, workspace.id, floor),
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
            {"ref": _core_ref(x, workspace.id, floor)} for x in items if isinstance(x, Multiverse)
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
