"""When Data publishes a newer version, the Question that rests on an older one is told what
changed and what takes it. It keeps its pin: the version a question rests on is the person's to
change, through a new link."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.workspace import continuity, objects, runs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.objects import DATA_HANDOFF
from management.workspace.record import append_record, study_writes

TOLD_TEXT = (
    "[platform] The Data step published {name}; this study still reads v{old}. What changed: "
    "{changed}. Nothing here changes by itself: a new link from the Data step takes the newer "
    "version. Say to the researcher in plain words what the change means for the question, and go "
    "on with v{old} until they link it."
)
#: how many columns a change names before it counts the rest
NAMED = 8


def _names(columns: list[str]) -> str:
    more = len(columns) - NAMED
    return ", ".join(columns[:NAMED]) + (f" and {more} more" if more > 0 else "")


def _columns(handed: dict[str, Any]) -> dict[str, Any]:
    """Each column with what the dictionary says of it."""
    said = {d["column"]: d for d in handed["research_contract"].get("dictionary") or []}
    return {c: said.get(c) for c in handed["facts"].get("columns") or said}


def changes(old: dict[str, Any], new: dict[str, Any], rows: tuple[int, int], same: bool) -> str:
    """What the newer handoff says otherwise, in a few plain parts."""
    before, after = _columns(old), _columns(new)
    out = [] if rows[0] == rows[1] else [f"{rows[0]:,} rows became {rows[1]:,}"]
    for what, columns in (
        ("new columns", [c for c in after if c not in before]),
        ("columns gone", [c for c in before if c not in after]),
        ("columns described otherwise", [c for c in after if c in before
                                         and after[c] != before[c]]),
    ):  # fmt: skip
        if columns:
            out.append(f"{what}: {_names(columns)}")
    before_steps = [{**s, "step": None} for s in old["facts"].get("transformations") or []]
    steps = [
        f"{s['kind']} ({_names(s['columns'])})"
        for s in new["facts"].get("transformations") or []
        if {**s, "step": None} not in before_steps
    ]
    if steps:
        out.append(f"cleaning steps added: {', '.join(steps)}")
    elif not same and not out:
        out.append("some values of the table differ")
    return "; ".join(out) or "the table is the same, and its notes or its review changed"


async def data_published(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """Tell the Question once of each version published after the one it pinned; its assistant
    hears of it when free, while the study is still open."""
    from management.workspace.question import store

    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        pin = (await store.load(db, workspace)).data_handoff
        if pin is None:
            return
        held = await objects.creation(db, workspace.project_id, pin.object_id, pin.version)
        newest = await db.scalar(
            select(StudyRecord).where(
                StudyRecord.workspace_id == UUID(pin.workspace_id),
                StudyRecord.object_kind == DATA_HANDOFF, StudyRecord.kind == "object.committed",
            ).order_by(StudyRecord.seq.desc()).limit(1)
        )  # fmt: skip
        if held is None or newest is None or newest.seq <= held.seq:
            return
        ref = objects.ref(DATA_HANDOFF, newest.object_id, newest.version)
        told = await db.scalars(
            select(StudyRecord.refs).where(
                StudyRecord.workspace_id == workspace_id, StudyRecord.kind == continuity.NEWER_DATA
            )
        )
        if any(ref in refs for refs in told):
            return
        old, new = held.payload["data"], newest.payload["data"]
        was, now = [await db.get(DatasetVersion, UUID(x["dataset_version_id"])) for x in (old, new)]
        changed = changes(old, new, (was.row_count, now.row_count), was.sha256 == now.sha256)
        await append_record(
            db, workspace_id, kind=continuity.NEWER_DATA, actor_kind="platform",
            actor_user_id=user_id, refs=[ref],
            payload={
                "summary": f"Data published a newer version: {changed}. A new link takes it.",
                "text": TOLD_TEXT.format(
                    name=f"{new['dataset']} v{new['version_number']}",
                    old=old["version_number"], changed=changed,
                ),
            },
        )  # fmt: skip
        going = await runs.open_run(db, workspace_id) is not None
    if going:
        continuity.deliver(app_state, workspace_id)
