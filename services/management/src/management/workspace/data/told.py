"""The cards the platform shows the researcher by itself (``logos_dataset.told``): worked out after
each operation on the record that wrote something, and written with it as ``researcher.shown``."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from logos_data.objects import DatasetVersion
from logos_dataset import told as core
from logos_dataset.phases import PHASES, PLAN
from logos_dataset.steps import STEP_WORDS
from sqlalchemy import select

from management.datasets.models import DatasetVersion as PlatformVersion
from management.workspace.data import service
from management.workspace.data.store import WorkspaceRecord
from management.workspace.models import StudyRecord
from management.workspace.record import append_record, object_id
from management.workspace.show import SHOWN

HOW_READ = "how_read"
#: the phases after the repairs of the data are decided
_REPAIRED = [key for key, _ in PHASES][[key for key, _ in PHASES].index("treat") + 1 :]


@dataclass
class Held:
    """What the cards rest on beside the core record: those shown, the researcher's words, and the
    file with what its Intake recorded."""

    shown: list[dict[str, Any]] = field(default_factory=list)
    said: str = ""
    name: str = "your table"
    details: dict[str, Any] = field(default_factory=dict)


async def held(db, workspace_id, opened_from) -> Held:
    rows = list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.in_((SHOWN, "turn.started")),
            )
            .order_by(StudyRecord.seq.asc())
        )
    )
    out = Held(
        shown=[r.payload for r in rows if r.kind == SHOWN and r.payload.get("key")],
        said="\n".join(str(r.payload.get("said") or "") for r in rows if r.kind != SHOWN),
    )
    version = await db.get(PlatformVersion, opened_from) if opened_from else None
    if version is not None:
        parent = version.parent_version_id and await db.get(
            PlatformVersion, version.parent_version_id
        )
        source = parent if version.kind == "intake" and parent else version
        out.name = source.original_filename or out.name
        out.details = version.source_details or {}
    return out


def due(record: WorkspaceRecord, workspace_id: UUID, given: Held) -> list[dict[str, Any]]:
    """The cards to show now."""
    if next(iter(record.items(DatasetVersion)), None) is None:
        return []
    work = service.cleaning(record)
    out = []
    keys = {x["key"] for x in given.shown}
    checked = any(f.source == "library" for f in work.findings())
    if checked and (key := f"{HOW_READ}:{work.version.id}") not in keys:
        card = core.how_read(work, given.name, given.details)
        ref = object_id(work.version.id, workspace_id)
        out.append({**card, "key": key, "evidence": [{**e, "ref": ref} for e in card["evidence"]]})
    pictures = [x for x in given.shown if x.get("column")]
    opened = PLAN.current(record) in _REPAIRED
    start = len(record.lines)
    picture = core.first_picture(work, given.said, pictures[-1] if pictures else None, opened)
    if picture is None:
        record.back_to(start)  # a look nobody was shown is no look
    else:
        ref = object_id(picture["picture"]["source"], workspace_id)
        picture["picture"]["source"] = ref
        out.append({**picture, "evidence": [{**e, "ref": ref} for e in picture["evidence"]]})
    return out


async def show(db, workspace_id, card: dict[str, Any], user_id) -> None:
    await append_record(
        db, workspace_id, kind=SHOWN, actor_kind="platform", actor_user_id=user_id,
        payload={"summary": card["headline"][:300], **card},
    )  # fmt: skip


def objection(step: Any, text: str, ref: str) -> dict[str, Any]:
    """The card of an objection of the independent reviewer to a change they approved."""
    what = STEP_WORDS.get(step.kind, step.kind)
    said = hashlib.sha256(text.encode()).hexdigest()[:12]
    return {
        "headline": f"The independent reviewer disagrees with a change you approved: {what}, on "
        f"{', '.join(step.columns)}.",
        "evidence": [{"says": text, "source": "the independent reviewer", "ref": ref}],
        "picture": None,
        "unsure": "Both sides' evidence held up when it was run again. Should the change stay?",
        "undo": "Say so, and the change is taken back: your file itself is unchanged.",
        "key": f"objection:{step.id}:{said}",
    }
