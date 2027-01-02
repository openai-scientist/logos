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
from management.workspace.data.store import WorkspaceRecord, data_id
from management.workspace.models import StudyRecord
from management.workspace.record import append_record
from management.workspace.show import SHOWN

HOW_READ = "how_read"
#: the phases after the repairs of the data are decided
_REPAIRED = [key for key, _ in PHASES][[key for key, _ in PHASES].index("treat") + 1 :]


@dataclass
class Held:
    """What the cards rest on beside the core record: those shown, and the file with what its
    Intake recorded."""

    shown: list[dict[str, Any]] = field(default_factory=list)
    name: str = "your table"
    details: dict[str, Any] = field(default_factory=dict)


async def held(db, workspace_id, opened_from) -> Held:
    rows = list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind == SHOWN,
            )
            .order_by(StudyRecord.seq.asc())
        )
    )
    out = Held(
        shown=[r.payload for r in rows if r.payload.get("key")],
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
        ref = data_id(work.version.id, workspace_id, record.floor)
        out.append({**card, "key": key, "evidence": [{**e, "ref": ref} for e in card["evidence"]]})
    pictures = [x for x in given.shown if x.get("column")]
    opened = PLAN.current(record) in _REPAIRED
    start = len(record.lines)
    picture = core.first_picture(work, pictures[-1] if pictures else None, opened)
    if picture is None:
        record.back_to(start)  # a look nobody was shown is no look
    else:
        ref = data_id(picture["picture"]["source"], workspace_id, record.floor)
        picture["picture"]["source"] = ref
        out.append({**picture, "evidence": [{**e, "ref": ref} for e in picture["evidence"]]})
    return out


async def show(db, workspace_id, card: dict[str, Any], user_id) -> None:
    await append_record(
        db, workspace_id, kind=SHOWN, actor_kind="platform", actor_user_id=user_id,
        payload={"summary": card["headline"][:300], **card},
    )  # fmt: skip


def objection(steps: list[Any], point: dict[str, Any], ref: str) -> dict[str, Any]:
    """The card of one objection of the independent reviewer (as ``critic._judge`` left it), with
    every change they approved that it is about."""
    text = point["text"]
    stood = (
        f"Not all the evidence held up: {point['reason']}."
        if point.get("unreproduced") or point.get("lost")
        else "Every run it cites gave the same output again."
        if point.get("replays")
        else "It cites no run, so nothing was run again."
    )
    what = list(dict.fromkeys(
        f"{STEP_WORDS.get(s.kind, s.kind)}, on {', '.join(s.columns)}" for s in steps))  # fmt: skip
    said = hashlib.sha256(text.encode()).hexdigest()[:12]
    return {
        "headline": f"The independent reviewer disagrees with "
        f"{'a change' if len(steps) == 1 else 'changes'} you approved: {'; '.join(what)}.",
        "evidence": [{"says": text, "source": "the independent reviewer", "ref": ref}],
        "picture": None,
        "unsure": f"{stood} Should {'the change' if len(steps) == 1 else 'they'} stay?",
        "undo": "Say so, and what you do not want is taken back: your file itself is unchanged.",
        "key": f"objection:{'+'.join(s.id for s in steps)}:{said}",
    }
