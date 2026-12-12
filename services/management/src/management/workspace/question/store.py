"""The question core's record kept in the platform's Study Record.

The question stage reads the data stage directly: before an operation, the core lines of the
data Workspace it reads (``data_workspace``: the one it pinned, ``data.*``) and the question
Workspace's own lines (``question.*``) are read into one ``QuestionRecord``. The core runs on
it; then every object it appended becomes a record of the question Workspace, in order.
Nothing is ever written to the data Workspace.

Each core object is a Workspace object of kind ``question.<type>`` whose id is the core's content
id with the Workspace's mark; the core line is kept in ``payload.core``.
"""

from __future__ import annotations

from typing import Any

from logos_data.objects import PhaseEntered, PhaseSummary, Stored
from logos_data.product import ProductDraft, sha256
from logos_data.record import MemoryRecord
from logos_question.objects import (
    DataHandoffRef,
    Decision,
    Handed,
    Hypothesis,
    Question,
    Stopped,
)
from logos_question.phases import PLAN, handed_of
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace import kinds, objects, products
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import (
    CORE,
    Actor,
    append_record,
    expect,
    object_id,
    parse,
    replay,
)
from management.workspace.record import head as record_head

KIND_PREFIX = "question."
PHASE_ENTERED = "phase.entered"


def object_kind(item: Stored) -> str:
    return KIND_PREFIX + type(item).__name__.lower()


class QuestionRecord(MemoryRecord):
    """The question Workspace's own lines; ``new_lines`` are what the operation appended.
    ``data_workspace``: the data Workspace read, if any; ``facts``: what its handoff package says
    of the data (``logos_data.facts``), the only thing of it this stage reads; ``pinned``:
    whether they come from a pinned package, or from the data Workspace as it stands."""

    data_handoff: DataHandoffRef | None = None

    def __init__(
        self,
        own_lines: list[str],
        data_workspace=None,
        facts: dict[str, Any] | None = None,
        pinned: bool = False,
        head: int = 0,
    ) -> None:
        super().__init__()
        self.lines = list(own_lines)
        self.loaded = len(self.lines)
        self.data_workspace = data_workspace
        self.facts = facts
        self.pinned = pinned
        #: the sequence of the last research event when it was read (``record.expect``)
        self.head = head

    def new_lines(self) -> list[str]:
        return self.lines[self.loaded :]


async def data_workspace(db: AsyncSession, workspace: Workspace) -> Workspace | None:
    """The data Workspace the question stage reads: the one whose object this Workspace pinned
    (a data handoff accepted through a link), the latest pin first. With no such pin, the
    project's data Workspace when it has exactly one; with several and none pinned, none: which
    one is the researcher's to pin, never the code's to guess."""
    fallback = None
    for pinned in reversed(await objects.active_inputs(db, workspace.id)):
        if pinned.source_workspace_id is None:
            continue
        source = await db.get(Workspace, pinned.source_workspace_id)
        if source is None or source.kind != "data":
            continue
        made = await objects.creation(db, workspace.project_id, pinned.object_id, pinned.version)
        if made is not None and made.object_kind == "data.handoff":
            return source
        if fallback is None:
            fallback = source
    if fallback is not None:
        return fallback
    found = list(
        await db.scalars(
            select(Workspace)
            .where(Workspace.project_id == workspace.project_id, Workspace.kind == "data")
            .limit(2)
        )
    )
    return found[0] if len(found) == 1 else None


async def pinned_at(db: AsyncSession, workspace: Workspace, data: Workspace) -> int | None:
    """Where the question stage's view of ``data`` ends: the record that made the version of the
    object it pinned from that Workspace (a data handoff); None when it pinned none, and then it
    reads the data Workspace as it stands. A newer version published since is not read: the pin
    says which one the study rests on, and moving it is the researcher's choice."""
    for pinned in reversed(await objects.active_inputs(db, workspace.id)):
        if pinned.source_workspace_id != data.id:
            continue
        made = await objects.creation(db, workspace.project_id, pinned.object_id, pinned.version)
        if made is not None:
            return made.seq
    return None


async def _pinned_handoff(
    db: AsyncSession, workspace: Workspace, data: Workspace
) -> StudyRecord | None:
    for pin in reversed(await objects.active_inputs(db, workspace.id)):
        if pin.source_workspace_id != data.id:
            continue
        row = await objects.creation(db, workspace.project_id, pin.object_id, pin.version)
        if row is not None and row.object_kind == "data.handoff":
            return row
    return None


async def package_facts(
    db: AsyncSession, workspace: Workspace, data: Workspace
) -> tuple[dict[str, Any], bool]:
    """Return facts from the data Workspace and whether they were frozen. A pinned
    ``data.handoff`` carries its facts, frozen with the published version. With no pin (the
    project's one data Workspace), or a package frozen before it carried facts, the data kind
    builds them as its record stands up to the pin (``WorkspaceKind.facts``)."""
    made = await _pinned_handoff(db, workspace, data)
    if made is not None:
        manifest = products.verified(made)
        payload = made.payload.get("data") or {}
        frozen = payload.get("facts")
        contract = payload.get("research_contract", {})
        carried = {
            "readiness": (contract.get("readiness") or {}).get("level"),
            "data_constraints": contract.get("constraints", []),
            "limitations": contract.get("limitations", []),
            "dictionary": contract.get("dictionary", []),
            "publication": {
                "workspace_id": str(data.id),
                "dataset_version_id": payload.get("dataset_version_id"),
                "sha256": manifest["result"].get("dataset_sha256") if manifest else None,
            },
        }
        if frozen:
            return {**frozen, **carried}, True
        built = kinds.kind_of(data.kind).facts
        return {**await built(db, data, made.seq), **carried}, False
    # no package frozen yet: the source kind builds its facts from its own record
    built = kinds.kind_of(data.kind).facts
    return await built(db, data, await pinned_at(db, workspace, data)), False


async def _product(
    db: AsyncSession,
    workspace: Workspace,
    item: Handed,
    data: dict,
    actor: Actor,
) -> dict[str, Any]:
    previous = await db.scalar(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace.id,
               StudyRecord.object_kind == "question.handed", StudyRecord.kind == "object.committed")
        .order_by(StudyRecord.seq.desc()).limit(1)
    )  # fmt: skip
    prior = products.verified(previous) if previous is not None else None
    version = prior["product"]["version"] + 1 if prior else 1
    document = item.document or {}
    readiness = document.get("readiness")
    return await products.publication(
        db, workspace,
        ProductDraft(
            product_schema="logos.question-handoff/" + document["schema_version"],
            result={"outcome": "stopped" if document["outcome"] == "stopped" else "produced",
                    "content_sha256": sha256(data), "document_sha256": item.document_sha256},
            inputs=[item.data_handoff.model_dump()] if item.data_handoff else [],
            evidence=[{"id": card["id"], "stance": card.get("stance"),
                       "quote_checked": card["quote_checked"]}
                      for card in document["evidence"]["cards"]],
            exposure=[{"hypothesis_id": h["id"], "look": h["look"], "looked": h["looked"]}
                      for h in document["hypotheses"]],
            quality={"critique": document.get("critique"), "ethics": document["ethics"]},
            readiness=[readiness] if readiness else [],
            constraints=document.get("data_constraints", []),
            open_items=[{"text": text} for text in document["limitations"]],
        ), kind="question.handed", product_id=f"{workspace.id}:research", version=version,
        previous={"version": version - 1, "sha256": prior["sha256"]} if prior else None,
        actor_user_id=actor.user_id if actor.kind == "user" else None,
    )  # fmt: skip


async def load(
    db: AsyncSession,
    workspace: Workspace,
    *,
    capture_data_handoff: bool = False,
) -> QuestionRecord:
    data = await data_workspace(db, workspace)
    facts, pinned = (None, False) if data is None else await package_facts(db, workspace, data)
    own = await replay(db, workspace.id, KIND_PREFIX)
    record = QuestionRecord(own, data, facts, pinned, await record_head(db, workspace.id))
    if capture_data_handoff and data is not None:
        made = await _pinned_handoff(db, workspace, data)
        if made is not None:
            manifest = products.verified(made)
            record.data_handoff = DataHandoffRef(
                workspace_id=str(data.id),
                object_id=made.object_id,
                version=made.version,
                product_sha256=manifest["sha256"] if manifest else None,
            )
    return record


async def handoff_current(db: AsyncSession, workspace: Workspace, snapshot: Handed) -> bool:
    """Check whether an accepted or pending handoff still describes the current study."""
    record = await load(db, workspace, capture_data_handoff=True)
    current = handed_of(record)
    binding = record.data_handoff
    if binding is not None and snapshot.data_handoff and not snapshot.data_handoff.product_sha256:
        # A snapshot published before the product hash was recorded still pins its exact version.
        binding = binding.model_copy(update={"product_sha256": None})
    return current is not None and current.id == snapshot.id and binding == snapshot.data_handoff


def _summary(item: Stored) -> str:
    match item:
        case Question():
            chosen = f", chosen by {item.chosen_by}" if item.chosen_by else ""
            return f"Question ({item.family}, ceiling {item.ceiling}{chosen}): {item.text}"
        case Hypothesis():
            return f"Hypothesis ({item.form}): {item.statement}"
        case Decision():
            return f"Decision at {item.stop} on {item.subject}: {item.choice}"
        case PhaseEntered():
            moved = f" from {item.from_phase}" if item.from_phase else ""
            why = f": {item.reason}" if item.reason else ""
            return f"Entered phase {item.phase}{moved} ({item.by}){why}."
        case Stopped():
            return f"Stopped ({item.by}): {item.why}"
        case PhaseSummary():
            left = f"; {len(item.carried)} carried to the handoff" if item.carried else ""
            return f"Left phase {item.phase} ({item.by}): {item.text}{left}."
        case _:
            return f"{type(item).__name__}."


async def flush(
    db: AsyncSession, workspace: Workspace, record: QuestionRecord, actor: Actor
) -> list[dict[str, Any]]:
    """Write every object the operation appended as records of ``workspace``; returns their refs."""
    refs: dict[str, dict[str, Any]] = {}
    for line in record.lines[: record.loaded]:
        item = parse(line)
        refs[item.id] = objects.ref(object_kind(item), object_id(item.id, workspace.id), 1)
    actor_args = {
        "actor_kind": actor.kind,
        "actor_user_id": actor.user_id,
        "actor_label": actor.label,
    }
    if record.new_lines():
        await expect(db, workspace.id, record.head)
    written = []
    for line in record.new_lines():
        item = parse(line)
        if item.id in refs:  # the same content again: the object is already on the record
            continue
        mine = refs[item.id] = objects.ref(object_kind(item), object_id(item.id, workspace.id), 1)
        summary = _summary(item)
        payload = {"summary": summary, "data": item.model_dump(mode="json"), CORE: line}
        if isinstance(item, Handed) and item.document is not None:
            payload["product"] = await _product(db, workspace, item, payload["data"], actor)
        await append_record(
            db,
            workspace.id,
            kind="object.committed",
            payload=payload,
            based_on=[refs[b] for b in item.based_on if b in refs],
            object_id=mine["id"],
            object_kind=mine["kind"],
            version=1,
            status="committed",
            **actor_args,
        )
        if isinstance(item, PhaseEntered) and item.plan == PLAN.name:
            await append_record(
                db,
                workspace.id,
                kind=PHASE_ENTERED,
                payload={"summary": summary, **item.model_dump(mode="json")},
                refs=[mine],
                **actor_args,
            )
        written.append(mine)
    return written


async def draft_data_source(db: AsyncSession, workspace: Workspace) -> Workspace | None:
    """Only a study without a pinned publication needs dynamic readiness from the data host."""
    source = await data_workspace(db, workspace)
    if source is not None and await _pinned_handoff(db, workspace, source) is None:
        return source
    return None


async def readiness_of(app_state, data: Workspace | None, actor: Actor) -> str | None:
    """The level the data Workspace's clean version reaches, as the data kind says
    (``WorkspaceKind.readiness``); None with no data Workspace."""
    if data is None:
        return None
    return await kinds.kind_of(data.kind).readiness(app_state, data, actor)
