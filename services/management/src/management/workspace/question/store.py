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

import json
from typing import Any
from uuid import UUID

from logos_agent import Refused
from logos_data.objects import Look, PhaseEntered, PhaseSummary, Stored
from logos_data.product import ProductDraft, sha256
from logos_data.record import MemoryRecord
from logos_question import data_view, feasibility
from logos_question.framing import HYPOTHESIS_WITHDRAWN
from logos_question.objects import (
    Appraisal,
    DataHandoffRef,
    Decision,
    EvidenceComparison,
    EvidenceFinding,
    ExtractionLimit,
    FullText,
    Gap,
    Handed,
    Hypothesis,
    Protocol,
    Purpose,
    Question,
    ScreeningDecision,
    SearchRun,
    SourceCard,
    Stopped,
    StudyGroup,
)
from logos_question.phases import PLAN, handed_of, publication_basis
from logos_question.rules import QUESTION_WITHDRAWN
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import intake, kinds, objects, products
from management.workspace.models import StudyRecord, Workspace
from management.workspace.objects import creation
from management.workspace.opened import rows_opened
from management.workspace.record import (
    CAUSATION,
    CORE,
    PHASE_ENTERED,
    Actor,
    append_record,
    core_events,
    core_lines,
    expect,
    object_id,
    parse,
    replay,
    study_writes,
)
from management.workspace.record import head as record_head

KIND_PREFIX = "question."


def object_kind(item: Stored) -> str:
    return KIND_PREFIX + type(item).__name__.lower()


#: What a new data version leaves as it was: what the literature says and what the answer is for.
LITERATURE = (
    Appraisal, EvidenceComparison, EvidenceFinding, ExtractionLimit, FullText, Gap, Protocol,
    ScreeningDecision, SearchRun, SourceCard, StudyGroup,
)  # fmt: skip


def _carried(rows, selected_only: bool) -> tuple[list[StudyRecord], list[dict[str, str]]]:
    """Of the work before a new Data link: the rows that go on as they are, and the questions and
    hypotheses that rest on the data before, to be looked at again (the latest of each, but one
    taken back). A person who chose only selected sources for the new Run gets no earlier paper in
    it. The looks at the outcome go on always: a hypothesis written again after them was not
    written before them."""
    kept: list[StudyRecord] = []
    again: dict[str, dict[str, str]] = {}
    for row in rows:
        if CORE not in (row.payload or {}):
            continue
        item = parse(row.payload[CORE])
        if isinstance(item, Purpose | Look) or (isinstance(item, LITERATURE) and not selected_only):
            kept.append(row)
        elif isinstance(item, Question | Hypothesis):
            for old in item.based_on:
                again.pop(old, None)
            text = item.text if isinstance(item, Question) else item.statement
            again[item.id] = {"id": item.id, "kind": type(item).__name__.lower(), "text": text}
        elif isinstance(item, Decision) and item.stop in (QUESTION_WITHDRAWN, HYPOTHESIS_WITHDRAWN):
            again.pop(item.subject, None)
    return kept, list(again.values())


class QuestionRecord(MemoryRecord):
    """The question Workspace's own lines; ``new_lines`` are what the operation appended.
    ``data_workspace``: the data Workspace read, if any; ``facts``: what its handoff package says
    of the data (``logos_data.facts``), the only thing of it this stage reads; ``pinned``:
    whether they come from a pinned package, or from the data Workspace as it stands."""

    data_handoff: DataHandoffRef | None = None
    question_intake: dict[str, Any] | None = None
    pin_status: str = "na"
    pin_reason: str | None = None
    run_id: str | None = None
    #: the questions and hypotheses made on the data before this Run's (``_carried``)
    look_again: list[dict[str, str]] = []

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
        self.object_ids: dict[str, str] = {}
        #: the sequence of the last research event when it was read (``record.expect``)
        self.head = head

    def new_lines(self) -> list[str]:
        return self.lines[self.loaded :]

    def ref(self, item: Stored, workspace_id: UUID) -> dict[str, Any]:
        selected = self.object_ids.get(item.id)
        if selected is None:
            selected = object_id(item.id, UUID(self.run_id) if self.run_id else workspace_id)
        return objects.ref(object_kind(item), selected, 1)


async def data_workspace(db: AsyncSession, workspace: Workspace) -> Workspace | None:
    """The data Workspace the question stage reads: the one whose object this Workspace pinned
    (a data handoff accepted through a link), the latest pin first. With no such pin, the
    project's data Workspace when it has exactly one; with several and none pinned, none: which
    one is the researcher's to pin, never the code's to guess."""
    fallback = None
    for pinned in reversed(await intake.inputs(db, workspace)):
        if pinned.source_workspace_id is None:
            continue
        source = await db.get(Workspace, pinned.source_workspace_id)
        if source is None or source.kind != "data":
            continue
        made = await creation(db, workspace.project_id, pinned.object_id, pinned.version)
        if made is not None and made.object_kind == objects.DATA_HANDOFF:
            return source
        if fallback is None:
            fallback = source
    if fallback is not None:
        return fallback
    if await intake.current(db, workspace) is not None:
        return None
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
    reads the data Workspace as it stands. A newer version published since is not read: the
    question stands on what it was asked of, and an open plan follows the newest by itself."""
    for pinned in reversed(await intake.inputs(db, workspace)):
        if pinned.source_workspace_id != data.id:
            continue
        made = await creation(db, workspace.project_id, pinned.object_id, pinned.version)
        if made is not None:
            return made.seq
    return None


async def _pinned_handoff(
    db: AsyncSession, workspace: Workspace, data: Workspace
) -> StudyRecord | None:
    for pin in reversed(await intake.inputs(db, workspace)):
        if pin.source_workspace_id != data.id:
            continue
        row = await creation(db, workspace.project_id, pin.object_id, pin.version)
        if row is not None and row.object_kind == objects.DATA_HANDOFF:
            return row
    return None


async def with_openings(
    db: AsyncSession, project_id: UUID, facts: dict[str, Any]
) -> dict[str, Any]:
    """``facts`` with what was opened of the rows kept aside since the package was frozen."""
    seal = facts.get("seal")
    opened = await rows_opened(db, project_id, seal["id"]) if seal and seal.get("id") else None
    if opened is None:
        return facts
    said = opened.text or "these rows were already opened for a final check"
    return {**facts, "seal": {**seal, "opened": said}}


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
            # the rows this package was made of, whatever step the data stage takes next
            "clean_version": (contract.get("clean_version") or {}).get("id"),
            "readiness": (contract.get("readiness") or {}).get("level"),
            "outcome": {
                "column": contract.get("outcome"),
                "positive_class": contract.get("positive_class"),
            },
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
            return {**await with_openings(db, workspace.project_id, frozen), **carried}, True
        built = kinds.kind_of(data.kind).facts
        live = await built(db, data, made.seq)
        return {**await with_openings(db, workspace.project_id, live), **carried}, False
    # no package frozen yet: the source kind builds its facts from its own record
    built = kinds.kind_of(data.kind).facts
    live = await built(db, data, await pinned_at(db, workspace, data))
    return await with_openings(db, workspace.project_id, live), False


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
    run = await intake.current(db, workspace)
    selected_docs = run.data["question_intake"]["documents"] if run else []
    return await products.publication(
        db, workspace,
        ProductDraft(
            product_schema="logos.question-handoff/" + document["schema_version"],
            result={"outcome": "stopped" if document["outcome"] == "stopped" else "produced",
                    "content_sha256": sha256(data), "document_sha256": item.document_sha256},
            inputs=[
                *([item.data_handoff.model_dump()] if item.data_handoff else []),
                *[{"kind": "project_document", "id": d["file_id"], "sha256": d["sha256"]}
                  for d in selected_docs],
            ],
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
    db: AsyncSession, workspace: Workspace, *, withdrawn: bool = False
) -> QuestionRecord:
    """``withdrawn``: read the facts of a pinned version nobody may use any more too, to compare
    the question with what it was; never to work on it."""
    run = await intake.current(db, workspace)
    data = await data_workspace(db, workspace)
    made = None if data is None else await _pinned_handoff(db, workspace, data)
    manifest = products.verified(made) if made is not None else None
    pin_reason = None
    if run is not None and run.data["question_intake"]["mode"] == "dsw":
        binding = run.data.get("question_data") or {}
        if made is None:
            pin_reason = (
                "No verified data publication is available for this Run. Accept a Data Link."
            )
        else:
            pin_reason = await intake.unavailable_publication(db, made, manifest, binding)
        if pin_reason and not (withdrawn and made is not None):
            data = None
    facts, pinned = (None, False) if data is None else await package_facts(db, workspace, data)
    again: list[dict[str, str]] = []
    if run is not None:
        before = []
        if run.carries_after is not None:
            earlier = await db.scalars(
                core_events(workspace.id, KIND_PREFIX)
                .where(StudyRecord.seq > run.carries_after, StudyRecord.seq < run.start_seq)
                .order_by(StudyRecord.seq.asc())
            )
            sources = run.data["question_intake"]["public_sources"]
            before, again = _carried(earlier, sources == "selected_only")
        scoped = before + list(
            await db.scalars(
                core_events(workspace.id, KIND_PREFIX)
                .where(StudyRecord.seq > run.start_seq)
                .order_by(StudyRecord.seq.asc())
            )
        )
        own = core_lines(scoped)
    else:
        scoped = []
        own = await replay(db, workspace.id, KIND_PREFIX)
    record = QuestionRecord(own, data, facts, pinned, await record_head(db, workspace.id))
    record.run_id = run.id if run else None
    record.look_again = again
    record.object_ids = {
        parse(row.payload[CORE]).id: row.object_id
        for row in scoped
        if CORE in (row.payload or {}) and row.object_id
    }
    record.question_intake = run.data["question_intake"] if run is not None else None
    record.pin_reason = pin_reason
    record.pin_status = "fail" if pin_reason else ("pass" if pinned else "na")
    if data is not None and made is not None:
        record.data_handoff = DataHandoffRef(
            workspace_id=str(data.id),
            object_id=made.object_id,
            version=made.version,
            product_sha256=manifest["sha256"] if manifest else None,
        )
    return record


async def read_pinned(
    db: AsyncSession, workspace: Workspace, object_id, version, topic, query, cursor
) -> dict | None:
    """``read_input`` of the data handoff this Workspace pinned: what it says on ``topic``, or
    None for its publication itself (read as any object). Refused for another handoff."""
    study = await load(db, workspace)
    binding = study.data_handoff
    if binding is None or (binding.object_id, binding.version) != (object_id, version):
        raise Refused(study.pin_reason or "this data handoff is outside the Run's pin")
    if topic == "publication":
        return None
    return read_facts(study, topic or "overview", query, cursor)


def read_facts(record: QuestionRecord, topic: str, query: str | None, cursor: int) -> dict:
    """Page the data publication's recorded observations. Every item stays with its source ref."""
    facts = record.facts or {}
    ref = record.data_handoff
    sections = {
        "dictionary": facts.get("dictionary", []) + facts.get("timing", []),
        "profile": [
            {
                "column": c,
                "role": facts.get("roles", {}).get(c),
                "distinct": facts.get("distinct", {}).get(c),
                "known_before": facts.get("known_before", {}).get(c),
            }
            for c in facts.get("columns", [])
        ],
        "findings": facts.get("findings", []),
        "transformations": facts.get("transformations", []) + facts.get("features", []),
        "candidates": facts.get("candidates", []),
        "patterns": facts.get("patterns", []),
        "analyses": facts.get("analyses", []),
        "constraints": facts.get("data_constraints", []) + facts.get("limitations", []),
        "exposure": ([facts["seal"]] if facts.get("seal") else []) + facts.get("looks", []),
    }
    publication = {**(facts.get("publication") or {}), **ref.model_dump()}
    depth = "published" if record.pinned else "legacy_reconstructed"
    if topic == "overview":
        view = data_view.read(record, None, record.facts)
        return {
            "ref": f"input:{ref.object_id}@{ref.version}",
            "publication": publication,
            "topic": topic,
            "depth": depth,
            "status": "available",
            "readiness": facts.get("readiness"),
            "outcome": facts.get("outcome"),
            "row_scope": {
                "total_dataset_rows": view.rows,
                "held_out_confirmation_rows": view.confirmation_rows,
                "unseen_confirmation_rows": feasibility.unseen_rows(view),
            },
            "topics": {name: len(items) for name, items in sections.items()},
        }
    if topic not in sections:
        raise Refused(f"choose a topic: {', '.join(sections)}")
    needle = (query or "").strip().casefold()
    exact = [
        item
        for item in sections[topic]
        if needle
        and topic in ("dictionary", "profile")
        and str(item.get("column")).casefold() == needle
    ]
    matches = exact or [
        item
        for item in sections[topic]
        if not needle
        or needle
        in json.dumps(
            item.get("column") if topic == "profile" else item, ensure_ascii=False, default=str
        ).casefold()
    ]
    start = max(0, cursor)
    end = start + 20
    return {
        "ref": f"input:{ref.object_id}@{ref.version}",
        "publication": publication,
        "topic": topic,
        "depth": depth,
        "status": "available" if matches else "missing",
        "items": matches[start:end],
        "next_cursor": end if end < len(matches) else None,
    }


async def handoff_current(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, *, data: bool = True
) -> bool:
    """Check whether an accepted or pending handoff still describes the current study.
    ``data`` false: also when its data version was withdrawn, for a reader on a later one."""
    try:
        record = await load(db, workspace, withdrawn=not data)
        if record.question_intake:
            await intake.check_documents(db, workspace.project_id, record.question_intake)
    except APIError:
        return False
    current = handed_of(record)
    binding = record.data_handoff
    if binding is not None and snapshot.data_handoff and not snapshot.data_handoff.product_sha256:
        # A snapshot published before the product hash was recorded still pins its exact version.
        binding = binding.model_copy(update={"product_sha256": None})
    return current is not None and current.id == snapshot.id and binding == snapshot.data_handoff


def handoff_basis(record: QuestionRecord, run_id: str) -> str:
    return sha256(
        {
            "research": publication_basis(record),
            "run": run_id,
            "pin": record.data_handoff.model_dump() if record.data_handoff else None,
            "intake": record.question_intake,
            "integrity": record.pin_reason,
        }
    )


async def approved_card(
    db: AsyncSession,
    workspace: Workspace,
    user_id,
    tool_name: str,
) -> tuple[str, dict]:
    """Find the exact approval and preview that authorized the executing tool call."""
    cause = CAUSATION.get()
    started = await db.get(StudyRecord, cause) if cause else None
    if started is None or started.workspace_id != workspace.id:
        raise Refused("This decision needs a researcher approval card.")
    call_id = started.payload.get("call_id")
    rows = list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace.id,
                StudyRecord.actor_user_id == user_id,
                StudyRecord.correlation_id == started.correlation_id,
                StudyRecord.kind.in_(("approval.requested", "approval.decided")),
                StudyRecord.payload["call_id"].as_string() == call_id,
                StudyRecord.payload["tool"].as_string() == tool_name,
            )
            .order_by(StudyRecord.seq.asc())
        )
    )
    previewed = next(
        (r for r in rows if r.kind == "approval.requested" and r.payload.get("preview")), None
    )
    latest = next((r for r in reversed(rows) if r.kind == "approval.decided"), None)
    if previewed is None or latest is None or latest.payload.get("decision") != "approved":
        raise Refused("This decision needs a researcher approval of its preview.")
    return str(previewed.id), previewed.payload["preview"]


def _summary(item: Stored) -> str:
    match item:
        case SearchRun():
            return (
                f"Searched {'; '.join(item.queries)}. Retrieved {item.found} records "
                f"and kept {len(item.papers)} distinct reports for screening."
            )
        case ScreeningDecision():
            return f"{item.round}: {item.paper_id} {item.outcome}. {item.reason}"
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


async def add(app_state, workspace: Workspace, actor: Actor, made: Stored) -> dict[str, Any]:
    """Put one object on the study's record, in a write of its own; returns it."""
    async with study_writes(app_state, workspace.id) as db:
        record = await load(db, workspace)
        record.append(made)
        await flush(db, workspace, record, actor)
    return made.model_dump(mode="json")


async def flush(
    db: AsyncSession, workspace: Workspace, record: QuestionRecord, actor: Actor
) -> list[dict[str, Any]]:
    """Write every object the operation appended as records of ``workspace``; returns their refs."""
    refs: dict[str, dict[str, Any]] = {}
    for line in record.lines[: record.loaded]:
        item = parse(line)
        refs[item.id] = record.ref(item, workspace.id)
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
        mine = refs[item.id] = record.ref(item, workspace.id)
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
