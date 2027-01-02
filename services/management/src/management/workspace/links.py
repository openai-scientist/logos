"""A link between two Workspaces: the one way a result of one Workspace reaches another.

1. A member who contributes asks for it: from one finished Run of the source Workspace, the
   items it hands on (a Dataset Workspace: the ``data.handoff`` it committed in that Run), to a
   target Workspace of the next kind (a question Workspace: Hypothesis).
2. A Project Manager decides on the version they read: approve (the items approved, with the
   conditions or limits that go with them, and comments), request changes or reject.
3. The requester is told: the decision, its reason and comments, what was approved, the
   conditions.
4. The requester answers an approval: accept (run what was approved) or decline (nothing runs).
   The Project Manager may pass it on in the same step (``decide`` then ``respond`` with
   ``passed_on_by``): asking was already the requester's yes.
   Asked for changes, they revise the request (a new submission the PM decides again) or
   withdraw it.
5. Only an accepted link reaches the target: the approved versions are pinned there, and a Run a
   researcher starts from them names the source Run and the link in its lineage and keeps the
   conditions of the approval. The Runs open there go on with what they were started from.

The link is a ``link.request`` object of the source Workspace whose every step is a new version
holding the whole state, so the versions are its history and each decision names the version it
was made on. The target Workspace's stream is told at each step. Nothing of the source is copied
or imported into the target: what it reads is the pinned version of a committed object."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from logos_agent.events import NOT_INDEPENDENT
from logos_dataset.phases import PLAN as DATA
from logos_question.handoff import HandoffRefused, read_snapshot
from logos_question.objects import Handed
from logos_question.phases import PLAN as QUESTION
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import other_managers
from management.core.clock import as_utc
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.notifications.service import notify_project_members
from management.workspace import (
    intake,
    kinds,
    objects,
    plain,
    products,
    runs,
    settled,
)
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record

LINK = runs.LINK
SUBMITTED, CHANGES, APPROVED, REJECTED = "submitted", "changes_requested", "approved", "rejected"
WITHDRAWN, ACCEPTED, DECLINED = "withdrawn", "accepted", "declined"
OPEN = (SUBMITTED, CHANGES, APPROVED)
#: a question handed on whose study moved since, and what clears it
STUDY_CHANGED = "The study changed after this: hand it on again from the Workspace it came from."
DECISIONS = {"approve": APPROVED, "request_changes": CHANGES, "reject": REJECTED}
STATUS_TEXT = {
    SUBMITTED: "waiting for review",
    CHANGES: "changes requested",
    APPROVED: "approved",
    REJECTED: "rejected",
    WITHDRAWN: "withdrawn",
    ACCEPTED: "accepted to run",
    DECLINED: "not run",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


async def _versions(db: AsyncSession, study_id: UUID, link_id: str) -> list[StudyRecord]:
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.study_id == study_id,
                StudyRecord.object_id == link_id,
                StudyRecord.object_kind == LINK,
            )
            .execution_options(include_all_runs=True)
            .order_by(StudyRecord.version.asc())
        )
    )


async def current(db: AsyncSession, study_id: UUID, link_id: str) -> StudyRecord:
    found = await _versions(db, study_id, link_id)
    if not found:
        raise APIError(404, "NOT_FOUND", "Link request was not found")
    return found[-1]


def item(row: StudyRecord) -> dict[str, Any]:
    """A link as the API shows it: its state at this version."""
    return {
        "id": row.object_id,
        "version": row.version,
        "status": row.status,
        "status_text": STATUS_TEXT.get(str(row.status)),
        **(row.payload.get("data") or {}),
    }


async def approved_record(
    db: AsyncSession,
    study_id: UUID,
    data: dict,
    approved: dict,
) -> StudyRecord:
    key = approved["object_id"], approved["version"]
    row = await objects.creation(db, study_id, *key)
    if (
        row is None
        or row.object_kind != approved["kind"]
        or str(row.workspace_id) != data["source"]["workspace_id"]
    ):
        raise APIError(409, "HANDOFF_UNAVAILABLE", "The approved publication is missing")
    manifest = products.verified(row)
    preview = next(i["preview"] for i in data["items"] if (i["object_id"], i["version"]) == key)
    if (manifest["sha256"] if manifest else None) != preview.get("product_sha256"):
        raise APIError(409, "PRODUCT_INTEGRITY", "The approved product hash changed")
    return row


async def question_run_source(
    db: AsyncSession, workspace: Workspace, link_id: str
) -> tuple[dict, dict, dict, list[str]]:
    """Resolve exactly one accepted data handoff and its still-active pin for a new Run."""
    from management.workspace.run_scope import requested_run

    token = requested_run.set(None)
    try:
        row = await current(db, workspace.project_id, link_id)
        data = row.payload.get("data") or {}
        if (
            row.status != ACCEPTED
            or workspace.kind != "question"
            or data.get("target", {}).get("workspace_id") != str(workspace.id)
            or data.get("source", {}).get("kind") != "data"
        ):
            raise APIError(409, "HANDOFF_UNAVAILABLE", "Select an accepted Data to Question link")
        selection = data.get("question_intake")
        response = data.get("response") or {}
        decision = data.get("decision") or {}
        approved = decision.get("approved_items") or []
        pins = response.get("pins") or []
        if not selection or selection.get("mode") != "dsw" or len(approved) != 1 or len(pins) != 1:
            raise APIError(409, "HANDOFF_UNAVAILABLE", "The accepted link has no data intake")
        await intake.check_documents(db, workspace.project_id, selection)
        chosen = approved[0]
        pin = next(
            (
                pin
                for pin in await objects.active_inputs(db, workspace.id)
                if str(pin.id) == pins[0]
            ),
            None,
        )
        source = data["source"]
        if (
            pin is None
            or pin.object_id != chosen["object_id"]
            or pin.version != chosen["version"]
            or str(pin.source_workspace_id) != source["workspace_id"]
        ):
            raise APIError(409, "HANDOFF_UNAVAILABLE", "The approved input is no longer pinned")
        status = await objects.status_of(
            db, workspace.project_id, chosen["object_id"], chosen["version"]
        )
        if status != "committed":
            raise APIError(409, "ITEM_SUPERSEDED", "The approved publication was replaced")
        publication = await approved_record(db, workspace.project_id, data, chosen)
        preview = data["items"][0]["preview"]
        binding = response.get("question_data") or {
            **chosen,
            "workspace_id": source["workspace_id"],
            "run_id": source["run_id"],
            "product_sha256": preview.get("product_sha256"),
            "dataset_version_id": preview.get("dataset_version_id"),
            "dataset_sha256": preview.get("dataset_sha256"),
            "input_id": pins[0],
        }
        if (
            binding.get("input_id") != pins[0]
            or binding.get("object_id") != chosen["object_id"]
            or binding.get("version") != chosen["version"]
            or binding.get("workspace_id") != source["workspace_id"]
            or binding.get("run_id") != source["run_id"]
        ):
            raise APIError(409, "HANDOFF_UNAVAILABLE", "The accepted input does not match its link")
        unavailable = await intake.unavailable_publication(
            db, publication, products.verified(publication), binding
        )
        if unavailable:
            raise APIError(409, "HANDOFF_UNAVAILABLE", unavailable)
        lineage = {
            "link": {
                "id": link_id,
                "version": row.version,
                "source_workspace_id": source["workspace_id"],
                "source_run_id": source["run_id"],
                "source_run_number": source["run_number"],
                "approved_by": decision["by"],
                "decided_on": decision["on_version"],
            },
            "bound_by_links": [link_id],
        }
        return selection, binding, lineage, list(decision.get("conditions") or [])
    finally:
        requested_run.reset(token)


async def question_snapshots(db: AsyncSession, study_id: UUID, link: StudyRecord) -> list[Handed]:
    data = link.payload["data"]
    previews = {(i["object_id"], i["version"]): i["preview"] for i in data["items"]}
    snapshots = []
    for i in data["decision"]["approved_items"]:
        key = i["object_id"], i["version"]
        row = await approved_record(db, study_id, data, i)
        if row.object_kind != "question.handed":
            raise APIError(409, "HANDOFF_UNAVAILABLE", "The approved question handoff is missing")
        snapshot = Handed.model_validate(row.payload["data"])
        if snapshot.document_sha256 != previews[key].get("document_sha256"):
            raise APIError(409, "HANDOFF_UNAVAILABLE", "The approved handoff hash changed")
        try:
            read_snapshot(snapshot)
        except HandoffRefused as error:
            raise APIError(409, "HANDOFF_UNAVAILABLE", str(error)) from error
        snapshots.append(snapshot)
    return snapshots


async def _items(
    db: AsyncSession, source: Workspace, run: runs.Run, kind: str, asked: list[dict] | None
) -> list[dict[str, Any]]:
    """The items the link hands on: each a committed object of ``kind`` made in ``run`` (the
    last one when none is named), with what a reviewer reads of it."""
    # the records that made a version during the Run: a later record of an older version (its
    # supersession by this Run's newer one) stands for nothing the Run made
    made: dict[tuple[str, int], StudyRecord] = {}
    every = list(await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == source.id,
            StudyRecord.object_kind == kind,
            StudyRecord.kind == "object.committed",
        )
        .order_by(StudyRecord.seq.asc())
    ))  # fmt: skip
    for r in every:
        if run.holds(r.seq):
            made.setdefault((str(r.object_id), int(r.version or 0)), r)
    rows = list(made.values())
    if not rows and run.finished is not None and run.finished.payload["data"].get("handoff"):
        # the Run handed on what an earlier one published: nothing had changed
        rows = [r for r in every if r.seq <= run.end_seq][-1:]
    if not rows:
        raise APIError(422, "NOTHING_TO_HAND_ON", f"Run #{run.number:03d} made no {kind}")
    if asked:
        wanted = {(str(a["object_id"]), int(a["version"])) for a in asked}
        chosen = [r for r in rows if (r.object_id, r.version) in wanted]
        if len(chosen) != len(wanted):
            raise APIError(
                422, "NOT_IN_RUN", f"Each item must be a {kind} made in Run #{run.number:03d}"
            )
    else:
        chosen = rows[-1:]
    return [{"object_id": r.object_id, "kind": r.object_kind, "version": r.version,
             "summary": (r.payload or {}).get("summary"), "preview": preview(r)}
            for r in chosen]  # fmt: skip


def _brief(kind: str, data: dict[str, Any]) -> dict[str, Any]:
    """What is decided on a handoff in words: what the work before says of it, its limits, and
    what each answer does. No id, no hash, no name of a field."""
    document, contract = data.get("document") or {}, data.get("research_contract") or {}
    question, label = document.get("question") or {}, data.get("quality_label") or {}
    plans = [m.get("protocol") or {} for m in data.get("members") or []]
    asked = dict.fromkeys(str((p.get("question") or {}).get("text")) for p in plans)
    if kind == "data.handoff":
        decides = f"Choose a question on the prepared table {data.get('dataset') or ''}".strip()
        outcome = contract.get("outcome")
        named = f"The result to explain is {outcome}." if outcome else "No result is named yet."
        kept = "Some rows were kept aside unseen, so the answer can be checked on them once."
        first = "What is found on it counts as a first look, not as confirmed."
        reading = f"{named} {kept if label.get('claim_level') == 'confirmatory' else first}"
    elif kind == "design.handed":
        decides = f"Run the locked plans as they are written, to test: {' '.join(asked)}"
        reading = " ".join(p["statement"] for p in plans if p.get("statement"))
    elif kind == "execution.package":
        decides = f"Write a paper from the finished study: {data.get('title')}"
        document = json.loads(data["files"]["contents.json"])
        reading = " ".join(
            f"{r.get('member')} ({r.get('part')} rows): {r['rule_says']}."
            for r in document.get("results") or []
            if r.get("rule_says")
        )
    elif kind == "question.handed":
        decides = "Go on from a study that found no question to test"
        if question:
            decides = f"Plan how to answer: {question.get('text')}"
        reading = question.get("why_it_matters")
    else:
        decides = f"Take up this observation: {data.get('statement')}"
        reading = " ".join(
            said for c in data.get("cells") or [] if (said := (c.get("summary") or {}).get("text"))
        )
    limits = [f"{', '.join(c['columns'])}: {c['rule']}" for c in contract.get("constraints") or []
              if c.get("columns") and c.get("rule") and c.get("kind") != "outcome"]  # fmt: skip
    said = next((d["limitations"] for d in (contract, label, document) if d.get("limitations")), [])
    texts = [str(x.get("text") if isinstance(x, dict) else x) for x in said]
    texts += dict.fromkeys(x for p in plans for x in p.get("limits") or [])
    limits += [
        "No independent reviewer has checked this table." if x == NOT_INDEPENDENT else x
        for x in texts
        if not (QUESTION.is_own(x) or DATA.is_own(x))
    ]
    return {
        "decides": decides,
        "reading": reading or "The assistant wrote no summary of it.",
        "limitations": {"count": len(limits), "first": limits[:3]},
        "if_you_agree": "Work on the next step starts from this, with these limits.",
        "if_you_do_not": "Nothing is handed on, and the work here stays as it is.",
    }


def preview(row: StudyRecord) -> dict[str, Any]:
    """What a reviewer reads of a handoff before deciding, ``brief`` first: the dataset version,
    its quality label, the readiness, the outcome, the constraints and limitations it carries, the
    candidate questions. Facts of the published version, never a row of data. A nomination of an
    Explore Workspace: its statement, claim level, looks, the state of the confirmation part and
    each cell's question, summary and correction. A question handoff: the question chosen, or the
    stop, and the hash of the document handed on."""
    data = (row.payload or {}).get("data") or {}
    manifest = products.verified(row)
    identity: dict[str, Any] = {"brief": _brief(str(row.object_kind), data)}
    if manifest:
        identity["product_sha256"] = manifest["sha256"]
    if row.object_kind == "question.handed":
        document = data.get("document") or {}
        return {
            **identity,
            "summary": (row.payload or {}).get("summary"),
            "question": data.get("question"),
            "document_sha256": data.get("document_sha256"),
            "outcome": document.get("outcome"),
            "question_text": (document.get("question") or {}).get("text"),
            "hypothesis_count": len(document.get("hypotheses", [])),
        }
    for kind in kinds.registry().values():
        if kind.preview is not None and row.object_kind in kind.hands_to.values():
            read = kind.preview(data)
            return {**identity, "summary": (row.payload or {}).get("summary"), **read}
    if row.object_kind == "explore.nomination":
        return {
            **identity,
            "statement": data.get("statement"),
            "claim_level": data.get("claim_level"),
            "looks": data.get("looks"),
            "confirmation": data.get("confirmation"),
            "cells": [
                {
                    "question": c.get("question"),
                    "summary": c.get("summary"),
                    "correction": (c.get("correction") or {}).get("label"),
                }
                for c in data.get("cells") or []
            ],
        }
    contract = data.get("research_contract") or {}
    label = data.get("quality_label") or {}
    readiness = contract.get("readiness") or {}
    return {
        **identity,
        "dataset": data.get("dataset"),
        "version_number": data.get("version_number"),
        "dataset_version_id": data.get("dataset_version_id"),
        "dataset_sha256": manifest["result"].get("dataset_sha256") if manifest else None,
        "quality_label": label.get("text"),
        "claim_level": label.get("claim_level"),
        "readiness": readiness.get("level"),
        "outcome": contract.get("outcome"),
        "constraints": [
            {"kind": c.get("kind"), "columns": c.get("columns"), "rule": c.get("rule")}
            for c in contract.get("constraints") or []
        ],
        # the version's own limitations (its label), then those the Workspace recorded
        "limitations": [
            str(x.get("text"))
            for x in [*(label.get("limitations") or []), *(contract.get("limitations") or [])]
            if isinstance(x, dict) and x.get("text")
        ][:20],
        "candidate_questions": [
            f"{q.get('text')} ({q['claim']})" if q.get("claim") else q.get("text")
            for q in contract.get("candidate_questions") or []
        ],
    }


async def _write(
    db: AsyncSession,
    source: Workspace,
    target_id: UUID,
    link_id: str,
    version: int,
    status: str,
    data: dict[str, Any],
    *,
    actor_user_id: UUID | None,
    summary: str,
) -> StudyRecord:
    """One step: a new version of the link in the source, a note in the target's stream. With no
    ``actor_user_id`` it is the platform's own step."""
    actor_kind = "platform" if actor_user_id is None else "user"
    row = await append_record(
        db,
        source.id,
        kind=f"link.{status}",
        payload={"summary": summary, "data": data},
        actor_kind=actor_kind,
        actor_user_id=actor_user_id,
        object_id=link_id,
        object_kind=LINK,
        version=version,
        status=status,
        refs=[objects.ref(i["kind"], i["object_id"], i["version"]) for i in data["items"]],
    )
    await append_record(
        db,
        target_id,
        kind="link.noted",
        payload={"summary": summary, "status": status},
        actor_kind=actor_kind,
        actor_user_id=actor_user_id,
        refs=[objects.ref(LINK, link_id, version), objects.ref("workspace", str(source.id), None)],
    )
    await runs.refresh_status(db, source)
    return row


async def request_link(
    db: AsyncSession,
    source: Workspace,
    target: Workspace,
    *,
    run_id: str,
    items: list[dict] | None,
    message: str,
    actor_user_id: UUID,
    question_intake: intake.QuestionIntake | None = None,
) -> StudyRecord:
    """Ask the managers to pass a finished Run's result on. What they approved already is not
    asked again: a family of designs is approved when it is locked, for Execution to run exactly
    that version, so its request comes back approved."""
    kind = kinds.links().get((source.kind, target.kind))
    if source.project_id != target.project_id or kind is None:
        allowed = ", ".join(f"{a} → {b}" for a, b in kinds.links())
        raise APIError(422, "INVALID_LINK", f"A link goes between Workspaces as: {allowed}")
    run = await runs.run_of(db, source.id, run_id)
    if run.status != "completed":
        raise APIError(
            422, "RUN_NOT_COMPLETED", "Only a completed Run hands on: its history is final"
        )
    for row in await _project_links(db, source.project_id):
        data = row.payload.get("data") or {}
        if (
            row.status in OPEN
            and data.get("source", {}).get("run_id") == run.id
            and data.get("target", {}).get("workspace_id") == str(target.id)
        ):
            raise APIError(409, "LINK_OPEN", "This Run already has an open link to that Workspace")
    data = {
        "source": {"workspace_id": str(source.id), "workspace_name": source.name,
                   "kind": source.kind, "run_id": run.id, "run_number": run.number,
                   "run_title": run.data.get("title")},
        "target": {"workspace_id": str(target.id), "workspace_name": target.name,
                   "kind": target.kind},
        "items": (handed := await _items(db, source, run, kind, items)),
        "settled": await settled.handed_on(db, source, handed),
        "message": message.strip(),
        "requested_by": str(actor_user_id),
        "requested_at": _now(),
        "submission": 1,
        "decision": None,
        "response": None,
    }  # fmt: skip
    if question_intake is not None:
        if (source.kind, target.kind, question_intake.mode) != ("data", "question", "dsw"):
            raise APIError(422, "INVALID_INTAKE", "Use data intake on a Data to Question Link")
        if len(data["items"]) != 1:
            raise APIError(422, "INVALID_INTAKE", "Select one data publication for this Run")
        data["question_intake"] = await intake.snapshot(db, source.project_id, question_intake)
    link_id = str(uuid4())
    row = await _write(
        db, source, target.id, link_id, 1, SUBMITTED, data, actor_user_id=actor_user_id,
        summary=f"Link request {source.name} Run #{run.number:03d} → {target.name}: "
        f"{data['message'] or runs.NO_REASON}",
    )  # fmt: skip
    approval = await _approval_of_locks(db, source.project_id, data["items"])
    if approval is not None:
        data = {**data, "decision": {**approval, "on_version": row.version}}
        return await _write(
            db, source, target.id, link_id, row.version + 1, APPROVED, data,
            actor_user_id=None,
            summary=f"Link request {source.name} → {target.name}: approved when the "
            "Project Manager locked the plan.",
        )  # fmt: skip
    await notify_project_members(
        db, source.project_id, "link_requested", actor_user_id=actor_user_id,
        roles=[ProjectRole.MANAGER], exclude_user_id=actor_user_id,
        note=f"{source.name} Run #{run.number:03d} → {target.name}",
        workspace_id=source.id, subject_id=row.object_id,
    )  # fmt: skip
    return row


async def _approval_of_locks(
    db: AsyncSession, study_id: UUID, items: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The decision the locks of the handed designs already hold; None when a manager still has to
    decide. A manager who locked their own design while alone stands for it only as long as there
    is no other manager."""
    locks: list[StudyRecord] = []
    for i in items:
        if i["kind"] != "design.handed":
            return None
        handed = await objects.creation(db, study_id, i["object_id"], i["version"])
        for member in (handed.payload.get("data") or {}).get("members") or [] if handed else []:
            lock = await objects.creation(db, study_id, member["design_id"], member["version"])
            data = (lock.payload.get("data") or {}) if lock else {}
            if data.get("approved_version") is None or lock.actor_user_id is None:
                return None
            if data.get("self_approved") and await other_managers(db, study_id, lock.actor_user_id):
                return None
            locks.append(lock)
    if not locks:
        return None
    last = max(locks, key=lambda lock: lock.seq)
    return {
        "decision": "approve",
        "reason": None,
        "comments": None,
        "approved_items": [
            {"object_id": i["object_id"], "kind": i["kind"], "version": i["version"]} for i in items
        ],
        "conditions": [],
        "by": str(last.actor_user_id),
        "at": as_utc(last.created_at).isoformat(),
        "self_approved": any(lock.payload["data"].get("self_approved") for lock in locks),
        "with_lock": True,
    }


async def _project_links(db: AsyncSession, study_id: UUID) -> list[StudyRecord]:
    """The latest version of every link of the project."""
    latest: dict[str, StudyRecord] = {}
    for row in await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.study_id == study_id, StudyRecord.object_kind == LINK)
        .order_by(StudyRecord.seq.asc())
    ):
        latest[str(row.object_id)] = row
    return list(latest.values())


async def links_of(db: AsyncSession, study_id: UUID) -> list[dict[str, Any]]:
    rows = sorted(await _project_links(db, study_id), key=lambda r: r.created_at, reverse=True)
    return [item(r) for r in rows]


async def history(db: AsyncSession, study_id: UUID, link_id: str) -> dict[str, Any]:
    versions = await _versions(db, study_id, link_id)
    if not versions:
        raise APIError(404, "NOT_FOUND", "Link request was not found")
    now = item(versions[-1])
    for i in now.get("items") or []:
        i["current_status"] = await objects.status_of(db, study_id, i["object_id"], i["version"])
    return {
        **now,
        "versions": [
            {"version": r.version, "status": r.status, "kind": r.kind,
             "at": r.created_at.isoformat(),
             "by": None if r.actor_user_id is None else str(r.actor_user_id),
             "summary": (r.payload or {}).get("summary")}
            for r in versions
        ],
    }  # fmt: skip


async def _source_of(db: AsyncSession, row: StudyRecord) -> Workspace:
    return await db.get(Workspace, row.workspace_id)


def _target_id(row: StudyRecord) -> UUID:
    return UUID((row.payload.get("data") or {})["target"]["workspace_id"])


async def decide(
    db: AsyncSession,
    study_id: UUID,
    link_id: str,
    *,
    version: int,
    decision: str,
    reason: str | None,
    comments: str | None,
    approved: list[dict] | None,
    conditions: list[str],
    actor_user_id: UUID,
    tell: bool = True,
) -> StudyRecord:
    """A Project Manager's decision on the version ``version`` they read (refused when the link
    moved on since). Approving names the items approved (all by default, never one that was not
    asked for) and the conditions that go with them. With ``tell`` off the caller tells the
    requester (``tell_decided``), once it knows whether the approval was passed on."""
    row = await current(db, study_id, link_id)
    if row.version != version:
        raise APIError(
            409, "STALE", f"The request is at version {row.version}: read it again before deciding"
        )
    if row.status != SUBMITTED:
        raise APIError(409, "NOT_WAITING", f"This request is {STATUS_TEXT[str(row.status)]}")
    if decision not in DECISIONS:
        raise APIError(422, "INVALID_DECISION", "approve, request_changes or reject")
    data = dict(row.payload.get("data") or {})
    # as for a design: whoever sent the request does not approve it while another manager can
    if (
        decision == "approve"
        and data["requested_by"] == str(actor_user_id)
        and await other_managers(db, study_id, actor_user_id)
    ):
        raise APIError(
            403, "SELF_APPROVAL", "You sent this request: another Project Manager approves it."
        )
    asked = {(i["object_id"], i["version"]): i for i in data["items"]}
    if decision == "approve":
        wanted = list(
            dict.fromkeys((str(a["object_id"]), int(a["version"])) for a in approved or [])
        )
        wanted = wanted or list(asked)
        if any(w not in asked for w in wanted):
            raise APIError(422, "NOT_ASKED", "Only an item the request names can be approved")
        approved_items = [asked[w] for w in wanted]
    else:
        approved_items = []
    status = DECISIONS[decision]
    data["decision"] = {
        "decision": decision,
        "reason": (reason or "").strip() or None,
        "comments": (comments or "").strip() or None,
        "approved_items": [{"object_id": i["object_id"], "kind": i["kind"],
                            "version": i["version"]} for i in approved_items],
        "conditions": [c.strip() for c in conditions if c.strip()],
        "on_version": row.version,
        "by": str(actor_user_id),
        "at": _now(),
        "self_approved": decision == "approve"
        and objects.own_approval(actor_user_id, data["requested_by"]),
    }  # fmt: skip
    why = data["decision"]["reason"] or (None if decision == "approve" else runs.NO_REASON)
    said = f": {why}" if why else ""
    source = await _source_of(db, row)
    made = await _write(
        db, source, _target_id(row), link_id, row.version + 1, status, data,
        actor_user_id=actor_user_id,
        summary=f"Link request {data['source']['workspace_name']} → "
        f"{data['target']['workspace_name']}: {STATUS_TEXT[status]}"
        + said + ("" if said else ".")
        + (f" {objects.OWN_APPROVAL}"
           if data["decision"]["self_approved"] else ""),
    )  # fmt: skip
    if tell:
        await tell_decided(db, study_id, made)
    return made


async def tell_decided(
    db: AsyncSession, study_id: UUID, row: StudyRecord, *, passed_on: bool = False
) -> None:
    """Tell the requester the decision, and what is left for them to do."""
    data = row.payload.get("data") or {}
    decision, target = data["decision"], data["target"]["workspace_name"]
    status = DECISIONS[decision["decision"]]
    left = f". {target} has it now" if passed_on else f". Accept it so {target} can use it"
    conditions = "; ".join(decision["conditions"])
    await notify_project_members(
        db, study_id, "link_decided", actor_user_id=UUID(decision["by"]),
        only_user_id=UUID(data["requested_by"]), exclude_user_id=UUID(decision["by"]),
        note=(f"approved with conditions: {conditions}" if conditions else STATUS_TEXT[status])
        + (f": {decision['reason']}" if decision["reason"] else "")
        + (left if status == APPROVED else ""),
        workspace_id=row.workspace_id, subject_id=str(row.object_id),
    )  # fmt: skip


def _requester(row: StudyRecord, actor_user_id: UUID) -> dict[str, Any]:
    data = dict(row.payload.get("data") or {})
    if data.get("requested_by") != str(actor_user_id):
        raise APIError(403, "NOT_REQUESTER", "Only who sent the request answers it")
    return data


async def handed_by(
    db: AsyncSession, workspace: Workspace, inputs: list[dict[str, Any]], link_id: str, wanted: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The ``inputs`` of a new Run that the accepted link ``link_id`` pinned here, and the lineage
    the Run keeps of it. ``wanted``: what to select when the link gives none."""
    row = await current(db, workspace.project_id, link_id)
    data = row.payload.get("data") or {}
    pins = set((data.get("response") or {}).get("pins") or [])
    handed = [i for i in inputs if i["input_id"] in pins]
    if row.status != ACCEPTED or data["target"]["workspace_id"] != str(workspace.id) or not handed:
        raise APIError(409, "HANDOFF_UNAVAILABLE", wanted)
    source, decision = data["source"], data["decision"]
    return handed, {
        "link": {"id": link_id, "version": row.version,
                 "source_workspace_id": source["workspace_id"],
                 "source_run_id": source["run_id"], "source_run_number": source["run_number"],
                 "approved_by": decision["by"], "decided_on": decision["on_version"]},
    }  # fmt: skip


async def revise(
    db: AsyncSession,
    study_id: UUID,
    link_id: str,
    *,
    message: str | None,
    run_id: str | None,
    items: list[dict] | None,
    actor_user_id: UUID,
    question_intake: intake.QuestionIntake | None = None,
) -> StudyRecord:
    """The requester's revision after a request for changes: another submission, from the same
    or another completed Run of the source, which the PM decides again."""
    row = await current(db, study_id, link_id)
    data = dict(row.payload.get("data") or {})
    if data.get("requested_by") != str(actor_user_id):
        raise APIError(403, "NOT_REQUESTER", "Only who sent the request revises it")
    if row.status != CHANGES:
        raise APIError(
            409, "NOT_ASKED_TO_CHANGE", f"This request is {STATUS_TEXT[str(row.status)]}"
        )
    source = await _source_of(db, row)
    target = await db.get(Workspace, _target_id(row))
    run = await runs.run_of(db, source.id, run_id or data["source"]["run_id"])
    if run.status != "completed":
        raise APIError(422, "RUN_NOT_COMPLETED", "Only a completed Run hands on")
    kind = kinds.links()[(source.kind, target.kind)]
    data["source"] = {**data["source"], "run_id": run.id, "run_number": run.number,
                      "run_title": run.data.get("title")}  # fmt: skip
    data["items"] = await _items(db, source, run, kind, items)
    data["settled"] = await settled.handed_on(db, source, data["items"])
    if question_intake is not None:
        if (source.kind, target.kind, question_intake.mode) != ("data", "question", "dsw"):
            raise APIError(422, "INVALID_INTAKE", "Use data intake on a Data to Question Link")
        data["question_intake"] = await intake.snapshot(db, study_id, question_intake)
    if "question_intake" in data and len(data["items"]) != 1:
        raise APIError(422, "INVALID_INTAKE", "Select one data publication for this Run")
    data["message"] = (message or "").strip() or data["message"]
    data["submission"] = int(data.get("submission") or 1) + 1
    data["previous_decision"] = data.pop("decision")
    data["decision"] = None
    made = await _write(
        db, source, target.id, link_id, row.version + 1, SUBMITTED, data,
        actor_user_id=actor_user_id,
        summary=f"Link request sent again (submission {data['submission']}) "
        f"{source.name} Run #{run.number:03d} → {target.name}.",
    )  # fmt: skip
    await notify_project_members(
        db, study_id, "link_requested", actor_user_id=actor_user_id,
        roles=[ProjectRole.MANAGER], exclude_user_id=actor_user_id,
        note=f"{source.name} Run #{run.number:03d} → {target.name} "
        f"(submission {data['submission']})",
        workspace_id=source.id, subject_id=link_id,
    )  # fmt: skip
    return made


async def withdraw(
    db: AsyncSession,
    study_id: UUID,
    link_id: str,
    *,
    reason: str | None,
    actor_user_id: UUID,
    manager: bool = False,
) -> StudyRecord:
    """The requester, or a Project Manager (so a link whose requester left never stays open),
    closes a link not yet answered."""
    row = await current(db, study_id, link_id)
    data = dict(row.payload.get("data") or {})
    if data.get("requested_by") != str(actor_user_id):
        if not manager:
            raise APIError(403, "NOT_REQUESTER", "Only who sent the request or a manager closes it")
    if row.status not in OPEN:
        raise APIError(409, "NOT_OPEN", f"This request is {STATUS_TEXT[str(row.status)]}")
    data["withdrawn"] = {"reason": (reason or "").strip() or None, "at": _now(),
                         "by": str(actor_user_id)}  # fmt: skip
    return await _write(
        db, await _source_of(db, row), _target_id(row), link_id, row.version + 1, WITHDRAWN,
        data, actor_user_id=actor_user_id,
        summary="The link request was withdrawn"
        + f": {data['withdrawn']['reason'] or runs.NO_REASON}",
    )  # fmt: skip


async def respond(
    db: AsyncSession,
    app_state,
    study_id: UUID,
    link_id: str,
    *,
    accept: bool,
    note: str | None,
    actor_user_id: UUID,
    manager: bool = False,
    passed_on_by: UUID | None = None,
) -> StudyRecord:
    """The requester's answer to an approval. Accepting pins the approved versions in the target;
    a researcher starts any subsequent Run explicitly. ``passed_on_by``: the Project Manager who
    accepts it for the requester while approving; the record names them, not the requester."""
    row = await current(db, study_id, link_id)
    data = _requester(row, actor_user_id) if accept else dict(row.payload.get("data") or {})
    actor_user_id = passed_on_by or actor_user_id
    if row.status == ACCEPTED and accept:
        return row
    if row.status != APPROVED:
        raise APIError(409, "NOT_APPROVED", f"This request is {STATUS_TEXT[str(row.status)]}")
    if not (accept or manager or data["requested_by"] == str(actor_user_id)):
        raise APIError(403, "NOT_REQUESTER", "Only who sent the request or a manager declines it")
    source = await _source_of(db, row)
    target = await db.get(Workspace, _target_id(row))
    receives_snapshot = source.kind == "question" and target.kind == "design"
    response: dict[str, Any] = {
        "response": "accept" if accept else "decline",
        "note": (note or "").strip() or None,
        "by": str(actor_user_id),
        "at": _now(),
    }
    summary = "The sender did not run; nothing started in the target Workspace."
    if accept:
        question_intake = data.get("question_intake")
        question_data = None
        if question_intake is not None:
            await intake.check_documents(db, study_id, question_intake)
        decision = data["decision"]
        for i in decision["approved_items"]:
            state = await objects.status_of(db, study_id, i["object_id"], i["version"])
            if state != "committed":
                raise APIError(
                    409, "ITEM_SUPERSEDED",
                    f"The {plain.name(i['kind'])} was replaced since the approval: withdraw this "
                    "request and ask again from the Run that made the newer version",
                )  # fmt: skip
        if receives_snapshot:
            snapshots = await question_snapshots(db, study_id, row)
            latest = await db.scalar(
                select(StudyRecord.object_id)
                .where(StudyRecord.workspace_id == source.id,
                       StudyRecord.object_kind == "question.handed",
                       StudyRecord.kind == "object.committed")
                .order_by(StudyRecord.seq.desc()).limit(1)
            )  # fmt: skip
            approved_ids = {i["object_id"] for i in decision["approved_items"]}
            if latest is not None and approved_ids != {latest}:
                raise APIError(
                    409, "ITEM_SUPERSEDED", "A newer version exists: withdraw this and link that"
                )
            check = kinds.kind_of(source.kind).handoff_current
            for snapshot in snapshots:
                if check is not None and not await check(db, source, snapshot):
                    raise APIError(409, "HANDOFF_STALE", STUDY_CHANGED)
        else:
            for i in decision["approved_items"]:
                publication = await approved_record(db, study_id, data, i)
                if question_intake is None:
                    continue
                preview = data["items"][0]["preview"]
                question_data = {
                    **i,
                    "workspace_id": str(source.id),
                    "run_id": data["source"]["run_id"],
                    "product_sha256": preview.get("product_sha256"),
                    "dataset_version_id": preview.get("dataset_version_id"),
                    "dataset_sha256": preview.get("dataset_sha256"),
                }
                unavailable = await intake.unavailable_publication(
                    db,
                    publication,
                    products.verified(publication),
                    question_data,
                )
                if unavailable:
                    raise APIError(409, "HANDOFF_UNAVAILABLE", unavailable)
        held = {p.object_id: p for p in await objects.active_inputs(db, target.id)}
        pins = []
        for i in decision["approved_items"]:
            older = held.get(i["object_id"])
            if older is not None and older.version == i["version"]:
                pins.append(str(older.id))
                continue
            if older is not None:  # the accepted version replaces the one pinned before
                await objects.unpin_input(db, target, older.id, actor_user_id=actor_user_id)
            pin = await objects.pin_input(
                db, target, actor_user_id=actor_user_id, object_id=i["object_id"],
                version=i["version"],
            )  # fmt: skip
            pins.append(str(pin.id))
        response["pins"] = pins
        if question_data is not None:
            response["question_data"] = {**question_data, "input_id": pins[0]}
        if receives_snapshot:
            summary = f"{target.name} received the approved question handoff."
        else:
            summary = f"{target.name} received the approved inputs; start a Run to use them."
        if passed_on_by is not None:
            response["for_requester"] = True
            summary += " The Project Manager passed it on with the approval."
    data["response"] = response
    status = ACCEPTED if accept else DECLINED
    made = await _write(
        db, source, target.id, link_id, row.version + 1, status, data,
        actor_user_id=actor_user_id,
        summary=summary,
    )  # fmt: skip
    if passed_on_by is not None:
        return made
    await notify_project_members(
        db, study_id, "link_answered", actor_user_id=actor_user_id,
        roles=[ProjectRole.MANAGER], also_user_id=UUID(data["requested_by"]),
        exclude_user_id=actor_user_id,
        note=STATUS_TEXT[status], workspace_id=source.id, subject_id=link_id,
    )  # fmt: skip
    return made
