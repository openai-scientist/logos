"""The operations of a data Workspace on its core record. Each runs synchronously (in a thread,
from ``jobs``) and returns what a route or a tool sends: counts, summaries, findings and specs,
never a row of data."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

from logos_data import charts, structured_text
from logos_data import eda as eda_core
from logos_data import handoff as handoff_core
from logos_data.cleaning import Cleaning, CleaningError
from logos_data.context import UNKNOWN, context_of, correct_context, settle_context
from logos_data.coverage import CATALOGUE
from logos_data.dictionary import (
    add_document,
    add_extract,
    confirm_role,
    declare_one_row_per_case,
    document,
    explains,
    extract_text,
    extracts,
    label,
    meanings,
    read_passage,
    roles_of,
    search_document,
)
from logos_data.explore import Exploration, shown
from logos_data.layers import ingest
from logos_data.multiverse import multiverse as run_multiverse
from logos_data.numbers import unknown
from logos_data.objects import (
    CleanVersion,
    Constraint,
    Coverage,
    DatasetVersion,
    Document,
    Finding,
    Multiverse,
    ParamsChange,
    PhaseSummary,
    Run,
    Step,
    Stored,
)
from logos_data.params import INTEGRITY, ParamsRefused, change_params, params_of
from logos_data.profile import Profile, profile
from logos_data.seal import SealGate
from logos_data.steps import StepRefused
from logos_data.study import check, recheck
from logos_data.verify import verify as verify_version
from sqlalchemy import select

from management.workspace import objects
from management.workspace.data.store import SOURCE_PREFIX, WorkspaceRecord, core_id, object_id
from management.workspace.data.tables import TABLE_NAME
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_writes

#: The source of a document the researcher uploaded.
UPLOAD_SOURCE = "upload"


def dump(item: Stored | None) -> dict[str, Any] | None:
    if item is None:
        return None
    return {"type": type(item).__name__, **item.model_dump(mode="json")}


def latest(record: WorkspaceRecord) -> DatasetVersion:
    versions = list(record.items(DatasetVersion))
    if not versions:
        raise CleaningError("no data version yet: run the checks on a dataset version first")
    return versions[-1]  # type: ignore[return-value]


def _opened_version(record: WorkspaceRecord) -> DatasetVersion | None:
    """The data version of the dataset version the Workspace was opened from."""
    source = f"{SOURCE_PREFIX}{record.opened_from}"
    mine = [v for v in record.items(DatasetVersion) if v.source == source]  # type: ignore[attr-defined]
    return mine[-1] if mine else None  # type: ignore[return-value]


def cleaning(record: WorkspaceRecord) -> Cleaning:
    """The cleaning of the version the Workspace was opened from (else the latest data
    version), with this Workspace's own ``Params`` and the steps of its Working Revision."""
    version = (_opened_version(record) if record.opened_from else None) or latest(record)
    return Cleaning(
        record, version, outcome=record.outcome, p=params_of(record), steps=record.steps or []
    )


def _revising(record: WorkspaceRecord) -> Cleaning:
    """The cleaning a change of the steps runs on: the table of the version the Workspace was
    opened from (its layer 1 kept in the core record the first time, with no check run)."""
    if record.steps is None:
        raise CleaningError("open this Workspace from a dataset version first (data/open)")
    if _opened_version(record) is None:
        if record.parent_table is None:
            raise CleaningError("the table of the version this Workspace was opened from is unread")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / TABLE_NAME
            path.write_bytes(record.parent_table)
            ingest(path, record, source=f"{SOURCE_PREFIX}{record.opened_from}")
    return cleaning(record)


def _revised(record: WorkspaceRecord, work: Cleaning, change: str) -> None:
    """The steps the core computed, committed as the next revision by ``jobs``."""
    record.steps = work.step_dicts()
    record.change = change


def _check(
    record: WorkspaceRecord,
    data: bytes,
    file_name: str,
    source: str,
    *,
    outcome: str | None,
    positive: str | None,
    seal_text: str | None,
    allow_unsealed: bool = False,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(file_name).name
        path.write_bytes(data)
        checked = check(
            path,
            record,
            outcome=outcome,
            positive=positive,
            seal_text=seal_text,
            source=source,
            allow_unsealed=allow_unsealed,
            p=params_of(record),
            # the Platform takes only CSV files whose first row names the columns
            header=True,
        )
    classify_documented(record)
    rec = checked.profile.recommendation
    found = [f for f in checked.findings if f.kind not in ("clear", "skipped")]
    return {
        "dataset_version": latest(record).id,
        "findings": len(found),
        "skipped": sum(1 for f in checked.findings if f.kind == "skipped"),
        "looks": checked.looks,
        "recommendation": {
            "method": rec.method,
            "fraction": rec.fraction,
            "columns": rec.columns,
            "reason": rec.reason,
        },
        "seal": dump(checked.seal),
    }


def run_checks(
    record: WorkspaceRecord,
    data: bytes,
    file_name: str,
    platform_version_id: str,
    *,
    outcome: str | None,
    positive: str | None,
    allow_unsealed: bool = False,
) -> dict[str, Any]:
    """Layers 0 and 1, the profile and the suite of a platform dataset version. With
    ``allow_unsealed`` (a Workspace opened with a purpose) and no seal, the checks that read the
    outcome read every row, each read recorded as a Look."""
    source = f"{SOURCE_PREFIX}{platform_version_id}"
    return _check(
        record,
        data,
        file_name,
        source,
        outcome=outcome,
        positive=positive,
        seal_text=None,
        allow_unsealed=allow_unsealed,
    )


def seal(
    record: WorkspaceRecord, method: str, fraction: float | None, columns: list[str]
) -> dict[str, Any]:
    """Seal the latest data version and run the suite again, its outcome checks now on the
    exploration rows."""
    version = latest(record)
    outcome = positive = None
    for c in record.items(Constraint):
        if version.id in c.based_on and c.kind == "outcome":  # type: ignore[attr-defined]
            outcome = c.columns[0]  # type: ignore[attr-defined]
        if version.id in c.based_on and c.kind == "positive_class":  # type: ignore[attr-defined]
            positive = c.value  # type: ignore[attr-defined]
    text = method
    if fraction is not None or columns:
        text += f":{'' if fraction is None else fraction}"
    if columns:
        text += ":" + ",".join(columns)
    return _check(
        record,
        record.raw(version.raw_sha256),
        str(version.reader_options["file_name"]),
        version.source,
        outcome=outcome,
        positive=positive,
        seal_text=text,
    )


def findings(record: WorkspaceRecord) -> list[dict[str, Any]]:
    """The findings; a column's relation to the outcome only once a prediction opened the chart
    of the outcome (``eda/outcome``): before, the timing questions say how many wait."""
    work = cleaning(record)
    shown = handoff_core.outcome_open(work)
    return [
        _documented(record, f) for f in work.findings() if shown or f.kind != "outcome_association"
    ]


#: Who classifies a finding a checked entry of a document explains.
SYSTEM = "system"


def classify_documented(record: WorkspaceRecord) -> list[str]:
    """Classify as an error each finding still ``unknown`` that a ``code`` entry of a document
    (its quote checked by code) explains exactly (``dictionary.explains``: the same column and
    value), never by a column's name or a threshold. The reason names the entry and its quote;
    the classifier is ``system``. A finding someone classified before (even back to unknown) is
    theirs: it is left alone. The core ids of the findings classified."""
    if not any(True for _ in record.items(DatasetVersion)):
        return []
    work = cleaning(record)
    entries = [e for e in extracts(record) if e.kind == "code"]
    done = []
    for finding in work.findings():
        if finding.status != "unknown" or finding.source == "rejected":
            continue
        if any(v.reason for v in work.history(finding.id)):
            continue
        said = next((e for e in entries if explains(e, finding)), None)
        if said is None:
            continue
        why = f'the document entry {said.id} says what this value is: "{said.quote}"'
        done.append(work.classify(finding.id, "error", why, SYSTEM).id)
    return done


def _documented(record: WorkspaceRecord, finding: Finding) -> dict[str, Any]:
    """The finding, with what the documents say its code stands for, if they do."""
    item = dump(finding)
    said = [dump(e) for e in extracts(record) if explains(e, finding)]
    return {**item, "documented": said} if said else item  # type: ignore[dict-item,return-value]


def findings_of(record: WorkspaceRecord, source: str) -> list[dict[str, Any]]:
    """The findings of one source (library, agent, rejected); an agent's and a rejected one come
    with every version of it, so the reason, the evidence and the restoration show."""
    work = cleaning(record)
    out = []
    for f in work.findings():
        if f.source != source:
            continue
        item = _documented(record, f)
        if source != "library" or f.version > 1:
            item["history"] = [dump(v) for v in work.history(f.id)]  # type: ignore[index]
        out.append(item)  # type: ignore[arg-type]
    return out


def restore(record: WorkspaceRecord, finding_id: str, reason: str, by: str) -> dict[str, Any]:
    work = cleaning(record)
    restored = work.restore_finding(core_id(finding_id), reason, by)
    return {**dump(restored), "history": [dump(v) for v in work.history(restored.id)]}  # type: ignore[dict-item]


def dictionary(record: WorkspaceRecord) -> dict[str, Any]:
    """The meaning of each column (with "có nguồn" or "chưa có nguồn") and the documents."""
    work = cleaning(record)
    return {
        "columns": [{**dump(m), "label": label(m)} for m in meanings(work)],  # type: ignore[dict-item]
        "documents": [_document(d) for d in record.items(Document)],  # type: ignore[arg-type]
        "extracts": [dump(e) for e in extracts(record)],
    }


def _document(d: Document) -> dict[str, Any]:
    return {
        "name": d.name,
        "sha256": d.sha256,
        "source": d.source,
        "characters": len(d.text),
        "file_sha256": d.file_sha256,
    }


# ---- source documents ------------------------------------------------------------------------


def upload_document(record: WorkspaceRecord, filename: str, data: bytes) -> dict[str, Any]:
    """Keep the text of a file the researcher gave, with the hash of the file."""
    text = extract_text(filename, data)
    file_sha256 = hashlib.sha256(data).hexdigest()
    return _document(add_document(record, filename, text, UPLOAD_SOURCE, file_sha256))


def _held(record: WorkspaceRecord, sha256: str) -> tuple[Document, Any]:
    """The document, and the table its lines are checked against (None before any data)."""
    doc = document(record, sha256)
    if doc is None:
        raise CleaningError(f"no document {sha256} in the study record")
    has_data = any(record.items(DatasetVersion))
    return doc, cleaning(record).frame if has_data else None


def read_document(record: WorkspaceRecord, sha256: str, start: int, length: int) -> dict[str, Any]:
    doc, frame = _held(record, sha256)
    text, start, end, withheld = read_passage(doc, start, length, frame, params_of(record))
    return {"text": text, "start": start, "end": end, "total": len(doc.text), "withheld": withheld}


def find_in_document(record: WorkspaceRecord, sha256: str, query: str) -> dict[str, Any]:
    doc, frame = _held(record, sha256)
    passages, matches, withheld = search_document(doc, query, frame, params_of(record))
    return {"passages": passages, "matches": matches, "withheld": withheld}


def extract_from_document(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """Keep one thing a document says. ``findings``: the code findings it explains.
    ``context``: a new version of the data context when a sampling or collection entry filled a
    question the agent had left unknown (``mark_stale_after_context`` follows), else None."""
    work = cleaning(record) if any(record.items(DatasetVersion)) else None
    made, meant = add_extract(record, work, by=by, **asked)
    explained = [] if work is None else [f.id for f in work.findings() if explains(made, f)]
    classify_documented(record)
    return {
        "extract": dump(made),
        "meanings": [m.id for m in meant],
        "sourced": sum(m.sourced for m in meant),
        "findings": explained,
        "context": _fill_context(record, by),
    }


def _from_documents(
    record: WorkspaceRecord, datasheet: dict[str, Any], evidence: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The datasheet with the documents' words on sampling and collection where nothing else is
    said, and the quotes added to the evidence."""
    sheet, held = dict(datasheet), list(evidence)
    for item in extracts(record):
        if item.kind in ("sampling", "collection") and sheet.get(item.kind) in (None, "", UNKNOWN):
            sheet[item.kind] = item.content
            held.append({"ref": item.document, "quote": item.quote})
    return sheet, held


def _fill_context(record: WorkspaceRecord, by: str) -> dict[str, Any] | None:
    before = context_of(record)
    # a context a person corrected is theirs
    if before is None or not before.by.startswith("agent:"):
        return None
    sheet, _ = _from_documents(record, before.datasheet, [])
    if sheet == before.datasheet:
        return None
    return settle_data_context(
        record,
        by,
        domain=before.domain,
        certainty=before.certainty,
        evidence=list(before.evidence),
        alternatives=list(before.alternatives),
        datasheet=dict(before.datasheet),
        reason="a source document says how the rows were sampled or collected",
    )


def confirm(record: WorkspaceRecord, column: str, role: str, by: str) -> dict[str, Any]:
    """Confirm a column's role; the profile and the checks run again when the roles changed.
    ``stale``: the core ids of what the old roles made that the new ones did not give again,
    which ``mark_stale_after_role`` marks stale once written."""
    work = cleaning(record)
    before = roles_of(record, work.version.id)
    made = confirm_role(work, column, role, by)
    stale = rerun_after_roles(record, before)
    return {**dump(made), "label": label(made), "stale": stale}  # type: ignore[dict-item]


def rerun_after_roles(
    record: WorkspaceRecord, before: dict[str, str], force: bool = False
) -> list[str]:
    """The profile and the suite again (``study.recheck``) when the roles now differ from
    ``before`` (or ``force``: the outcome changed); the core ids of the findings gone stale."""
    work = cleaning(record)
    if not force and roles_of(record, work.version.id) == before:
        return []
    stale = recheck(work, allow_unsealed=record.opened_from is not None).stale
    classify_documented(record)
    return stale


def one_row_per_case(record: WorkspaceRecord, by: str) -> dict[str, Any]:
    """Settle that each row is one case: the unit of observation is the row."""
    return dump(declare_one_row_per_case(cleaning(record), by))  # type: ignore[return-value]


def run_of(record: WorkspaceRecord, run_id: str) -> dict[str, Any] | None:
    """A run of the sandbox: its command, the hashes, how it ended, its disclosed output."""
    for item in record.items(Run):
        if item.id == core_id(run_id):
            return dump(item)
    return None


def classify(
    record: WorkspaceRecord, finding_id: str, status: str, reason: str, by: str
) -> dict[str, Any]:
    return dump(cleaning(record).classify(core_id(finding_id), status, reason, by))  # type: ignore[arg-type,return-value]


def steps(record: WorkspaceRecord) -> list[dict[str, Any]]:
    """The steps of the latest Working Revision."""
    return list(record.steps or [])


def propose(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    asked["findings"] = [core_id(f) for f in asked.get("findings") or []]
    work = _revising(record)
    made = work.propose(by=by, **asked)
    _revised(record, work, f"thêm bước {made.kind}")
    return _step(made)


def propose_text_structure(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """The agent's proposal of the structure a text column carries, checked on the column and
    recorded as a step waiting for the researcher."""
    work = _revising(record)
    try:
        made = structured_text.propose(work, by=by, **asked)
    except structured_text.StructureRefused as error:
        raise StepRefused(error.reason, str(error)) from error
    _revised(record, work, "thêm bước cấu trúc văn bản")
    return {**dump(made["step"]), "check": made["check"], "explanation": made["explanation"]}  # type: ignore[dict-item]


def propose_code(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    asked["findings"] = [core_id(f) for f in asked.get("findings") or []]
    work = _revising(record)
    made = work.propose_code(by=by, **asked)
    _revised(record, work, "thêm bước viết bằng code")
    return _step(made)


def waiting(work: Cleaning) -> str:
    """The steps waiting for a decision, each its id, kind and columns: what a call that named
    no step of the Working Revision could have meant."""
    pending = [s for s in work.steps() if s.state == "proposed"]
    if not pending:
        return "no step waits for a decision"
    shown = [f"{s.id} ({s.kind} on {', '.join(s.columns) or 'no column'})" for s in pending]
    return "steps waiting for a decision: " + "; ".join(shown)


def _known_step(work: Cleaning, step_id: str) -> str:
    """The core id of ``step_id`` when the Working Revision holds it; else refused with the
    steps waiting, so the caller need not guess an id."""
    found = core_id(step_id)
    if not any(s.id == found for s in work.steps()):
        raise CleaningError(f"no step {step_id}; {waiting(work)}")
    return found


def preview(record: WorkspaceRecord, step_id: str) -> dict[str, Any]:
    work = cleaning(record)
    return work.preview(_known_step(work, step_id))


def approve(
    record: WorkspaceRecord, step_id: str, reviewer: str, reason: str | None
) -> dict[str, Any]:
    """Approve a step; the next revision's table is its parent's plus the approved steps."""
    work = _revising(record)
    review = work.approve(_known_step(work, step_id), reviewer, reason)
    _revised(record, work, f"duyệt bước {review.step.kind}")
    version = work.head() if review.step.state == "approved" else None
    return {
        "step": _step(review.step),
        "version": dump(version),
        "constraint": dump(review.constraint),
    }


def reject(record: WorkspaceRecord, step_id: str, reviewer: str, reason: str) -> dict[str, Any]:
    work = _revising(record)
    made = work.reject(_known_step(work, step_id), reviewer, reason)
    _revised(record, work, f"từ chối bước {made.kind}")
    return _step(made)


def remove(record: WorkspaceRecord, step_id: str) -> dict[str, Any]:
    """Take a step out of the Working Revision."""
    work = _revising(record)
    made = work.step(step_id)
    record.steps = [s for s in work.step_dicts() if s["id"] != made.id]
    record.change = "bỏ một bước"
    return _step(made)


def undo(record: WorkspaceRecord, step_id: str) -> list[str]:
    """Take a step out of the Working Revision with the later steps that depend on it: the ids
    taken out, the undone one first. A later step depends on a step taken out when it works on,
    or derives from, a column that step changed."""
    work = _revising(record)
    made = work.step(step_id)
    steps = work.step_dicts()
    i = next(n for n, s in enumerate(steps) if s["id"] == made.id)
    removed, touched = [made.id], set(steps[i].get("columns") or [])
    for step in steps[i + 1 :]:
        uses = set(step.get("columns") or []) | set(step.get("derived_from") or [])
        if uses & touched:
            removed.append(step["id"])
            touched |= set(step.get("columns") or [])
    record.steps = [s for s in steps if s["id"] not in removed]
    record.change = f"hoàn tác bước {made.kind}"
    return removed


def _step(step: Step) -> dict[str, Any]:
    return {"type": "Step", **step.model_dump(mode="json", exclude={"version", "based_on"})}


def versions(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return [dump(v) for v in cleaning(record).versions()]  # type: ignore[misc]


def compare(record: WorkspaceRecord, a: str, b: str) -> dict[str, Any]:
    return cleaning(record).compare(core_id(a), core_id(b))


def verify(record: WorkspaceRecord, version_id: str | None) -> dict[str, Any]:
    work = cleaning(record)
    version: CleanVersion = work.clean_version(core_id(version_id)) if version_id else work.head()
    result = verify_version(work, version)
    return {**dump(result), "clean_version": version.id}  # type: ignore[dict-item]


#: The Skill that says how to read the findings of each kind of error of the coverage card.
COVERAGE_SKILLS = {
    "missing": "missing-mechanisms",
    "disguised_missing": "codes-and-zeros",
    "zero_inflation": "codes-and-zeros",
    "sparse_levels": "codes-and-zeros",
    "repeated_units": "unit-of-observation",
    "clustering": "unit-of-observation",
    "leakage": "leakage-and-timing",
    "sorted_by_outcome": "leakage-and-timing",
    "structured_text": "structured-text",
}


def coverage_card(work: Cleaning, keep: bool = True) -> dict[str, Any]:
    """The coverage card with, for each kind of error, the findings its checks gave (each with
    its readings, its status and the Skill that says how to decide) and that kind's Skill: what a
    check found sits on the card beside the fact that it ran."""
    card = dump(work.coverage(keep=keep)) or {}
    hits = [f for f in work.findings() if f.kind not in ("clear", "skipped")]
    for entry in card.get("entries", []):
        checks = set(CATALOGUE.get(entry["kind"], ("", ()))[1])
        entry["findings"] = [
            {
                "id": f.id,
                "check": f.check,
                "kind": f.kind,
                "columns": list(f.columns),
                "status": f.status,
                "readings": list(f.statistics.get("readings") or []),
                "skill": f.statistics.get("skill"),
            }
            for f in hits
            if f.check in checks
        ]
        entry["skill"] = COVERAGE_SKILLS.get(entry["kind"])
    return card


def coverage(record: WorkspaceRecord) -> dict[str, Any]:
    return coverage_card(cleaning(record))


# ---- the Workspace's own thresholds ---------------------------------------------------


def params(record: WorkspaceRecord) -> dict[str, Any]:
    """The Workspace's ``Params``, the changes made to them and the bounds no change crosses."""
    return {
        "params": params_of(record).model_dump(mode="json"),
        "changes": [dump(c) for c in record.items(ParamsChange)],
        "integrity": {k: {"side": side, "limit": v} for k, (side, v) in INTEGRITY.items()},
    }


def change_param(
    record: WorkspaceRecord, field: str, value: Any, reason: str, by: str
) -> dict[str, Any]:
    """Change one threshold. ``computed``: the core ids of what the old thresholds made, which
    ``mark_stale_after_params`` marks stale once the change is written."""
    computed = computed_under_params(record)
    try:
        made = change_params(record, field, value, reason, by)
    except ParamsRefused as error:
        raise CleaningError(str(error)) from error
    return {"change": dump(made), "computed": computed}


def computed_under_params(record: WorkspaceRecord) -> list[str]:
    """The core ids of the objects the thresholds made: the findings of the library, the
    coverage cards and the multiverses. What is built on them follows by ``based_on``."""
    return [
        item.id
        for item in record.items()
        if (isinstance(item, Finding) and item.source == "library")
        or isinstance(item, Coverage | Multiverse)
    ]


async def mark_stale_after_params(
    app_state, workspace_id: UUID, change: dict[str, Any], computed: list[str]
) -> int:
    """Mark stale, through the Study Record's own stale mechanism, every object the old thresholds
    made and what was built on them; nothing runs again by itself. Returns how many objects of
    this Workspace were marked."""
    cause = objects.ref(
        "data.paramschange", object_id(change["id"], workspace_id), change.get("version", 1)
    )
    why = f"ngưỡng {change.get('field')} đã đổi. Không có gì tự chạy lại"
    return await _mark_stale(app_state, workspace_id, cause, computed, why)


async def mark_stale_after_role(
    app_state, workspace_id: UUID, meaning: dict[str, Any], computed: list[str]
) -> int:
    """Mark stale what the old roles made that the profile and the checks did not give again
    (``rerun_after_roles``), as for a change of a threshold. Returns how many were marked."""
    if not computed:
        return 0
    cause = objects.ref(
        "data.columnmeaning", object_id(meaning["id"], workspace_id), meaning.get("version", 1)
    )
    why = f"vai của cột {meaning.get('column')} đã đổi thành {meaning.get('role')}"
    return await _mark_stale(app_state, workspace_id, cause, computed, why)


async def _mark_stale(
    app_state, workspace_id: UUID, cause: dict[str, Any], computed: list[str], why: str
) -> int:
    marks = {object_id(c, workspace_id) for c in computed}
    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        rows = await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.object_id.in_(marks),
                StudyRecord.kind.like("object.%"),
            )
            .order_by(StudyRecord.seq.asc())
        )
        upstream: list[tuple[str, int]] = []
        for row in rows:
            key = (row.object_id, row.version)
            if row.kind == "object.stale" or key in upstream:
                continue
            upstream.append(key)
            await append_record(
                db,
                workspace_id,
                kind="object.stale",
                payload={
                    "summary": f"{row.object_kind} phiên bản {row.version} đã cũ: {why}.",
                    "by": cause,
                },
                actor_kind="user",
                actor_user_id=None,
                refs=[objects.ref(row.object_kind, row.object_id, row.version), cause],
                object_id=row.object_id,
                object_kind=row.object_kind,
                version=row.version,
            )
        await objects._mark_stale(db, workspace.project_id, upstream, cause)
    return len(upstream)


# ---- the context of the data -------------------------------------------------------------


def data_context(record: WorkspaceRecord) -> dict[str, Any] | None:
    """The latest version of the context of the data, or None."""
    return dump(context_of(record))


def settle_data_context(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """The agent settles the context. ``replaced``: the core id of the version before, whose
    dependents ``mark_stale_after_context`` marks stale."""
    before = context_of(record)
    evidence = [
        {**e, "ref": core_id(str(e.get("ref") or ""))} for e in asked.pop("evidence", []) or []
    ]
    sheet = asked.pop("datasheet", None) or {}
    if evidence:  # a context without evidence of its own is still refused
        sheet, evidence = _from_documents(record, sheet, evidence)
    made = settle_context(record, evidence=evidence, datasheet=sheet, by=by, **asked)
    return {"context": dump(made), "replaced": None if before is None else before.id}


def correct_data_context(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    """A person corrects the context; ``replaced`` as for ``settle_data_context``."""
    before = context_of(record)
    made = correct_context(record, by=by, **asked)
    return {"context": dump(made), "replaced": None if before is None else before.id}


async def mark_stale_after_context(
    app_state, workspace_id: UUID, context: dict[str, Any], replaced: str | None
) -> None:
    """What was built on the old version of the context goes stale (the Study Record's own stale
    mechanism); nothing runs again by itself."""
    if replaced is None:
        return
    cause = objects.ref("data.datacontext", object_id(context["id"], workspace_id), 1)
    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        old = object_id(replaced, workspace_id)
        await objects._mark_stale(db, workspace.project_id, [(old, 1)], cause)


def label_issues(record: WorkspaceRecord) -> dict[str, Any]:
    found = cleaning(record).find_label_issues()
    return dump(found.finding)  # type: ignore[return-value]


# ---- phase 6: the picture story and the gate of the outcome --------------------------------------


def _profiled(record: WorkspaceRecord) -> tuple[Cleaning, Profile]:
    work = cleaning(record)
    return work, profile(work.ingested, work.outcome, work.p)


def eda(record: WorkspaceRecord) -> dict[str, Any]:
    """The charts in layer order, each a Vega-Lite spec of summaries with its explanation."""
    work, prof = _profiled(record)
    return eda_core.story(prof, work.findings()).as_dict()


def outcome(
    record: WorkspaceRecord,
    expected: list[str],
    note: str | None,
    *,
    allow_unsealed: bool = False,
) -> dict[str, Any]:
    """The chart of the outcome: refused before the seal (unless the Workspace goes without one,
    ``allow_unsealed``) and without a prediction; the prediction, then the look based on it, are
    recorded before the chart is built."""
    work, prof = _profiled(record)
    if work.outcome is None:
        raise CleaningError("no outcome is declared: run the checks with an outcome")
    gate = SealGate(work.frame, work.seal, record, allow_unsealed=allow_unsealed)
    if (gate.seal is not None or allow_unsealed) and expected:
        shown = eda_core.outcome_columns(prof.view, work.p)
        unknown = [c for c in expected if c not in shown]
        if unknown:
            raise CleaningError(f"not a column the chart shows: {', '.join(unknown)}")
    view = eda_core.outcome_view(
        prof, gate, expected=expected, note=note, findings=work.findings(), p=work.p
    )
    return view.as_dict()


def chart(record: WorkspaceRecord, run_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    """A Vega-Lite spec the agent wrote (with Altair, in the sandbox) from the numbers of one run:
    refused when the run did not end ok, read the outcome (that chart goes through ``outcome``),
    breaks an honesty rule or the pinned schema, or draws a number the run did not give."""
    run = Exploration(cleaning(record)).run(core_id(run_id))
    if run.reads_outcome or cleaning(record).reads_outcome(run.id):
        raise CleaningError(
            "this run read the outcome: a chart of the outcome goes through the prediction "
            "and the gate (data_outcome_chart)"
        )
    broken = charts.honesty(spec) + charts.schema_errors(spec)
    if broken:
        raise CleaningError("the chart is refused: " + "; ".join(broken[:5]))
    drawn = [
        repr(v) if isinstance(v, float) else str(v)
        for record_ in charts.data_values(spec)
        for v in record_.values()
        if isinstance(v, int | float) and not isinstance(v, bool)
    ]
    strange = [v for v in drawn if unknown(v, run.output or {})]
    if strange:
        raise CleaningError(
            "the chart draws numbers the run did not give: " + ", ".join(strange[:5])
        )
    return {"run": run.id, "spec": spec, "values": len(charts.data_values(spec))}


# ---- phase 8: the handoff --------------------------------------------------------------------


def timing_questions(record: WorkspaceRecord) -> list[dict[str, Any]]:
    """The questions, each with what the documents say about when its column is known."""
    said = [e for e in extracts(record) if e.kind == "timing"]
    return [
        {**q, "hints": [dump(e) for e in said if q["column"] in e.columns]}
        for q in handoff_core.timing_questions(cleaning(record), gated=True)
    ]


def answer_timing(
    record: WorkspaceRecord, column: str, known_before: bool, reason: str, by: str
) -> dict[str, Any]:
    answer, constraint = handoff_core.answer_timing(
        cleaning(record), column, known_before, reason, by
    )
    return {"answer": dump(answer), "constraint": dump(constraint)}


def purpose_view(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    return dump(handoff_core.purpose_view(cleaning(record), by=by, **asked))  # type: ignore[return-value]


def handoff(record: WorkspaceRecord) -> dict[str, Any]:
    return handoff_core.handoff(cleaning(record), gated=True, purpose=_purpose(record))


def handoff_to_publish(record: WorkspaceRecord) -> dict[str, Any]:
    """The handoff document a published version keeps: of the version the Workspace was opened
    from, its table read into the core first when it is not yet."""
    work = _revising(record)
    return handoff_core.handoff(work, gated=True, purpose=_purpose(record))


def _purpose(record: WorkspaceRecord) -> str:
    """The Workspace's purpose, which sets the conditions of the readiness (predict or test when
    it was opened with none)."""
    return record.purpose or handoff_core.PREDICT


def _work_or_none(record: WorkspaceRecord) -> Cleaning | None:
    """The cleaning, or None while the core holds no data version yet."""
    return cleaning(record) if any(True for _ in record.items(DatasetVersion)) else None


def phases(
    record: WorkspaceRecord,
    published: bool = False,
    critique: str | None = None,
    failed: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """The nine phases (``handoff.progress``): a Workspace opened from a dataset version has
    chosen its data even before the core read it. ``failed``: the work of entering a phase that
    failed (phase -> why), an item of its list of work."""
    return handoff_core.progress(
        _work_or_none(record), published, critique, chosen=record.opened_from is not None,
        failed=failed,
    )  # fmt: skip


def progress(
    record: WorkspaceRecord,
    published: bool = False,
    critique: dict[str, Any] | None = None,
    failed: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The nine phases, the constraints, the limitations, the coverage card and the label;
    ``published``: a version published from the Workspace's recipe is active. ``critique``: the
    state of the independent critique (``critic.latest``): "stale" once the Study Record marked
    it so (a newer revision or data version); a stale one's limitations leave the label. With
    no data version yet, the phases alone (the Workspace is choosing its data)."""
    state = None if critique is None else critique["state"]
    work = _work_or_none(record)
    if work is None:
        return {
            "phases": phases(record, published, state, failed),
            "critique": state,
            "critique_limitations": [],
            "constraints": [],
            "readiness": None,
            "verification": None,
            "label": None,
            "coverage": None,
            "clean_version": None,
        }
    head_version = work.head()
    document = handoff_core.handoff(work, gated=True, purpose=_purpose(record))
    limits = list(critique["limitations"]) if critique and state != "stale" else []
    label = document["verification"]["label"] if document["verification"] else None
    if label is not None and limits:
        label += "; " + "; ".join(limits)
    return {
        "phases": phases(record, published, state, failed),
        "critique": state,
        "critique_limitations": limits,
        "constraints": document["constraints"],
        "readiness": document["readiness"],
        "verification": document["verification"],
        "label": label,
        "coverage": dump(work.coverage()),
        "clean_version": head_version.id,
    }


# ---- the phases ---------------------------------------------------------------------------------


def phase_preview(
    record: WorkspaceRecord, to: str, published: bool = False, critique: str | None = None
) -> dict[str, Any]:
    """What a change to ``to`` would record (``handoff.phase_change``), written nowhere."""
    return handoff_core.phase_change(cleaning(record), to, published=published, critique=critique)


def change_phase(
    record: WorkspaceRecord,
    to: str,
    *,
    by: str,
    summary: str,
    reason: str | None = None,
    published: bool = False,
    critique: str | None = None,
) -> dict[str, Any]:
    """Move to phase ``to`` (``handoff.change_phase``): the summary, the phase entered and the
    limitations the unmet exit conditions became."""
    done, entered, limits = handoff_core.change_phase(
        cleaning(record), to, by=by, summary=summary, reason=reason, published=published,
        critique=critique,
    )  # fmt: skip
    return {
        "summary": dump(done),
        "entered": dump(entered),
        "limitations": [dump(x) for x in limits],
    }


PHASE_GUIDE = (
    "Work on this phase through its list of work, in its order. Items of the agent are yours to "
    "settle with evidence; items of the system are done by code (they need no call of yours); "
    "items of the researcher are theirs: a step waiting is decided on its own approval card, "
    "and you ask a question (ask_researcher, with the item's id) only for an item of the "
    "researcher it names. What code can check or a document says is no question; a "
    "contradiction in the data is a limitation or an item of yours. A tool of another phase "
    "still runs when the work needs it, but say why. When the list is empty code offers the "
    "researcher the move to the next phase; if they want to go on before, propose it with "
    "`propose_phase_change` and a plain summary: the researcher approves every change, and an "
    "exit condition not met becomes an open limitation carried to the handoff. Going back to "
    "an earlier phase needs a reason. No phase changes by itself."
)
#: The kinds of item an agent's question may serve (``handoff.ASKED``), by who does them.
ASKED = handoff_core.ASKED


def todo_lines(items: list[dict[str, Any]]) -> list[str]:
    """The list of work as the agent reads it: each item its id, who does it and what."""
    return [f"- [{i['id']}] ({i['doer']}) {i['text']}" for i in items]


def phase_now(
    record: WorkspaceRecord,
    published: bool = False,
    critique: str | None = None,
    failed: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The current phase for the agent's instructions: its ``key``, its list of work
    (``todo``) and a ``text`` with its goal, its exit conditions met and not met, its list of
    work and what the phase before left open."""
    rows = phases(record, published, critique, failed)
    (now,) = [p for p in rows if p["current"]]
    met = [c["text"] for c in now["exit"] if c["met"]]
    unmet = [c["text"] for c in now["exit"] if not c["met"]]
    lines = [
        f"## Current phase: {now['phase'] + 1} of {len(rows)}, {now['name']} ({now['key']})",
        f"Goal: {now['goal']}",
        "Exit conditions met: " + ("; ".join(met) or "none"),
        "Exit conditions not met: " + ("; ".join(unmet) or "none"),
    ]
    if now["todo"]:
        lines.append("List of work (id, who, what):\n" + "\n".join(todo_lines(now["todo"])))
    else:
        lines.append(
            "List of work: empty. Code offered the researcher the move to the next phase; tell "
            "them in one plain sentence what this phase did."
        )
    left = list(record.items(PhaseSummary))
    if left and left[-1].open:  # type: ignore[attr-defined]
        lines.append("Open from earlier phases: " + "; ".join(left[-1].open))  # type: ignore[attr-defined]
    lines.append(PHASE_GUIDE)
    return {
        "key": now["key"],
        "todo": now["todo"],
        "phases": rows,
        "text": "\n\n".join(lines),
    }


def researcher_items(
    record: WorkspaceRecord,
    published: bool = False,
    critique: str | None = None,
) -> list[dict[str, Any]]:
    """The researcher's items open in any phase, the current phase's first, each once."""
    rows = phases(record, published, critique)
    rows.sort(key=lambda p: not p["current"])
    seen: dict[str, dict[str, Any]] = {}
    for phase in rows:
        for item in phase["todo"]:
            if item["doer"] == "researcher" and item["id"] not in seen:
                seen[item["id"]] = item
    return list(seen.values())


def enter_survey(record: WorkspaceRecord, allow_unsealed: bool) -> dict[str, Any]:
    """The work of entering the survey: the checks, when none ran on this data version."""
    work = cleaning(record)
    if any(f.source == "library" for f in work.findings()):
        return {"ran": False, "findings": len(work.findings())}
    found = recheck(work, allow_unsealed=allow_unsealed)
    classify_documented(record)
    return {"ran": True, "findings": len(found.findings)}


# ---- features, patterns and the multiverse ------------------------------------------------------


def exploration(record: WorkspaceRecord) -> Exploration:
    return Exploration(cleaning(record))


def features(record: WorkspaceRecord) -> list[dict[str, Any]]:
    """Every feature in its latest state, with its claim and the runs and looks beside it."""
    return [shown(f) for f in exploration(record).features()]


def patterns(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return [shown(p) for p in exploration(record).patterns()]


def questions(record: WorkspaceRecord) -> list[dict[str, Any]]:
    return exploration(record).questions()


def propose_feature(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    return shown(exploration(record).propose_feature(by=by, **asked))


def approve_feature(
    record: WorkspaceRecord, feature_id: str, reviewer: str, reason: str | None
) -> dict[str, Any]:
    feature, constraint = exploration(record).approve_feature(core_id(feature_id), reviewer, reason)
    return {"feature": shown(feature), "constraint": dump(constraint)}


def reject_feature(
    record: WorkspaceRecord, feature_id: str, reviewer: str, reason: str
) -> dict[str, Any]:
    return shown(exploration(record).reject_feature(core_id(feature_id), reviewer, reason))


def add_pattern(record: WorkspaceRecord, by: str, **asked: Any) -> dict[str, Any]:
    if asked.get("run"):
        asked["run"] = core_id(asked["run"])
    return shown(exploration(record).add_pattern(by=by, **asked))


def correct(record: WorkspaceRecord, object_id: str, run: str) -> dict[str, Any]:
    return shown(exploration(record).correct(core_id(object_id), core_id(run)))


def multiverse(record: WorkspaceRecord) -> dict[str, Any]:
    return dump(run_multiverse(cleaning(record)))  # type: ignore[return-value]
