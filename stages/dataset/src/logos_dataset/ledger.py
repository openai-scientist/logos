"""The decisions of the dataset stage, recorded where each one is stored.

Every write of the workspace goes through ``workspace.put``, which hands the old and the new value
of the objects that hold a judgment to ``after_put``. For each value that changed it records who
decided it and why (``logos_engine.decisions``):

- ``dictionary``: what each column means, its unit, type and measure (with the reason for the
  measure of whole numbers), its role and its tier on the timeline. The source mark of the
  attribute says who: the researcher; an agent (``model``, or ``codebook`` and a passage); code
  (``code``, or ``file`` when the file itself states it). A reading stands when the agent gave a
  reason (``reasons``, or the passage that backs a tier); the reason the one-shot description
  gives for the measure of whole numbers is kept, and the measure stays a proposal;
- ``question_map``: which column covers each requirement of the question, by whoever answered;
- ``sensitive``: code's marks and the researcher's answers;
- ``fitness``: the verdict, accepted by the researcher or not;
- ``provenance``: each part of where the data came from, in the researcher's words.

A write that may not overrule the record in force (code over an agent's reading) is not recorded.
The snapshot fills the timeline, the source marks of the dictionary, the sensitive columns, the
coverage of the question map, the accepted verdict and the origin from the records in force."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.artifacts import carried_from
from logos_contract.handoff_dataset import Claim, ClaimEvidence
from logos_contract.handoff_decisions import (
    COLUMN_MEANING,
    COLUMN_MEASURE,
    COLUMN_ROLE,
    COLUMN_TIME,
    COLUMN_TYPE,
    COLUMN_UNIT,
    FITNESS,
    ORIGIN_PART,
    QUESTION_COLUMN,
    RELATIVE_TIME,
    SENSITIVE,
    Decision,
    TimeReading,
)
from logos_engine import decisions, statements
from logos_engine.harness import Actor, Workspace

from logos_dataset.record import NOT_STATED, STATE_PREFIX

STAGE = "dataset"
#: The dictionary attribute behind each kind, and back.
ROW_KINDS = {
    "meaning": COLUMN_MEANING,
    "unit": COLUMN_UNIT,
    "type": COLUMN_TYPE,
    "measure": COLUMN_MEASURE,
    "role": COLUMN_ROLE,
    "time_axis": COLUMN_TIME,
}
#: The source mark of an attribute the researcher answered in an earlier run and the stage applied
#: again here: theirs, but not given at this run.
EARLIER_RUN_MARK = "researcher_earlier_run"
#: Who stands behind a source mark.
_BY_MARK = {
    "researcher": "researcher",
    EARLIER_RUN_MARK: "researcher",
    "model": "agent",
    "codebook": "agent",
}
_FILE_REASON = "the file states it"
_SENSITIVE_REASON = "the name or the values of the column match a listed sensitive kind"
#: The prefix of an evidence ref that names the passage of a tier.
_PASSAGE = "passage"
_ROW_CLAIMS = {"time_axis": "time_claim", "unit": "unit_claim"}


def held(ws: Workspace) -> list[Decision]:
    return decisions.of_workspace(ws)


def review_limits(ws: Workspace) -> list[str]:
    """The findings of the stage's review that stand at the hand-off, each as a named limit: a
    finding nobody answered yet, or one the agent answered by keeping the record as it is. A
    finding that changed its record is not listed. None of them blocks anything."""
    return [
        f"reviewer's {c.severity or 'unrated'} finding "
        f"{'stands' if c.state == 'kept' else 'is open'} at hand-off: {c.issue}"
        for record in held(ws)
        for c in record.challenges
        if c.state in ("open", "kept")
    ]


def statement_frame(ws: Workspace) -> statements.Frame:
    """What the researcher's own words may settle at a question of this stage: that they have
    already seen data or results of this file. The snapshot carries the record to every later
    stage."""
    return statements.declarations_frame(STAGE)


def _note(ws: Workspace, **fields: Any) -> None:
    try:
        decisions.note(ws, stage=STAGE, **decisions.citing_the_running_answer(ws, fields))
    except decisions.DecisionRefused as why:
        # a weaker decider leaves the record in force as it is; the stage review says why
        ws.note_decided(f"Not recorded: {fields['kind']} of {fields['subject']}: {why}")


def left_open(ws: Workspace, column: str, reason: str) -> None:
    """Write that the documents leave the time of ``column`` open, as the agent's record (a
    ``column_time`` of ``unknown``): a later stage reads the column as already looked at, and the
    time stays a limit."""
    _note(ws, kind=COLUMN_TIME, subject=column, value="unknown", by="agent", reason=reason)


def reread(ws: Workspace, record: Decision, reading: TimeReading) -> None:
    """Write the agent's tier ``record`` again with the independent reading of the passage it
    cites (``time_reading``): it stands when the two agree, else it stays proposed, both kept."""
    _note(
        ws,
        kind=COLUMN_TIME,
        subject=record.subject,
        value=record.value,
        by=record.by,
        reason=record.reason,
        evidence_refs=record.evidence_refs,
        time_reading=reading,
    )


def relative_time(ws: Workspace, column: str, reference: str, tier: str, answer: Any) -> None:
    """Write the researcher's time of ``column`` against ``reference``, as ``answer`` gave it."""
    _note(
        ws,
        kind=RELATIVE_TIME,
        subject=f"{column}@{reference}",
        value=tier,
        by="researcher",
        answer=answer,
    )


def _agent_covariate(record: Decision) -> bool:
    return (
        record.kind == QUESTION_COLUMN
        and record.by == "agent"
        and record.status == "standing"
        and record.subject.startswith("covariate:")
    )


def carried_covariates(ws: Workspace, mapped: Sequence[Mapping[str, Any]]) -> list[Decision]:
    """The covariates the agent chose in an earlier run, carried in, when the question map
    ``mapped`` has the exposure and the outcome the researcher confirmed in that run: for another
    pair of columns they are not this question's."""
    records = held(ws)
    confirmed = {
        kind: {
            r.value["column"]
            for r in records
            if r.kind == QUESTION_COLUMN
            and r.by == "researcher"
            and r.status == "confirmed"
            and r.subject.startswith(f"{kind}:")
            and carried_from(r) is not None
            and isinstance(r.value, Mapping)
            and r.value.get("column")
        }
        for kind in ("exposure", "outcome")
    }
    now = {
        kind: {r["column"] for r in mapped if r.get("kind") == kind and r.get("column")}
        for kind in ("exposure", "outcome")
    }
    if not all(confirmed[k] and confirmed[k] == now[k] for k in confirmed):
        return []
    standing = [r for r in records if _agent_covariate(r) and carried_from(r) is not None]
    return [
        r
        for r in standing
        if in_force(records, QUESTION_COLUMN, r.subject) is r and isinstance(r.value, Mapping)
    ]


def carry(ws: Workspace, carried: Sequence[Decision]) -> None:
    """Take into the records the premises the researcher settled on this file in earlier runs, as
    the Platform sent them: each the researcher's, confirmed, citing the run it came from. Only
    a record of the researcher is taken, but the covariates of a question map they confirmed, which
    stay the agent's; a new answer of theirs supersedes any of them like any other."""
    found = [
        r
        for r in carried
        if (r.by == "researcher" and r.status == "confirmed") or _agent_covariate(r)
    ]
    with ws.exclusive():
        have = {r.id for r in held(ws)}
        new = [r for r in found if r.id not in have]
        if new:
            ws.put(
                decisions.OBJECT,
                [r.model_dump(mode="json") for r in [*held(ws), *new]],
                Actor.code,
            )


def with_carried(row: dict[str, Any], records: Sequence[Decision]) -> dict[str, Any]:
    """A dictionary row with every attribute the researcher settled in an earlier run (a record
    of theirs carried in and in force) set to their value and marked as theirs, so the stage does
    not ask it again."""
    marks = dict(row.get("source_marks") or {})
    for attr, kind in ROW_KINDS.items():
        found = in_force(records, kind, row["column"])
        if found is not None and found.by == "researcher" and carried_from(found) is not None:
            row = {**row, attr: found.value}
            marks[attr] = "researcher"
    return {**row, "source_marks": marks}


def _reason_of(row: Mapping[str, Any], attr: str) -> Any:
    """The reason given for one attribute of a row: for the measure, the agent's own, or else the
    one the one-shot description gave."""
    reasons = row.get("reasons") or {}
    if attr == "measure":
        return reasons.get("measure") or row.get("measure_reason")
    return reasons.get(attr)


def _row_fact(row: Mapping[str, Any], attr: str) -> tuple[Any, ...]:
    marks = row.get("source_marks") or {}
    claim = row.get(_ROW_CLAIMS.get(attr, ""))
    reason = _reason_of(row, attr)
    return (row.get(attr), marks.get(attr), reason, repr(claim))


def _earlier_run_reason(ws: Workspace, column: str) -> str:
    """Why an answer applied again stands as the agent's record: the researcher gave it at an
    earlier run, and no answer of theirs at this run backs it."""
    answers = (ws.get("confirmations") or {}).get("answers") or []
    runs = sorted(
        {a["from_run_id"] for a in answers if a.get("column") == column and a.get("from_run_id")}
    )
    where = f"at run {', '.join(runs)}" if runs else "at an earlier run on the same file"
    return f"the researcher answered this {where}; no answer of theirs at this run backs it"


def _row_decision(ws: Workspace, row: Mapping[str, Any], attr: str) -> None:
    value = row.get(attr)
    if value is None:
        return
    mark = (row.get("source_marks") or {}).get(attr) or "code"
    by = _BY_MARK.get(mark, "code")
    current = in_force(held(ws), ROW_KINDS[attr], row["column"])
    if by == "researcher" and current is not None and (current.by, current.value) == (by, value):
        return  # the researcher's word in force already: an earlier answer carried in, or this one

    # the agent's reason for its reading; a researcher's answer needs none
    stated = _reason_of(row, attr)
    reason = str(stated or "") if by == "agent" else ""
    if mark == EARLIER_RUN_MARK:
        reason = _earlier_run_reason(ws, row["column"])
    refs: list[str] = []
    claim = row.get(_ROW_CLAIMS.get(attr, ""))
    if claim and claim.get("evidence"):
        # the passage for the timing or unit is the agent's reason, or the file's;
        # a researcher's answer shown with that passage stays theirs
        evidence = claim["evidence"]
        source = claim.get("source") or "document"
        by = "code" if source == "file" and by != "researcher" else by
        refs = [f"{_PASSAGE}:{source}:{evidence['locator']}"]
        reason = reason or evidence["quote"]
    elif mark == "codebook":
        refs = [f"{_PASSAGE}:codebook:{attr}"]
    _note(
        ws,
        kind=ROW_KINDS[attr],
        subject=row["column"],
        value=value,
        by=by,
        reason=reason or (_FILE_REASON if mark == "file" else ""),
        evidence_refs=refs,
        derived=mark == "file",
        # the one-shot description only proposes a measure; the agent's own reading, with the
        # reason it gave through the dictionary tool, stands
        guess=attr == "measure" and not (row.get("reasons") or {}).get("measure"),
    )


def _dictionary(
    ws: Workspace, old: Sequence[Mapping[str, Any]], new: Sequence[Mapping[str, Any]]
) -> None:
    before = {r["column"]: r for r in old}
    for row in new:
        earlier = before.get(row["column"]) or {}
        for attr in ROW_KINDS:
            if _row_fact(row, attr) != _row_fact(earlier, attr):
                _row_decision(ws, row, attr)


def requirement_subject(row: Mapping[str, Any]) -> str:
    """The subject of the record of a requirement of the question map."""
    return f"{row['kind']}:{row.get('requirement') or ''}"


def row_subjects(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The subject of the record of each row of the question map, in order. A requirement the map
    meets with several columns has one row per column, so each row's record names its column too;
    a requirement of one row keeps the subject of its requirement."""
    rows_of: dict[str, int] = {}
    for r in rows:
        rows_of[requirement_subject(r)] = rows_of.get(requirement_subject(r), 0) + 1
    return [
        f"{requirement_subject(r)}#{r.get('column') or ''}"
        if rows_of[requirement_subject(r)] > 1
        else requirement_subject(r)
        for r in rows
    ]


def _coverage_by(by: str) -> str:
    return by if by in ("researcher", "code") else "agent"


def _question_map(
    ws: Workspace, old: Sequence[Mapping[str, Any]], new: Sequence[Mapping[str, Any]], by: str
) -> None:
    before = dict(zip(row_subjects(old), old, strict=True))
    subjects = row_subjects(new)
    # a requirement the new map no longer holds was replaced by whoever wrote the map
    for subject in before.keys() - set(subjects):
        _note(ws, kind=QUESTION_COLUMN, subject=subject, value=None, by=by)
    for subject, row in zip(subjects, new, strict=True):
        fact = (row.get("column"), row.get("coverage"), row.get("coverage_by"), row.get("note"))
        earlier = before.get(subject) or {}
        if fact == tuple(earlier.get(k) for k in ("column", "coverage", "coverage_by", "note")):
            continue
        _note(
            ws,
            kind=QUESTION_COLUMN,
            subject=subject,
            value={"column": row.get("column"), "coverage": row.get("coverage")},
            by=_coverage_by(str(row.get("coverage_by") or "agent")),
            reason=str(row.get("note") or ""),
        )


def _sensitive(ws: Workspace, old: Mapping[str, Any], new: Mapping[str, Any]) -> None:
    marks, answers = new.get("marks") or {}, new.get("answers") or {}
    old_marks, old_answers = old.get("marks") or {}, old.get("answers") or {}
    for column, kind in marks.items():
        if column not in old_marks:
            _note(
                ws, kind=SENSITIVE, subject=column, value=kind, by="code", reason=_SENSITIVE_REASON
            )
    for column, answer in answers.items():
        if old_answers.get(column) != answer:
            value = marks.get(column) if answer else None
            _note(ws, kind=SENSITIVE, subject=column, value=value, by="researcher")


def _fitness(ws: Workspace, new: Mapping[str, Any]) -> None:
    """The verdict code computed, with its reasons and rules, accepted by the researcher or by a
    rule of the run (an away researcher's default), which stands behind nothing."""
    by = "researcher" if new.get("accepted_by") == "researcher" else "code"
    value = {k: new.get(k) for k in ("verdict", "reasons", "rules")}
    _note(ws, kind=FITNESS, subject="table", value=value, by=by)


def _provenance(ws: Workspace, new: Mapping[str, Any]) -> None:
    """A part is the researcher's only when they stated it: its record carries their quote when
    code read it from their words. A part nobody stated (a placeholder, an unknown kind of data) is
    a gap and has no record; a part that cannot exist for the kind of data is code's."""
    from logos_dataset.tools.provenance import PROPOSED  # noqa: PLC0415 - it imports the workspace

    read = ws.get(PROPOSED) or {}
    quotes = {**(read.get("read") or {}), **(read.get("parts") or {})}
    for part, text in new.items():
        if part.startswith(STATE_PREFIX):
            if text == "none_by_nature":
                _note(ws, kind=ORIGIN_PART, subject=part, value=text, by="code")
            continue
        state = new.get(STATE_PREFIX + part)
        if text == NOT_STATED or state == "unknown":
            continue
        if state == "none_by_nature":
            _note(ws, kind=ORIGIN_PART, subject=part, value=text, by="code")
            continue
        said = quotes.get(part) or {}
        quote = said.get("quote", "") if said.get("value") == text else ""
        current = in_force(held(ws), ORIGIN_PART, part)
        same = current is not None and (current.by, current.value) == ("researcher", text)
        if same and not quote:
            continue  # their word in force already, with the quote it was recorded with
        _note(ws, kind=ORIGIN_PART, subject=part, value=text, by="researcher", reason=quote)


#: Who stands behind a write of the workspace.
_BY_ACTOR = {Actor.user: "researcher", Actor.agent: "agent", Actor.code: "code"}


def after_put(ws: Workspace, name: str, old: Any, new: Any, actor: Actor) -> None:
    """Record the decisions a write of ``name`` by ``actor`` made, from its old and new value."""
    if name == "dictionary":
        _dictionary(ws, old or [], new or [])
    elif name == "question_map":
        _question_map(ws, old or [], new or [], _BY_ACTOR.get(actor, "code"))
    elif name == "sensitive":
        _sensitive(ws, old or {}, new or {})
    elif name == "fitness" and new:
        _fitness(ws, new)
    elif name == "provenance" and new:
        _provenance(ws, new)


# -- the wire fields the snapshot fills from the records ------------------------------------------


def unplaced(records: Sequence[Decision], column: str) -> Decision | None:
    """The record that says nobody can place ``column`` when no tier does: the researcher's
    "cannot tell" first, else the newest reading that names no tier. In force reads only tiers,
    so without this an unknown would read as code's when a model or the researcher said it."""
    held = [r for r in decisions.of_kind(records, COLUMN_TIME, column) if r.status != "overruled"]
    said = [r for r in held if r.by == "researcher"]
    return (said or held)[-1] if held else None


def time_claim(record: Decision | None) -> Claim:
    """The tier claim of a column from the record in force, or from ``unplaced`` when no tier is
    in force. The timeline has no standing status: a standing tier is still a proposal there, and
    the record says who stands behind it."""
    if record is None or record.value not in ("before", "concurrent", "after"):
        # no answer yet is code's report; an unknown names who wrote it
        source = "code" if record is None else mark_of(record)
        return Claim(source=source, status="unknown")  # type: ignore[arg-type]
    passage = next((r for r in record.evidence_refs if r.startswith(f"{_PASSAGE}:")), None)
    if record.by == "researcher":
        source = "researcher"
    elif passage is not None:
        source = passage.split(":", 2)[1]
    else:
        source = "code" if record.by == "code" else "model"
    evidence = (
        ClaimEvidence(quote=record.reason, locator=passage.split(":", 2)[2])
        if passage is not None
        else None
    )
    return Claim(
        value=record.value,
        source=source,  # type: ignore[arg-type]
        status="confirmed" if record.status == "confirmed" else "proposed",
        evidence=evidence,
    )


def mark_of(record: Decision) -> str:
    """The source mark of a dictionary attribute from the record in force."""
    if record.by == "researcher":
        return "researcher"
    if record.by == "agent":
        cited = any(r.startswith(f"{_PASSAGE}:codebook") for r in record.evidence_refs)
        return "codebook" if cited else "model"
    return "file" if record.reason == _FILE_REASON else "code"


def in_force(records: Sequence[Decision], kind: str, subject: str) -> Decision | None:
    return decisions.in_force(records, kind, subject)


def sensitive_columns(records: Sequence[Decision]) -> dict[str, str]:
    """Column to kind, for every column whose record in force says it holds a sensitive kind."""
    columns = dict.fromkeys(r.subject for r in decisions.of_kind(records, SENSITIVE))
    found = {c: in_force(records, SENSITIVE, c) for c in columns}
    return {c: str(r.value) for c, r in found.items() if r is not None and r.value is not None}


def sensitive_assumed(records: Sequence[Decision]) -> list[str]:
    """The marked columns nobody answered for: code's mark stands as an assumption."""
    columns = sensitive_columns(records)
    return [c for c in columns if (r := in_force(records, SENSITIVE, c)) and r.by == "code"]
