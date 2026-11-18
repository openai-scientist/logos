"""The one way a stage writes and reads decision records (``logos_contract.handoff_decisions``).

The records are a list in order of writing. ``record`` appends one and settles what it does to the
records already there for the same kind and subject:

- the same value: the new record stands beside the earlier ones (an agent's reason for a proposed
  order, the researcher's confirmation); a record that adds no authority, status or reason is not
  written again;
- another value: the earlier records of another value become ``overruled`` and name the new one.
  A decider never overrules one with more authority (researcher over agent over code), nor one
  with a stronger status unless it revises its own reading in its own stage (a one-shot model
  reading never does), and an agent overrules a standing record of an earlier stage's agent only
  with a reason and evidence. Such a write is refused (``DecisionRefused``) and changes nothing.

``in_force`` is the record a later reader acts on: of the records not overruled, the one with the
strongest status, then the most authority, then the latest. It lives beside the record in the
contract, so the Platform and the analysis package read with the same rule; this module re-exports
it. A stage keeps its list in the workspace object ``decisions``, starting from the records of the
objects it was built on.

A claim rests on some kinds of record (``PREMISE_KINDS``): when a column was recorded, what a third
column is to the pair, which columns the main program adjusts for. An agent's record of one of
those kinds stands only on a ground code can check (``grounded``); a reason alone, however
plausible, leaves it proposed, and a proposed premise is open for the claim."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    AUTHORITY,
    COLUMN_TIME,
    COVARIATE_ROLE,
    STATUS_RANK,
    Challenge,
    Decision,
    DecisionBy,
    RoleParts,
    RoleReading,
    in_force,
    of_kind,
)

from logos_engine.harness import Actor, Workspace

__all__ = [
    "GROUNDS",
    "OBJECT",
    "PREMISE_KINDS",
    "REVIEW_NOTE",
    "DecisionRefused",
    "answer",
    "attach_findings",
    "attach_review",
    "challenge",
    "challenge_id",
    "grounded",
    "in_force",
    "note",
    "of_kind",
    "of_workspace",
    "open_challenges",
    "review_view",
    "overrule",
    "record",
    "status_for",
]

#: The workspace object that holds a stage's records.
OBJECT = "decisions"


#: The kinds of record a claim rests on: the order of a column with the exposure, the role of a
#: third column for the pair and the adjustment set of the main program.
PREMISE_KINDS = frozenset({COLUMN_TIME, COVARIATE_ROLE, ADJUSTMENT_SET})
#: The evidence refs code can check, by prefix: a passage the dataset stage found in a file it
#: read and that names the column (``passage:<document|codebook>:<locator>``), or the file's own
#: statement (``passage:file:...``). A literature card speaks of other populations, and a row of
#: the adjustment table is a shift between two estimates: neither says when this table recorded a
#: column. A label read by a model (``passage:model:...``) says nothing of time.
GROUNDS = ("passage:document:", "passage:codebook:", "passage:file:")


class DecisionRefused(ValueError):
    """A record that may not overrule the one in force; nothing was written."""


def grounded(refs: Sequence[str], records: Sequence[Decision] = ()) -> bool:
    """Whether ``refs`` hold a ground code can check: a passage of a file the stage read
    (``GROUNDS``), or the id of a record of the researcher among ``records`` (an earlier
    answer)."""
    answers = {r.id for r in records if r.by == "researcher"}
    return any(ref.startswith(GROUNDS) or ref in answers for ref in refs)


def status_for(
    by: DecisionBy,
    reason: str,
    *,
    derived: bool = False,
    guess: bool = False,
    premise: bool = False,
    ground: bool = False,
) -> str:
    """The status a new record takes: the researcher's is confirmed; an agent's stands on a stated
    reason, unless it is a one-shot model reading (``guess``), which only proposes, or a premise
    of a claim (``premise``) without a ground code can check (``ground``); code's stands only when
    it derived the value from a confirmed fact (``derived``)."""
    if by == "researcher":
        return "confirmed"
    if by == "agent":
        stands = reason.strip() and not guess and (ground or not premise)
        return "standing" if stands else "proposed"
    return "standing" if derived else "proposed"


def _rank(record: Decision) -> tuple[int, int]:
    return (STATUS_RANK[record.status], AUTHORITY[record.by])


def overrule(records: Sequence[Decision], target: str, by: str) -> list[Decision]:
    """``records`` with the record ``target`` overruled by the record ``by``."""
    return [
        r.model_copy(update={"status": "overruled", "overruled_by": by}) if r.id == target else r
        for r in records
    ]


def _refusal(current: Decision, new: Decision, guess: bool) -> str | None:
    if AUTHORITY[new.by] < AUTHORITY[current.by]:
        return f"{new.by} may not overrule the {current.by}'s {current.kind} of {current.subject}"
    # a decider revises its own reading in its own stage; a one-shot reading never overrules one
    # that stands
    revises = (new.by, new.stage) == (current.by, current.stage) and not guess
    if STATUS_RANK[new.status] < STATUS_RANK[current.status] and not revises:
        return (
            f"a {new.status} {current.kind} of {current.subject} may not overrule a "
            f"{current.status} one"
        )
    if guess and current.kind in PREMISE_KINDS and current.by == "agent" and current.reason:
        # a premise an agent argued stays proposed without a ground; a one-shot reading still
        # does not replace it
        return f"a one-shot reading may not overrule the agent's argued {current.kind}"
    if (
        new.by == current.by == "agent"
        and current.status == "standing"
        and new.stage != current.stage
        and not (new.reason.strip() and new.evidence_refs)
    ):
        return (
            f"the {current.stage} agent's {current.kind} of {current.subject} is overruled only "
            "with a reason and evidence"
        )
    return None


def record(
    records: Sequence[Decision],
    *,
    kind: str,
    subject: str,
    value: Any,
    by: DecisionBy,
    stage: str,
    reason: str = "",
    evidence_refs: Sequence[str] = (),
    derived: bool = False,
    guess: bool = False,
    at: str | None = None,
    parts: RoleParts | None = None,
    readings: Sequence[RoleReading] = (),
) -> tuple[list[Decision], Decision]:
    """``records`` with a new decision, and the record in force for its subject afterwards.
    ``derived`` and ``guess`` set its status (``status_for``); ``parts`` and ``readings`` are the
    reasoning of a ``covariate_role``. Raises ``DecisionRefused`` when it may not overrule the
    record in force."""
    found = list(records)
    current = in_force(found, kind, subject)
    n = len(of_kind(found, kind, subject)) + 1
    new = Decision(
        id=f"{kind}:{subject}#{n}",
        kind=kind,
        subject=subject,
        value=value,
        by=by,
        reason=reason.strip(),
        evidence_refs=list(evidence_refs),
        status=status_for(  # type: ignore[arg-type]
            by,
            reason,
            derived=derived,
            guess=guess,
            premise=kind in PREMISE_KINDS,
            ground=grounded(evidence_refs, found),
        ),
        stage=stage,
        # the day, as a confirmation keeps it: the list holds the order, and two runs of the same
        # answers on one day publish the same records
        at=at or datetime.now(UTC).date().isoformat(),
        parts=parts,
        readings=list(readings),
    )
    if current is not None and current.value == value:
        same = (
            current.by,
            current.status,
            current.reason,
            current.evidence_refs,
            current.parts,
            current.readings,
        )
        if _rank(new) < _rank(current) or same == (
            new.by,
            new.status,
            new.reason,
            new.evidence_refs,
            new.parts,
            new.readings,
        ):
            return found, current  # it adds nothing to the record in force
        return [*found, new], new
    if current is not None and (why := _refusal(current, new, guess)):
        raise DecisionRefused(why)
    for earlier in of_kind(found, kind, subject):
        if earlier.status != "overruled" and earlier.value != value:
            found = overrule(found, earlier.id, new.id)
    return [*found, new], new


def challenge(records: Sequence[Decision], record_id: str, found: Challenge) -> list[Decision]:
    """``records`` with ``found`` attached to the record ``record_id`` as an open challenge; a
    challenge of the same id is not attached twice."""
    return [
        r.model_copy(update={"challenges": [*r.challenges, found]})
        if r.id == record_id and all(c.id != found.id for c in r.challenges)
        else r
        for r in records
    ]


def answer(
    records: Sequence[Decision], record_id: str, challenge_id: str, state: str, words: str
) -> list[Decision]:
    """``records`` with the challenge ``challenge_id`` of ``record_id`` answered: ``kept`` with a
    reason, or ``changed`` when the agent replaced the record."""
    return [
        r.model_copy(
            update={
                "challenges": [
                    c.model_copy(update={"state": state, "answer": words.strip()})
                    if c.id == challenge_id
                    else c
                    for c in r.challenges
                ]
            }
        )
        if r.id == record_id
        else r
        for r in records
    ]


def challenge_id(stage: str, anchor: str, evidence: str) -> str:
    """The id of the challenge one review finding makes: the same finding gives the same id."""
    digest = hashlib.sha256(f"{anchor}\n{evidence}".encode()).hexdigest()[:10]
    return f"{stage}-review-{digest}"


def attach_review(ws: Workspace, findings: Iterable[Any], stage: str) -> list[str]:
    """``attach_findings`` on the stage's own list; the ids attached."""
    stored = ws.get(OBJECT)
    if not stored:
        return []
    held, attached = attach_findings([Decision.model_validate(r) for r in stored], findings, stage)
    if attached:
        ws.put(OBJECT, [r.model_dump(mode="json") for r in held], Actor.code)
    return attached


def attach_findings(
    records: Sequence[Decision], findings: Iterable[Any], stage: str
) -> tuple[list[Decision], list[str]]:
    """``records`` with each confirmed review finding that names one of them (its record id in
    its anchor or its quote) attached to it as an open challenge, and the ids attached. A finding
    is a ``HarnessFinding`` or its dump."""
    held = list(records)
    ids = {r.id for r in held if r.status != "overruled"}
    attached: list[str] = []
    for raw in findings:
        f = raw if isinstance(raw, dict) else raw.model_dump(mode="json")
        if f.get("verification") != "confirmed":
            continue
        said = f"{f.get('anchor', '')} {f.get('evidence', '')}"
        named = sorted(i for i in ids if re.search(re.escape(i) + r"(?!\d)", said))
        for record_id in named:
            found = Challenge(
                id=challenge_id(stage, str(f.get("anchor")), str(f.get("evidence"))),
                stage=stage,
                severity=str(f.get("severity") or ""),
                issue=str(f.get("failure_scenario") or f.get("evidence") or ""),
            )
            held = challenge(held, record_id, found)
            attached.append(found.id)
    return held, attached


#: What a reviewer is told of the records, beside the object it reviews.
REVIEW_NOTE = (
    "Each entry of records is a decision the claim rests on, under its record id. A finding "
    "about one of them is anchored at its path, so the deciding agent must answer it."
)


def review_view(records: Sequence[Decision], kinds: Collection[str] = PREMISE_KINDS) -> dict:
    """The records of ``kinds`` not overruled, by record id, as a reviewer reads them: what was
    decided, by whom, how far it stands and why."""
    return {
        r.id: {
            "kind": r.kind,
            "subject": r.subject,
            "value": r.value,
            "by": r.by,
            "status": r.status,
            "reason": r.reason,
        }
        for r in records
        if r.kind in kinds and r.status != "overruled"
    }


def open_challenges(records: Sequence[Decision]) -> list[tuple[Decision, Challenge]]:
    """Each challenge nobody answered, with its record."""
    return [(r, c) for r in records for c in r.challenges if c.state == "open"]


def of_workspace(ws: Workspace, upstream: Iterable[Any] = ()) -> list[Decision]:
    """The records a stage holds; before its first record, those of the objects it was built on
    (``upstream``: records or their dumps)."""
    stored = ws.get(OBJECT)
    source = stored if stored is not None else upstream
    return [Decision.model_validate(r) for r in source]


def note(ws: Workspace, upstream: Iterable[Any] = (), **fields: Any) -> Decision:
    """Write one decision into the stage's records (``record``'s fields); the record in force for
    its subject afterwards. Raises ``DecisionRefused`` as ``record`` does, and writes nothing."""
    held = of_workspace(ws, upstream)
    found, current = record(held, **fields)
    if found != held or ws.get(OBJECT) is None:
        ws.put(OBJECT, [r.model_dump(mode="json") for r in found], Actor.code)
    return current
