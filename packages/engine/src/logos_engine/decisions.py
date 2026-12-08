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
- a ``column_time`` that names no tier (unknown, cannot tell) places nothing: it is kept and
  overrules no record, except the researcher's own earlier tier, which they withdraw; ``in_force``
  reads only tiers, so the order an agent argued stays in force, and ``researcher_answer`` finds
  the researcher's "cannot tell" as their answer. A later order overrules it only when it is the
  researcher's.

``in_force`` is the record a later reader acts on: of the records not overruled, the one with the
strongest status, then the most authority, then the latest. It lives beside the record in the
contract, so the Platform and the analysis package read with the same rule; this module re-exports
it. A stage keeps its list in the workspace object ``decisions``, starting from the records of the
objects it was built on.

A claim rests on some kinds of record (``PREMISE_KINDS``): when a column was recorded, what a third
column is to the pair, which columns the main program adjusts for. An agent's record of one of
those kinds stands only on a ground code can check (``grounded``); a reason alone, however
plausible, leaves it proposed, and a proposed premise is open for the claim. A passage is such a
ground only when it is bound to the column the record speaks of, and for an order only when an
independent reading of the passage gives the same tier.

What the exploration rows say of a premise (``logos_engine.refute``) can contest an agent's role;
beside a researcher's record it changes nothing by itself (``attach_refutation``).

A record names the records it rests on (``rests_on``). It stands only while each of them stands
or is confirmed (``stands``): written on a proposed or overruled record it is proposed itself,
and a reader that acts on a record takes it through ``usable``, which returns the record in force
only when its chain stands. A proposed record may be shown as a hint; it is never a ground.

Critique has an address. A confirmed review finding names the record it bears on, or the
premise that is missing (its kind and subject, ``address``); ``attach_findings`` attaches it to
that record as an open challenge, and a missing premise gets a proposed record of code with no
value to carry it. The deciding agent answers each challenge (``logos_engine.challenges``)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    ASSIGNMENT,
    AUTHORITY,
    COLUMN_MEANING,
    COLUMN_MEASURE,
    COLUMN_ROLE,
    COLUMN_TIME,
    COLUMN_TYPE,
    COLUMN_UNIT,
    COVARIATE_ROLE,
    DIRECTION,
    EXPOSURE_FORM,
    FITNESS,
    MARGIN,
    RESEARCHER_DECISIONS,
    ROLE_PARTS,
    STATUS_RANK,
    STUDENT_FORECAST,
    TIME_TIERS,
    Challenge,
    Decision,
    DecisionBy,
    Refutation,
    RoleParts,
    RoleReading,
    TimeReading,
    in_force,
    of_kind,
)
from logos_contract.words import DIRECTION_WORDS, TIER_WORDS, VERDICT_WORDS

from logos_engine.answering import refusal as answer_refusal
from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace
from logos_engine.harness import answer_ref as running_answer_ref
from logos_engine.harness.actions import answer_text as running_answer_text

__all__ = [
    "GROUNDS",
    "MISSING",
    "OBJECT",
    "ANCHOR_KINDS",
    "HYPOTHESIS_KINDS",
    "PREMISE_KINDS",
    "DecisionRefused",
    "ResearcherAnswerRefused",
    "address",
    "answer",
    "attach_findings",
    "attach_refutation",
    "attach_review",
    "bound",
    "citing_the_running_answer",
    "part_source_problems",
    "passage_book",
    "challenge",
    "challenge_id",
    "follow_changes",
    "grounded",
    "in_force",
    "note",
    "of_kind",
    "of_workspace",
    "open_challenges",
    "review_view",
    "overrule",
    "record",
    "record_downgrading",
    "researcher_answer",
    "stands",
    "status_for",
    "usable",
    "value_words",
]

#: The workspace object that holds a stage's records.
OBJECT = "decisions"


#: The kinds of record a claim rests on: the order of a column with the exposure, the role of a
#: third column for the pair, the adjustment set of the main program and how the exposure was
#: assigned.
PREMISE_KINDS = frozenset({COLUMN_TIME, COVARIATE_ROLE, ADJUSTMENT_SET, ASSIGNMENT})
#: The two things a finding may bear on beside a stored record: the analysis a hypothesis is
#: tested with (its program, its estimated quantity) and the estimand it states. A finding about
#: either names ``analysis:<hypothesis>`` or ``estimand:<hypothesis>``. They are anchors, not
#: premises: no claim rests on them, and an answer to a finding on one settles nothing about
#: another kind of record.
ANCHOR_KINDS = frozenset({"analysis", "estimand"})
#: The kinds whose subject is a hypothesis id, which follows the order of a run's hypotheses: a
#: record of another run names the pair of columns it is about (``pair:exposure|outcome``), and a
#: later run reads it only for its hypothesis with the same pair, never by the id.
HYPOTHESIS_KINDS = frozenset({MARGIN, STUDENT_FORECAST, EXPOSURE_FORM, ADJUSTMENT_SET})
#: The evidence refs code can check, by prefix: a passage the dataset stage found in a file it
#: read and that names the column (``passage:<document|codebook>:<locator>``), or the file's own
#: statement (``passage:file:...``). A literature card speaks of other populations, and a row of
#: the adjustment table is a shift between two estimates: neither says when this table recorded a
#: column. A label read by a model (``passage:model:...``) says nothing of time.
GROUNDS = ("passage:document:", "passage:codebook:", "passage:file:")


class DecisionRefused(ValueError):
    """A record that may not overrule the one in force; nothing was written."""


class ResearcherAnswerRefused(DecisionRefused):
    """A record in the researcher's name that no answer of theirs allows: its kind is not theirs
    to own, or the answer behind it does not decide what the record says."""


#: The kinds whose subject is one column, so a passage cited by a record of them speaks of it.
COLUMN_KINDS = frozenset(
    {COLUMN_TIME, COLUMN_MEANING, COLUMN_UNIT, COLUMN_TYPE, COLUMN_MEASURE, COLUMN_ROLE}
)


def passage_book(records: Sequence[Decision]) -> dict[str, set[str]]:
    """Each passage ref (``GROUNDS``) the records cite, with the columns it is bound to: the
    subject of each column record that cites it. The dataset stage writes such a record only for
    a passage that names its column (``documents.claim_of``)."""
    book: dict[str, set[str]] = {}
    for r in records:
        if r.kind not in COLUMN_KINDS or r.status == "overruled":
            continue
        for ref in r.evidence_refs:
            if ref.startswith(GROUNDS):
                book.setdefault(ref, set()).add(r.subject)
    return book


def bound(ref: str, columns: Collection[str], records: Sequence[Decision]) -> bool:
    """Whether the passage ``ref`` is bound to one of ``columns`` (``passage_book``)."""
    return bool(passage_book(records).get(ref, set()) & set(columns))


def _columns_of(kind: str, subject: str, value: Any) -> set[str]:
    """The columns a premise speaks of: a column's own; a role's third column; an adjustment
    set's columns."""
    if kind == COVARIATE_ROLE:
        return {subject.rpartition(":")[2]}
    if kind == ADJUSTMENT_SET:
        return {str(c) for c in value or []}
    return {subject}


def grounded(
    refs: Sequence[str],
    records: Sequence[Decision] = (),
    *,
    kind: str = "",
    subject: str = "",
    value: Any = None,
    time_reading: TimeReading | None = None,
) -> bool:
    """Whether ``refs`` hold a ground code can check for a record of ``kind`` on ``subject``: the
    id of a record of the researcher among ``records`` (an earlier answer), or a passage of a file
    the stage read (``GROUNDS``) that is bound to the column the record speaks of (``bound``).
    A passage grounds an order (``column_time``) only when an independent reading of it gives the
    same tier (``time_reading``). Without a ``kind`` a passage is a ground by its prefix alone."""
    answers = {r.id for r in records if r.by == "researcher" and r.status == "confirmed"}
    if any(ref in answers for ref in refs):
        return True
    passages = [ref for ref in refs if ref.startswith(GROUNDS)]
    if not kind or not passages:
        return bool(passages)
    if kind == COLUMN_TIME:
        return (
            time_reading is not None
            and time_reading.agrees
            and time_reading.tier == value
            and time_reading.ref in passages
        )
    columns = _columns_of(kind, subject, value)
    return any(bound(ref, columns, records) for ref in passages)


def part_source_problems(
    parts: RoleParts, known: Collection[str], records: Sequence[Decision], columns: Collection[str]
) -> list[str]:
    """The parts of a role known from a source the stage does not hold (``known``), or from a
    passage bound to none of ``columns`` (the third column and the pair it speaks of)."""
    problems = []
    for key in ROLE_PARTS:
        source = getattr(parts, key).source
        if not source:
            continue
        if source not in known:
            problems.append(
                f"{key} is known from {source!r}, which is no card or passage the stage holds; "
                "cite one, or leave the source empty when you assume it"
            )
        elif source.startswith(GROUNDS) and not bound(source, columns, records):
            problems.append(
                f"{key} is known from {source!r}, a passage that speaks of none of "
                f"{', '.join(sorted(columns))}; cite the passage of the column or of the pair, "
                "or leave the source empty when you assume it"
            )
    return problems


def attach_refutation(
    records: Sequence[Decision], record_id: str, refutation: Refutation
) -> list[Decision]:
    """``records`` with ``refutation`` beside the record ``record_id``, its status unchanged; one
    of the same id replaces the earlier one. A test the rows do not fit is also an open challenge
    on a record that is not the researcher's, which the deciding agent answers."""
    target = next((r for r in records if r.id == record_id), None)
    if refutation.fits is False and target is not None and target.by != "researcher":
        records = challenge(
            records,
            record_id,
            Challenge(
                id=f"{refutation.stage}-misfit-{refutation.id}",
                stage=refutation.stage,
                severity="major",
                issue=f"The exploration rows do not fit this record: {refutation.words}",
            ),
        )
    return [
        r.model_copy(
            update={
                "refutations": [
                    *(f for f in r.refutations if f.id != refutation.id),
                    refutation,
                ]
            }
        )
        if r.id == record_id
        else r
        for r in records
    ]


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
    refutations: Sequence[Refutation] = (),
    time_reading: TimeReading | None = None,
    rests_on: Sequence[str] = (),
    verified: bool = False,
    proposed_by: DecisionBy | None = None,
    answer_ref: str | None = None,
    answer: Answer | None = None,
    said: str = "",
    quote: str = "",
) -> tuple[list[Decision], Decision]:
    """``records`` with a new decision, and the record in force for its subject afterwards.
    ``derived`` and ``guess`` set its status (``status_for``); ``parts`` and ``readings`` are the
    reasoning of a ``covariate_role``, ``refutations`` what the exploration rows say of it, and
    ``time_reading`` the independent reading of the passage an order cites. ``rests_on`` names
    the records it rests on: when one of them does not stand (``stands``), an agent's or code's
    record is proposed. ``verified`` says code checked the source the record cites (the words are
    in a passage it holds), which is a ground for a premise. ``proposed_by`` is who first offered
    the value when another decides it. A researcher's record is of a kind on their closed list
    (``RESEARCHER_DECISIONS``) and names the answer it rests on, always explicitly: ``answer_ref``
    is ``gate:<id>`` (the ``answer`` they gave, whose chosen option must set this kind, subject
    and value, gives it when ``answer_ref`` is not) or ``quote:<what>`` for their words, ``said``,
    which ``quote`` (the reason when not given) or the value must repeat as they wrote them. Any
    other ref, an earlier answer included, is refused. Raises ``ResearcherAnswerRefused`` for a
    record no answer of theirs allows, and ``DecisionRefused`` when it may not overrule the record
    in force."""
    if by == "researcher":
        answer_ref = _researcher_ref(
            kind, subject, value, answer, answer_ref, said, quote or reason
        )
    found = list(records)
    current = in_force(found, kind, subject)
    n = len(of_kind(found, kind, subject)) + 1
    status = status_for(
        by,
        reason,
        derived=derived,
        guess=guess,
        premise=kind in PREMISE_KINDS,
        ground=verified
        or grounded(
            evidence_refs,
            found,
            kind=kind,
            subject=subject,
            value=value,
            time_reading=time_reading,
        ),
    )
    by_id = {r.id: r for r in found}
    if status == "standing" and not all(
        ref in by_id and stands(found, by_id[ref]) for ref in rests_on
    ):
        status = "proposed"
    new = Decision(
        id=f"{kind}:{subject}#{n}",
        kind=kind,
        subject=subject,
        value=value,
        by=by,
        reason=reason.strip(),
        evidence_refs=list(evidence_refs),
        status=status,  # type: ignore[arg-type]
        rests_on=list(dict.fromkeys(rests_on)),
        proposed_by=proposed_by if proposed_by != by else None,
        answer_ref=answer_ref or None,
        stage=stage,
        # the day, as a confirmation keeps it: the list holds the order, and two runs of the same
        # answers on one day publish the same records
        at=at or datetime.now(UTC).date().isoformat(),
        parts=parts,
        readings=list(readings),
        refutations=list(refutations),
        time_reading=time_reading,
    )
    if current is not None and current.value == value:
        same = (
            current.by,
            current.status,
            current.reason,
            current.evidence_refs,
            current.parts,
            current.readings,
            current.refutations,
            current.time_reading,
            current.rests_on,
        )
        if _rank(new) < _rank(current) or same == (
            new.by,
            new.status,
            new.reason,
            new.evidence_refs,
            new.parts,
            new.readings,
            new.refutations,
            new.time_reading,
            new.rests_on,
        ):
            return found, current  # it adds nothing to the record in force
        return [*found, new], new
    if kind == COLUMN_TIME and value not in TIME_TIERS:
        return _not_knowing(found, new)
    if current is not None and (why := _refusal(current, new, guess)):
        raise DecisionRefused(why)
    for earlier in of_kind(found, kind, subject):
        if earlier.status == "overruled" or earlier.value == value:
            continue
        if _answered_cannot_tell(earlier) and by != "researcher":
            continue  # the researcher's "cannot tell" stays their answer beside the new order
        found = overrule(found, earlier.id, new.id)
    return [*found, new], new


def _researcher_ref(
    kind: str,
    subject: str,
    value: Any,
    answer: Answer | None,
    answer_ref: str | None,
    said: str,
    quote: str,
) -> str:
    """The id of the answer a record by the researcher rests on, or ``ResearcherAnswerRefused``."""
    if kind not in RESEARCHER_DECISIONS:
        raise ResearcherAnswerRefused(
            f"a {kind} is not a decision the researcher alone owns; the agent or code records it "
            "with their answer in the evidence"
        )
    ref = (answer_ref or "").strip()
    if not ref and answer is not None:
        ref = answer.ref(f"{kind}:{subject}")
    if why := answer_refusal(ref, kind, subject, value, answer=answer, said=said, quote=quote):
        raise ResearcherAnswerRefused(f"the researcher's {kind} of {subject}: {why}")
    return ref


def citing_the_running_answer(ws: Workspace, fields: dict[str, Any]) -> dict[str, Any]:
    """``fields`` of a record by the researcher that names no answer, with the id of the answer
    that let the running action go on (empty when none did, which ``record`` then refuses). A
    stage writer calls it once; the answer goes to ``record`` as a parameter. When it is their
    words (``quote:``), ``said`` is what they typed with that answer and at this stage's
    questions: the record must repeat it as they wrote it."""
    if fields.get("by") != "researcher" or fields.get("answer_ref") or fields.get("answer"):
        return fields
    ref = running_answer_ref()
    if ref.startswith("gate:"):
        # a gate ref counts only with the answer the run holds for that gate
        found = ws.answer_of(ref)
        return {**fields, "answer_ref": ref, **({"answer": found} if found is not None else {})}
    if not ref.startswith("quote:") or fields.get("said"):
        return {**fields, "answer_ref": ref}
    typed = [running_answer_text(), *ws.researcher_words(with_approved=True)]
    return {**fields, "answer_ref": ref, "said": "\n".join(t for t in typed if t)}


def downgraded(fields: dict[str, Any], why: str) -> dict[str, Any]:
    """``fields`` of a record by the researcher, written instead as the agent's with their answer
    in its evidence and the refusal in its reason: nothing is lost and nothing is silent."""
    answer = fields.get("answer")
    ref = str(fields.get("answer_ref") or "")
    if not ref and answer is not None and answer.by == "researcher":
        ref = answer.ref(f"{fields['kind']}:{fields['subject']}")
    reason = f"not recorded as the researcher's ({why}). {fields.get('reason') or ''}".strip()
    rest = {k: v for k, v in fields.items() if k not in ("answer", "answer_ref", "said", "quote")}
    return {
        **rest,
        "by": "agent",
        "reason": reason,
        "evidence_refs": [*(fields.get("evidence_refs") or ()), *([ref] if ref else [])],
    }


def record_downgrading(
    records: Sequence[Decision], **fields: Any
) -> tuple[list[Decision], Decision]:
    """``record``, but a researcher's record no answer of theirs allows is written as the agent's
    (``downgraded``): the refusal is in its ``reason``, which whoever reads the record sees."""
    try:
        return record(records, **fields)
    except ResearcherAnswerRefused as why:
        if fields.get("by") != "researcher":
            raise
        return record(records, **downgraded(fields, str(why)))


def _answered_cannot_tell(record: Decision) -> bool:
    return (
        record.kind == COLUMN_TIME
        and record.value not in TIME_TIERS
        and (record.by, record.status) == ("researcher", "confirmed")
    )


def _not_knowing(found: list[Decision], new: Decision) -> tuple[list[Decision], Decision]:
    """Keep a ``column_time`` that names no tier. It places nothing (``in_force`` reads only
    tiers), so it overrules no record, but the researcher's own earlier tier: they withdrew it. The
    same answer of the same decider is not written again."""
    held = [r for r in of_kind(found, new.kind, new.subject) if r.status != "overruled"]
    for earlier in held:
        if (earlier.by, earlier.value, earlier.status) == (new.by, new.value, new.status):
            return found, earlier  # said already
    if new.by in ("researcher", "agent"):
        for earlier in held:
            if earlier.by == new.by and earlier.value in TIME_TIERS:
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


def follow_changes(records: Sequence[Decision]) -> list[Decision]:
    """``records`` with each open challenge on a record no longer in force marked ``changed``:
    the state follows the record a reader acts on, whoever replaced it and whether or not the
    agent said so."""
    held = list(records)
    for r, c in open_challenges(held):
        current = in_force(held, r.kind, r.subject)
        if current is not None and current.id == r.id:
            continue
        now = f"{current.id} ({current.value!r})" if current is not None else "no record"
        held = answer(held, r.id, c.id, "changed", f"The record in force is now {now}.")
    return held


def challenge_id(stage: str, anchor: str, evidence: str) -> str:
    """The id of the challenge one review finding makes: the same finding gives the same id."""
    digest = hashlib.sha256(f"{anchor}\n{evidence}".encode()).hexdigest()[:10]
    return f"{stage}-review-{digest}"


#: The reason of the record code writes for a premise a reviewer names as missing: it holds no
#: value and carries the challenge until the deciding agent answers it.
MISSING = "a reviewer names this premise as missing"


def address(records: Sequence[Decision], said: str | None) -> str | None:
    """The record a finding bears on, from what the reviewer named: the id of a record (an
    overruled one gives the record in force for its subject), or ``<kind>:<subject>`` of a
    premise (``PREMISE_KINDS``) or anchor (``ANCHOR_KINDS``), which gives the record in force or,
    when there is none, the same ``<kind>:<subject>`` for a premise that is missing (an anchor only
    of a subject some record names). None when it names no known record."""
    said = (said or "").strip().strip("[]` ")
    if not said:
        return None
    by_id = {r.id: r for r in records}
    if said in by_id:
        named = by_id[said]
        current = in_force(records, named.kind, named.subject)
        return current.id if current is not None else None
    kind, _, subject = said.partition(":")
    subject = re.sub(r"#\d+$", "", subject.strip())
    if kind not in PREMISE_KINDS | ANCHOR_KINDS or not subject:
        return None
    current = in_force(records, kind, subject)
    if current is not None:
        return current.id
    if kind in ANCHOR_KINDS and not any(r.subject == subject for r in records):
        return None  # an anchor names a hypothesis the plan holds, which has a record of some kind
    return f"{kind}:{subject}"


def attach_findings(
    records: Sequence[Decision], findings: Iterable[Any], stage: str
) -> tuple[list[Decision], list[str]]:
    """``records`` with each confirmed review finding attached to the record it names
    (``record_id``, read by ``address``) as an open challenge, and the challenge ids attached. A
    finding naming a missing premise first gets a proposed record of code with no value to carry
    it. A finding is a ``HarnessFinding`` or its dump; one that names no known record is not
    attached (verification refuses it)."""
    held = list(records)
    attached: list[str] = []
    for raw in findings:
        f = raw if isinstance(raw, dict) else raw.model_dump(mode="json")
        if f.get("verification") != "confirmed":
            continue
        cid = challenge_id(stage, str(f.get("anchor")), str(f.get("evidence")))
        target = address(held, f.get("record_id"))
        if target is None or any(c.id == cid for r in held for c in r.challenges):
            continue  # no record named, or attached already (and maybe answered)
        if target not in {r.id for r in held}:
            kind, _, subject = target.partition(":")
            held, made = record(
                held,
                kind=kind,
                subject=subject,
                value=None,
                by="code",
                stage=stage,
                reason=MISSING,
            )
            target = made.id
        found = Challenge(
            id=cid,
            stage=stage,
            severity=str(f.get("severity") or ""),
            issue=str(f.get("failure_scenario") or f.get("evidence") or ""),
        )
        held = challenge(held, target, found)
        attached.append(found.id)
    return held, attached


def attach_review(
    ws: Workspace, findings: Iterable[Any], stage: str, seen: Sequence[Decision] = ()
) -> list[str]:
    """``attach_findings`` on the stage's own list (before its first record, ``seen``: the
    records the reviewer was shown); the challenge ids attached."""
    with ws.exclusive():
        held = of_workspace(ws, seen)
        found, attached = attach_findings(held, findings, stage)
        if found != held:
            ws.put(OBJECT, [r.model_dump(mode="json") for r in found], Actor.code)
        return attached


def review_view(records: Sequence[Decision]) -> dict:
    """The records not overruled, by record id, as a reviewer reads them: what was decided, by
    whom, how far it stands, why and what it rests on."""
    return {
        r.id: {
            "kind": r.kind,
            "subject": r.subject,
            "value": r.value,
            "by": r.by,
            "status": r.status,
            "reason": r.reason,
            **({"rests_on": r.rests_on} if r.rests_on else {}),
        }
        for r in records
        if r.status != "overruled"
    }


def stands(records: Sequence[Decision], target: Decision) -> bool:
    """Whether ``target`` stands or is confirmed, and so does every record it rests on, all the
    way down. A record it names that is not among ``records`` does not stand."""
    by_id = {r.id: r for r in records}
    seen: set[str] = set()

    def ok(r: Decision) -> bool:
        if r.id in seen:
            return True
        seen.add(r.id)
        if r.status not in ("standing", "confirmed"):
            return False
        return all(ref in by_id and ok(by_id[ref]) for ref in r.rests_on)

    return ok(target)


def usable(records: Sequence[Decision], kind: str, subject: str) -> Decision | None:
    """The record in force of ``kind`` on ``subject`` when it can ground what a reader does: it
    and its chain stand or are confirmed (``stands``); None for a proposed one, which is a hint
    at most."""
    current = in_force(records, kind, subject)
    return current if current is not None and stands(records, current) else None


def researcher_answer(records: Sequence[Decision], kind: str, subject: str) -> Decision | None:
    """The researcher's confirmed record in force of ``kind`` on ``subject``, or None. A tool that
    would ask the researcher about ``kind`` of ``subject`` calls it first and, with an answer,
    returns it (its ``evidence_refs`` say where it was given) instead of asking again. An answer
    of "I do not know" is one: it is a confirmed record with no value, or, on when a column was
    recorded, the researcher's "cannot tell" kept beside the order in force (``_not_knowing``)."""
    current = in_force(records, kind, subject)
    if current is not None and (current.by, current.status) == ("researcher", "confirmed"):
        return current
    said = [r for r in of_kind(records, kind, subject) if r.status != "overruled"]
    return next((r for r in reversed(said) if _answered_cannot_tell(r)), None)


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
    its subject afterwards. A researcher's record no answer of theirs allows is written as the
    agent's, with the refusal in its reason (``record_downgrading``). Raises ``DecisionRefused``
    as ``record`` does for any other refusal, and writes nothing."""
    with ws.exclusive():  # read, add, write back: two writers at once never drop each other's
        held = of_workspace(ws, upstream)
        found, current = record_downgrading(held, **fields)
        if found != held or ws.get(OBJECT) is None:
            ws.put(OBJECT, [r.model_dump(mode="json") for r in found], Actor.code)
        return current


def value_words(value: Any, kind: str) -> str:
    """The value of a record of ``kind`` in words a researcher reads: a direction as what it
    expects, a verdict or a tier as its meaning, columns as the columns, a value not set as not
    decided yet."""
    if kind == ADJUSTMENT_SET:
        if value is None:
            return "no columns held steady (not decided yet)"
        if not value:
            return "no columns held steady"
    if value is None:
        return "nothing decided yet"
    if isinstance(value, list):
        return ", ".join(map(str, value)) or "none"
    if kind == EXPOSURE_FORM and isinstance(value, dict):
        # the researcher's own reply on whom to compare: a pair [reference, compared] or per unit
        contrast = value.get("contrast")
        if isinstance(contrast, list) and len(contrast) == 2:
            return f"{contrast[1]} compared with {contrast[0]}"
        return str(contrast) if contrast else "the reply named no comparison"
    by_kind = {DIRECTION: DIRECTION_WORDS, FITNESS: VERDICT_WORDS, COLUMN_TIME: TIER_WORDS}
    if str(value) in by_kind.get(kind, {}):
        return by_kind[kind][str(value)]
    return str(value).replace("_", " ")
