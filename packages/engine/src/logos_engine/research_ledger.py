"""The research ledger: what the run has learned, in one list a stage reads before it asks.

It is a view, not a store. A stage's records already hold the facts and decisions
(``logos_engine.decisions``), the researcher's typed words and notes, the requests not yet done
(``harness.requests``) and the limits of the data; ``entries`` reads them as ``LedgerEntry`` lines,
after the lines the upstream hand-off carried (``seed`` keeps those in the workspace object
``research_ledger``). Nothing is written back to the records. ``known`` answers "has the
researcher or the data already said this?" so a stage does not ask again; ``carry`` is the list
the stage's hand-off publishes.

S2: a claim, a next step and a selected answer rest on a confirmatory result. Until the Execution
stage's ``unseal`` object exists (written only after a valid Unseal; the same check as its
items), ``entries`` leaves them out, so neither ``known`` nor ``carry`` can expose them."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from logos_contract.handoff_decisions import (
    COLUMN_MEANING,
    COLUMN_MEASURE,
    COLUMN_TIME,
    COLUMN_TYPE,
    COLUMN_UNIT,
    COVARIATE_ROLE,
    EXPLORATION_SEEN,
    FITNESS,
    FORK,
    ORIGIN_PART,
    QUESTION_COLUMN,
    RELATIVE_TIME,
    RIVAL_JUDGEMENT,
    SEALED_KINDS,
    SENSITIVE,
    UNMEASURED_CAUSE,
    Decision,
    EarlierJudgement,
    LedgerEntry,
    in_force,
)

from logos_engine import decisions
from logos_engine.harness import Actor, Workspace, requests
from logos_engine.harness.review import review_not_done
from logos_engine.harness.stage_review import (
    AGENT_CHANGES,
    AGENT_CHANGES_SHOWN,
    NOTE_REPLY,
    RESEARCHER_NOTES,
)

__all__ = [
    "OBJECT",
    "SEALED_KINDS",
    "UNSEAL",
    "Entry",
    "asked_of",
    "carry",
    "earlier_judgements",
    "entries",
    "finding_entries",
    "hypothesis_entries",
    "known",
    "seed",
]

Entry = LedgerEntry

#: The workspace object that holds the entries an upstream hand-off carried.
OBJECT = "research_ledger"
#: The Execution stage's object that exists only after a valid Unseal.
UNSEAL = "unseal"
#: The kinds of record whose entry shows the agent's own reason (the contract's ``SEALED_KINDS``
#: are the kinds that rest on a confirmatory result).
_REASONED = frozenset({FORK, RIVAL_JUDGEMENT})
#: The kinds whose entry shows the reason the record holds: the above and a covariate's role, whose
#: reason is the agent's reading of its parts. Only ``_REASONED`` kinds are judgements a later try
#: of the same stage answers (``earlier_judgements``).
_SHOWN_REASON = _REASONED | {COVARIATE_ROLE}
#: The kinds of record that read the data or the documents; every other kind is a decision.
_FACT_KINDS = frozenset(
    {
        COLUMN_MEANING,
        COLUMN_MEASURE,
        COLUMN_TIME,
        RELATIVE_TIME,
        COLUMN_TYPE,
        COLUMN_UNIT,
        EXPLORATION_SEEN,
        FITNESS,
        ORIGIN_PART,
        QUESTION_COLUMN,
        SENSITIVE,
        UNMEASURED_CAUSE,
    }
)


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode()).hexdigest()[:10]


#: The subject prefix of an entry that is a request another stage raised to this one. It is read
#: from the project each time a stage starts, so ``carry`` does not hand it on.
ASKED = "project_request:"


def asked_of(views: Any, scope: str) -> list[LedgerEntry]:
    """The open requests other stages raised to ``scope``, from the project views, as entries of
    the agent's asking: what was asked, by whom and why. Nothing here applies a request."""
    return [
        LedgerEntry(
            id=f"{ASKED}{r.record_id}",
            kind="open_question",
            subject=f"{ASKED}{r.request_kind or 'other'}",
            value={
                "from": r.from_scope,
                "kind": r.request_kind,
                "reasons": r.reasons,
                "evidence_refs": r.evidence_refs,
            },
            source="agent",
            state="none",
            by="agent",
            at=r.recorded_at,
            stage=r.from_scope or "",
            request_state="open",
        )
        for r in (getattr(views, "requests", None) or [])
        if r.to == scope and r.request_state in (None, "open")
    ]


def seed(
    ws: Workspace,
    upstream: Iterable[Any],
    earlier: Iterable[Any] = (),
    asked: Iterable[Any] = (),
) -> None:
    """Keep the entries the upstream hand-off carried (``LedgerEntry`` or their dumps), then the
    entries of earlier tries of this stage (``earlier``) and the requests other stages raised to
    it (``asked``), once: a stage that already holds its object (a resumed run) is not seeded
    again. They are context for the agent: nothing here applies them. S2: an earlier entry that
    rests on a confirmatory result (``_sealed``) is not kept, as the agent reads this object as it
    is stored."""
    kept = [e for e in map(LedgerEntry.model_validate, earlier) if not _sealed(ws, e)]
    held = [
        LedgerEntry.model_validate(e).model_dump(mode="json") for e in [*upstream, *kept, *asked]
    ]
    if held and ws.get(OBJECT) is None:
        ws.put(OBJECT, held, Actor.code)


def _source(d: Decision) -> str:
    if d.by == "researcher":
        return "student"
    if any(ref.startswith(decisions.GROUNDS) for ref in d.evidence_refs):
        return "document"
    return "data" if d.by == "code" else "agent"


def _from_decisions(records: Sequence[Decision]) -> list[LedgerEntry]:
    replaced = {r.overruled_by: r.id for r in records if r.overruled_by}
    return [
        LedgerEntry(
            id=r.id,
            kind="fact" if r.kind in _FACT_KINDS else "decision",
            subject=f"{r.kind}:{r.subject}",
            value=r.value,
            source=_source(r),  # type: ignore[arg-type]
            state="confirmed"
            if r.status == "confirmed"
            else "none"
            if r.status == "overruled"
            else "suggested",
            by=r.by,
            at=r.at,
            supersedes=replaced.get(r.id),
            stage=r.stage,
            reason=r.reason if r.kind in _SHOWN_REASON and r.reason else None,
        )
        for r in records
    ]


def _words(ws: Workspace) -> list[LedgerEntry]:
    stage = str(getattr(ws.ctx, "engine_key", "") or "")
    typed = [(e.typed, e.at.date().isoformat()) for e in ws.decision_entries() if e.typed]
    notes = [(n, "") for n in (ws.get(RESEARCHER_NOTES) or {}).get("notes") or []]
    found: dict[str, LedgerEntry] = {}
    for text, at in [*typed, *notes]:
        text = " ".join(str(text).split())
        if text and (key := f"words:{_digest(text)}") not in found:
            found[key] = LedgerEntry(
                id=key,
                kind="words",
                subject="researcher",
                value=text,
                source="student",
                state="confirmed",
                by="researcher",
                at=at,
                quote=text,
                stage=stage,
            )
    return list(found.values())


def _answers(ws: Workspace) -> list[LedgerEntry]:
    """Each question the researcher answered, read from the decision log where answers are kept.
    The question's text is left out of the value: it may name a result the stage has not opened."""
    stage = str(getattr(ws.ctx, "engine_key", "") or "")
    found: list[LedgerEntry] = []
    for i, e in enumerate(ws.decision_entries()):
        if e.answered_by != "researcher" or not (e.chosen or e.typed):
            continue
        text = " ".join(e.typed.split())
        found.append(
            LedgerEntry(
                id=f"answer:{i}:{_digest(f'{e.action} {e.chosen} {text}')}",
                kind="decision",
                subject=f"answer:{e.action}",
                value={"chosen": e.chosen, "typed": text},
                source="student",
                state="confirmed",
                by="researcher",
                at=e.at.date().isoformat(),
                quote=text or None,
                stage=stage,
            )
        )
    return found


def _agent_changes(ws: Workspace) -> list[LedgerEntry]:
    """What the agent changed from a note and the student has not read yet is "suggested"; a line
    the next stage's first screen showed (``AGENT_CHANGES_SHOWN``) is "confirmed" there."""
    stage = str(getattr(ws.ctx, "engine_key", "") or "")
    shown = set(ws.get(AGENT_CHANGES_SHOWN) or [])
    lines = [(f"{NOTE_REPLY}:{_digest(t)}", t, stage) for t in ws.get(AGENT_CHANGES) or []]
    for e in ws.get(OBJECT) or []:
        if e.get("subject") == NOTE_REPLY and e.get("id") in shown:
            lines.append((e["id"], e["value"], e.get("stage") or stage))
    return [
        LedgerEntry(
            id=i,
            kind="decision",
            subject=NOTE_REPLY,
            value=text,
            source="agent",
            state="confirmed" if i in shown else "suggested",
            by="agent",
            stage=s,
        )
        for i, text, s in lines
    ]


def _request_entry(r: Mapping[str, Any]) -> LedgerEntry:
    """One request of the researcher as a line: their words as typed, where it stands, why the
    agent declined or recorded it, and what did it."""
    state, reason, by_what = str(r["state"]), str(r.get("reason") or ""), str(r.get("entry") or "")
    if state == requests.DECLINED and reason.startswith(requests.ALREADY_RECORDED):
        state = requests.RECORDED
        cited, _, reason = reason.removeprefix(requests.ALREADY_RECORDED).partition("): ")
        by_what = cited
    stage = str(r.get("stage") or "")
    return LedgerEntry(
        id=f"request:{stage}:{r['id']}",
        kind="open_question",
        subject=f"request:{r['id']}",
        value=r["quote"],
        source="student",
        state="none",
        by="researcher",
        at=str(r.get("at") or ""),
        quote=r["quote"],
        stage=stage,
        request_state=state,
        request_reason=reason or None,
        request_entry=by_what or None,
    )


def _open_questions(ws: Workspace) -> list[LedgerEntry]:
    """Every request of the stage, closed or not: an entry of the same id is the present state,
    so a later round updates it and none is written twice."""
    return [_request_entry(r) for r in requests.held(ws)]


def _review_not_done(ws: Workspace) -> list[LedgerEntry]:
    """The independent review of this stage did not run to its end: a limit of its result, which
    the next stage reads, so no review that ran nothing is taken for a review that found nothing."""
    if not (why := review_not_done(ws)):
        return []
    stage = str(getattr(ws.ctx, "engine_key", "") or "")
    return [
        LedgerEntry(
            id=f"review_not_done:{stage}",
            kind="limit",
            subject=f"review:{stage}",
            value=f"The independent review of the {stage} stage was not done: {why}",
            source="agent",
            state="none",
            by="code",
            stage=stage,
        )
    ]


def _limits(ws: Workspace, given: Sequence[Mapping[str, Any]]) -> list[LedgerEntry]:
    snapshot = ws.get("snapshot")
    held = snapshot.get("limit_records") if isinstance(snapshot, Mapping) else None
    found: dict[str, LedgerEntry] = {}
    for r in [*(held or []), *given]:
        text = str(r.get("text") or "").strip()
        if text and (key := f"limit:{_digest(text)}") not in found:
            found[key] = LedgerEntry(
                id=key,
                kind="limit",
                subject=f"{r.get('kind') or 'data'}:{r.get('subject') or 'table'}",
                value=text,
                source="data",
                state="none",
                by="code",
                stage="dataset",
            )
    return list(found.values())


def hypothesis_entries(
    hypotheses: Iterable[Mapping[str, Any]], stage: str, at: str = ""
) -> list[LedgerEntry]:
    """The nodes of the question's tree: one ``hypothesis`` entry per hypothesis (``id``,
    ``statement``, ``origin``), its ``parent`` the id in the hypothesis's ``parent`` key when it
    names one, else None. A node states a claim to test, never a result."""
    return [
        LedgerEntry(
            id=f"hypothesis:{h['id']}",
            kind="hypothesis",
            subject=f"hypothesis:{h['id']}",
            value=h.get("statement"),
            source="student" if h.get("origin") in ("student", "user") else "agent",
            state="suggested",
            by="researcher" if h.get("origin") in ("student", "user") else "agent",
            at=at,
            parent=f"hypothesis:{h['parent']}" if h.get("parent") else None,
            stage=stage,
        )
        for h in hypotheses
    ]


def finding_entries(
    findings: Iterable[Any], envelope: Iterable[str] = (), stage: str = "execution", at: str = ""
) -> list[LedgerEntry]:
    """One ``finding`` entry per finding (``ResearchFinding``): its ``value`` is the claim and its
    codes, which code derived; the numbers stay in the computations it points to
    (``computation_ids``, and the ``envelope_refs`` among them that ``envelope`` holds). A model
    writes none of it. ``entries`` leaves these out until a valid Unseal."""
    held = set(envelope)
    found = []
    for f in findings:
        ids = list(dict.fromkeys(a.experiment_id for a in f.answers if a.experiment_id))
        found.append(
            LedgerEntry(
                id=f"finding:{f.hypothesis_id}",
                kind="finding",
                subject=f"finding:{f.hypothesis_id}",
                value={"claim": f.claim, "codes": list(f.codes)},
                source="data",
                state="none",
                by="code",
                at=at,
                parent=f"hypothesis:{f.hypothesis_id}",
                computation_ids=ids,
                envelope_refs=[i for i in ids if i in held],
                stage=stage,
            )
        )
    return found


#: The keys of a hypothesis node's value that say how a test came out.
_OUTCOME_KEYS = frozenset({"status", "verdict", "outcome", "result", "supported", "tested"})
#: The ledger id of the root of the question's tree.
QUESTION = "question:root"


def _question(ws: Workspace) -> list[LedgerEntry]:
    case = (getattr(ws.ctx, "params", None) or {}).get("case") or {}
    text = str((case.get("problem") or {}).get("text") or "").strip()
    if not text:
        return []
    return [
        LedgerEntry(
            id=QUESTION,
            kind="question",
            subject=QUESTION,
            value=text,
            source="student",
            state="confirmed",
            by="researcher",
            quote=text,
        )
    ]


def _sealed(ws: Workspace, e: LedgerEntry) -> bool:
    """S2: whether ``e`` rests on a confirmatory result no valid Unseal has opened."""
    return e.subject.partition(":")[0] in SEALED_KINDS and ws.get(UNSEAL) is None


def _guarded(ws: Workspace, e: LedgerEntry) -> LedgerEntry:
    """S2: a hypothesis node's text travels, but a field that says how its test came out does
    not until a valid Unseal."""
    if e.kind == "hypothesis" and isinstance(e.value, Mapping) and ws.get(UNSEAL) is None:
        kept = {k: v for k, v in e.value.items() if k not in _OUTCOME_KEYS}
        return e.model_copy(update={"value": kept})
    return e


def entries(
    ws: Workspace,
    limits: Sequence[Mapping[str, Any]] = (),
    case: Sequence[LedgerEntry] = (),
) -> list[LedgerEntry]:
    """The ledger of the stage: the carried entries, then its own records read as entries. An
    entry of the same id is the stage's present reading (a carried decision whose status changed).
    ``limits``: limit records (``text``, ``kind``, ``subject``) the stage holds outside the
    workspace. ``case``: the hypothesis and finding entries the stage built. Never holds a sealed
    confirmatory value (``_sealed``)."""
    carried = [LedgerEntry.model_validate(e) for e in ws.get(OBJECT) or []]
    own = [
        *_from_decisions(decisions.of_workspace(ws)),
        *_words(ws),
        *_answers(ws),
        *_agent_changes(ws),
        *_open_questions(ws),
        *_limits(ws, limits),
        *_review_not_done(ws),
        *case,
        *_question(ws),
    ]
    merged = {e.id: e for e in [*carried, *own]}
    root = QUESTION in merged
    return [
        _guarded(ws, e.model_copy(update={"parent": QUESTION}))
        if root and e.kind == "hypothesis" and e.parent is None
        else _guarded(ws, e)
        for e in merged.values()
        if not _sealed(ws, e)
    ]


def known(ws: Workspace, kind: str, subject: str) -> LedgerEntry | None:
    """The latest entry of ``kind`` on ``subject`` that the researcher or the data confirmed and
    nothing replaced, or None. ``kind`` is a ledger kind, or a decision kind (``column_time``)
    whose entry has the subject ``<kind>:<subject>``."""
    found = entries(ws)
    replaced = {e.supersedes for e in found if e.supersedes}
    for e in reversed(found):
        if (e.kind, e.subject) != (kind, subject) and e.subject != f"{kind}:{subject}":
            continue
        if e.id not in replaced and e.state == "confirmed":
            if e.by == "researcher" or e.source in ("data", "document"):
                return e
    return None


def carry(
    ws: Workspace,
    limits: Sequence[Mapping[str, Any]] = (),
    case: Sequence[LedgerEntry] = (),
) -> list[dict[str, Any]]:
    """The entries the stage's hand-off publishes (``ledger``), as dumps."""
    return [
        e.model_dump(mode="json") for e in entries(ws, limits, case) if not e.id.startswith(ASKED)
    ]


def earlier_judgements(ws: Workspace) -> list[EarlierJudgement]:
    """What this try did with each judgement an earlier try of the stage made (a seeded entry of a
    reasoned kind that still stood, with its ``iteration``), read from the records this try wrote:
    the same value again is ``kept``, another value ``revised``, and none, or a record that
    withdraws it, ``not_kept``, with the reason the agent gave. Prose is never read."""
    now = decisions.of_workspace(ws)
    found = []
    for e in (LedgerEntry.model_validate(x) for x in ws.get(OBJECT) or []):
        kind, _, subject = e.subject.partition(":")
        if e.iteration is None or kind not in _REASONED or e.state == "none":
            continue
        if isinstance(e.value, Mapping) and e.value.get("removed"):
            continue
        current = in_force(now, kind, subject)
        if current is None or (isinstance(current.value, Mapping) and current.value.get("removed")):
            status = "not_kept"
        else:
            status = "kept" if current.value == e.value else "revised"
        found.append(
            EarlierJudgement(
                entry_id=e.id,
                subject=e.subject,
                iteration=e.iteration,
                status=status,
                reason=(current.reason if current is not None else "") or None,
            )
        )
    return found
