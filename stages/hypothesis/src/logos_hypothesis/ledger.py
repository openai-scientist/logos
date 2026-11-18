"""The decisions of the hypothesis stage, recorded when each one is made, on top of the snapshot's.

- A proposed hypothesis: why it is proposed (``new``, ``replicate`` or ``sharpen``) and the
  predicted direction, each with the reason the agent gave; the mechanism of a theory hypothesis;
  the margin its cited cards suggest (code's). Each third column the agent argues for the pair is a
  premise about its role (common cause, mediator or collider) and so about its tier on the
  timeline (``TIER_OF_ROLE``), with the agent's reason and the evidence it read: the adjustment
  table's row of that column and the cards it cites. A premise that agrees with the snapshot's
  proposed tier makes that tier stand; one that disagrees with a tier another stage's agent
  stands behind is refused without evidence, and one against the researcher's is refused.
- The rivals call is a one-shot reading: its confounders and the columns it calls no confounder are
  proposals.
- The gaps the review works on, the researcher's or code's.

A researcher's hypothesis records the researcher's decisions, confirmed. The hand-off fills the
confounders, the prediction and the mechanism of each hypothesis from the records in force."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COVARIATE_ROLE,
    DIRECTION,
    GAP,
    HYPOTHESIS_AIM,
    MARGIN,
    MECHANISM,
    TIER_OF_ROLE,
    Decision,
    role_subject,
)
from logos_engine import decisions
from logos_engine.harness import Workspace

STAGE = "hypothesis"
#: The evidence ref of one row of the adjustment table: what the estimate does with the column.
EVIDENCE_PREFIX = "adjustment_evidence"


def upstream(ws: Workspace) -> list[dict[str, Any]]:
    """The records of the snapshot the stage reads."""
    return list((ws.get("snapshot") or {}).get("decisions") or [])


def held(ws: Workspace) -> list[Decision]:
    """Every record so far: the snapshot's, with their present status, then this stage's."""
    return decisions.of_workspace(ws, upstream(ws))


def note(ws: Workspace, **fields: Any) -> str | None:
    """Write one record; why it was refused, or None when it was written or added nothing."""
    try:
        decisions.note(ws, upstream(ws), stage=STAGE, **fields)
    except decisions.DecisionRefused as refused:
        return str(refused)
    return None


def evidence_refs(ws: Workspace, exposure: str, outcome: str, column: str) -> list[str]:
    """The row of the adjustment table for ``column`` on the pair, when the agent could read it."""
    tables = (ws.get(EVIDENCE_PREFIX) or {}).get("pairs") or []
    found = any(
        t["exposure"] == exposure
        and t["outcome"] == outcome
        and any(r["column"] == column for r in t.get("columns") or [])
        for t in tables
    )
    return [f"{EVIDENCE_PREFIX}:{role_subject(exposure, outcome, column)}"] if found else []


def _pairs(h: dict[str, Any]) -> list[tuple[str, str]]:
    """The column pairs of ``h``; its concepts when it names no column."""
    variables = h.get("variables") or {}
    found = [
        (e, o) for e in variables.get("exposure") or [] for o in variables.get("outcome") or []
    ]
    return found or [(h["exposure"], h["outcome"])]


def _premises(ws: Workspace, h: dict[str, Any], by: str) -> list[str]:
    """Record each third column the hypothesis argues, its role and its tier; the refusals."""
    refused: list[str] = []
    for entry in h.get("confounders") or []:
        role = entry.get("role") or "common_cause"
        reason = str(entry.get("reason") or "")
        cards = [f"card:{c}" for c in entry.get("card_ids") or []]
        column = entry.get("column")
        for exposure, outcome in _pairs(h):
            refs = [*evidence_refs(ws, exposure, outcome, column), *cards] if column else cards
            found = note(
                ws,
                kind=COVARIATE_ROLE,
                subject=role_subject(exposure, outcome, column or entry["name"]),
                value=role,
                by=by,
                reason=reason,
                evidence_refs=refs,
            )
            refused += [found] if found else []
            if column and role in TIER_OF_ROLE:
                found = note(
                    ws,
                    kind=COLUMN_TIME,
                    subject=column,
                    value=TIER_OF_ROLE[role],
                    by=by,
                    reason=reason,
                    evidence_refs=refs,
                )
                refused += [found] if found else []
    return refused


def record_hypothesis(ws: Workspace, h: dict[str, Any], by: str) -> list[str]:
    """Record the decisions of a stored hypothesis; why any of them was refused."""
    hid, cards = h["id"], [f"card:{c}" for c in h.get("card_ids") or []]
    refused = [
        note(
            ws,
            kind=HYPOTHESIS_AIM,
            subject=hid,
            value=h.get("aim") or "new",
            by=by,
            reason=str(h.get("aim_reason") or ""),
        ),
        note(
            ws,
            kind=DIRECTION,
            subject=hid,
            value=h["prediction"],
            by=by,
            reason=str(h.get("direction_reason") or ""),
            evidence_refs=cards,
        ),
    ]
    if mechanism := str(h.get("mechanism") or "").strip():
        # the sentence is both what the agent states and its reason for the basis
        refused.append(
            note(ws, kind=MECHANISM, subject=hid, value=mechanism, by=by, reason=mechanism)
        )
    margin = h.get("sesoi_suggestion") or {}
    if margin.get("value") is not None:
        refused.append(
            note(
                ws,
                kind=MARGIN,
                subject=hid,
                value=margin["value"],
                by="code",
                reason=str(margin.get("limitation") or margin.get("source") or ""),
                evidence_refs=cards,
            )
        )
    return [r for r in refused if r] + _premises(ws, h, by)


def record_rivals(
    ws: Workspace,
    h: dict[str, Any],
    rivals: Sequence[dict[str, Any]],
    not_confounders: Sequence[str],
) -> None:
    """Record what a one-shot rivals call said of the third columns of ``h``: each column of a
    confounder rival a common cause, each column it named no confounder not a cause."""
    named = {c: r for r in rivals if r.get("kind") == "confounder" for c in r.get("columns") or []}
    for exposure, outcome in _pairs(h):
        for column, rival in named.items():
            note(
                ws,
                kind=COVARIATE_ROLE,
                subject=role_subject(exposure, outcome, column),
                value="common_cause",
                by="agent",
                reason=str(rival.get("statement") or ""),
                evidence_refs=[f"card:{c}" for c in rival.get("card_ids") or []],
                guess=True,
            )
        for column in not_confounders:
            note(
                ws,
                kind=COVARIATE_ROLE,
                subject=role_subject(exposure, outcome, column),
                value="not_a_cause",
                by="agent",
                guess=True,
            )


def record_gaps(ws: Workspace, chosen: dict[str, Any]) -> None:
    """Record the gaps the review works on, by the researcher when they confirmed them."""
    note(
        ws,
        kind=GAP,
        subject="gaps",
        value=list(chosen.get("cells") or []),
        by="researcher" if chosen.get("confirmed") else "code",
    )


# -- the wire fields the hand-off fills from the records ------------------------------------------


def in_force(records: Sequence[Decision], kind: str, subject: str) -> Decision | None:
    return decisions.in_force(records, kind, subject)


def confounders(records: Sequence[Decision], h: dict[str, Any]) -> list[dict[str, Any]]:
    """The confounders of ``h`` as the hand-off publishes them: each third column the hypothesis
    named whose record in force calls it a common cause of a pair, with the cards and the reason
    of that record and who stands behind it."""
    found = []
    for entry in h.get("confounders") or []:
        key = entry.get("column") or entry["name"]
        held = [in_force(records, COVARIATE_ROLE, role_subject(e, o, key)) for e, o in _pairs(h)]
        record = next((r for r in held if r is not None and r.value == "common_cause"), None)
        if record is None:
            continue
        refs = record.evidence_refs
        cards = [ref.removeprefix("card:") for ref in refs if ref.startswith("card:")]
        found.append(
            {
                "name": entry["name"],
                "card_ids": cards,
                **({"column": entry["column"]} if entry.get("column") else {}),
                "source": "cards" if cards else "dictionary",
                "reason": record.reason,
                "by": record.by,
                "status": record.status,
            }
        )
    return found


def value_of(records: Sequence[Decision], kind: str, subject: str, default: Any = None) -> Any:
    """The value of the record in force, or ``default`` when there is none."""
    found = in_force(records, kind, subject)
    return default if found is None else found.value
