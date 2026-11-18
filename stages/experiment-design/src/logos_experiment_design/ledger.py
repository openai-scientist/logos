"""The decision records of the design stage (``logos_contract.handoff_decisions``): the records of
the hypothesis set it was built on, then its own, each with who decided and why.

The prelude seeds them from the set. A tool writes a record when it decides (the order an agent
states for a column, the researcher's answer on an order). ``sync`` writes the parts of a design
as its program holds them (the adjustment set, the exposure form, the rows kept, the family and
the margin), each by whoever chose it: the researcher when they approved the call at its gate or
objected to the record by its id, the agent when it chose with a reason, else code. A record the
writer refuses (``DecisionRefused``) leaves the stronger record in force; the step goes on."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    COLUMN_TIME,
    COVARIATE_ROLE,
    EXPOSURE_FORM,
    FAMILY,
    MARGIN,
    ROLE_PARTS,
    ROWS_KEPT,
    Decision,
    RoleParts,
    in_force,
    parts_words,
    role_of,
    role_subject,
)
from logos_engine.decisions import (
    OBJECT,
    DecisionRefused,
    note,
    of_workspace,
    part_source_problems,
    record,
)
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.actions import answer_text, answered_by

from logos_experiment_design.workspace import hypotheses_of, hypothesis_of, mapping

logger = logging.getLogger("logos_experiment_design.ledger")

STAGE = "experiment_design"
#: The records of a design a researcher may object to, by kind, each on the hypothesis.
PLAN_KINDS = (ADJUSTMENT_SET, EXPOSURE_FORM, ROWS_KEPT, FAMILY, MARGIN)
#: The researcher's objections to a record of the lock question, by record id, until the part
#: they object to is chosen again: ``{id: {"kind", "subject", "words"}}``.
OBJECTIONS = "objections"
#: The tier of the timeline an answer of the timing question places a column in.
TIER_OF_WORD = {"before": "before", "changed": "after"}
CODE_SET = (
    "code's default set: the columns placed before the exposure, the columns of the confounder "
    "rivals and the confounders the hypothesis stage named that may adjust"
)


def seed(ws: Workspace, upstream: Sequence[Decision]) -> None:
    """The stage's records before its first decision: those of the hypothesis set."""
    ws.put(OBJECT, [r.model_dump(mode="json") for r in upstream], Actor.code)


def records(ws: Workspace) -> list[Decision]:
    return of_workspace(ws)


def write(ws: Workspace, **fields: Any) -> Decision | None:
    """Write one record of this stage; the record in force afterwards, or None when the writer
    refused it and the stronger record stays in force."""
    try:
        return note(ws, stage=STAGE, **fields)
    except DecisionRefused as exc:
        logger.info("decision record refused: %s", exc)
        return None


def refusal(ws: Workspace, **fields: Any) -> str | None:
    """Why the writer would refuse this record, or None; nothing is written."""
    try:
        record(records(ws), stage=STAGE, **fields)
    except DecisionRefused as exc:
        return str(exc)
    return None


def decider(ws: Workspace, kind: str, subject: str) -> dict[str, Any]:
    """Who decides the part ``kind`` of ``subject`` that a tool chooses now: the researcher when
    they approved this call at its gate (their typed words are the reason), or when they objected
    to the record in force by its id at the lock question (the id is the evidence); else the
    agent. ``{"by", "words", "refs"}``."""
    if answered_by() == "researcher":
        return {"by": "researcher", "words": answer_text(), "refs": []}
    for rid, said in (ws.get(OBJECTIONS) or {}).items():
        if (said["kind"], said["subject"]) == (kind, subject):
            return {"by": "researcher", "words": said["words"], "refs": [rid]}
    return {"by": "agent", "words": "", "refs": []}


def settle_objection(ws: Workspace, kind: str, subject: str) -> None:
    """The researcher's objection to ``kind`` of ``subject`` is answered: the part was chosen
    again."""
    held = dict(ws.get(OBJECTIONS) or {})
    kept = {rid: s for rid, s in held.items() if (s["kind"], s["subject"]) != (kind, subject)}
    if kept != held:
        ws.put(OBJECTIONS, kept, Actor.code)


def object_to(ws: Workspace, text: str) -> list[str]:
    """Keep the researcher's typed words as an objection to each record of the plan they name by
    its id; the ids named."""
    named = {
        r.id: r
        for r in records(ws)
        if r.status != "overruled" and re.search(rf"(?<![\w:#]){re.escape(r.id)}(?!\d)", text)
    }
    if not named:
        return []
    held = dict(ws.get(OBJECTIONS) or {})
    for rid, r in named.items():
        held[rid] = {"kind": r.kind, "subject": r.subject, "words": text.strip()}
    ws.put(OBJECTIONS, held, Actor.code)
    return sorted(named)


def _reason(chosen: dict[str, Any]) -> str:
    """The reason of a chosen part: the researcher's words when they gave any, else the agent's."""
    return str(chosen.get("words") or chosen.get("reason") or "")


def _part(
    ws: Workspace,
    kind: str,
    hid: str,
    value: Any,
    by: str,
    reason: str,
    refs: Sequence[str] = (),
) -> None:
    """Write the part ``kind`` of ``hid`` as its program holds it. Code's value after an agent's
    choice of this stage that no longer holds stays the agent's record, with code's reason, so
    the record in force says what the program does; a researcher's record is never replaced."""
    if write(ws, kind=kind, subject=hid, value=value, by=by, reason=reason, evidence_refs=refs):
        return
    current = in_force(records(ws), kind, hid)
    if by == "code" and current is not None and (current.by, current.stage) == ("agent", STAGE):
        write(
            ws,
            kind=kind,
            subject=hid,
            value=value,
            by="agent",
            reason=f"{reason}; the agent's choice ({current.id}) does not hold on the design as "
            "it now stands",
        )


def standing_orders(ws: Workspace, hid: str) -> dict[str, str]:
    """The columns an agent places before the exposure of ``hid`` on a ground code checked (a
    passage of a file the stage read, an earlier answer of the researcher), with its reason: the
    order in force of the column is the agent's, standing and ``before``. An agent's order on its
    reason alone stays proposed and is not here (``logos_engine.decisions.status_for``). One an
    earlier stage's agent gave counts only when the role in force of the column for the pair is
    a common cause."""
    held = records(ws)
    hypothesis = hypothesis_of(ws, hid) or {}
    exposure, outcome = hypothesis.get("exposure") or [], hypothesis.get("outcome") or []
    ends = {*exposure, *outcome}
    found: dict[str, str] = {}
    for column in dict.fromkeys(r.subject for r in held if r.kind == COLUMN_TIME):
        if column in ends:
            continue
        tier = in_force(held, COLUMN_TIME, column)
        if tier is None or (tier.by, tier.status, tier.value) != ("agent", "standing", "before"):
            continue
        if tier.stage != STAGE and not any(
            (role := in_force(held, COVARIATE_ROLE, role_subject(e, o, column))) is not None
            and role.value == "common_cause"
            for e in exposure
            for o in outcome
        ):
            continue
        found[column] = tier.reason
    return found


def researcher_tier(ws: Workspace, column: str) -> str | None:
    """The researcher's word on ``column`` from the order in force (``before`` or ``changed``),
    when the researcher stated it; else None."""
    tier = in_force(records(ws), COLUMN_TIME, column)
    if tier is None or tier.by != "researcher":
        return None
    return "before" if tier.value == "before" else "changed"


def researcher_order(
    ws: Workspace, column: str, word: str, reason: str = "", refs: Sequence[str] = ()
) -> None:
    """The researcher's word on the order of ``column`` with the exposure, as its tier."""
    if word not in TIER_OF_WORD:
        return
    write(
        ws,
        kind=COLUMN_TIME,
        subject=column,
        value=TIER_OF_WORD[word],
        by="researcher",
        reason=reason or "the researcher's answer on when the column was recorded",
        evidence_refs=refs,
    )


def agent_order(ws: Workspace, column: str, reason: str) -> None:
    """The design agent's order of ``column`` before the exposure, on its stated reason: a
    proposal, since the reason names no ground code can check."""
    write(ws, kind=COLUMN_TIME, subject=column, value="before", by="agent", reason=reason)


def agent_role(ws: Workspace, hypothesis: dict[str, Any], column: str, parts: RoleParts) -> None:
    """The design agent's role of ``column`` for each pair of ``hypothesis``, derived from the
    parts it stated: a proposal, as any role an agent argues."""
    for e in hypothesis.get("exposure") or []:
        for o in hypothesis.get("outcome") or []:
            write(
                ws,
                kind=COVARIATE_ROLE,
                subject=role_subject(e, o, column),
                value=role_of(parts),
                by="agent",
                reason=parts_words(parts),
                evidence_refs=[
                    getattr(parts, k).source for k in ROLE_PARTS if getattr(parts, k).source
                ],
                parts=parts,
            )


def source_problems(
    ws: Workspace, hypothesis: dict[str, Any], column: str, parts: RoleParts
) -> list[str]:
    """The parts of the role of ``column`` known from a source the stage does not hold (a card
    or a passage the records cite), or from a passage bound to neither the column nor the pair of
    ``hypothesis`` (``logos_engine.decisions.part_source_problems``)."""
    held = records(ws)
    known = {ref for r in held for ref in r.evidence_refs if ref.startswith(("card:", "passage:"))}
    pair = [*(hypothesis.get("exposure") or []), *(hypothesis.get("outcome") or [])]
    return part_source_problems(parts, known, held, [column, *pair])


def order_refusal(ws: Workspace, columns: dict[str, str]) -> str | None:
    """Why an agent's order of one of ``columns`` (column to reason) may not stand, or None."""
    for column, reason in columns.items():
        why = refusal(
            ws, kind=COLUMN_TIME, subject=column, value="before", by="agent", reason=reason
        )
        if why:
            return why
    return None


def _form(program: dict[str, Any]) -> str:
    from logos_experiment_design import programs  # noqa: PLC0415

    if programs.reads_per_step(program):
        return "per_step"
    return "categorical" if program.get("reference_level") is not None else "linear"


def _form_words(program: dict[str, Any]) -> str:
    exposure = ", ".join(program.get("exposure") or [])
    if program.get("reference_level") is None:
        return f"{exposure} enters as a number"
    return f"{exposure} compared with its level {program['reference_level']}"


def sync(ws: Workspace, hid: str) -> None:
    """Write the parts of the design of ``hid`` as its program and decision rule hold them."""
    from logos_experiment_design.workbench import state  # noqa: PLC0415
    from logos_experiment_design.workbench.choices import applied_population  # noqa: PLC0415

    program = mapping(ws, "programs").get(hid)
    if program is None:
        return
    covariates = sorted(program.get("covariates") or [])
    # a workbench run: code builds every part, its prelude included, and the agent changes parts
    on = state.on(ws) or ws.get(state.MENU) is not None
    chosen = (ws.get(state.ADJUSTMENT) or {}).get(hid) if on else None
    if chosen is not None:
        left = sorted(set(chosen["covariates"]) - set(covariates))
        reason = _reason(chosen) + (
            f" Code left out {', '.join(left)}, which the design cannot adjust for as it stands."
            if left
            else ""
        )
        by, refs = chosen.get("by", "agent"), chosen.get("refs") or []
        _part(ws, ADJUSTMENT_SET, hid, covariates, by, reason, refs)
    elif not on and mapping(ws, "dags").get(hid) is not None:
        why = "the adjustment set of the causal diagram the agent drew"
        _part(ws, ADJUSTMENT_SET, hid, covariates, "agent", why)
    else:
        _part(ws, ADJUSTMENT_SET, hid, covariates, "code", CODE_SET)
    _exposure_form(ws, hid, program, on)
    _rows(ws, hid, program, applied_population(ws, hid) if on else None)
    _family(ws, hid, program, on)
    _margin(ws, hid)


def _exposure_form(ws: Workspace, hid: str, program: dict[str, Any], on: bool) -> None:
    from logos_experiment_design.tools.estimands import COMPARISON_KEY  # noqa: PLC0415
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    value, words = _form(program), _form_words(program)
    said = ((ws.get(COMPARISON_KEY) or {}).get("hypotheses") or {}).get(hid) or {}
    chosen = (ws.get(state.COMPARISON) or {}).get(hid) if on else None
    if said.get("contrast"):
        _part(ws, EXPOSURE_FORM, hid, value, "researcher", f"{words}, as the researcher answered")
    elif chosen is not None:
        by, refs = chosen.get("by", "agent"), chosen.get("refs") or []
        _part(ws, EXPOSURE_FORM, hid, value, by, f"{words}: {_reason(chosen)}", refs)
    else:
        _part(ws, EXPOSURE_FORM, hid, value, "code", f"{words}, code's default for the exposure")


def _rows(ws: Workspace, hid: str, program: dict[str, Any], chosen: dict[str, Any] | None) -> None:
    value = {
        "filters": [chosen["filter"]] if chosen is not None else [],
        "population": list(program.get("population") or []),
    }
    if chosen is not None:
        by, refs = chosen.get("by", "agent"), chosen.get("refs") or []
        _part(ws, ROWS_KEPT, hid, value, by, _reason(chosen), refs)
        return
    why = "the rows code's rules keep: the compared groups and the filters the snapshot requires"
    _part(ws, ROWS_KEPT, hid, value, "code", why)


def _family(ws: Workspace, hid: str, program: dict[str, Any], on: bool) -> None:
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    family = program["family"]
    held = ws.get(state.KEY) or {}
    picked = (held.get("families") or {}).get(hid)
    if on and picked != family:
        _part(ws, FAMILY, hid, family, "code", "code built the design with this family")
        return
    chosen = (held.get("chosen_by") or {}).get(hid) or {}
    by, refs = chosen.get("by", "agent"), chosen.get("refs") or []
    _part(ws, FAMILY, hid, family, by, str(chosen.get("words") or ""), refs)


def _margin(ws: Workspace, hid: str) -> None:
    rule = mapping(ws, "decision_rules").get(hid)
    if rule is None:
        return
    value, kind = rule.get("sesoi"), rule.get("sesoi_source_kind")
    source = str(rule.get("sesoi_source") or "")
    stated = (mapping(ws, "sesoi_statements").get(hid) or {}).get("sesoi")
    if kind == "researcher" and value is not None and stated == value:
        _part(ws, MARGIN, hid, value, "researcher", source)
    elif value is None:
        _part(ws, MARGIN, hid, None, "code", source)
    else:
        _part(ws, MARGIN, hid, value, "agent", source)


def sync_all(ws: Workspace) -> None:
    for h in hypotheses_of(ws):
        sync(ws, h["id"])


def plan_records(ws: Workspace, columns: Sequence[str] = ()) -> list[dict[str, Any]]:
    """The records in force that the plan of each hypothesis rests on, one entry each, for the
    researcher to check and object to by id: the parts of each design, then the order of each
    column a program adjusts for and of each of ``columns``."""
    held = records(ws)
    found: list[Decision] = []
    order: list[str] = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        found += [r for kind in PLAN_KINDS if (r := in_force(held, kind, hid)) is not None]
        order += (mapping(ws, "programs").get(hid) or {}).get("covariates") or []
    for column in dict.fromkeys([*order, *columns]):
        if (r := in_force(held, COLUMN_TIME, column)) is not None:
            found.append(r)
    return [
        {
            "id": r.id,
            "kind": r.kind,
            "subject": r.subject,
            "value": r.value,
            "by": r.by,
            "status": r.status,
            "reason": r.reason,
        }
        for r in found
    ]
