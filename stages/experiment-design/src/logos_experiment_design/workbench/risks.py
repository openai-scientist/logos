"""The risks the independent reviewer raised that are still open when the plan is locked.

A blocking finding of the reviewer does not hold the lock: it joins the lock
question and the plan as a named gap, and the researcher decides."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace
from logos_engine.harness.review import reviewed_record

from logos_experiment_design.workbench import state
from logos_experiment_design.workbench.gap_words import say

#: The workspace object the review of the plan is stored under.
PLAN_OBJECT = "plan"


def open_findings(ws: Workspace) -> list[dict[str, Any]]:
    """The findings of the review of the current version of the plan that stay open: the
    blocking ones (each with its anchor, the field, and the scenario that fails) and every
    confirmed finding the agent has not answered, each with whether a record answers it:
    ``open, no record`` when the record it bears on holds no value (a finding about a part
    nobody recorded), else ``open``."""
    from logos_engine import decisions  # noqa: PLC0415

    from logos_experiment_design.ledger import STAGE, records  # noqa: PLC0415

    known = list(((reviewed_record(ws, PLAN_OBJECT)) or {}).get("known_risks") or [])
    pending = [(r, c) for r, c in decisions.open_challenges(records(ws)) if c.stage == STAGE]
    # each challenge, by its id, is one finding; a blocking finding of the review that says the
    # same takes it over once, with its own field as the anchor
    matched: dict[int, tuple[str, str]] = {}
    added: list[dict[str, Any]] = []
    for r, c in pending:
        state_ = "open, no record" if r.reason == decisions.MISSING else "open"
        same = (i for i, f in enumerate(known) if f["failure_scenario"] == c.issue)
        at = next((i for i in same if i not in matched), None)
        if at is not None:
            matched[at] = (c.id, state_)
        else:
            added.append(
                {"anchor": r.id, "failure_scenario": f"{c.issue} [{state_}]", "challenge": c.id}
            )
    return [
        {
            **f,
            "failure_scenario": f"{f['failure_scenario']} [{matched[i][1]}]",
            "challenge": matched[i][0],
        }
        if i in matched
        else f
        for i, f in enumerate(known)
    ] + added


def risk_lines(ws: Workspace) -> list[str]:
    return [
        say("reviewer_risk", anchor=r["anchor"], scenario=r["failure_scenario"])
        for r in open_findings(ws)
    ]


def record_gaps(ws: Workspace) -> None:
    """Make each open finding a gap of the plan, named ``review_finding_open``, with its field and
    its words; findings that are no longer open leave no gap."""
    state.drop_gaps(ws, state.REVIEW_FINDING_OPEN)
    shown: set[str] = set()
    for i, risk in enumerate(open_findings(ws)):
        anchor = risk["anchor"]
        field = f"{anchor}.{risk.get('challenge') or i}" if anchor in shown else anchor
        state.add_gap(ws, state.REVIEW_FINDING_OPEN, field, risk["failure_scenario"])
        shown.add(anchor)


#: The gaps of the parts the plan locks without; code records them again from state each time the
#: lock is asked, so a part made since leaves the list.
PROTOCOL_MISSING, STUDENT_FORECAST_MISSING, NOT_ASKED = (
    "protocol_missing",
    "student_forecast_missing",
    "question_not_asked",
)


#: The parts the plan holds as empty with a count, so the result states them: a negative control
#: the agent judged none could be, and a validation source nobody supplied.
NEGATIVE_CONTROL_NONE, EXTERNAL_VALIDATION_NONE = (
    "negative_control_none",
    "external_validation_none",
)
EMPTY_PARTS = (NEGATIVE_CONTROL_NONE, EXTERNAL_VALIDATION_NONE)


def _record_empty(ws: Workspace) -> None:
    """Make each part the plan holds empty a gap with its count: a hypothesis whose negative
    control the agent left empty with its reason, and a plan with no validation source. A part
    nobody chose yet stays under ``robustness_not_done``."""
    from logos_experiment_design.workspace import (  # noqa: PLC0415
        hypotheses_of,
        mapping,
        validation_sources_of,
    )

    robustness = mapping(ws, "robustness")
    for h in hypotheses_of(ws):
        hid = h["id"]
        control = (robustness.get(hid) or {}).get("negative_control") or {}
        if "none_reason" in control:
            reason = control["none_reason"] or "no reason recorded"
            state.add_gap(
                ws, NEGATIVE_CONTROL_NONE, hid, say("negative_control_none", hid=hid, reason=reason)
            )
    if not validation_sources_of(ws):
        state.add_gap(
            ws,
            EXTERNAL_VALIDATION_NONE,
            "external_validation",
            say("external_validation_none"),
        )


def record_missing(ws: Workspace) -> None:
    """Make each part the plan still lacks a gap it states: a hypothesis with no protocol, a
    student who gave no forecast, and a question nobody put to the researcher (whom to compare with
    whom, what they have already seen of the data). The lock waits for none of them."""
    from logos_experiment_design.tools import comparison, prior  # noqa: PLC0415
    from logos_experiment_design.workspace import (  # noqa: PLC0415
        hypotheses_of,
        mapping,
        prior_knowledge_of,
    )

    for kind in (PROTOCOL_MISSING, STUDENT_FORECAST_MISSING, NOT_ASKED, *EMPTY_PARTS):
        state.drop_gaps(ws, kind)
    protocols = mapping(ws, "protocols")
    # a student asked for a forecast who gave none: before they are asked, the gap of the part not
    # done says so
    student = ws.get("student_forecasts")
    not_built = {g["field"] for g in state.stored_gaps(ws) if g["kind"] == "protocol_not_built"}
    for h in hypotheses_of(ws):
        hid = h["id"]
        if not protocols.get(hid) and hid not in not_built:
            state.add_gap(
                ws,
                PROTOCOL_MISSING,
                hid,
                say("protocol_missing", hid=hid),
            )
        if student is not None and hid not in student:
            state.add_gap(
                ws,
                STUDENT_FORECAST_MISSING,
                hid,
                say("student_forecast_missing", hid=hid),
            )
    _record_empty(ws)
    asked = (
        (
            "comparison",
            bool(comparison.unanswered(ws)),
            say("comparison_not_asked"),
        ),
        (
            prior.KEY,
            prior_knowledge_of(ws)["status"] == "not_recorded",
            "người nghiên cứu chưa khai báo đã xem kết quả trước hay chưa",
        ),
    )
    for field, missing, text in asked:
        if missing:
            state.add_gap(ws, NOT_ASKED, field, text)
