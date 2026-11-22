"""The risks the independent reviewer raised that are still open when the plan is locked.

A blocking finding of the reviewer does not hold the lock: it joins the lock
question and the plan as a named gap, and the researcher decides."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace
from logos_engine.harness.review import reviewed_record

from logos_experiment_design.workbench import state

#: The workspace object the review of the plan is stored under.
PLAN_OBJECT = "plan"
LABEL = "Rủi ro reviewer nêu"


def open_findings(ws: Workspace) -> list[dict[str, Any]]:
    """The blocking findings of the review of the current version of the plan that stay open:
    each with its anchor (the field) and the scenario that fails."""
    record = reviewed_record(ws, PLAN_OBJECT)
    return list((record or {}).get("known_risks") or [])


def risk_lines(ws: Workspace) -> list[str]:
    return [f"{LABEL}: {r['anchor']}: {r['failure_scenario']}" for r in open_findings(ws)]


def record_gaps(ws: Workspace) -> None:
    """Make each open finding a gap of the plan, named ``review_finding_open``, with its field and
    its words; findings that are no longer open leave no gap."""
    state.drop_gaps(ws, state.REVIEW_FINDING_OPEN)
    for risk in open_findings(ws):
        state.add_gap(ws, state.REVIEW_FINDING_OPEN, risk["anchor"], risk["failure_scenario"])


#: The gaps of the parts the plan locks without; code records them again from state each time the
#: lock is asked, so a part made since leaves the list.
PROTOCOL_MISSING, FORECAST_MISSING, STUDENT_FORECAST_MISSING, NOT_ASKED = (
    "protocol_missing",
    "forecast_missing",
    "student_forecast_missing",
    "question_not_asked",
)


def record_missing(ws: Workspace) -> None:
    """Make each part the plan still lacks a gap it states: a hypothesis with no protocol or no
    forecast, and a question nobody put to the researcher (whom to compare with whom, what they
    have already seen of the data, what could explain a result opposite to the prediction). The
    lock waits for none of them."""
    from logos_experiment_design.tools import comparison, premortem, prior  # noqa: PLC0415
    from logos_experiment_design.workspace import hypotheses_of, mapping  # noqa: PLC0415

    for kind in (PROTOCOL_MISSING, FORECAST_MISSING, STUDENT_FORECAST_MISSING, NOT_ASKED):
        state.drop_gaps(ws, kind)
    protocols, forecasts = mapping(ws, "protocols"), mapping(ws, "forecasts")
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
                f"{hid}: no protocol is written, so the plan names no time zero or eligibility "
                "for the claim",
            )
        if hid not in forecasts:
            state.add_gap(
                ws,
                FORECAST_MISSING,
                hid,
                f"{hid}: the model wrote no forecast of the result before the lock",
            )
        if student is not None and hid not in student:
            state.add_gap(
                ws,
                STUDENT_FORECAST_MISSING,
                hid,
                f"{hid}: you gave no forecast of the result before the lock",
            )
    asked = (
        (
            "comparison",
            ws.get(comparison.KEY) is None and bool(comparison.asked_hypotheses(ws)),
            "nobody asked the researcher whom to compare with whom, so the comparison is the "
            "agent's proposal",
        ),
        (
            prior.KEY,
            ws.get(prior.KEY) is None,
            "nobody asked the researcher what they had already seen of the data, so the plan "
            "cannot say the result was unseen",
        ),
        (
            premortem.KEY,
            ws.get(premortem.KEY) is None,
            "nobody asked what could explain a result opposite to the prediction",
        ),
    )
    for field, missing, text in asked:
        if missing:
            state.add_gap(ws, NOT_ASKED, field, text)
