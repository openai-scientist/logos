"""The selection question shows a line of every selected hypothesis within the length the gate
shows: when the full lines (evidence, risks, rivals) do not fit, each hypothesis keeps a brief line
and the rest is in the report, rather than every line being cut away."""

from __future__ import annotations

from logos_engine.ask_text import ASK_MAX_CHARS, IN_REPORT, capped
from logos_engine.harness import Actor

from logos_hypothesis.hypotheses import SelectArgs
from tests.unit.test_hypotheses import _describe, two_hypotheses

LONG_RISK = (
    "the dataset stage limits the pair on measurement, and many of the values of the exposure sit "
    "at its lowest or highest value, so a small difference can come from how the column is coded"
)


def _shown(ws, ids):
    said = _describe(ws, SelectArgs(ids=ids, primary=ids[0]))
    prompt = (
        "Decision: Choose which hypotheses go on to experiment design, and which one is primary.\n"
        f"The data shows: {said}"
    )
    return capped(prompt, ASK_MAX_CHARS, IN_REPORT)


def test_every_selected_hypothesis_keeps_a_line_the_gate_shows():
    ws = two_hypotheses()
    ws.put(
        "hypotheses",
        [{**h, "risks": [LONG_RISK] * 4} for h in ws.get("hypotheses")],
        Actor.code,
    )
    ids = [h["id"] for h in ws.get("hypotheses")]
    shown = _shown(ws, ids)
    assert all(f"- {i}" in shown for i in ids), shown
    assert LONG_RISK not in shown


def test_a_brief_line_keeps_the_columns_the_direction_and_the_kind_of_claim():
    ws = two_hypotheses()
    ids = [h["id"] for h in ws.get("hypotheses")]
    shown = _shown(ws, ids)
    assert "- H1 (primary): RemoteWork -> JobSat; expects higher exposure, higher outcome" in shown
    assert "- H2: OrgSize -> JobSat; expects higher exposure, lower outcome" in shown
    assert "not proof of cause" in shown
