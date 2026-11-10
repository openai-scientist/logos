"""Where the data came from (when it was collected, who made it, whether the people consented):
only the researcher says, and what they did not say reads Unknown on the card."""

from __future__ import annotations

from logos_dataset import handoff
from logos_dataset.workspace import shown_to_a_model
from tests.support import as_researcher, call, mapped, prepared

ANSWER = {
    "collected_when": "May to June 2025",
    "created_by": "The survey team of the site",
    "consent": "Participants accepted the terms of the survey",
}


def _run(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling="self_selected",
        source="model",
    )
    return ctx, ws


def _section(ws) -> str:
    text = handoff.build_data_card_markdown(ws)
    return text.split("## Where the data came from")[1].split("\n## ")[0]


def test_a_card_nobody_answered_says_unknown_three_times(tmp_path):
    _, ws = _run(tmp_path)
    section = _section(ws)
    assert section.count("Unknown") == 3
    assert "When it was collected: Unknown" in section


def test_a_model_cannot_fill_the_fields(tmp_path):
    ctx, ws = _run(tmp_path)
    result = call(ctx, ws, "set_provenance", **ANSWER)  # the agent answers, not the researcher
    assert result["recorded"] is False
    assert ws.get("provenance") is None
    section = _section(ws)
    assert "May to June 2025" not in section and section.count("Unknown") == 3


def test_the_researcher_answer_is_printed_as_it_was_given(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        assert call(ctx, ws, "set_provenance", **ANSWER)["recorded"] is True
    section = _section(ws)
    assert "When it was collected: May to June 2025" in section
    assert "Created by: The survey team of the site" in section
    assert "Unknown" not in section  # the control: a answered field no longer reads Unknown


def test_a_part_the_researcher_did_not_know_stays_unknown(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(ctx, ws, "set_provenance", collected_when="2025", created_by="  ", consent="Unknown")
    section = _section(ws)
    assert "When it was collected: 2025" in section
    assert "Created by: Unknown" in section and "Consent of the people: Unknown" in section


def test_a_later_model_call_does_not_overwrite_the_researcher_answer(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(ctx, ws, "set_provenance", **ANSWER)
    call(ctx, ws, "set_provenance", collected_when="1999", created_by="x", consent="y")
    assert ws.get("provenance")["collected_when"] == "May to June 2025"


def test_a_model_may_read_what_the_researcher_said(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(ctx, ws, "set_provenance", **ANSWER)
    assert shown_to_a_model(ws, "provenance")["consent"] == ANSWER["consent"]
