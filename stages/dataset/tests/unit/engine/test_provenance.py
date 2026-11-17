"""Where the data came from (when it was collected, who made it, whether the people consented):
only the researcher says, and what they did not say reads Unknown on the card."""

from __future__ import annotations

from logos_dataset import handoff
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


def test_a_model_cannot_fill_the_fields(tmp_path):
    ctx, ws = _run(tmp_path)
    result = call(ctx, ws, "set_provenance", **ANSWER)  # the agent answers, not the researcher
    assert result["recorded"] is False
    assert ws.get("provenance") is None
    section = _section(ws)
    assert "May to June 2025" not in section and section.count("Unknown") == 3


def test_a_later_model_call_does_not_overwrite_the_researcher_answer(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(ctx, ws, "set_provenance", **ANSWER)
    call(ctx, ws, "set_provenance", collected_when="1999", created_by="x", consent="y")
    assert ws.get("provenance")["collected_when"] == "May to June 2025"
