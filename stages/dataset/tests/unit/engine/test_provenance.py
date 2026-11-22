"""Where the data came from (who made it, when, where and how, consent, licence, citation, how the
question columns were measured): only the researcher says, and what they did not say reads "not
stated by the researcher" on the card and in the snapshot, with a limit."""

from __future__ import annotations

from logos_dataset import handoff
from logos_dataset.record import FIELDS, NOT_STATED
from tests.support import as_researcher, call, mapped, prepared

ANSWER = {
    "collected_when": "May to June 2025",
    "created_by": "The survey team of the site",
    "consent": "Participants accepted the terms of the survey",
    "collected_where": "Four clinics of one city",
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
    assert "May to June 2025" not in section and section.count(NOT_STATED) == len(FIELDS)


def test_a_later_model_call_does_not_overwrite_the_researcher_answer(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(ctx, ws, "set_provenance", **ANSWER)
    call(ctx, ws, "set_provenance", collected_when="1999", created_by="x", consent="y")
    assert ws.get("provenance")["collected_when"] == "May to June 2025"


def test_the_snapshot_states_what_the_researcher_said_and_a_limit_for_what_they_left_out(tmp_path):
    ctx, ws = _run(tmp_path)
    assert set(handoff.build_snapshot(ws).origin["parts"].values()) == {NOT_STATED}
    with as_researcher():
        call(ctx, ws, "set_provenance", **ANSWER)
    origin = handoff.build_snapshot(ws).origin
    assert origin["parts"]["collected_where"] == "Four clinics of one city"
    assert origin["parts"]["licence"] == NOT_STATED
    assert origin["limits"] and "licence" in origin["limits"][0]


def test_the_primary_source_carries_the_licence_the_citation_and_the_address_or_none(tmp_path):
    ctx, ws = _run(tmp_path)
    (source, *_) = handoff.build_snapshot(ws).sources
    # nothing stated: none, never a sentence that says so
    assert (source["licence"], source["citation"], source["source_url"]) == (None, None, None)
    said = {
        "licence": "CC BY 4.0",
        "citation": "Cortez and Silva (2008)",
        "source_url": "https://archive.ics.uci.edu/dataset/320",
    }
    with as_researcher():
        call(ctx, ws, "set_provenance", **ANSWER, **said)
    (source, *_) = handoff.build_snapshot(ws).sources
    assert {k: source[k] for k in said} == said
