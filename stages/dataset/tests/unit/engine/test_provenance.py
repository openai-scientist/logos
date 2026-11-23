"""Where the data came from (who made it, when, where and how, consent, licence, citation, how the
question columns were measured): only the researcher says, and what they did not say reads "not
stated by the researcher" on the card and in the snapshot, with a limit."""

from __future__ import annotations

import httpx
import pytest
from logos_discovery.sources.datacite import Record
from logos_engine.context import Answer
from logos_engine.harness import bound_workspace

from logos_dataset import handoff
from logos_dataset.documents import DOCUMENTS
from logos_dataset.record import FIELDS, NOT_STATED
from logos_dataset.tools import data_source
from logos_dataset.tools.dictionary import attributes_question
from logos_dataset.tools.provenance import (
    PROVENANCE_ACCEPT,
    PROVENANCE_LEAVE,
    ask_provenance,
    proposals,
)
from logos_dataset.workspace import put
from tests.support import as_researcher, asks, call, mapped, prepared

ANSWER = {
    "collected_when": "May to June 2025",
    "created_by": "The survey team of the site",
    "consent": "Participants accepted the terms of the survey",
    "collected_where": "Four clinics of one city",
}


def _run(tmp_path, **dataset):
    ctx, ws = prepared(tmp_path, dataset=dataset or None)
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


def _primary(ws):
    return handoff.build_snapshot(ws).sources[0]


def test_a_placeholder_typed_as_an_answer_is_not_recorded(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(ctx, ws, "set_provenance", created_by="Not stated in the supplied response")
    assert ws.get("provenance") is None
    with as_researcher():  # control: a real answer is recorded
        call(ctx, ws, "set_provenance", created_by="The survey team of the site")
    assert ws.get("provenance")["created_by"] == "The survey team of the site"


def test_a_researcher_who_does_not_know_the_source_leaves_it_unknown_with_a_limit(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(ctx, ws, "set_provenance", data_kind="unknown")
    snapshot = handoff.build_snapshot(ws)
    source = snapshot.sources[0]
    states = snapshot.origin["states"]
    assert states["licence"] == states["citation"] == "unknown"
    assert source["data_kind"] == "unknown" and source["states"]["citation"] == "unknown"
    assert source["citation"] is None  # nothing is stated, and nothing says it was confirmed
    assert len(snapshot.origin["limits"]) == 2  # what was left out, and that the origin is unknown


def test_own_unpublished_data_states_what_it_has_none_of_and_how_it_can_be_obtained(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(
            ctx,
            ws,
            "set_provenance",
            data_kind="own_unpublished",
            availability="On request from the survey team",
            ethics="Approved by the school board",
        )
    source = _primary(ws)
    assert source["citation"] == source["licence"] == "none: own unpublished data"
    assert source["states"]["citation"] == source["states"]["licence"] == "none_by_nature"
    assert (source["availability"], source["ethics"]) == (
        "On request from the survey team",
        "Approved by the school board",
    )
    assert source["states"]["availability"] == "confirmed"


def test_what_a_public_import_states_of_itself_is_proposed_until_the_researcher_confirms(tmp_path):
    stated = {
        "license": "CC-BY-4.0",
        "citation": "Doe, 2024. Exams. Zenodo.",
        "doi": "10.5281/zenodo.1",
        "source_url": "https://zenodo.org/records/1",
    }
    ctx, ws = _run(tmp_path, **stated)
    source = _primary(ws)
    assert (source["licence"], source["citation"], source["doi"]) == (
        stated["license"],
        stated["citation"],
        stated["doi"],
    )
    assert source["states"]["citation"] == "proposed" and source["data_kind"] == "published"
    with as_researcher():  # approving the question as shown confirms what it proposed
        call(ctx, ws, "set_provenance")
    assert _primary(ws)["states"]["citation"] == "confirmed"


DOI_QUOTE = "Please cite: P. Cortez and A. Silva, Student performance, 2008. doi:10.24432/C5TG6P"


def test_a_doi_the_documentation_names_is_proposed_with_its_source(tmp_path):
    # strict disclosure: the tool makes no request, so the proposal is what the quote gives
    ctx, ws = _run(tmp_path, disclosure="strict")
    record = {
        "id": "doc1",
        "filename": "codebook.pdf",
        "kind": "codebook",
        "sha256": "0" * 64,
        "chars": len(DOI_QUOTE),
        "text": DOI_QUOTE,
    }
    put(ws, DOCUMENTS, [record])
    absent = "Cite 10.24432/C5TG6P as the source of the student data, a passage the documents lack"
    call(ctx, ws, "propose_data_source", doi="10.24432/C5TG6P", quote=absent)
    assert ws.get("data_source") is None  # control: a passage the documents lack proposes nothing
    call(ctx, ws, "propose_data_source", doi="10.24432/C5TG6P", quote=DOI_QUOTE)
    held = ws.get("data_source")
    assert set(held["fields"]) == {"doi", "source_url"}
    assert "codebook.pdf" in held["sources"]["doi"]
    assert proposals(ws)["doi"][0] == "10.24432/C5TG6P"


DOI = "10.24432/C5TG6P"
PAPER = "P. Cortez and A. Silva, Using data mining to predict student performance, FUBUTEC 2008."


def _typed(monkeypatch, ws, text):
    """The researcher typed ``text`` at an earlier question of the stage."""
    monkeypatch.setattr(type(ws), "researcher_words", lambda self, action=None: [text])


def _datacite(monkeypatch, record):
    def lookup(client, doi):
        if record is None:
            raise httpx.ConnectError("offline")
        return record

    monkeypatch.setattr(data_source, "lookup", lookup)


@pytest.mark.parametrize(
    ("problem", "looked_up"),
    [
        (f"Does study time raise grades in the data at doi:{DOI}?", True),  # the brief is theirs
        ("Does study time raise grades in this data?", False),  # control: the DOI is agent text
    ],
)
def test_a_doi_in_the_problem_the_researcher_wrote_is_theirs_and_is_looked_up(
    tmp_path, monkeypatch, problem, looked_up
):
    ctx, ws = _run(tmp_path)
    asks(ws, problem)
    asked = []

    def lookup(client, doi):
        asked.append(doi)
        return None

    monkeypatch.setattr(data_source, "lookup", lookup)
    call(ctx, ws, "propose_data_source", doi=DOI)
    assert (ws.get("data_source") is not None) is looked_up
    assert asked == ([DOI] if looked_up else [])


def test_what_datacite_states_beats_the_paper_the_agent_types(tmp_path, monkeypatch):
    ctx, ws = _run(tmp_path)
    call(ctx, ws, "propose_data_source", doi=DOI)
    assert ws.get("data_source") is None  # control: no passage and no typed DOI proposes nothing
    _typed(monkeypatch, ws, f"the data is at doi:{DOI}")
    found = Record(
        doi=DOI,
        title="Student performance",
        creators=("Cortez, Paulo", "Silva, Alice"),
        year=2008,
        publisher="UCI Machine Learning Repository",
        version=None,
        license="CC-BY-4.0",
        url="https://archive.ics.uci.edu/dataset/320",
        kind="Dataset",
    )
    _datacite(monkeypatch, found)
    call(ctx, ws, "propose_data_source", doi=DOI)
    with as_researcher():
        call(ctx, ws, "set_provenance", citation=PAPER, created_by="P. Cortez")
    stored = ws.get("provenance")
    assert stored["citation"] == data_source.citation_of(found)
    assert stored["created_by"] == "Cortez, Paulo; Silva, Alice"
    source = handoff.build_snapshot(ws).sources[0]
    assert (source["creators"], source["year"]) == (["Cortez, Paulo", "Silva, Alice"], 2008)


def test_a_doi_the_researcher_typed_stays_theirs_when_the_lookup_fails(tmp_path, monkeypatch):
    ctx, ws = _run(tmp_path)
    _typed(monkeypatch, ws, f"the data is at doi:{DOI}")
    _datacite(monkeypatch, None)
    call(ctx, ws, "propose_data_source", doi=DOI)
    with as_researcher():
        call(ctx, ws, "set_provenance", citation=PAPER)  # the agent offers the 2008 paper
    stored = ws.get("provenance")
    assert (stored["doi"], stored["state:doi"]) == (DOI, "confirmed")
    assert (stored["citation"], stored["state:citation"]) == (NOT_STATED, "unknown")
    assert (stored["created_by"], stored["state:created_by"]) == (NOT_STATED, "unknown")
    assert "creators" not in handoff.build_snapshot(ws).sources[0]


@pytest.mark.parametrize(
    ("option", "recorded", "answered_first"),
    [
        (PROVENANCE_ACCEPT, True, False),  # the researcher approves the question code asked
        (PROVENANCE_LEAVE, False, False),  # control: leaving it records nothing
        (PROVENANCE_ACCEPT, True, True),  # control: the agent asked first, so code asks nothing
    ],
)
def test_a_run_reaching_the_hand_off_with_no_provenance_answer_asks_it(
    tmp_path, option, recorded, answered_first
):
    ctx, ws = _run(tmp_path)
    cards = []

    def ask(question, options, recommended, why, **_):
        cards.append(question)
        return Answer(option_id=option, label=option, text="", by="researcher")

    ctx.ask = ask
    if answered_first:
        with as_researcher():
            call(ctx, ws, "set_provenance", **ANSWER)
    ask_provenance(ctx, ws)
    ask_provenance(ctx, ws)  # asked once
    assert len(cards) == (0 if answered_first else 1)
    assert (ws.get("provenance") is not None) is recorded


@pytest.mark.parametrize(("restate", "cards"), [(True, 1), (False, 0)])
def test_source_attributes_restated_after_an_answer_are_asked_again_on_the_same_screen(
    tmp_path, restate, cards
):
    ctx, ws = _run(tmp_path)
    asked = []

    def ask(question, options, recommended, why, **_):
        asked.append(question)
        return Answer(option_id=PROVENANCE_ACCEPT, label="", text="", by="researcher")

    ctx.ask = ask
    with as_researcher():
        call(ctx, ws, "set_provenance", **ANSWER)
    if restate:  # control: without new statements the same ones are not asked twice
        call(
            ctx,
            ws,
            "set_source_attributes",
            measurement="self_report",
            design="cross_section",
            sampling="census",
            source="model",
        )
    ask_provenance(ctx, ws)
    assert len(asked) == cards
    assert ws.get("source_attributes")["confirmed"] is restate
    assert ws.get("provenance")["collected_when"] == ANSWER["collected_when"]


@pytest.mark.parametrize(
    ("groups", "shown"),
    [
        ([{"columns": ["JobSat"], "measurement": "administrative"}], False),
        ([], True),  # control: with no group the table-level word is what is shown
    ],
)
def test_the_table_level_self_report_word_is_not_shown_where_groups_exist(tmp_path, groups, shown):
    ctx, ws = _run(tmp_path)
    attributes = {**ws.get("source_attributes"), "measurement_groups": groups}
    put(ws, "source_attributes", attributes)
    with bound_workspace(ws):
        assert ("self-report" in attributes_question()) is shown
