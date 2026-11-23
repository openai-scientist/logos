"""What the dataset stage and the research case learn of the connection a dataset was read from."""

from __future__ import annotations

import json

from logos_contract import Intent, IntentKind, Reference

from management.research.case import (
    connection_provenance,
    new_case,
    public_provenance,
    with_data_reference,
)

QUERY = "SELECT id, score FROM exams WHERE school = 'north' AND year >= 2024"
DETAILS = {
    "connection_id": "c-1",
    "connection_name": "Exams database",
    "connection_kind": "postgres",
    "source": {"type": "query", "sql": QUERY},
    "fetched_at": "2026-11-09T10:00:00Z",
}


def test_the_text_of_the_query_never_leaves_the_platform():
    assert "SELECT" in json.dumps(DETAILS)  # the control: the stored details hold the statement
    sent = json.dumps(connection_provenance("connection", DETAILS))
    assert "SELECT" not in sent and "school" not in sent and "exams" not in sent
    assert "Exams database" not in sent and "c-1" not in sent


PUBLIC = {
    "source": "zenodo",
    "record_id": "123",
    "doi": "10.5281/zenodo.123",
    "source_url": "https://zenodo.org/records/123",
    "license": "CC-BY-4.0",
    "citation": "Doe, 2024. Exams. Zenodo. https://doi.org/10.5281/zenodo.123",
    "file_url": "https://zenodo.org/records/123/files/exams.csv",
    "imported_at": "2026-11-09T10:00:00Z",
}


def test_what_a_public_import_states_of_itself_reaches_the_stage_and_nothing_else():
    sent = public_provenance("public", PUBLIC)
    assert sent == {k: PUBLIC[k] for k in ("license", "citation", "doi", "source_url")}
    # controls: an upload sends none, and the stored details hold more than is sent
    assert public_provenance("upload", PUBLIC) == {}
    assert "file_url" in PUBLIC


def test_the_data_doi_is_a_data_reference_and_the_researchers_references_stay_literature():
    case = new_case(
        intent=Intent(kind=IntentKind.test, text="Check whether sleep predicts exam scores"),
        problem="Does sleep predict exam scores in school students?",
        context="",
        constraints=[],
        references=[Reference(citation="10.1000/paper.one")],
        domains=["education"],
        dataset_version_id=None,
    )
    with_data = with_data_reference(case, "public", PUBLIC)
    assert [(r.doi, r.role) for r in with_data.references] == [
        ("10.1000/paper.one", "literature"),
        ("10.5281/zenodo.123", "data"),
    ]
    assert with_data_reference(case, "upload", PUBLIC) == case  # control: no import, no reference
