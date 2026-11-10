"""What the dataset stage and the research case learn of the connection a dataset was read from."""

from __future__ import annotations

import json

from management.research.case import connection_provenance

QUERY = "SELECT id, score FROM exams WHERE school = 'north' AND year >= 2024"
DETAILS = {
    "connection_id": "c-1",
    "connection_name": "Exams database",
    "connection_kind": "postgres",
    "source": {"type": "query", "sql": QUERY},
    "fetched_at": "2026-11-09T10:00:00Z",
}


def test_a_dataset_read_through_a_connection_gives_its_kind_and_time():
    found = connection_provenance("connection", DETAILS)
    assert found == {
        "connection_kind": "postgres",
        "fetched_at": "2026-11-09T10:00:00Z",
        "selection": "query",
    }


def test_the_text_of_the_query_never_leaves_the_platform():
    assert "SELECT" in json.dumps(DETAILS)  # the control: the stored details hold the statement
    sent = json.dumps(connection_provenance("connection", DETAILS))
    assert "SELECT" not in sent and "school" not in sent and "exams" not in sent
    assert "Exams database" not in sent and "c-1" not in sent


def test_a_table_or_a_series_says_what_was_read_without_a_name():
    table = {**DETAILS, "source": {"type": "table", "schema": "public", "name": "exams"}}
    assert connection_provenance("connection", table)["selection"] == "table"
    assert "exams" not in json.dumps(connection_provenance("connection", table))


def test_an_upload_or_a_public_import_has_no_connection_to_report():
    assert connection_provenance("upload", None) == {}
    assert connection_provenance("upload", DETAILS) == {}
    assert connection_provenance("public", {"source": "zenodo"}) == {}
    assert connection_provenance("connection", None) == {}
