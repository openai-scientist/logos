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


def test_the_text_of_the_query_never_leaves_the_platform():
    assert "SELECT" in json.dumps(DETAILS)  # the control: the stored details hold the statement
    sent = json.dumps(connection_provenance("connection", DETAILS))
    assert "SELECT" not in sent and "school" not in sent and "exams" not in sent
    assert "Exams database" not in sent and "c-1" not in sent
