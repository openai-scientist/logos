"""Design reads the level of each column from the data handoff: a limitation that records a
decision taken knowingly lowers no column, even in a handoff published before that was so."""

from management.workspace.design.facts import _scoped


def test_a_decided_limitation_lowers_no_column_an_unknown_does():
    document = {
        "limitations": [
            {"id": "L1", "kind": "kept_as_is", "text": "kept", "columns": ["col6"]},
            {"id": "L2", "kind": "class_outcome_metric", "text": "score", "columns": ["col10"]},
            {"id": "L3", "kind": "unanswered_question", "text": "unknown", "columns": ["col0"]},
        ],
        "readiness": {
            "scoped": [
                {"columns": ["col6"], "level": "exploration", "limitation": "L1"},
                {"columns": ["col10"], "level": "exploration", "limitation": "L2"},
                {"columns": ["col0"], "level": "exploration", "limitation": "L3"},
            ]
        },
    }
    assert _scoped(document) == {"col0": "exploration"}
