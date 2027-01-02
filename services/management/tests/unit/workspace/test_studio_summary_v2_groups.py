from management.workspace.data.studio_summary import (
    _display,
    _observations,
    _step_display,
    diagnose,
)


def test_grouping_keeps_decisions_and_does_not_count_clear_or_rejected_as_open():
    findings = [
        {
            "id": "a",
            "check": "missingness",
            "status": "error",
            "reason": "Known error",
            "based_on": ["evidence-1"],
            "stale": True,
        },
        {"id": "b", "kind": "duplicate_rows", "status": "unknown"},
        {"id": "c", "kind": "clear", "status": "unknown"},
        {"id": "d", "kind": "outlier", "status": "unknown", "source": "rejected"},
        {"id": "e", "kind": "unexpected_kind", "status": "signal"},
        {"id": "p", "kind": "outcome_profile", "status": "unknown"},
    ]
    result = diagnose(findings)
    assert (result["total"], result["classified"], result["open"], result["other_results"]) == (
        3,
        2,
        1,
        3,
    )
    assert result["groups"]["missing"][0] == {
        **findings[0],
        "treatments": [],
        "display": {"reason": "Known error", "reason_excerpt": False},
    }
    assert result["groups"]["duplicates"][0]["id"] == "b"
    assert result["groups"]["unusual values"][0]["id"] == "d"
    assert any(f.get("id") == "e" for f in result["groups"]["other"])
    mapped = diagnose(
        [
            {"id": "f", "kind": "sentinel"},
            {"id": "g", "kind": "sparse_category"},
            {"id": "h", "kind": "linear_combination"},
        ],
        [{"id": "step-1", "state": "approved", "findings": ["f"]}],
    )
    assert mapped["groups"]["missing"][0]["treatments"] == ["step-1"]
    assert mapped["groups"]["labels"][0]["id"] == "g"
    assert mapped["groups"]["relationships"][0]["id"] == "h"


def test_display_keeps_legacy_reason_and_marks_excerpts():
    reason = (
        "May not be missing. Alternative: Drop the rows. Not chosen because: It may bias results."
    )
    assert _step_display(reason) == {
        "reason": "May not be missing.",
        "alternative": "Drop the rows",
        "not_chosen_because": "It may bias results",
    }
    partial = "Not known. Alternative: Drop the rows."
    assert _step_display(partial) == {"reason": partial}
    assert _step_display(None) == {"reason": None}
    long = "May not " + "be known. " * 25
    display = _display(long, "meaning")
    assert display["meaning_excerpt"] is True
    assert display["meaning"].startswith("May not ") and len(display["meaning"]) == 181
    assert _display(None, "reason") == {"reason": None, "reason_excerpt": False}
    finding = {"id": "long", "reason": long}
    shown = diagnose([finding])["groups"]["other"][0]
    assert shown["reason"] == long and shown["display"]["reason_excerpt"] is True


def test_malformed_saved_eda_is_ignored():
    for value in (
        None,
        "legacy",
        [],
        {"items": None},
        {"items": "bad"},
        {"items": [None, {"spec": {}, "explanation": []}]},
    ):
        assert _observations(value) == []


def test_summary_preserves_full_dictionary_and_step_fields(monkeypatch):
    from management.workspace.data import service, studio_review, studio_summary

    meaning = "May not be " + "certain. " * 30
    reason = "May not apply. Alternative: Drop rows. Not chosen because: Bias is possible."
    monkeypatch.setattr(service, "progress", lambda *_: {})
    monkeypatch.setattr(service, "_work_or_none", lambda _: True)
    monkeypatch.setattr(
        service,
        "dictionary",
        lambda _: {
            "columns": [{"id": "m1", "meaning": meaning}],
            "documents": [],
            "extracts": [],
        },
    )
    monkeypatch.setattr(service, "findings", lambda _: [])
    monkeypatch.setattr(service, "steps", lambda _: [{"id": "s1", "reason": reason}])
    monkeypatch.setattr(service, "data_context", lambda _: None)
    monkeypatch.setattr(studio_review, "review_summary", lambda *_: {})
    result = studio_summary.summarize(None, False, None, None, None)
    column = result["dictionary"]["columns"][0]
    step = result["treat"]["steps"][0]
    assert column["meaning"] == meaning and column["display"]["meaning_excerpt"]
    assert step["reason"] == reason and step["display"]["reason"] == "May not apply."
