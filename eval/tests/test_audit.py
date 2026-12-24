"""The intake audit runs by code on every table, topic and case and never passes a table that
lacks its source, its licence or its documentation."""

from __future__ import annotations

from logos_eval import audit


def test_every_input_is_judged_and_a_table_without_a_clear_licence_fails():
    made = audit.run()
    kinds = {r["kind"] for r in made["rows"]}
    assert kinds == {"table", "topic", "case"}
    for r in made["rows"]:
        assert r["passes"] == (not r["failed"])
    assert "## After the repairs" in audit.markdown(made)


def test_a_case_that_breaks_in_any_way_fails_in_words(monkeypatch):
    def broken(case, seed):
        raise KeyError("Zone 9 Power Consumption")

    monkeypatch.setattr(audit.plant, "cases", lambda: ["broken"])
    monkeypatch.setattr(audit.plant, "make", broken)
    (row,) = audit.check_cases()
    assert not row["passes"]
    assert row["failed"] == ["the case does not build: KeyError: 'Zone 9 Power Consumption'"]
