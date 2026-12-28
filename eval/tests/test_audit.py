"""The intake audit runs by code on every table, topic and case and never passes a table that
lacks its source, its licence or its documentation."""

from __future__ import annotations

from logos_eval import audit


class Made:
    spec = {"seal": "the last fifth"}


def test_every_input_is_judged_and_a_table_without_a_clear_licence_fails(monkeypatch):
    read, cases = audit._read, []
    name, clear = sorted(audit._read(audit.SOURCES)["tables"])[:2]

    def with_no_licence(path):
        held = read(path)
        if path == audit.SOURCES:
            held["tables"][name] |= {"licence": None, "paid_batches": False}
        return held

    monkeypatch.setattr(audit, "_read", with_no_licence)
    # building a case is test_plant's: here one stands for them all
    monkeypatch.setattr(audit.plant, "cases", lambda: ["one"])
    monkeypatch.setattr(audit.plant, "make", lambda case, seed: cases.append(case) or Made())
    made = audit.run()
    assert {r["kind"] for r in made["rows"]} == {"table", "topic", "case"} and cases == ["one"]
    failed = {r["name"]: r["failed"] for r in made["rows"] if r["kind"] == "table"}
    assert "licence unclear: none" in failed[name]
    assert not [x for x in failed[clear] if x.startswith("licence")]
    assert f"| table | {name} |" in audit.markdown(made)


def test_a_case_that_breaks_in_any_way_fails_in_words(monkeypatch):
    def broken(case, seed):
        raise KeyError("Zone 9 Power Consumption")

    monkeypatch.setattr(audit.plant, "cases", lambda: ["broken"])
    monkeypatch.setattr(audit.plant, "make", broken)
    (row,) = audit.check_cases()
    assert not row["passes"]
    assert row["failed"] == ["the case does not build: KeyError: 'Zone 9 Power Consumption'"]
