"""Columns whose timing nobody confirmed: a prediction leaves them out of its main models and
shows the models with them beside; a comparison keeps holding them equal."""

from __future__ import annotations

from logos_design import check, fill
from logos_design.model import ColumnFact, DataLimit
from logos_design.parts import WITH_OPEN, WITHOUT_OPEN
from logos_design.standard import load
from tests.fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)


def _bank(*columns: ColumnFact, **decided):
    data = bank_data()
    data = data.model_copy(update={"columns": [*data.columns, *columns]})
    return fill(
        bank_question(question_type="predict"), data, bank_decisions(arms=[], **decided)
    ).protocol


OPEN = ColumnFact(name="balance", timing_open=True)


def test_a_prediction_leaves_out_a_column_whose_timing_is_open_and_shows_it_beside():
    p = _bank(OPEN)
    assert p.features == ["age"]
    (fork,) = [f for f in p.forks if f.id == WITH_OPEN]
    assert fork.kept and fork.check == {"features": ["balance"]}
    assert any("left out of the main models" in x and "balance" in x for x in p.limits)
    assert not any("on the assumption" in x for x in p.limits)
    (row,) = [v for v in p.variables if v.column == "balance"]
    assert (row.use, row.timing) == ("excluded", "open")


def test_an_open_column_the_person_named_stays_and_the_plan_says_so():
    p = _bank(OPEN, features=["age", "balance"])
    assert p.features == ["age", "balance"]
    assert any("on the assumption" in x and "balance" in x for x in p.limits)
    (fork,) = [f for f in p.forks if f.id == WITHOUT_OPEN]
    assert fork.check == {"without": ["balance"]}


def test_a_prediction_with_nothing_else_to_read_is_not_stopped():
    data = bank_data()
    columns = [
        c.model_copy(update={"timing_open": True}) if c.name == "age" else c for c in data.columns
    ]
    made = fill(
        bank_question(question_type="predict"),
        data.model_copy(update={"columns": columns}),
        bank_decisions(arms=[]),
    )
    p = made.protocol
    assert p.features == ["age"] and not any(x.field == "features" for x in made.problems)
    assert any("on the assumption" in x for x in p.limits)
    (row,) = [v for v in p.variables if v.column == "age"]
    assert row.timing == "open" and "did not confirm" in row.ground
    (choice,) = [c for c in p.choices if c.field == "features"]
    assert "no open timing question" not in choice.why


def test_a_comparison_keeps_holding_an_open_column_equal():
    settled = fill(gpa_question(), gpa_data(), gpa_decisions()).protocol
    held = settled.adjust_for
    assert len(held) > 1
    data = gpa_data()
    columns = [
        c.model_copy(update={"timing_open": True}) if c.name == held[0] else c
        for c in data.columns
    ]
    data = data.model_copy(update={"columns": columns})
    p = fill(gpa_question(), data, gpa_decisions()).protocol
    assert p.adjust_for == held
    assert [f.check for f in p.forks if f.id == WITHOUT_OPEN] == [{"without": [held[0]]}]
    # a limit of the data on those columns already gives that analysis
    limit = DataLimit(id="t", kind="timing_open", text="Nobody said when.", columns=[held[0]])
    told = data.model_copy(update={"limitations": [limit]})
    ids = [f.id for f in fill(gpa_question(), told, gpa_decisions()).protocol.forks]
    assert "limit:t" in ids and WITHOUT_OPEN not in ids


def test_the_leakage_check_names_a_column_whose_timing_is_open():
    def said(protocol):
        facts = {"splits": [], "features": protocol.features}
        (item,) = [i for i in check.leakage(protocol, facts, load(), []) if i.code == "L2"]
        return item.status, item.text + item.detail

    status, text = said(_bank(OPEN, features=["age", "balance"]))
    assert status == "warn" and "balance" in text and "no open timing" not in text
    assert said(_bank(OPEN))[0] == "pass"
