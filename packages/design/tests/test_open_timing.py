"""Columns whose timing nobody confirmed: a prediction leaves them out of its main models and
shows the models with them beside; a comparison keeps holding them equal."""

from __future__ import annotations

from logos_design import fill
from logos_design.model import ColumnFact
from logos_design.parts import WITH_OPEN
from tests.fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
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
