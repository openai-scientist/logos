"""A comparison of nested sets of columns: one model reads each set, the smallest is compared with
the constant baseline and each set with the one before it."""

from __future__ import annotations

from logos_execution.plan import pairs

from logos_design import fill
from logos_design.check import alignment
from logos_design.decide import check
from logos_design.lifecycle import lock_hash
from logos_design.model import ColumnFact, FeatureSet
from logos_design.standard import load
from tests.fixtures import bank_data, bank_decisions, bank_question

COLUMNS = ["age", "job", "contact", "euribor3m", "pdays"]


def _data():
    return bank_data(columns=[*bank_data().columns, *(ColumnFact(name=c) for c in COLUMNS[1:])])


def _sets():
    return [
        FeatureSet(id="reduced", label="History and contact", columns=["age", "job", "contact"]),
        FeatureSet(id="full", label="With the economy", columns=COLUMNS),
    ]


def _filled(**changes):
    decisions = bank_decisions(arms=[], feature_sets=_sets(), **changes)
    return fill(bank_question(question_type="predict"), _data(), decisions)


def test_the_matrix_reads_each_set_with_one_model_against_the_constant_baseline():
    protocol = _filled().protocol
    c1, c2, c3 = protocol.matrix
    assert (c1.model, c1.role, c1.columns) == ("constant", "baseline", [])
    assert c2.model == c3.model == "logistic_regression" and c2.steps == c3.steps
    assert (c2.columns, c3.columns) == (["age", "job", "contact"], COLUMNS)
    assert protocol.features == COLUMNS
    assert pairs(protocol) == [("C2", "C1"), ("C3", "C2")]
    assert "History and contact (age, job, contact)" in protocol.estimand.exposure
    assert "+ euribor3m, pdays" in protocol.estimand.exposure


def test_sets_must_nest_hold_usable_columns_and_vary_alone():
    question, data = bank_question(question_type="predict"), _data()
    wrong = [
        FeatureSet(id="a", label="A", columns=["age", "job"]),
        FeatureSet(id="b", label="B", columns=["age", "duration"]),
    ]
    found = check(question, data, bank_decisions(arms=[], feature_sets=wrong), load())
    messages = " ".join(p.message for p in found if p.field == "feature_sets")
    assert "must hold every column of A" in messages and "forbidden" in messages
    armed = bank_decisions(arms=["model:random_forest"], feature_sets=_sets())
    assert any("not both" in p.message for p in check(question, data, armed, load()))
    described = check(
        bank_question(question_type="describe"), data, bank_decisions(feature_sets=_sets()), load()
    )
    assert any(p.field == "feature_sets" for p in described)


def test_a_design_without_sets_keeps_its_hash():
    protocol = fill(bank_question(), bank_data(), bank_decisions()).protocol
    dumped = protocol.model_dump(mode="json")
    assert "feature_sets" not in dumped["decisions"]
    assert all("columns" not in c for c in dumped["matrix"])
    assert lock_hash(type(protocol).model_validate(dumped)) == lock_hash(protocol)


def test_the_check_finds_a_model_that_read_another_set():
    protocol = _filled().protocol
    built = {
        "configs": [
            {"id": "C1", "columns": COLUMNS},
            {"id": "C2", "columns": ["age", "job", "contact"]},
            {"id": "C3", "columns": ["age"]},
        ]
    }
    found = [p.message for p in alignment(protocol, built, load())]
    assert any("C3: the model read other columns" in m for m in found)
    assert not any("C2: the model read other columns" in m for m in found)
