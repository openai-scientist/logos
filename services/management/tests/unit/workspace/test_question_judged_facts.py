"""A study judged before the data facts carried ``clean_version`` is not read as changed."""

from uuid import uuid4

import pytest
from logos_question import phases
from logos_question.objects import Critique, Purpose

from management.workspace.question import store
from management.workspace.question.store import QuestionRecord

BEFORE = {"version": "cleanversion-1", "limitations": ["small sample"]}
NOW = {**BEFORE, "clean_version": "cleanversion-1"}


@pytest.fixture(autouse=True)
def _nothing_kept():
    store._judged_before.clear()


def _reviewed(facts: dict) -> QuestionRecord:
    """A study whose review hashed ``facts``, read today."""
    record = QuestionRecord([], None, facts, True, 7)
    record.append(Critique(state="done", on=[], basis_sha256=phases.review_basis(record)))
    record.facts = NOW
    return record


def _read(record: QuestionRecord) -> QuestionRecord:
    record.facts = store._facts_as_judged(record, uuid4(), uuid4())
    return record


def test_a_study_judged_before_the_field_is_read_without_it():
    record = _reviewed(BEFORE)
    assert phases.critique_state(record) == "stale"
    assert _read(record).facts == BEFORE
    assert phases.critique_state(record) == "done"


def test_a_study_judged_with_the_field_keeps_it():
    record = _read(_reviewed(NOW))
    assert record.facts == NOW and phases.critique_state(record) == "done"


def test_a_study_that_did_change_stays_changed():
    record = _reviewed(BEFORE)
    record.append(Purpose(use="price a loan", if_a="lend", if_b="refuse", by="researcher"))
    assert _read(record).facts == NOW
    assert phases.critique_state(record) == "stale"


def test_a_study_nobody_judged_keeps_the_field():
    assert _read(QuestionRecord([], None, NOW, True, 7)).facts == NOW
