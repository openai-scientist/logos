"""Phase 7 checks on what the data stage recorded whether a question can be answered: its
columns, the time order of the predicting side, rows per group, and unseen rows for a hypothesis
stated after looking."""

from logos_data.objects import TimingAnswer
from logos_question import data_view
from logos_question.data_view import DataView
from logos_question.feasibility import confirm_on, feasibility, feasible
from tests.test_rules import _hypothesis, _question, _record


def _data(**extra):
    base = dict(
        version="v", columns=frozenset({"work_hours", "gpa", "year"}), roles={}, confirmed={},
        domain="student life", certainty="settled", domain_by_person=False, rows=1200,
    )  # fmt: skip
    return DataView(**{**base, **extra})


def _met(items):
    return {i["key"]: i["met"] for i in items}


def test_time_order_comes_from_the_researchers_answer_at_the_data_stage():
    question = _question()
    assert _met(feasibility(question, [], _data()))["time:work_hours"] is None
    after = _data(known_before={"work_hours": False})
    assert _met(feasibility(question, [], after))["time:work_hours"] is False
    items = feasibility(question, [], _data(known_before={"work_hours": True}))
    assert feasible(items)
    record = _record()
    record.append(TimingAnswer(column="work_hours", known_before=True, reason="asked", by="dat"))
    assert data_view.read(record).known_before == {"work_hours": True}


def test_small_groups_and_missing_columns_are_not_feasible():
    compare = _question("compare", {"group": ["year"], "measure": ["gpa"]}, "association")
    assert _met(feasibility(compare, [], _data(distinct={"year": 4})))["groups:year"] is True
    tiny = _data(distinct={"year": 4}, rows=30)
    assert _met(feasibility(compare, [], tiny))["groups:year"] is False
    ghost = _question(targets={"exposure": ["nope"], "outcome": ["gpa"]})
    assert _met(feasibility(ghost, [], _data()))["columns"] is False


def test_a_hypothesis_stated_after_looking_is_confirmed_only_on_unseen_rows():
    question = _question()
    after = _hypothesis(question, look="after", looked=["look-1"])
    known = {"work_hours": True}
    none_left = _data(known_before=known, confirmation_rows=0)
    assert _met(feasibility(question, [after], none_left))["unseen"] is False
    assert confirm_on(after, none_left) == "new data or a replication"
    some_left = _data(known_before=known, confirmation_rows=300)
    assert feasible(feasibility(question, [after], some_left))
    assert confirm_on(after, some_left) == "unseen rows"
    assert confirm_on(_hypothesis(question), some_left) == "the same rows"


def test_ethics_warns_of_small_groups_and_refuses_a_causal_claim_on_an_attribute():
    from logos_question import ethics, rules

    question = _question(targets={"exposure": ["year"], "outcome": ["gpa"]}, ceiling="causal")
    data = _data(distinct={"year": 400}, rows=1200, attributes=frozenset({"year"}))
    shown = ethics.warnings(_record(), [question], data)
    assert any("point to one person" in w for w in shown)
    assert any("attribute nobody can change" in w for w in shown)
    assert any("no causal claim" in p for p in rules.question_problems(question, data))
