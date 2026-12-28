"""Phase 7 checks on what the data stage recorded whether a question can be answered: its
columns, the time order of the predicting side, and unseen rows for a hypothesis
stated after looking."""

from logos_data.statements import BEFORE_OUTCOME, Statement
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


KNOWN = {"work_hours": Statement("work_hours", "timing", BEFORE_OUTCOME, "said", "", "", "user:a")}


def _met(items):
    return {i["key"]: i["met"] for i in items}


def test_a_missing_column_is_not_feasible():
    ghost = _question(targets={"exposure": ["nope"], "outcome": ["gpa"]})
    assert _met(feasibility(ghost, [], _data()))["columns"] is False


def test_a_hypothesis_stated_after_looking_is_confirmed_only_on_unseen_rows():
    question = _question()
    after = _hypothesis(question, look="after", looked=["look-1"])
    none_left = _data(timing=KNOWN, confirmation_rows=0)
    assert _met(feasibility(question, [after], none_left))["unseen"] is False
    assert confirm_on(after, none_left) == "new data or a replication"
    some_left = _data(timing=KNOWN, confirmation_rows=300, late_seal=False)
    assert feasible(feasibility(question, [after], some_left))
    assert confirm_on(after, some_left) == "unseen rows"
    # rows were sealed for it: a hypothesis stated before looking is confirmed on them too
    before = _hypothesis(question)
    assert confirm_on(before, some_left) == "unseen rows"
    assert confirm_on(before, none_left) == "the same rows"


def test_rows_held_out_after_a_look_at_the_outcome_are_not_unseen():
    question = _question()
    after = _hypothesis(question, look="after", looked=["look-1"])
    late = _data(timing=KNOWN, confirmation_rows=122, late_seal=True, rows_seen=612)
    (item,) = [i for i in feasibility(question, [after], late) if i["key"] == "unseen"]
    assert item["met"] is False and "612 rows" in item["text"] and "not unseen" in item["text"]
    assert confirm_on(after, late) == "new data or a replication"
    # a package of version 1 does not say: not counted as unseen, and said to be unknown
    unknown = _data(timing=KNOWN, confirmation_rows=122)
    assert _met(feasibility(question, [after], unknown))["unseen"] is None
    assert confirm_on(after, unknown) == "new data or a replication"


def test_rows_opened_under_another_split_are_not_unseen():
    question = _question()
    after = _hypothesis(question, look="after", looked=["look-1"])
    said = "60 of these rows were opened under another split of the same data"
    data = _data(timing=KNOWN, confirmation_rows=90, late_seal=False,
                 seal={"opened": said})  # fmt: skip
    (item,) = [i for i in feasibility(question, [after], data) if i["key"] == "unseen"]
    assert item["met"] is False and said in item["text"] and "rows nobody opened" in item["text"]
    assert confirm_on(after, data) == "new data or a replication"
    # sealed rows that were read end a confirmation whatever the hypothesis's own look
    before = _hypothesis(question)
    assert confirm_on(before, data) == "new data or a replication"
    assert _met(feasibility(question, [before], data))["unseen"] is False


def test_ethics_warns_of_small_groups_and_refuses_a_causal_claim_on_an_attribute():
    from logos_question import ethics, rules

    question = _question(targets={"exposure": ["year"], "outcome": ["gpa"]}, ceiling="causal")
    data = _data(distinct={"year": 400}, rows=1200, attributes=frozenset({"year"}))
    shown = ethics.warnings([question], data)
    assert any("point to one person" in w for w in shown)
    assert any("attribute nobody can change" in w for w in shown)
    assert any("no causal claim" in p for p in rules.question_problems(question, data))


def _finding(kind, columns, check=None, **extra):
    from logos_data.objects import Finding

    return Finding(check=check or kind, check_version="1", kind=kind, columns=columns, **extra)


def test_what_the_data_stage_found_reaches_the_question_and_its_handoff():
    from logos_question.data_view import ROW_ORDER
    from logos_question.feasibility import issues_for
    from logos_question.objects import Decision

    record = _record()
    record.append(_finding("missing_word", ["work_hours"], check="missing_words"))
    record.append(_finding("missing_word", ["other"], check="missing_words"))
    wrong = record.append(_finding("exact_duplicates", ["gpa"]))
    record.append(_finding("exact_duplicates", ["gpa"], source="rejected", based_on=[wrong.id]))
    record.append(_finding("skipped", [], check="leakage"))
    record.append(_finding("clear", ["gpa"], check="constant"))  # nothing was found: no limit
    record.append(_finding("unit_candidate", ["year"]))
    view = data_view.read(record)
    assert {i.kind for i in view.issues} == {"missing_word"}  # rejected, suggestion out
    assert view.skipped == frozenset({"leakage"})
    question = _question()  # an effect question: work_hours -> gpa
    lines = issues_for(question, [], view)
    assert "data stage found words often written for a missing value on work_hours" in lines
    # one line per kind, however many findings of it name the question's columns
    record.append(_finding("missing_word", ["gpa"], check="missing_words"))
    grouped = issues_for(question, [], data_view.read(record))
    assert [x for x in grouped if "missing value" in x] == [
        "data stage found words often written for a missing value on gpa, work_hours"
    ]
    assert not any("other" in line for line in lines)  # a column the question does not name
    assert any("did not check whether a column gives the outcome away" in line for line in lines)
    data = _data(issues=view.issues, skipped=view.skipped)
    met = _met(feasibility(question, [], data))
    assert met["outcome_checks"] is None
    record.append(
        Decision(stop=ROW_ORDER, subject="study", choice="sorted by date", by="dat", reads_as="yes")
    )
    assert data_view.read(record).order_verified
    unsure = Decision(stop=ROW_ORDER, subject="study", choice="Not sure", by="dat", reads_as="open")
    record.append(unsure)
    view = data_view.read(record)  # settles nothing: neither a no nor a person's yes
    assert not view.order_refused and not view.order_verified
    # a later no takes the place of the yes
    record.append(
        Decision(stop=ROW_ORDER, subject="study", choice="No, shuffled", by="dat", reads_as="no")
    )
    view = data_view.read(record)
    assert view.order_refused and not view.order_verified


def test_the_row_order_is_verified_by_a_person_alone():
    from logos_question.objects import Decision

    record = _record()
    fields = dict(stop="row_order", subject="row_order", choice="by date", reads_as="yes")
    record.append(Decision(**fields, by="agent:a"))
    data = data_view.read(record)
    assert not data.order_verified and data.order_judged
    record.append(Decision(**fields, by="person:dat"))
    assert data_view.read(record).order_verified
