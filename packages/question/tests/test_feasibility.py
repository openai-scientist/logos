"""Phase 7 checks on what the data stage recorded whether a question can be answered: its
columns, the time order of the predicting side, and unseen rows for a hypothesis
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


def _timed(subject, choice, known=False, reason=""):
    from logos_question.objects import Decision

    return Decision(stop="timing", subject=subject, choice=choice, known=known, reason=reason,
                    by="user:r" if known else "agent:a")  # fmt: skip


def test_where_the_researcher_does_not_know_the_assistant_decides_and_says_why():
    from logos_question.feasibility import issues_for

    question, record = _question(), _record()
    record.append(_timed("work_hours", "does not know"))
    data = data_view.read(record)
    # nobody decided yet: neither a yes nor a no, and the assistant is told to decide
    assert data.timing_unknown == {"work_hours"} and "work_hours" not in data.known_before
    assert _met(feasibility(question, [], data))["time:work_hours"] is None
    assert any("nobody settled" in s for s in data_view.settled(record, data))
    record.append(_timed("work_hours, year", data_view.KNOWN_BEFORE, reason="asked at intake"))
    data = data_view.read(record)
    assert data.known_before == {"work_hours": True, "year": True} and not data.timing_unknown
    assert feasible(feasibility(question, [], data))
    (line,) = [i for i in issues_for(question, [], data) if "judgement" in i]
    assert "work_hours" in line and "asked at intake" in line and "year" not in line
    # what is known replaces what was judged, whichever came last
    record.append(_timed("work_hours", data_view.KNOWN_AFTER, known=True))
    record.append(_timed("work_hours", data_view.KNOWN_BEFORE, reason="again"))
    data = data_view.read(record)
    assert data.known_before["work_hours"] is False and "work_hours" not in data.timing_judged


def test_the_assistants_call_on_the_row_order_and_the_domain_lets_the_study_go_on():
    from logos_question.handoff import _judged
    from logos_question.objects import Decision

    record = _record()
    for stop, choice in (("row_order", "in time order"), ("domain", "student life")):
        record.append(Decision(stop=stop, subject=stop, choice=choice, reason="the codebook",
                               known=False, by="agent:a", reads_as="yes"))  # fmt: skip
    data = data_view.read(record)
    assert data.domain_known and data.order_judged and not data.order_verified
    assert len(_judged(record)) == 2 and all("the codebook" in line for line in _judged(record))


def test_a_missing_column_is_not_feasible():
    ghost = _question(targets={"exposure": ["nope"], "outcome": ["gpa"]})
    assert _met(feasibility(ghost, [], _data()))["columns"] is False


def test_a_hypothesis_stated_after_looking_is_confirmed_only_on_unseen_rows():
    question = _question()
    after = _hypothesis(question, look="after", looked=["look-1"])
    known = {"work_hours": True}
    none_left = _data(known_before=known, confirmation_rows=0)
    assert _met(feasibility(question, [after], none_left))["unseen"] is False
    assert confirm_on(after, none_left) == "new data or a replication"
    some_left = _data(known_before=known, confirmation_rows=300, late_seal=False)
    assert feasible(feasibility(question, [after], some_left))
    assert confirm_on(after, some_left) == "unseen rows"
    # rows were sealed for it: a hypothesis stated before looking is confirmed on them too
    before = _hypothesis(question)
    assert confirm_on(before, some_left) == "unseen rows"
    assert confirm_on(before, none_left) == "the same rows"


def test_rows_held_out_after_a_look_at_the_outcome_are_not_unseen():
    question = _question()
    after = _hypothesis(question, look="after", looked=["look-1"])
    known = {"work_hours": True}
    late = _data(known_before=known, confirmation_rows=122, late_seal=True, rows_seen=612)
    (item,) = [i for i in feasibility(question, [after], late) if i["key"] == "unseen"]
    assert item["met"] is False and "612 rows" in item["text"] and "not unseen" in item["text"]
    assert confirm_on(after, late) == "new data or a replication"
    # a package of version 1 does not say: not counted as unseen, and said to be unknown
    unknown = _data(known_before=known, confirmation_rows=122)
    assert _met(feasibility(question, [after], unknown))["unseen"] is None
    assert confirm_on(after, unknown) == "new data or a replication"


def test_rows_opened_under_another_split_are_not_unseen():
    question = _question()
    after = _hypothesis(question, look="after", looked=["look-1"])
    said = "60 of these rows were opened under another split of the same data"
    data = _data(known_before={"work_hours": True}, confirmation_rows=90, late_seal=False,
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
    record.append(_finding("drift", ["year"]))
    record.append(_finding("missing_word", ["work_hours"], check="missing_words"))
    record.append(_finding("missing_word", ["other"], check="missing_words"))
    wrong = record.append(_finding("exact_duplicates", ["gpa"]))
    record.append(_finding("exact_duplicates", ["gpa"], source="rejected", based_on=[wrong.id]))
    record.append(_finding("skipped", [], check="leakage"))
    record.append(_finding("clear", ["gpa"], check="constant"))  # nothing was found: no limit
    record.append(_finding("unit_candidate", ["year"]))
    view = data_view.read(record)
    assert {i.kind for i in view.issues} == {"drift", "missing_word"}  # rejected, suggestion out
    assert view.skipped == frozenset({"leakage"})
    question = _question()  # an effect question: work_hours -> gpa
    lines = issues_for(question, [], view)
    assert "data stage found words that stand for a missing value on work_hours" in lines
    # one line per kind, however many findings of it name the question's columns
    record.append(_finding("missing_word", ["gpa"], check="missing_words"))
    grouped = issues_for(question, [], data_view.read(record))
    assert [x for x in grouped if "missing value" in x] == [
        "data stage found words that stand for a missing value on gpa, work_hours"
    ]
    assert not any("other" in line for line in lines)  # a column the question does not name
    assert any("drift along the rows in the table" in line for line in lines)
    assert any("did not check whether a column gives the outcome away" in line for line in lines)
    data = _data(issues=view.issues, skipped=view.skipped)
    met = _met(feasibility(question, [], data))
    assert met["order"] is None and met["outcome_checks"] is None
    record.append(
        Decision(stop=ROW_ORDER, subject="study", choice="sorted by date", by="dat", reads_as="yes")
    )
    verified = _data(issues=view.issues, order_verified=data_view.read(record).order_verified)
    assert _met(feasibility(question, [], verified))["order"] is True
    unsure = Decision(stop=ROW_ORDER, subject="study", choice="Not sure", by="dat", reads_as="open")
    record.append(unsure)
    view = data_view.read(record)  # settles nothing: neither a no nor a person's yes
    assert not view.order_refused and not view.order_verified
    # a later no takes the place of the yes
    record.append(
        Decision(stop=ROW_ORDER, subject="study", choice="No, shuffled", by="dat", reads_as="no")
    )
    view = data_view.read(record)
    denied = _data(issues=view.issues, order_verified=view.order_verified,
                   order_refused=view.order_refused)  # fmt: skip
    assert _met(feasibility(question, [], denied))["order"] is False


def test_the_order_and_timing_settled_from_a_source_need_no_second_answer():
    from logos_question.data_view import TIMING
    from logos_question.objects import Decision

    record = _record()
    record.append(_finding("drift", ["year"]))
    question = _question()
    kept = {"kind": "keep_row_order", "columns": []}
    base = {"facts_version": 2, "version": "v", "columns": ["work_hours", "gpa", "year"],
            "findings": [{"id": "f", "kind": "drift", "check": "drift", "columns": ["year"],
                          "counts": {}}]}  # fmt: skip
    # a seal by order keeps the order but says nothing of where it comes from
    sealed = data_view.read(record, facts={**base, "data_constraints": [{**kept, "value": None}]})
    assert _met(feasibility(question, [], sealed))["order"] is None
    value = {"reason": "the codebook", "by": "agent:a",
             "evidence": [{"ref": "doc", "quote": "ordered by date"}]}  # fmt: skip
    facts = {**base, "data_constraints": [{**kept, "value": value}]}
    view = data_view.read(record, facts=facts)
    items = {i["key"]: i for i in feasibility(question, [], view)}
    assert items["order"]["met"] is True and "ordered by date" in items["order"]["text"]
    assert items["time:work_hours"]["met"] is None
    record.append(Decision(stop=TIMING, subject="work_hours", choice="before", reason="asked at "
                           "enrolment", by="agent:q"))  # fmt: skip
    assert data_view.read(record, facts=facts).known_before == {"work_hours": True}
    # the data stage's own answer is never replaced here
    answered = {**facts, "known_before": {"work_hours": False}}
    assert data_view.read(record, facts=answered).known_before == {"work_hours": False}


def test_what_is_settled_of_the_data_is_one_line_each_from_the_record():
    from logos_question.objects import Decision

    record = _record()
    record.append(Decision(stop="sesoi", subject="h", choice="the design stage sets it",
                           known=False, by="user:r"))  # fmt: skip
    record.append(Decision(stop="lead", subject="l", choice="not pursued", by="agent:q"))
    value = {"reason": "the codebook", "evidence": [{"ref": "doc", "quote": "ordered by date"}]}
    seal = {"method": "tail_by_order", "rows": 100, "confirmation_rows": 20, "label":
            "confirmatory", "exploration_rows": 80, "columns": [], "late": False}  # fmt: skip
    facts = {"facts_version": 2, "version": "v", "columns": ["gpa", "year"], "seal": seal,
             "known_before": {"year": True},
             "data_constraints": [
                 {"kind": "keep_row_order", "columns": [], "value": value, "binding": True,
                  "rule": "do not shuffle the rows"},
                 {"kind": "note", "columns": ["gpa"], "value": None, "binding": False,
                  "rule": "not binding"}]}  # fmt: skip
    lines = data_view.settled(record, data_view.read(record, facts=facts))
    text = "\n".join(lines)
    assert "ordered by date" in lines[0]
    assert "20 of 100 rows (confirmatory), drawn by tail_by_order" in text
    assert "binding: do not shuffle the rows: the codebook" in text
    assert "come after every exploration row in time" in text
    # without a source for the order, the last rows are not said to be later
    unordered = {**facts, "data_constraints": []}
    assert "come after every exploration row" not in "\n".join(
        data_view.settled(record, data_view.read(record, facts=unordered))
    )
    assert "not binding" not in text
    assert "known before the outcome: year" in text
    assert "decided at sesoi on h: nobody confirmed it; your reading" in text
    assert "not pursued" not in text
    # what this stage's own analyses of the outcome returned stays in view, beside the rest
    from logos_data.objects import Run

    record.append(Run(command="run.py", image="py", execution_status="succeeded",
                      output_status="shown", output={"difference": -0.0043}, reads_outcome=True,
                      sequence=0))  # fmt: skip
    pinned = data_view.settled(record, data_view.read(record, facts=facts))
    assert any('returned: {"difference":-0.0043}' in x for x in pinned)


def test_a_prediction_without_the_columns_tied_to_the_outcome_is_said_beside_the_facts():
    tied = [
        {
            "id": f"f-{c}",
            "kind": "outcome_association",
            "check": "outcome",
            "counts": {},
            "columns": [c, "gpa"],
            "reads_outcome": True,
            "statistics": {"p_value": p},
        }
        for c, p in (("year", 0.001), ("season", 0.001), ("calls", 0.001), ("hours", 0.001))
    ]
    facts = {
        "facts_version": 2, "version": "v", "roles": {"gpa": "outcome"}, "findings": tied,
        "columns": ["gpa", "year", "season", "calls", "hours"],
        "known_before": {"year": True, "calls": False},
    }  # fmt: skip
    record = _record()
    targets = {"predictors": ["hours"], "target": ["gpa"]}
    record.append(_question(family="predict", targets=targets, main=True, chosen_by="user:r"))
    data = data_view.read(record, facts=facts)
    record.facts = facts
    # a column known only after the outcome is rightly out; an unsettled one is still named
    assert data_view.left_out(record, data) == {"season": None, "year": True}
    text = "\n".join(data_view.settled(record, data))
    assert "Nobody settled whether season are known" in text
    step = {"kind": "to_missing", "columns": ["calls"], "params": {"values": [999]}}
    record.facts = {**facts, "cleaning": [step]}
    assert "already applied to the rows by the data stage: to_missing on calls (values [999])" in (
        "\n".join(data_view.settled(record, data))
    )
    other = _record()
    other.facts = facts
    other.append(_question(main=True, chosen_by="user:r"))
    assert data_view.left_out(other, data) == {}


def test_an_attribute_nobody_confirmed_still_holds_a_causal_claim_down():
    from logos_question.objects import Decision

    def said(reads_as, known, by="agent:a"):
        record.append(Decision(stop="attribute", subject="origin", choice=reads_as, by=by,
                               known=known, reads_as=reads_as))  # fmt: skip
        return data_view.read(record).attributes

    record = _record()
    assert said("yes", False) == {"origin"}
    assert said("no", False) == {"origin"}  # an unconfirmed no lifts nothing
    assert said("no", True, "person:dat") == frozenset()


def test_the_row_order_is_verified_by_a_person_alone():
    from logos_question.objects import Decision

    record = _record()
    fields = dict(stop="row_order", subject="row_order", choice="by date", reads_as="yes")
    record.append(Decision(**fields, by="agent:a"))
    data = data_view.read(record)
    assert not data.order_verified and data.order_judged
    record.append(Decision(**fields, by="person:dat"))
    assert data_view.read(record).order_verified
