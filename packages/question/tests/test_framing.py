"""What frames the questions: a purpose whose two answers lead somewhere different, a cap on the
questions an agent proposes, and a causal graph whose every arrow is sourced or marked so."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import framing, phases, proposals
from logos_question.handoff import PURPOSE
from logos_question.objects import Question, SourceCard

AGENT, PERSON = "agent:question", "person:dat"


def _question(family="effect", by=AGENT, text="Does work lower grades?"):
    return Question(
        text=text, source="agent", kind=family, family=family, ceiling="explore",
        proposed_by=by,
    )  # fmt: skip


def _exit(record, key):
    row = next(p for p in phases.progress(record, None) if p["key"] == key)
    return {e["key"]: e["met"] for e in row["exit"]}


def test_two_answers_leading_to_the_same_action_are_named_and_the_goal_is_met():
    record = MemoryRecord()
    assert _exit(record, "context")["goal"] is False
    framing.write_purpose(
        record, use="open a support fund", if_a="Open the fund", if_b=" open the  FUND", by=PERSON
    )
    assert framing.warnings(record) == [framing.SAME_ACTION]
    assert _exit(record, "context")["goal"] is True
    framing.write_purpose(record, use="fund", if_a="open it", if_b="spend elsewhere", by=PERSON)
    assert framing.warnings(record) == []


def test_a_causal_graph_is_acyclic_and_rests_on_citable_cards():
    record = MemoryRecord()
    question = record.append(_question())
    assert _exit(record, "synthesis")["related"] is False
    with pytest.raises(ValueError, match="cycle"):
        framing.draw(record, question, [{"cause": "a", "effect": "b"},
                                        {"cause": "b", "effect": "a"}], by=PERSON)  # fmt: skip
    with pytest.raises(ValueError, match="not kept cards"):
        framing.draw(record, question, [{"cause": "a", "effect": "b", "source": "x"}], by=PERSON)
    card = record.append(
        SourceCard(title="t", quote="q", quote_checked=True, included=True, reason="r",
                   proposed_by=PERSON)
    )  # fmt: skip
    edges = [
        {"cause": "work", "effect": "grades", "source": card.id},
        {"cause": "income", "effect": "work"},
        {"cause": "income", "effect": "grades"},
    ]
    drawn = framing.draw(record, question, edges, by=PERSON)
    assert framing.unsourced(drawn) == ["income->work", "income->grades"]
    assert _exit(record, "synthesis")["related"] is True
    again = framing.draw(record, question, edges[:1], by=PERSON)
    assert again.version == 2 and again.based_on == [drawn.id]
    revised = proposals.revise_question(record, None, question.id, why_it_matters="fund")
    assert framing.sketch(record, revised.id) == again  # a new version keeps its graph


def test_a_goal_said_in_part_is_kept_and_is_no_empty_question():
    record = MemoryRecord()
    said = framing.write_purpose(record, use="Decide on filming", if_a="", if_b="", by="person:d")
    assert said.same_action is False and framing.warnings(record) == []


def test_the_answers_tied_to_an_action_are_kept_and_an_untied_purpose_reads_as_before():
    record = MemoryRecord()
    said = framing.write_purpose(record, use="fund", if_a="open it", if_b="wait", by=PERSON)
    assert not {"a_when", "b_when"} & set(said.model_dump())
    tied = framing.write_purpose(
        record, use="fund", if_a="open it", if_b="wait", a_when=["yes"], b_when=["no"], by=PERSON
    )
    assert tied.model_dump(include=PURPOSE)["a_when"] == ["yes"]


def test_the_purpose_handed_on_says_whose_words_it_is_not_who_typed_it():
    record = MemoryRecord()
    fields = {"use": "fund", "if_a": "open it", "if_b": "wait", "by": "agent:a"}
    assert framing.write_purpose(record, **fields, confirmed=False).by == "agent:a"
    assert framing.write_purpose(record, **fields, confirmed=True).by == "researcher"
    # said again by the assistant it stays theirs; what the assistant adds to it is not
    assert framing.write_purpose(record, **fields, confirmed=False).by == "researcher"
    added = framing.write_purpose(record, **fields, a_when=["yes"], confirmed=False)
    assert added.by == "agent:a" and added.a_when == ["yes"]


def test_a_goal_the_person_approved_takes_the_place_of_the_assistants_guess():
    from logos_question.handoff import _judged

    record = MemoryRecord()
    framing.write_purpose(record, use="find lapsed clients", if_a="", if_b="", by="agent:a",
                          confirmed=False)  # fmt: skip
    (guess,) = _judged(record)
    assert "find lapsed clients" in guess
    framing.write_purpose(record, use="choose where to advertise", if_a="", if_b="", by=PERSON)
    assert _judged(record) == []


def test_a_proposal_never_replaces_the_goal_the_person_stated():
    record = MemoryRecord()
    fields = dict(if_a="", if_b="")
    framing.write_purpose(record, use="choose where to advertise", by=PERSON, **fields)
    with pytest.raises(ValueError, match="question_request_change"):
        framing.write_purpose(record, use="find lapsed clients", by="agent:a", confirmed=False,
                              **fields)  # fmt: skip
    assert framing.purpose(record).use == "choose where to advertise"
