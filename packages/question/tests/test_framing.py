"""What frames the questions: a purpose whose two answers lead somewhere different, a cap on the
questions an agent proposes, and a causal graph whose every arrow is sourced or marked so."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import framing, phases, proposals
from logos_question.objects import Question, SourceCard

AGENT, PERSON = "agent:question", "person:dat"


def _question(family="effect", by=AGENT, text="Does work lower grades?", sources=()):
    return Question(
        text=text, source="agent", kind=family, family=family, ceiling="explore",
        proposed_by=by, sources=list(sources),
    )  # fmt: skip


def _exit(record, key):
    row = next(p for p in phases.progress(record, None) if p["key"] == key)
    return {e["key"]: e["met"] for e in row["exit"]}


def test_two_answers_leading_to_the_same_action_are_named_and_the_goal_is_met():
    record = MemoryRecord()
    assert _exit(record, "frame")["goal"] is False
    framing.write_purpose(
        record, use="open a support fund", if_a="Open the fund", if_b=" open the  FUND", by=PERSON
    )
    assert framing.warnings(record) == [framing.SAME_ACTION]
    assert _exit(record, "frame")["goal"] is True
    framing.write_purpose(record, use="fund", if_a="open it", if_b="spend elsewhere", by=PERSON)
    assert framing.warnings(record) == []


def test_an_agent_proposes_at_most_five_questions_a_person_more():
    record = MemoryRecord()
    framing.write_purpose(record, use="decide", if_a="a", if_b="b", by=PERSON)
    for i in range(framing.CANDIDATES):
        proposals.new_question(record, None, **_question(
            "describe", text=f"q{i}", sources=["purpose"]).model_dump(
            exclude={"id", "version", "based_on", "ceiling", "ceiling_reasons"}))  # fmt: skip
    with pytest.raises(ValueError, match="at most 5"):
        framing.check_candidates(record, AGENT)
    framing.check_candidates(record, PERSON)


def test_a_causal_graph_is_acyclic_and_rests_on_citable_cards():
    record = MemoryRecord()
    question = record.append(_question())
    assert _exit(record, "threats")["sketched"] is False
    with pytest.raises(ValueError, match="draws no causal graph"):
        framing.draw(record, _question("associate"), [{"cause": "a", "effect": "b"}], by=PERSON)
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
    assert _exit(record, "threats")["sketched"] is True
    again = framing.draw(record, question, edges[:1], by=PERSON)
    assert again.version == 2 and again.based_on == [drawn.id]
    revised = proposals.revise_question(record, None, question.id, why_it_matters="fund")
    assert framing.sketch(record, revised.id) == again  # a new version keeps its graph
