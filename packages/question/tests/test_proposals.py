"""A question or hypothesis comes onto the record the same way for a person and an agent: code
sets the ceiling and the look, and refuses what the data and the cards cannot carry."""

import pytest

from logos_question import data_view, proposals
from logos_question.objects import Decision
from tests.test_rules import _record

BY = "person:dat"


def _effect(record, data, **extra):
    return proposals.new_question(
        record,
        data,
        text="Do work hours lower the GPA?",
        source="researcher",
        kind="effect",
        family="effect",
        targets={"exposure": ["work_hours"], "outcome": ["gpa"]},
        proposed_by=BY,
        **extra,
    )


def test_a_domain_given_at_this_stage_stands_as_confirmed():
    record = _record(certainty="uncertain")
    assert not data_view.read(record).domain_known
    with pytest.raises(ValueError, match="domain"):
        _effect(record, data_view.read(record))
    record.append(Decision(stop="domain", subject="data", choice="student life in Hanoi", by=BY))
    data = data_view.read(record)
    assert data.domain_known and data.domain == "student life in Hanoi"
    assert _effect(record, data).ceiling == "adjusted_association"


def test_a_data_ready_for_exploration_only_lowers_the_ceiling():
    record = _record()
    question = _effect(record, data_view.read(record, readiness="exploration"))
    assert question.ceiling == "explore"
    assert any("exploration" in r for r in question.ceiling_reasons)


def test_a_change_of_meaning_loses_the_choice_and_a_new_version_is_based_on_the_old():
    record = _record()
    data = data_view.read(record)
    first = _effect(record, data, main=True, chosen_by=BY)
    worded = proposals.revise_question(record, data, first.id, why_it_matters="a fund")
    assert worded.chosen_by == BY and worded.based_on == [first.id] and worded.version == 2
    changed = proposals.revise_question(record, data, worded.id, text="Do hours lower grades?")
    assert changed.chosen_by is None and not changed.main
    with pytest.raises(ValueError, match="latest version"):
        proposals.revise_question(record, data, first.id, text="old")


def test_threats_are_named_only_where_another_explanation_can_stand():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    named = proposals.name_threats(record, data, effect.id, ["year of study"], ["ability"])
    assert named.threats == ["year of study"] and named.rivals == ["ability"]
    describe = proposals.new_question(
        record, data, text="How many work?", source="researcher", kind="describe",
        family="describe", targets={"target": ["gpa"]}, proposed_by=BY,
    )  # fmt: skip
    with pytest.raises(ValueError, match="no rival"):
        proposals.name_threats(record, data, describe.id, ["x"], [])


def test_a_hypothesis_gets_its_look_from_the_ledger_and_its_family_limit():
    record = _record(looked=[("work_hours", "gpa")])
    data = data_view.read(record)
    effect = _effect(record, data)
    fields = dict(form="direction", statement="More hours, lower GPA.", refuted_if="No drop.")
    made = proposals.new_hypothesis(
        record, data, question_id=effect.id, columns={"exposure": ["work_hours"]},
        proposed_by=BY, **fields,
    )  # fmt: skip
    assert made.look == "after" and made.looked
    with pytest.raises(ValueError, match="not in the data"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, columns={"x": ["nope"]}, proposed_by=BY, **fields
        )
    with pytest.raises(ValueError, match="kept cards"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, grounds=["sourcecard-x"], proposed_by=BY, **fields
        )
    for i in range(2):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, proposed_by=BY, rival=True,
            **{**fields, "statement": f"Rival {i}."},
        )  # fmt: skip
    with pytest.raises(ValueError, match="at most 3"):
        proposals.new_hypothesis(record, data, question_id=effect.id, proposed_by=BY, **fields)


def test_a_hypothesis_follows_its_question_to_a_new_version():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    proposals.new_hypothesis(
        record, data, question_id=effect.id, form="direction", statement="Lower.",
        refuted_if="Not lower.", proposed_by=BY,
    )  # fmt: skip
    chosen = proposals.revise_question(record, data, effect.id, main=True, chosen_by=BY)
    assert [h.question for h in proposals.hypotheses(record)] == [chosen.id]
