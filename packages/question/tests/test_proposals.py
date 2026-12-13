"""A question or hypothesis comes onto the record the same way for a person and an agent: code
sets the ceiling and the look, and refuses what the data and the cards cannot carry."""

import pytest

from logos_question import data_view, proposals, synthesis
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
    with pytest.raises(ValueError, match=f"latest version.*current: {changed.id}"):
        proposals.revise_question(record, data, first.id, text="old")


def test_an_earlier_id_of_a_question_that_asks_the_same_finds_its_current_version():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    named = proposals.name_threats(record, data, effect.id, ["year of study"], ["ability"])
    assert named.id != effect.id
    # naming threats keeps the meaning: the id the agent still holds is the same question
    assert proposals.find(record, effect.id) == named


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
    fields = dict(form="effect", statement="More hours, lower GPA.", refuted_if="No drop.")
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
        record, data, question_id=effect.id, form="effect", statement="Lower.",
        refuted_if="Not lower.", proposed_by=BY,
    )  # fmt: skip
    chosen = proposals.revise_question(record, data, effect.id, main=True, chosen_by=BY)
    assert [h.question for h in proposals.hypotheses(record)] == [chosen.id]


def _kept_card(record):
    from logos_question.objects import SourceCard

    return record.append(
        SourceCard(title="Time allocation", quote="hours displace study", quote_checked=True,
                   included=True, reason="on topic", proposed_by=BY)
    )  # fmt: skip


def test_hypotheses_can_use_checked_matrix_findings_without_losing_their_citation():
    record = _record()
    q = _effect(record, data_view.read(record))
    card = _kept_card(record)
    finding = synthesis.add_finding(
        record, claim="Work hours displace study time", card=card.id, population="Students",
        study_design="observational", measure="Time", direction="supports", locator="Results",
        by=BY,
    )  # fmt: skip
    made = proposals.new_hypothesis(
        record, data_view.read(record), question_id=q.id, form="effect",
        statement="Study time declines as work hours increase", refuted_if="No decline",
        chain={"theory": "Time allocation", "theory_grounds": [finding.id],
               "mechanism": "Working hours displace study"},
        grounds=[finding.id], proposed_by=BY,
    )  # fmt: skip
    assert made.grounds == [card.id]
    assert made.chain.theory_grounds == [card.id]
    assert finding.id in made.based_on
    revised = proposals.revise_question(
        record, data_view.read(record), q.id, text="Another question"
    )
    assert all(h.question != revised.id for h in proposals.hypotheses(record))


def test_code_writes_the_refutation_from_the_prediction_and_the_smallest_effect():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    card = _kept_card(record)
    chain = {"theory": "Time allocation", "theory_grounds": [card.id], "mechanism": "displace"}
    pair = {"exposure": ["work_hours"], "outcome": ["gpa"]}
    made = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="More hours, lower GPA.",
        chain=chain, prediction="< 0", columns=pair, proposed_by=BY,
        sesoi={"value": 0.15, "metric": "GPA points", "source": "the fund acts below 0.15"},
    )  # fmt: skip
    assert made.refuted_if.startswith("The claim is wrong if the association of work_hours")
    assert made.zone == [-0.15, None] and made.unit == "GPA points"
    assert proposals.rules.hypothesis_problems(made, data) == []
    with pytest.raises(ValueError, match="code writes refuted_if"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, form="effect", statement="x", chain=chain,
            prediction="< 0", columns=pair, refuted_if="mine", proposed_by=BY,
        )  # fmt: skip
    with pytest.raises(ValueError, match="pair"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, form="effect", statement="x", chain=chain,
            prediction="< 0", columns={"exposure": ["work_hours"]}, proposed_by=BY,
        )  # fmt: skip
    with pytest.raises(ValueError, match="kept cards"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, form="effect", statement="x", prediction="< 0",
            chain={**chain, "theory_grounds": ["sourcecard-x"]}, columns=pair, proposed_by=BY,
        )  # fmt: skip


def test_a_hypothesis_without_a_chain_or_a_rival_without_its_own_prediction_does_not_stand():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    bare = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="Lower.",
        refuted_if="Not lower.", proposed_by=BY,
    )  # fmt: skip
    assert "no chain of reasoning" in proposals.rules.hypothesis_problems(bare, data)[0]
    card = _kept_card(record)
    rival = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="Inverted U.", rival=True,
        refuted_if="Monotone.", proposed_by=BY,
        chain={"theory": "Skills", "theory_grounds": [card.id], "mechanism": "work trains"},
    )  # fmt: skip
    assert proposals.rules.chain_problems(rival) == [
        "a rival says how its prediction differs from the main hypothesis"
    ]
