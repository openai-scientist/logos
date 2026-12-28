"""A question or hypothesis comes onto the record the same way for a person and an agent: code
sets the ceiling and the look, and refuses what the data and the cards cannot carry."""

import pytest

from logos_data.objects import DatasetVersion
from logos_data.statements import Statement, standing
from logos_question import data_view, handoff, hypothesis_candidates, proposals
from logos_question.objects import Sesoi
from tests.test_rules import _record

BY = "person:dat"


def _effect(record, data, **extra):
    return proposals.new_question(
        record,
        data,
        text="Do work hours lower the GPA?",
        kind="effect",
        family="effect",
        targets={"exposure": ["work_hours"], "outcome": ["gpa"]},
        proposed_by=BY,
        **{"source": "researcher", **extra},
    )


def test_a_change_of_meaning_loses_the_choice_and_a_new_version_is_based_on_the_old():
    record = _record()
    data = data_view.read(record)
    first = _effect(record, data, main=True, chosen_by=BY)
    worded = proposals.revise_question(record, data, first.id, why_it_matters="a fund")
    assert worded.chosen_by == BY and worded.based_on == [first.id] and worded.version == 2
    changed = proposals.revise_question(record, data, worded.id, text="Do hours lower grades?")
    assert changed.chosen_by is None and not changed.main
    # the same words read on other rows ask another question
    third = proposals.revise_question(record, data, changed.id, main=True, chosen_by=BY)
    changed = proposals.revise_question(record, data, third.id, population="second-year students")
    assert changed.chosen_by is None and not changed.main
    with pytest.raises(ValueError, match=f"latest version of this question is {changed.id}"):
        proposals.revise_question(record, data, first.id, text="old")
    with pytest.raises(ValueError, match=f"latest version of this question is {changed.id}"):
        proposals.find(record, worded.id)
    with pytest.raises(ValueError, match="no question q-none"):
        proposals.find(record, "q-none")


def test_a_correction_a_person_approved_keeps_the_choice_and_what_was_built_on_the_question():
    record = _record()
    data = data_view.read(record)
    first = _effect(record, data, main=True, chosen_by=BY)
    candidate = hypothesis_candidates.propose(record, data, first.id,
        hypothesis_candidates.CandidateInput(
            statement="Long hours lower the GPA", distinguishes="not income"), by=BY)  # fmt: skip
    with pytest.raises(ValueError, match="at least one field"):
        proposals.correct(record, data, first.id, by=BY, reason="same", text=first.text)
    made = proposals.correct(record, data, first.id, by=BY, reason="one term only",
                             text="Do weekly hours lower this term's GPA?", unit="")  # fmt: skip
    assert made.main and made.chosen_by == BY and made.unit == first.unit
    assert proposals.find(record, made.id).text.startswith("Do weekly")
    assert [c["id"] for c in hypothesis_candidates.view(record, made.id)] == [candidate.id]


def test_a_hypothesis_gets_its_look_from_the_ledger():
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
    rivals = {f"Rival {i}." for i in range(3)}  # nothing caps how many a question may have
    for statement in sorted(rivals):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, proposed_by=BY, rival=True,
            **{**fields, "statement": statement},
        )  # fmt: skip
    assert rivals <= {h.statement for h in proposals.hypotheses(record)}


def test_a_hypothesis_is_revised_in_place_or_withdrawn_never_left_as_a_duplicate():
    from logos_question import rules

    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    fields = dict(form="effect", statement="More hours, lower GPA.", refuted_if="No drop.")
    first = proposals.new_hypothesis(record, data, question_id=effect.id, proposed_by=BY, **fields)
    twin = proposals.new_hypothesis(
        record, data, question_id=effect.id, proposed_by=BY,
        **{**fields, "statement": "More hours, a lower GPA."},
    )  # fmt: skip
    sharper = proposals.new_hypothesis(
        record, data, question_id=effect.id, proposed_by=BY, replaces=first.id,
        **{**fields, "refuted_if": "GPA drops by less than 0.1."},
    )  # fmt: skip
    assert sharper.version == 2 and sharper.based_on == [first.id]
    kept = proposals._kept(sharper, {"refuted_if": "GPA drops by less than 0.2."})
    assert kept["statement"] == sharper.statement  # what a new version leaves out stays
    assert {h.id for h in proposals.hypotheses(record)} == {sharper.id, twin.id}
    with pytest.raises(ValueError, match="not a current hypothesis"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, proposed_by=BY, replaces=first.id, **fields
        )
    proposals.withdraw_hypothesis(record, twin.id, "A duplicate of the main one.", BY)
    assert [h.id for h in proposals.hypotheses(record)] == [sharper.id]
    proposals.new_hypothesis(
        record, data, question_id=effect.id, proposed_by=BY, rival=True,
        rival_prediction="No drop once prior grades are held fixed",
        **{**fields, "statement": "Weaker students work more."},
    )  # fmt: skip
    assert rules.set_problems(effect, proposals.hypotheses(record)) == []
    with pytest.raises(ValueError, match="not a current hypothesis"):
        proposals.withdraw_hypothesis(record, twin.id, "again", BY)


def _kept_card(record):
    from logos_question.objects import SourceCard

    return record.append(
        SourceCard(title="Time allocation", quote="hours displace study", quote_checked=True,
                   included=True, reason="on topic", proposed_by=BY)
    )  # fmt: skip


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
    assert made.refuted_if.startswith("Wrong if gpa is not lower where work_hours is higher.")
    # what refutes "it falls" and what is too small to act on are two results, never one
    assert made.zone == [0.0, None] and made.unit == "GPA points"
    assert "up to 0.15 (GPA points) would not change the decision." in made.refuted_if
    # a new version that leaves the size out keeps it
    again = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="More work, lower GPA.",
        chain=chain, prediction="< 0", columns=pair, proposed_by=BY, replaces=made.id,
    )  # fmt: skip
    assert again.sesoi == made.sesoi and "0.15" in again.refuted_if
    # a claim the plain association does not say: the writer's own words stand, version to version
    grows = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="mediation", chain=chain, proposed_by=BY,
        statement="The gap grows with hours.", prediction="< 0", columns=pair,
        refuted_if="The gap is as wide at 30 hours as at 10.",
    )  # fmt: skip
    kept = proposals.new_hypothesis(
        record, data, question_id=effect.id, statement="The gap widens with hours.",
        prediction="< 0", proposed_by=BY, replaces=grows.id,
    )  # fmt: skip
    assert kept.refuted_if == "The gap is as wide at 30 hours as at 10." and kept.zone == []
    # its words were written for another size: they stand, and the page says so
    resized = kept
    for value in (0.15, 0.3):
        resized = proposals.new_hypothesis(
            record, data, question_id=effect.id, proposed_by=BY, replaces=resized.id,
            statement=kept.statement, prediction="< 0",
            sesoi={"value": value, "metric": "GPA points", "source": "the fund"},
        )  # fmt: skip
    assert resized.refuted_if == kept.refuted_if
    assert any("was 0.15; it is 0.3 now" in x for x in resized.limits)
    # new words on what refutes it drop the old direction, which they may not mean
    turned = proposals.new_hypothesis(
        record, data, question_id=effect.id, proposed_by=BY, replaces=again.id,
        statement="The gap between schools grows.", refuted_if="The schools stay as far apart.",
    )  # fmt: skip
    assert turned.prediction is None and turned.zone == []
    # what nobody said is kept as a limit, not refused; said later, the limit goes
    for said in ({"form": "", "refuted_if": "  "},
                 {"form": "effect", "prediction": "< 0",
                  "columns": {"exposure": ["work_hours"]}}):  # fmt: skip
        bare = proposals.new_hypothesis(
            record, data, question_id=effect.id, statement="x", proposed_by=BY, **said
        )
        assert bare.refuted_if == "" and any("show it wrong" in x for x in bare.limits)
    full = proposals.new_hypothesis(
        record, data, question_id=effect.id, replaces=bare.id, refuted_if="No gap.",
        proposed_by=BY,
    )  # fmt: skip
    assert full.refuted_if and not any("show it wrong" in x for x in full.limits)
    with pytest.raises(ValueError, match="kept cards"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, form="effect", statement="x", prediction="< 0",
            chain={**chain, "theory_grounds": ["sourcecard-x"]}, columns=pair, proposed_by=BY,
        )  # fmt: skip


def test_code_lists_the_leads_no_question_candidate_or_hypothesis_rests_on():
    from logos_data.objects import Run
    from logos_question import phases

    record = _record(looked=[("work_hours", "gpa")])
    version = next(iter(record.items(DatasetVersion))).id
    mined = record.append(Run(
        command="mining.subgroups(...)", image="logos_dataset", execution_status="succeeded",
        output_status="shown", reads_outcome=True, sequence=0, based_on=[version],
        output={"subgroups": [
            {"where": {"work_hours": "(20, 40]"}, "rows": 80, "rate": 0.6, "p_adjusted": 0.001},
            {"where": {"year": "4"}, "rows": 90, "rate": 0.5, "p_adjusted": 0.02},
        ]},
    ))  # fmt: skip
    found = data_view.leads(record)
    hours, year = f"{mined.id}#work_hours=(20, 40]", f"{mined.id}#year=4"
    assert set(found) == {hours, year} and "80 rows" in found[hours]

    def open_leads():
        row = phases.rows(record, data_view.read(record))["question"]
        return set(row.counts["leads_unused"])

    assert open_leads() == {hours, year}
    data = data_view.read(record)
    effect = _effect(record, data)
    hypothesis_candidates.propose(record, data, effect.id,
        hypothesis_candidates.CandidateInput(
            statement="Long hours go with a lower GPA", distinguishes="Holds by year",
            refs=[hours],
        ), by=BY)  # fmt: skip
    assert open_leads() == {year}
    opened = proposals.new_question(
        record, data, text="Does the share differ in the final year?", source="agent",
        kind="describe", family="describe", proposed_by=BY, refs=[year],
        targets={"target": ["gpa"]},
    )  # fmt: skip
    assert open_leads() == set()
    # a direction taken back gives its lead back, and leaves the open set
    proposals.withdraw_question(record, opened.id, "The same as the hours question", BY)
    assert open_leads() == {year}
    assert opened.id not in {q.id for q in proposals.questions(record)}
    # a reader of the work gets each lead it names whole, the run by its command and output
    shown = data_view.evidence_of(record, [hours, mined.id, "nowhere"])
    assert list(shown) == [hours, mined.id] and "80 rows" in shown[hours]
    assert shown[mined.id]["command"] == "mining.subgroups(...)"


def _told(value, unit, status="said"):
    amount = {"amount": value, "unit": unit}
    said = Statement("gpa", "size_that_matters", amount, status, "What filming costs", "", "user:d")
    return standing([said])


def test_the_size_told_of_the_study_goes_to_its_hypothesis_and_never_to_a_rival():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    record.known = _told(0.2, "GPA points")  # told in any Workspace, before the question or after
    fields = dict(form="effect", prediction="< 0", question_id=effect.id, proposed_by=BY)
    main = proposals.new_hypothesis(record, data, statement="More hours, lower GPA.", **fields)
    assert main.sesoi == Sesoi(value=0.2, metric="GPA points", source="What filming costs")
    assert handoff._size(record, main, effect.targets)["given_by"] == "researcher"
    # by its question, by its own name, or with nothing named, a size is about the same column
    names = (main.id, effect.id, "gpa", "")
    assert {proposals.outcome_of(record, x, data.columns) for x in names} == {"gpa"}
    rival = proposals.new_hypothesis(
        record, data, statement="Weak students work more.", rival=True,
        rival_prediction="The GPA before the job already differs.", **fields,
    )  # fmt: skip
    assert rival.sesoi is None
    # a new wording keeps what it leaves out, that it is a rival included
    reworded = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", proposed_by=BY, replaces=rival.id,
        statement="Students with a weak start take on more hours.",
    )  # fmt: skip
    assert reworded.rival and reworded.rival_prediction == rival.rival_prediction
    assert reworded.prediction == rival.prediction and reworded.columns == rival.columns
