"""A question or hypothesis comes onto the record the same way for a person and an agent: code
sets the ceiling and the look, and refuses what the data and the cards cannot carry."""

import pytest

from logos_data.objects import DatasetVersion
from logos_question import data_view, hypothesis_candidates, proposals
from logos_question.objects import Decision, EvidenceFinding, Sesoi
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
    (candidate,) = hypothesis_candidates.propose(record, data, first.id, [
        hypothesis_candidates.CandidateInput(
            statement="Long hours lower the GPA", mechanism="less time to study",
            expected_observation="a lower GPA", distinguishes="not income", check="compare")
    ], by=BY)  # fmt: skip
    with pytest.raises(ValueError, match="at least one field"):
        proposals.correct(record, data, first.id, by=BY, reason="same", text=first.text)
    made = proposals.correct(record, data, first.id, by=BY, reason="one term only",
                             text="Do weekly hours lower this term's GPA?", unit="")  # fmt: skip
    assert made.main and made.chosen_by == BY and made.unit == first.unit
    assert proposals.find(record, made.id).text.startswith("Do weekly")
    assert [c["id"] for c in hypothesis_candidates.view(record, made.id)] == [candidate.id]


def test_threats_and_rivals_are_named_on_a_question():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    named = proposals.name_threats(record, data, effect.id, ["year of study"], ["ability"])
    assert named.threats == ["year of study"] and named.rivals == ["ability"]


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
    for i in range(3):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, proposed_by=BY, rival=True,
            **{**fields, "statement": f"Rival {i}."},
        )  # fmt: skip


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
    assert {h.id for h in proposals.hypotheses(record)} == {sharper.id, twin.id}
    with pytest.raises(ValueError, match="not a current hypothesis"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, proposed_by=BY, replaces=first.id, **fields
        )
    with pytest.raises(ValueError, match="reason"):
        proposals.withdraw_hypothesis(record, twin.id, " ", BY)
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
    finding = record.append(EvidenceFinding(
        claim="Work hours displace study time", card=card.id, based_on=[card.id],
        population="Students", study_design="observational", measure="Time",
        direction="supports", locator="Results", by=BY,
    ))  # fmt: skip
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
    # what refutes "it falls" and what is too small to act on are two results, never one
    assert made.zone == [0.0, None] and made.unit == "GPA points"
    assert "is zero or above zero." in made.refuted_if
    assert "not larger in size than 0.15 (GPA points), the claim holds but" in made.refuted_if
    # a new version that leaves the size out keeps it
    again = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="More work, lower GPA.",
        chain=chain, prediction="< 0", columns=pair, proposed_by=BY, replaces=made.id,
    )  # fmt: skip
    assert again.sesoi == made.sesoi and "0.15" in again.refuted_if
    with pytest.raises(ValueError, match="code writes refuted_if"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, form="effect", statement="x", chain=chain,
            prediction="< 0", columns=pair, refuted_if="mine", proposed_by=BY,
        )  # fmt: skip
    with pytest.raises(ValueError, match="name its columns by those two roles"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, form="effect", statement="x", chain=chain,
            prediction="< 0", columns={"exposure": ["work_hours"]}, proposed_by=BY,
        )  # fmt: skip
    with pytest.raises(ValueError, match="kept cards"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, form="effect", statement="x", prediction="< 0",
            chain={**chain, "theory_grounds": ["sourcecard-x"]}, columns=pair, proposed_by=BY,
        )  # fmt: skip


def test_a_hypothesis_without_a_chain_is_named_and_a_rival_with_its_chain_is_not():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    bare = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="Lower.",
        refuted_if="Not lower.", proposed_by=BY,
    )  # fmt: skip
    assert "no chain of reasoning" in proposals.rules.chain_problems(bare)[0]
    card = _kept_card(record)
    rival = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="Inverted U.", rival=True,
        refuted_if="Monotone.", proposed_by=BY,
        chain={"theory": "Skills", "theory_grounds": [card.id], "mechanism": "work trains"},
    )  # fmt: skip
    assert proposals.rules.chain_problems(rival) == []


def test_what_the_data_stage_computed_grounds_a_candidate_and_the_hypothesis_grown_from_it():
    from logos_data.objects import Run

    record = _record(looked=[("work_hours", "gpa")])
    version = next(iter(record.items(DatasetVersion))).id
    mined = record.append(Run(
        command="mining.subgroups(...)", image="logos_dataset", execution_status="succeeded",
        output_status="shown", output={"subgroups": [{"where": {"work_hours": "(20, 40]"}}]},
        reads_outcome=True, sequence=0, based_on=[version],
    ))  # fmt: skip
    data = data_view.read(record)
    effect = _effect(record, data)
    (candidate,) = hypothesis_candidates.propose(record, data, effect.id, [
        hypothesis_candidates.CandidateInput(
            statement="Students working over 20 hours have a lower GPA",
            mechanism="Hours of paid work take hours of study",
            expected_observation="A lower GPA in the subgroup the data stage mined",
            distinguishes="Unlike selection, it holds within one year",
            check="Compare the GPA on the unseen rows", refs=[mined.id],
        )], by=BY)  # fmt: skip
    assert mined.id in candidate.based_on and candidate.look == "after"
    made = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", candidate=candidate.id,
        proposed_by=BY,
    )  # fmt: skip
    assert made.grounds == [mined.id] and made.look == "after"
    assert not any("no data evidence" in limit for limit in made.limits)
    with pytest.raises(ValueError, match="data handoff"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, form="effect", statement="Other.",
            refuted_if="No drop.", grounds=["run-unknown"], proposed_by=BY,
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
    hypothesis_candidates.propose(record, data, effect.id, [
        hypothesis_candidates.CandidateInput(
            statement="Long hours go with a lower GPA", mechanism="Study time is taken",
            expected_observation="Lower GPA in the subgroup", distinguishes="Holds by year",
            check="Unseen rows", refs=[hours],
        )], by=BY)  # fmt: skip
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


def test_an_outcome_finding_of_a_package_without_its_level_is_still_a_lead():
    from types import SimpleNamespace

    finding = {"id": "finding-v", "kind": "outcome_association", "columns": ["visits", "y"],
               "reads_outcome": True, "statistics": {"p_value": 2e-16}}  # fmt: skip
    old = SimpleNamespace(facts={"findings": [finding]})
    assert "no test level" in data_view.leads(old)["finding-v"]
    weak = {**finding, "params": {"level": 0.05}, "statistics": {"p_value": 0.2}}
    assert data_view.leads(SimpleNamespace(facts={"findings": [weak]})) == {}


def test_a_lead_on_a_column_no_search_took_in_says_so():
    from types import SimpleNamespace

    def finding(fid, column):
        return {"id": fid, "kind": "outcome_association", "columns": [column, "y"],
                "reads_outcome": True, "params": {"level": 0.05},
                "statistics": {"p_value": 1e-10}}  # fmt: skip

    run = {"id": "run-m", "command": "logos_dataset.mining.subgroups(columns=['spend', 'seg_a'], "
           "seed=1, min_cell=5)", "output": {"subgroups": []}}  # fmt: skip
    facts = {
        "roles": {"y": "outcome"},
        "analyses": [run],
        "findings": [finding("finding-s", "spend"), finding("finding-v", "visits")],
    }
    shown = data_view.leads(SimpleNamespace(facts=facts))
    # a column outside every search has no kept group because nobody looked, not because none is
    assert "no subgroup search of the data stage took in visits" in shown["finding-v"]
    assert "search" not in shown["finding-s"]
    # without any search, or with one for rules that never read the outcome, every column is open
    rules = {**run, "command": "logos_dataset.mining.rules(columns=['spend', 'visits'])"}
    for analyses in ([], [rules]):
        bare = data_view.leads(SimpleNamespace(facts={**facts, "analyses": analyses}))
        assert all("no subgroup search" in what for what in bare.values())


def test_a_rule_found_both_ways_is_one_lead_and_a_drift_is_a_lead():
    from types import SimpleNamespace

    both = [{"if": {"a": "1"}, "then": {"b": "1"}, "confidence": 0.9, "lift": 2.0},
            {"if": {"b": "1"}, "then": {"a": "1"}, "confidence": 0.8, "lift": 2.0}]  # fmt: skip
    facts = {
        "analyses": [{"id": "run-r", "command": "logos_dataset.mining.rules(columns=['a', 'b'])",
                      "output": {"rules": both}}],
        "findings": [{"id": "finding-d", "kind": "drift", "columns": ["a"], "status": "signal",
                      "statistics": {"p_value": 0.001}},
                     {"id": "finding-c", "kind": "drift", "columns": ["b"], "status": "clear"}],
    }  # fmt: skip
    held = SimpleNamespace(facts=facts)
    assert list(data_view.leads(held)) == ["finding-d", "run-r#a=1 -> b=1"]
    assert data_view._reversed("run-r#a=1 -> b=1") == "run-r#b=1 -> a=1"
    # the whole package at once, each part named, and what no question rests on is seen
    shown = data_view.package_map(held)
    assert [f["id"] for f in shown["findings_by_kind"]["drift"]] == ["finding-d", "finding-c"]
    assert list(shown["mined"]) == ["run-r#a=1 -> b=1"]
    assert data_view.parts(held) == {"finding-d": "drift", "run-r#a=1 -> b=1": "rule"}


def test_an_open_question_is_revised_with_its_refs_and_the_chosen_one_is_not():
    record = _record()
    data = data_view.read(record)
    fields = dict(source="agent", kind="describe", family="describe", proposed_by=BY,
                  targets={"target": ["work_hours"]})  # fmt: skip
    with pytest.raises(ValueError, match="are none"):
        proposals.new_question(record, data, text="Who works?", refs=["nowhere"], **fields)
    first = proposals.new_question(record, data, text="Who works?", refs=["column:gpa"], **fields)
    second = proposals.new_question(record, data, text="Who works in term?", replaces=first.id,
                                    refs=["column:work_hours"], **fields)  # fmt: skip
    assert second.refs == ["column:gpa", "column:work_hours"]
    assert [q.id for q in proposals.questions(record)] == [second.id]
    other = proposals.new_question(record, data, text="When do they work?", **fields)
    main = proposals.choose(record, data, second.id, by="person:dat", reason="Worth it",
                            why_not={other.id: "No time column"})  # fmt: skip
    assert main.refs == second.refs
    for act in (lambda: proposals.new_question(record, data, text="x", replaces=main.id, **fields),
                lambda: proposals.withdraw_question(record, main.id, "no", BY)):  # fmt: skip
        with pytest.raises(ValueError, match="chosen main question"):
            act()
    from logos_question import rules

    kept = [d for d in record.items(Decision) if d.stop == rules.NOT_CHOSEN]
    assert [(d.subject, d.reason) for d in kept] == [(other.id, "No time column")]


def test_a_column_the_data_stage_never_searched_stays_open_until_this_study_searches_it():
    from types import SimpleNamespace

    from logos_data.objects import Run

    finding = {"id": "finding-v", "kind": "outcome_association", "columns": ["visits", "y"],
               "reads_outcome": True, "params": {"level": 0.05},
               "statistics": {"p_value": 1e-10}}  # fmt: skip
    searched = {"id": "run-m", "command": "logos_dataset.mining.subgroups(columns=['spend'])"}
    facts = {"roles": {"y": "outcome"}, "analyses": [searched], "findings": [finding]}

    class Held(SimpleNamespace):
        def items(self, kind):
            return [r for r in self.runs if isinstance(r, kind)]

    held = Held(facts=facts, runs=[])
    # the handoff is input, not the answer: what it never searched is open for this study
    assert data_view.unsearched(held) == ["visits"]
    held.runs.append(Run(command="logos_dataset.mining.subgroups(columns=['visits', 'spend'])",
                         image="i", execution_status="succeeded", output_status="shown",
                         sequence=0))  # fmt: skip
    assert data_view.unsearched(held) == []


def test_a_directed_hypothesis_asks_the_researcher_how_large_an_effect_matters():
    from logos_question import phases

    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    made = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="More hours, lower GPA.",
        prediction="< 0", columns={"exposure": ["work_hours"], "outcome": ["gpa"]},
        chain={"theory": "Time is finite", "mechanism": "Hours displace study"}, proposed_by=BY,
    )  # fmt: skip

    def magnitude():
        return phases.rows(record, data_view.read(record))["hypothesis"].criteria["magnitude"]

    assert magnitude().state == "fail" and made.id in magnitude().evidence["hypotheses"]
    record.append(Decision(stop=phases.SESOI, subject=made.id, choice="the design stage sets it",
                           by=BY))  # fmt: skip
    assert magnitude().state == "pass"
    sized = proposals.new_hypothesis(
        record, data, question_id=effect.id, form="effect", statement="More hours, lower GPA.",
        prediction="< 0", columns={"exposure": ["work_hours"], "outcome": ["gpa"]},
        chain={"theory": "Time is finite", "mechanism": "Hours displace study"}, proposed_by=BY,
        sesoi={"value": 0.1, "metric": "GPA points", "source": "the researcher"},
        replaces=made.id,
    )  # fmt: skip
    assert sized.sesoi is not None and magnitude().state == "pass"


def test_a_claim_read_on_one_side_only_is_said_to_who_writes_it():
    """Live, a test plan asked for an interval inside -250 to 250 and gave the direction "< size":
    Design wrote the one-sided rule, nobody there could change it, and the study stopped."""
    from logos_question import rules

    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    plan = {"quantity": "video minus photos", "unit": "a stone", "rows": "the sealed rows",
            "supports": "the interval is inside -250 to 250", "refutes": "it is beyond",
            "undecided": "it crosses a bound"}  # fmt: skip

    def said(direction):
        made = proposals.new_hypothesis(
            record, data, question_id=effect.id, form="equivalence", proposed_by=BY,
            statement="The difference is too small to matter.", refuted_if="it is 250 or more",
            chain={"theory": "Like stones sell alike", "mechanism": "Buyers read the grades"},
            sesoi={"value": 250, "metric": "USD", "source": "the researcher"},
            test={**plan, "direction": direction},
        )  # fmt: skip
        return " ".join(rules.against_pilot(made))

    assert "one side only" in said("< size") and "≈ 0" in said("< size")
    assert "one side only" not in said("≈ 0")


def test_a_test_plan_direction_counts_as_the_prediction_and_asks_for_the_size_too():
    """A hypothesis no pair of columns can carry (a model against a baseline) predicts through
    its test plan's direction; a structure predicts none."""
    from logos_question import phases

    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    plan = {"quantity": "balanced accuracy of the model minus the baseline's", "unit": "a row",
            "rows": "the sealed rows", "supports": "above zero", "refutes": "not above zero",
            "undecided": "the interval holds zero"}  # fmt: skip
    common = dict(form="performance", statement="The model beats the baseline.",
                  refuted_if="the difference is not above zero", proposed_by=BY,
                  chain={"theory": "More signal", "mechanism": "It reads pairs"})  # fmt: skip
    made = proposals.new_hypothesis(record, data, question_id=effect.id, test=plan, **common)

    def criteria():
        return phases.rows(record, data_view.read(record))["hypothesis"].criteria

    assert criteria()["prediction"].state == "fail"  # no direction anywhere
    directed = proposals.new_hypothesis(record, data, question_id=effect.id, replaces=made.id,
                                        test={**plan, "direction": "> 0"}, **common)  # fmt: skip
    assert criteria()["prediction"].state == "pass"
    assert directed.id in criteria()["magnitude"].evidence["hypotheses"]
    record.append(Decision(stop=phases.SESOI, subject=directed.id, choice="unknown", known=False,
                           by=BY))  # fmt: skip
    # the researcher does not know: the size is the assistant's to set, not left out
    assert criteria()["magnitude"].state == "fail"
    (work,) = [w for w in phases.rows(record, data_view.read(record))["hypothesis"].work
               if "sesoi_json" in str(w)]  # fmt: skip
    assert "set it yourself" in str(work)
    record.append(Decision(stop=phases.SESOI, subject=directed.id, known=True, by="user:r",
                           choice="the design stage sets it"))  # fmt: skip
    assert criteria()["magnitude"].state == "pass"


def test_a_prediction_reads_the_pair_by_its_roles_and_says_which_when_misnamed():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    fields = dict(form="effect", statement="More hours, lower GPA.", prediction="< 0")
    # named under another family's roles: read, and kept under its own
    for named in ("measure", "outcome"):  # and one side under each family's name
        other = proposals.new_hypothesis(
            record, data, question_id=effect.id, columns={"group": ["work_hours"],
            named: ["gpa"]}, proposed_by=BY, **fields,
        )  # fmt: skip
        assert other.columns == {"exposure": ["work_hours"], "outcome": ["gpa"]}
    # one side only: refused with the two roles and the question's own map
    with pytest.raises(ValueError, match="'exposure' and 'outcome'.*name its columns by"):
        proposals.new_hypothesis(
            record, data, question_id=effect.id, columns={"group": ["work_hours"]},
            proposed_by=BY, **fields,
        )  # fmt: skip
    # named none: it reads the question's, and code writes what refutes it
    made = proposals.new_hypothesis(record, data, question_id=effect.id, proposed_by=BY, **fields)
    assert made.columns == effect.targets and made.prediction == "< 0" and made.refuted_if


def test_what_the_data_stage_computed_on_a_columns_is_named_and_leads_left_come_by_part():
    from types import SimpleNamespace

    from logos_data.record import MemoryRecord

    facts = {
        "roles": {"y": "outcome"},
        "findings": [
            {"id": "finding-a", "kind": "drift", "columns": ["a"], "status": "signal"},
            {"id": "finding-b", "kind": "drift", "columns": ["b"], "status": "signal"},
            {"id": "finding-c", "kind": "drift", "columns": ["a"], "status": "clear"},
            {"id": "finding-y", "kind": "imbalance", "columns": ["y"]},
        ],
        "patterns": [{"id": "pattern-a", "columns": ["a", "y"], "description": "a rises"}],
    }
    held = SimpleNamespace(facts=facts)
    # what the package kept on its columns, the outcome aside, and only what it does not cite
    near = data_view.on_columns(held, {"feature": ["a"], "target": ["y"]}, ["pattern-a"])
    assert near == {"finding-a": "drift on a"}
    assert data_view.on_columns(held, ["y"], []) == {}
    record = MemoryRecord()
    record.facts = facts
    left = data_view.unused_by_part(record)
    assert {k: v["leads"] for k, v in left.items()} == {"pattern": 1, "drift": 2}
    assert left["drift"]["one"] == "finding-a: drift on a"


def test_the_size_settled_with_the_question_goes_to_its_hypothesis_and_never_to_a_rival():
    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    size = Sesoi(value=0.2, metric="GPA points", source="It moves a scholarship")
    proposals.agree_size(record, effect.id, size, by=BY, known=False)
    fields = dict(form="effect", prediction="< 0", question_id=effect.id, proposed_by=BY)
    main = proposals.new_hypothesis(record, data, statement="More hours, lower GPA.", **fields)
    assert main.sesoi == size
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
    # an option gives the size only in the unit agreed before
    assert proposals.size_said(record, main.id, "0.3 GPA points").value == 0.3
    assert proposals.size_said(record, main.id, "5%") is None
    assert proposals.size_said(record, main.id, "0") is None
    # words about one hypothesis that give no size leave the agreed one
    record.append(Decision(stop="sesoi", subject=main.id, choice="5% or so", by=BY))
    assert proposals.agreed_size(record, effect.id) == size
    # a later answer at the stop takes its place
    record.append(Decision(stop="sesoi", subject=effect.id, choice="the design sets it", by=BY))
    assert proposals.agreed_size(record, effect.id) is None


def test_the_size_settled_with_a_question_follows_it_through_a_correction_of_its_words():
    from logos_question import phases

    record = _record()
    data = data_view.read(record)
    effect = _effect(record, data)
    size = {"value": 0.15, "metric": "GPA points", "source": "the fund"}
    record.append(Decision(stop=phases.SESOI, subject=effect.id, choice="0.15", size=size,
                           by="user:r"))  # fmt: skip
    reworded = proposals.revise_question(record, data, effect.id, text="Do long hours cost GPA?")
    assert proposals.agreed_size(record, reworded.id).value == 0.15
    moved = proposals.revise_question(
        record, data, reworded.id, targets={**effect.targets, "exposure": ["year"]}
    )
    assert proposals.agreed_size(record, moved.id) is None


def test_a_correction_that_names_one_role_keeps_the_others():
    record = _record()
    data = data_view.read(record)
    chosen = proposals.choose(record, data, _effect(record, data).id, by="user:r", reason="ours")
    made = proposals.correct(record, data, chosen.id, by="user:r", reason="year differs too",
                             targets={"covariates": ["year"]})  # fmt: skip
    assert made.targets == {**chosen.targets, "covariates": ["year"]}
