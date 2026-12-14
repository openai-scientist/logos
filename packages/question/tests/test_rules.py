import pytest

from logos_data.objects import (
    Column,
    DataContext,
    DatasetVersion,
    Look,
    Pattern,
    RaisedQuestion,
)
from logos_data.reads import sealing
from logos_data.record import MemoryRecord
from logos_question import data_view, rules
from logos_question.objects import Chain, Decision, Hypothesis, Question


def _record(*, domain_by: str | None = "agent:hoa", certainty: str = "settled", looked=()):
    record = MemoryRecord()
    version = record.append(
        DatasetVersion(
            raw_sha256="r",
            source="survey.csv",
            reader="csv",
            tier1_sha256="t",
            environment={},
            rows=1200,
            columns=3,
        )
    )
    for name in ("work_hours", "gpa", "year"):
        record.append(
            Column(
                name=name,
                storage_type="float",
                role_suggested="measure",
                missing=0,
                missing_share=0.0,
                based_on=[version.id],
            )
        )
    if domain_by is not None:
        record.append(
            DataContext(domain="student life", evidence=[], certainty=certainty, by=domain_by)
        )
    for i, columns in enumerate(looked):
        record.append(
            Look(
                check="association",
                columns=list(columns),
                seal="s",
                rows_read=900,
                rows_digest="d",
                comparisons=1,
                sequence=i,
            )
        )
    return record


def test_the_questions_a_pattern_and_a_chart_raised_are_both_read_with_where_they_come_from():
    record = _record()
    pattern = record.append(
        Pattern(description="late years work more", run="r1", columns=["work_hours", "year"],
                size=300, question="Do late years work more?", reads_outcome=False,
                after_outcome=False, runs=1, looks=2, proposed_by="agent:hoa")
    )  # fmt: skip
    record.append(
        RaisedQuestion(text="Does the GPA fall with work?", form="compare",
                       columns=["work_hours", "gpa"], part="exploration", look="look-1",
                       prediction="lower")
    )  # fmt: skip
    found = data_view.read(record).candidates
    assert [(c.text, c.source, c.looks) for c in found] == [
        ("Do late years work more?", pattern.id, 2),
        ("Does the GPA fall with work?", "look-1", 1),
    ]
    # a package frozen at version 1 keyed each candidate by its kind: it reads the same
    facts = data_view.facts_of(record)
    old = {**facts, "facts_version": 1, "candidates": [
        {"text": c["text"], ("pattern" if c["source"] == pattern.id else "look"): c["source"],
         "columns": c["columns"], "looks": c["looks"]}
        for c in facts["candidates"]
    ]}  # fmt: skip
    assert data_view.read(record, facts=old).candidates == data_view.read(record).candidates
    # and one frozen at version 1 after the shape became one: ``source`` already
    assert data_view.read(record, facts={**facts, "facts_version": 1}).candidates == (
        data_view.read(record).candidates
    )  # fmt: skip
    with pytest.raises(ValueError, match="version 9"):
        data_view.read(record, facts={**facts, "facts_version": 9})


def _seal(**extra):
    from logos_data.objects import Seal

    base = dict(
        method="random", fraction=0.2, raw_sha256="r", tier1_sha256="t", seed=1, rows=1200,
        exploration_rows=960, confirmation_rows=240, exploration_digest="e",
        confirmation_digest="c", label="confirmatory",
    )  # fmt: skip
    return Seal(**{**base, **extra})


def test_the_data_facts_say_when_the_seal_came_after_a_look_at_the_outcome():
    # _record looks at the outcome on 900 rows with seal "s"; a look with no seal is "unsealed"
    on_time = _record()
    on_time.append(_seal())
    assert data_view.facts_of(on_time)["seal"] | {"late": False, "rows_seen": 0} == (
        data_view.facts_of(on_time)["seal"]
    )  # fmt: skip
    late = _record()
    late.append(Look(check="association", columns=["gpa"], seal="unsealed", rows_read=1200,
                     rows_digest="d", comparisons=1, sequence=9))  # fmt: skip
    late.append(_seal())
    sealed = data_view.facts_of(late)["seal"]
    assert (sealed["late"], sealed["rows_seen"], sealed["confirmation_rows"]) == (True, 1200, 240)
    view = data_view.read(late)
    assert (view.late_seal, view.rows_seen) == (True, 1200)
    # a seal on time, then a look at other content not yet sealed, then that content's seal:
    # the facts read the flag and the rows of the first seal, the one the gate keeps and a
    # publication hands on, never the flag of one with the rows of the other
    first = _record()
    first.append(_seal())
    first.append(Look(check="association", columns=["gpa"], seal="unsealed", rows_read=612,
                      rows_digest="d2", comparisons=1, sequence=10))  # fmt: skip
    first.append(_seal(raw_sha256="other", method="none", confirmation_rows=0))
    sealed = data_view.facts_of(first)["seal"]
    assert (sealed["late"], sealed["rows_seen"], sealed["confirmation_rows"]) == (False, 0, 240)
    assert sealing(list(first.items())).seal.raw_sha256 == "r"


def _question(family="effect", targets=None, ceiling="adjusted_association", **extra):
    return Question(
        text="Does working more hours lower the GPA?",
        source="researcher",
        kind="causal",
        family=family,
        targets=targets
        if targets is not None
        else {"exposure": ["work_hours"], "outcome": ["gpa"]},
        ceiling=ceiling,
        proposed_by="agent:hypothesis",
        **extra,
    )


def _hypothesis(question, *, rival=False, look="before", looked=()):
    return Hypothesis(
        question=question.id,
        form="effect",
        statement="More hours, lower GPA.",
        refuted_if="The adjusted difference is inside the SESOI.",
        chain=Chain(
            theory="Time allocation",
            theory_grounds=["sourcecard-1"],
            mechanism="Work hours displace study hours",
        ),
        rival_prediction="An inverted U" if rival else "",
        rival=rival,
        columns={"exposure": ["work_hours"], "outcome": ["gpa"]},
        look=look,
        looked=list(looked),
        proposed_by="agent:hypothesis",
    )


def test_a_describe_question_stands_without_a_pair_but_holds_its_hypotheses():
    data = data_view.read(_record())
    question = _question("describe", {"target": ["gpa"]}, "describe")
    assert rules.question_problems(question, data) == []
    (owed,) = rules.set_problems(question, [])
    assert owed.startswith("a describe question holds 2 to 4 hypotheses, not 0")
    held = [_hypothesis(question), _hypothesis(question, rival=True)]
    assert rules.set_problems(question, held) == []


def test_an_effect_question_names_its_exposure_and_outcome():
    data = data_view.read(_record())
    problems = rules.question_problems(_question(targets={"outcome": ["gpa"]}), data)
    assert problems == ["a effect question names the exposure column(s)"]


def test_an_unknown_column_is_refused():
    data = data_view.read(_record())
    question = _question("describe", {"target": ["income"]}, "describe")
    assert "not in the data version" in rules.question_problems(question, data)[0]


def test_the_unit_the_data_stage_found_fills_no_role_of_a_question():
    from dataclasses import replace

    data = replace(data_view.read(_record()), roles={"year": "unit"})
    question = _question("compare", {"group": ["year"], "measure": ["gpa"]}, "association")
    (problem,) = rules.question_problems(question, data)
    assert "['year'] is the unit the data stage found" in problem and "not a group" in problem
    assert rules.question_problems(_question(), data) == []


def test_a_performance_hypothesis_answers_a_predict_question_only():
    compare = _question("compare", {"group": ["year"], "measure": ["gpa"]}, "association")
    scored = _hypothesis(compare).model_copy(update={"form": "performance"})
    assert any("propose the question as predict" in p
               for p in rules.set_problems(compare, [scored]))  # fmt: skip
    predict = _question("predict", {"target": ["gpa"], "predictors": ["year"]}, "association")
    on_predict = scored.model_copy(update={"question": predict.id})
    assert not any("as predict" in p for p in rules.set_problems(predict, [on_predict]))


def test_an_uncertain_domain_only_the_agent_read_allows_structure_questions_only():
    data = data_view.read(_record(certainty="uncertain"))
    assert not data.domain_known
    claim, why = rules.ceiling("effect", data)
    assert claim == "explore" and "domain is not known" in why[-1]
    assert any(
        "domain is not known" in p
        for p in rules.question_problems(_question(ceiling="explore"), data)
    )
    assert (
        rules.question_problems(_question("explore", {"features": ["gpa"]}, "explore"), data) == []
    )


def test_a_domain_a_person_corrected_is_known_even_when_uncertain():
    assert data_view.read(_record(domain_by="person:dat", certainty="uncertain")).domain_known


def test_causal_needs_a_random_assignment_or_a_reviewed_diagram():
    data = data_view.read(_record())
    assert rules.ceiling("effect", data)[0] == "adjusted_association"
    assert rules.ceiling("effect", data, dag_reviewed=True)[0] == "causal"
    assert rules.ceiling("associate", data, randomised=True)[0] == "association"


def test_a_ceiling_above_the_computed_one_is_refused():
    data = data_view.read(_record())
    problems = rules.question_problems(_question(ceiling="causal"), data)
    assert problems == ["the ceiling causal is above adjusted_association"]


def test_readiness_of_exploration_lowers_the_ceiling():
    claim, why = rules.ceiling("compare", data_view.read(_record()), readiness="exploration")
    assert claim == "explore" and why == ["the data is ready for exploration only"]


def test_no_data_lowers_the_ceiling_and_needs_no_columns():
    question = _question(targets={}, ceiling="explore")
    assert rules.question_problems(question, None) == []
    assert rules.ceiling("effect", None)[0] == "explore"


def test_the_look_is_computed_from_the_ledger():
    data = data_view.read(_record(looked=[("gpa", "year")]))
    question = _question()
    look, looked = rules.look_of({"outcome": ["gpa"]}, data)
    assert look == "after" and len(looked) == 1
    after = _hypothesis(question, look="after", looked=looked)
    assert rules.hypothesis_problems(after, data) == []
    wrong = after.model_copy(update={"look": "before"})
    assert "the look is before" in rules.hypothesis_problems(wrong, data)[0]


def test_a_look_after_the_statement_leaves_its_label_standing():
    first = data_view.read(_record(looked=[("gpa", "year")]))
    look, looked = rules.look_of({"outcome": ["gpa"]}, first)
    stated = _hypothesis(_question(), look=look, looked=looked)
    later = data_view.read(_record(looked=[("gpa", "year"), ("gpa",)]))
    assert len(later.looks_of({"gpa"})) == 2
    assert rules.labelled(stated, later)
    assert rules.labelled(_hypothesis(_question()), later)  # stated before any look
    assert not rules.labelled(stated.model_copy(update={"looked": ["look-unknown"]}), later)


def test_hypotheses_are_counted_by_family_with_one_main():
    question = _question()
    (problem,) = rules.set_problems(question, [])
    assert problem.startswith("a effect question holds 2 to 4 hypotheses, not 0")
    assert question.id in problem  # the agent is told which question needs them
    two_main = [_hypothesis(question), _hypothesis(question).model_copy(update={"id": "x"})]
    (problem,) = rules.set_problems(question, two_main)
    assert problem.startswith("one hypothesis is the main one; the others are rivals")
    assert "x" in problem and "replaces" in problem  # which ones, and how to settle it
    describe = _question("describe", {"target": ["gpa"]}, "describe")
    five = [_hypothesis(describe)] + [
        _hypothesis(describe, rival=True).model_copy(update={"id": f"r{i}"}) for i in range(4)
    ]
    assert rules.set_problems(describe, five) == [
        "a describe question holds 2 to 4 hypotheses, not 5"
    ]


def test_a_chosen_question_changed_in_meaning_needs_a_decision():
    old = _question(chosen_by="person:dat")
    new = _question(targets={"exposure": ["year"], "outcome": ["gpa"]}, based_on=[old.id])
    assert rules.change_problems(old, new, []) != []
    approved = Decision(
        stop=rules.MEANING_CHANGE, subject=old.id, choice="use year", by="person:dat"
    )
    assert rules.change_problems(old, new, [approved]) == []
    unknown = approved.model_copy(update={"known": False})
    assert rules.change_problems(old, new, [unknown]) != []


def test_the_objects_live_in_the_data_record():
    record = _record()
    question = record.append(_question())
    assert list(record.items(Question)) == [question]


def test_a_hypothesis_takes_one_of_the_four_forms():
    q = _question()
    assert not [p for p in rules.hypothesis_problems(_hypothesis(q), None) if "form" in p]
    odd = _hypothesis(q).model_copy(update={"form": "direction"})
    assert any("form" in p for p in rules.hypothesis_problems(odd, None))


def test_code_says_when_a_hypothesis_departs_from_its_own_analysis():
    plan = dict(quantity="AP a minus b", unit="row", rows="set aside", supports="s", refutes="r",
                undecided="u", direction="> 0")  # fmt: skip
    size = {"value": 0.01, "metric": "AP", "source": "the researcher"}

    def said(low, high, form="performance", **test):
        expected = {"estimate": (low + high) / 2, "low": low, "high": high, "run": "run-1"}
        base = _hypothesis(_question()).model_dump()
        base |= {"form": form, "sesoi": size, "test": {**plan, "expected": expected, **test}}
        h = Hypothesis(**base)
        return " ".join(rules.against_pilot(h))

    assert "too small to matter" in said(-0.008, 0.002)
    assert said(-0.008, 0.002, form="equivalence") == ""
    assert "settle neither" in said(-0.002, 0.02)
    assert said(0.012, 0.02) == ""
    assert "the other direction" in said(-0.03, -0.02)
    assert "as large as" in said(0.012, 0.02, form="equivalence")
    assert "no result confirms" in said(-0.0065, 0.0184, form="equivalence")
    assert "no result confirms" not in said(-0.0065, 0.0184)
    assert "no result confirms" not in said(-0.002, 0.012, form="equivalence")
    assert "no row of this study" in said(0.012, 0.02, needs_new_data=True)
