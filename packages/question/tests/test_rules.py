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
from logos_question import data_view, proposals, rules
from logos_question.objects import Chain, Hypothesis, Question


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


def test_only_a_question_that_claims_something_owes_a_hypothesis():
    data = data_view.read(_record())
    question = _question("describe", {"target": ["gpa"]}, "describe")
    assert rules.question_problems(question, data) == []
    assert rules.set_problems(question, []) == []
    question = _question("associate", {"x": ["work_hours"], "y": ["gpa"]}, "association")
    (owed,) = rules.set_problems(question, [])
    assert question.id in owed and "question_propose_hypothesis" in owed
    assert question.id in owed  # the agent is told which question needs them
    held = [_hypothesis(question)]
    assert rules.set_problems(question, held) == []


def test_an_unknown_column_is_refused():
    data = data_view.read(_record())
    question = _question("describe", {"target": ["income"]}, "describe")
    assert "not in the data version" in rules.question_problems(question, data)[0]


def test_a_domain_a_person_corrected_is_known_even_when_uncertain():
    assert data_view.read(_record(domain_by="person:dat", certainty="uncertain")).domain_known


def test_the_assignment_decides_the_claim_not_the_family_nor_a_quote_alone():
    """A Diamonds run asked "does the video raise the price" of pages drawn at random; no code
    passed the assignment on, so the question was turned into a description. And a passage found
    word for word, "chosen by our photographers", once made a claim causal by itself."""
    said = "work_hours - hours given, drawn at random for each student"
    facts = data_view.facts_of(_record(certainty="uncertain"))
    entry = {"column": "work_hours", "sourced": True, "quote": said}
    data = data_view.read(MemoryRecord(), facts={**facts, "dictionary": [entry]})
    fields = {"text": "Does it lower the GPA?", "source": "agent", "kind": "research",
              "family": "effect", "proposed_by": "agent:hoa",
              "targets": {"exposure": ["work_hours"], "outcome": ["gpa"]}}  # fmt: skip

    def asked(quote, **more):
        given = {**fields, "drawn": True, **more}
        return proposals.new_question(MemoryRecord(), data, **given, assigned=quote)

    made = asked("drawn at random for each student")
    assert made.ceiling == "causal" and rules.question_problems(made, data) == []
    assert "the assistant reads" in rules.reading_of(made)
    for family, targets in (("compare", {"group": ["work_hours"], "measure": ["gpa"]}),
                            ("associate", {"x": ["work_hours"], "y": ["gpa"]})):  # fmt: skip
        named = asked("drawn at random for each student", family=family, targets=targets)
        assert named.ceiling == "causal" and rules.question_problems(named, data) == []
        plain = asked("", family=family, targets=targets)
        assert plain.ceiling == "association"
    unread = asked("drawn at random for each student", drawn=False)
    assert unread.ceiling == "adjusted_association"
    # a prediction, a description and an exploration compare nothing
    for family in ("predict", "describe", "explore"):
        assert rules.ceiling(family, data, randomised=True)[0] != "causal"
    # the quote of one column says nothing of another
    pair = {"exposure": ["work_hours"], "group": ["year"], "measure": ["gpa"]}
    both = asked("drawn at random for each student", family="compare", targets=pair)
    assert both.ceiling == "association"
    assert any("domain" in why for why in made.ceiling_reasons)
    invented = asked("a randomised trial")
    assert invented.ceiling != "causal"
    assert any("word for word" in why for why in invented.ceiling_reasons)


def test_a_ceiling_above_the_computed_one_is_refused():
    data = data_view.read(_record())
    problems = rules.question_problems(_question(ceiling="causal"), data)
    assert problems == ["the ceiling causal is above adjusted_association"]


def test_no_data_lowers_the_ceiling_and_needs_no_columns():
    question = _question(targets={}, ceiling="explore")
    assert rules.question_problems(question, None) == []
    assert rules.ceiling("effect", None)[0] == "explore"


def test_the_look_is_computed_from_the_ledger():
    data = data_view.read(_record(looked=[("gpa", "work_hours")]))
    question = _question()
    look, looked = rules.look_of(question.targets, data)
    assert look == "after" and len(looked) == 1
    after = _hypothesis(question, look="after", looked=looked)
    assert rules.labelled(after, data)
    wrong = after.model_copy(update={"look": "before"})
    assert not rules.labelled(wrong, data)


def test_only_a_look_at_the_relation_itself_makes_a_hypothesis_stated_after():
    """One look at the outcome's profile marked 156 of 156 stored hypotheses."""
    pair = {"exposure": ["work_hours"], "outcome": ["gpa"]}
    record = _record(looked=[("gpa",), ("gpa", "year")])
    look, looked = rules.look_of(pair, data_view.read(record))
    assert look == "before" and len(looked) == 2  # each is named, none reads the pair
    stated = _hypothesis(_question(), looked=looked)
    record.append(Look(check="question_code", columns=["gpa", "work_hours"], seal="s",
                       rows_read=900, rows_digest="d", comparisons=1, sequence=2))  # fmt: skip
    data = data_view.read(record)
    look, looked = rules.look_of(pair, data)
    assert look == "after" and len(looked) == 3
    assert rules.labelled(stated, data)  # stated before that look
    assert not rules.labelled(stated.model_copy(update={"looked": looked}), data)


def test_a_run_given_the_whole_table_counts_as_a_look_at_the_relation():
    """The sandbox of the data stage records its look under the outcome alone."""
    record = _record()
    pair = {"exposure": ["work_hours"], "outcome": ["gpa"]}
    record.append(Look(check="agent_run", columns=["gpa"], seal="s", rows_read=900,
                       rows_digest="d", comparisons=1, sequence=0, based_on=["run-1"]))  # fmt: skip
    assert rules.look_of(pair, data_view.read(record))[0] == "after"
    # also when it read a second outcome that has no role in the hypothesis
    other = _record()
    other.append(Look(check="agent_run", columns=["gpa", "year"], seal="s", rows_read=900,
                      rows_digest="d", comparisons=1, sequence=0, based_on=["run-1"]))  # fmt: skip
    assert rules.look_of(pair, data_view.read(other))[0] == "after"


def test_a_look_at_a_derived_column_is_a_look_at_the_column_it_came_from():
    data = data_view.read(_record(looked=[("gpa", "work_hours__log")]))
    pair = {"exposure": ["work_hours"], "outcome": ["gpa"]}
    assert rules.look_of(pair, data)[0] == "after"
    assert len(data.looks_of({"work_hours"})) == 1


def test_a_look_after_the_statement_leaves_its_label_standing():
    first = data_view.read(_record(looked=[("gpa", "year")]))
    look, looked = rules.look_of({"outcome": ["gpa"]}, first)
    stated = _hypothesis(_question(), look=look, looked=looked)
    later = data_view.read(_record(looked=[("gpa", "year"), ("gpa",)]))
    assert len(later.looks_of({"gpa"})) == 2
    assert rules.labelled(stated, later)
    assert rules.labelled(_hypothesis(_question()), later)  # stated before any look
    assert not rules.labelled(stated.model_copy(update={"looked": ["look-unknown"]}), later)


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
    assert "go with it" in said(0.012, 0.02)  # wholly beyond the size, the way it predicts
    assert "go against it" in said(-0.05, 0.008)  # never reaches the size it predicts
    assert "settle neither" not in said(-0.05, 0.008)
    assert "go with it" in said(-0.02, -0.012, direction="< 0")
    assert "go against it" in said(-0.008, 0.05, direction="< 0")
    assert "the other direction" in said(-0.03, -0.02)
    assert "as large as" in said(0.012, 0.02, form="equivalence")
    assert "no result confirms" in said(-0.0065, 0.0184, form="equivalence")
    assert "no result confirms" not in said(-0.0065, 0.0184)
    assert "no result confirms" not in said(-0.002, 0.012, form="equivalence")
    assert "no row of this study" in said(0.012, 0.02, needs_new_data=True)
