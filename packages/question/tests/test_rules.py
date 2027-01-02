from logos_data.facts import amounts
from logos_data.objects import (
    Column,
    DataContext,
    DatasetVersion,
    Look,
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
    # sent again with its passage and no reading, the question keeps the one it had
    record, given = MemoryRecord(), {**fields, "assigned": "drawn at random for each student"}
    first = proposals.new_question(record, data, **given, drawn=True)
    again = proposals.new_question(record, data, replaces=first.id, **given, unit="a student")
    assert again.ceiling == "causal"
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


def test_the_amounts_are_read_from_what_the_data_stage_hands_on():
    """Live (0101-184709): they were read from the dictionary, which says no kind of a column, and
    no hypothesis could be saved."""
    record = _record()
    handed = data_view.facts_of(record)
    assert data_view.amounts(record) == {"work_hours", "gpa", "year"}
    record.facts = {**handed, "dictionary": [{"column": "gpa", "meaning": "Mark", "role": None}]}
    assert data_view.amounts(record) == {"work_hours", "gpa", "year"}
    record.facts = {"dictionary": [{"column": "gpa"}]}  # a package frozen before
    assert data_view.amounts(record) == frozenset()


def test_a_number_that_names_a_group_is_no_amount():
    def column(name, storage="int64", distinct=9):
        return Column(name=name, storage_type=storage, role_suggested="measure", missing=0,
                      missing_share=0.0, distinct=distinct)  # fmt: skip

    table = [column("age"), column("card", distinct=2), column("city"), column("hours", "object"),
             column("code", "float64"), column("town", "object")]  # fmt: skip
    recipe = [{"kind": "map_values", "columns": ["city"], "params": {"mapping": {"1": "Hue"}}},
              {"kind": "map_values", "columns": ["age"], "params": {"mapping": {"250": 25}}},
              {"kind": "cast", "columns": ["hours"], "params": {"to": "float"}},
              {"kind": "cast", "columns": ["code"], "params": {"to": "text"}}]  # fmt: skip
    assert amounts(table, recipe) == ["age", "hours"]


def test_a_slope_is_held_against_the_size_that_matters_only_for_the_step_it_is_given_for():
    def said(step=None, columns=None, **at):
        return " ".join(rules.against_pilot(Hypothesis(
            question="q", form="association", statement="Longer waits go with fewer visits",
            refuted_if="it is not below zero", look="after", proposed_by="agent:a",
            prediction="< 0", columns=columns or {"x": ["wait"], "y": ["visits"]},
            sesoi={"value": 1, "metric": "visits", "source": "the owner", "as_recorded": True},
            test={"quantity": "visits by wait", "unit": "a customer", "rows": "new",
                  "supports": "-", "refutes": "+", "undecided": "both",
                  "expected": {**at, "run": "run-1", **({"step": step} if step else {})}},
        ), {"wait", "visits"}))  # fmt: skip

    one_minute = {"estimate": -0.25, "low": -0.3, "high": -0.2}
    assert "not held against the 1" in said(**one_minute)
    assert "too small" not in said(**one_minute)
    assert "says nothing of a larger one" in said(1, **one_minute)
    assert "all of it beyond the 1" in said(6, estimate=-1.5, low=-1.8, high=-1.2)
    # two groups have no step: as before
    groups = {"group": ["card"], "measure": ["visits"]}
    assert "form equivalence" in said(columns=groups, **one_minute)
