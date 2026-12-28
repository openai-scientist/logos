from datetime import UTC, datetime

import pytest

from logos_data.record import MemoryRecord
from logos_question import design_input
from logos_question.handoff import HandoffRefused, publish
from logos_question.objects import CausalSketch, Decision, Edge, Sesoi, TestPlan

from .test_handoff import _hypothesis, _question, _ready, _theory_citation


@pytest.mark.parametrize(
    ("family", "outcome_role", "predicted", "direction"),
    [("effect", "outcome", "< 0", "decrease"), ("associate", "y", "< size", "below_size")],
)
def test_builds_the_ed_input_using_approved_statements_and_explicit_design_fields(
    family, outcome_role, predicted, direction
):
    record = MemoryRecord()
    _theory_citation(record)
    question = record.append(
        _question("What affects GPA?", family, main=True, chosen_by="person:dat")
    )
    original = record.append(
        _hypothesis(question, "Work lowers GPA.").model_copy(
            update={"columns": {outcome_role: ["gpa"]}, "prediction": predicted}
        )
    )
    record.append(_hypothesis(question, "Weak students work more.", rival=True))
    arrows = [Edge(cause="major", effect="gpa"), Edge(cause="major", effect="hours")]
    record.append(CausalSketch(question=question.id, edges=arrows, by="person:dat"))
    _ready(record)
    snapshot = publish(record, by="person:dat")
    data = {
        "workspace_id": "data-1",
        "clean_version_id": "clean-1",
        "sha256": "a" * 64,
        "rows": 400,
        "source": "Licensed study dataset",
        "unit": "one student",
        "one_row_per_unit": True,
        "dictionary": [
            {
                "name": "gpa",
                "meaning": "Grade average",
                "kind": "numeric",
                "role": "outcome",
                "measured": "at_outcome",
            }
        ],
    }
    spec = {
        "id": original.id,
        "question_type": "explore",
        "claim": "exploratory",
        "population": {"text": "Undergraduate students"},
        "direction": direction,
        "contrast": {"kind": "none", "text": "No group contrast"},
        "prediction": "Lower GPA with more work",
        "origin": {"kind": "theory"},
    }
    fields = {
        "data": data,
        "hypotheses": [spec],
        "researcher": {"prior_knowledge": "The published column descriptions."},
    }
    now = datetime(2026, 12, 10, tzinfo=UTC)
    output = design_input.build(snapshot, fields, at=now)
    assert output["schema"] == "logos.design-input/1.0"
    assert output["data"]["one_row_per_unit"] is True
    assert output["hypotheses"][0]["statement"] == original.statement
    assert output["hypotheses"][0]["falsification"] == original.refuted_if
    # what the question settled comes with it: its outcome's column and its causal sketch
    assert output["hypotheses"][0]["outcome"] == {"column": "gpa"}
    if family == "effect":
        assert output["hypotheses"][0]["diagram"] == {
            "nodes": [{"name": n, "measured": n == "gpa"} for n in ("major", "gpa", "hours")],
            "edges": [["major", "gpa"], ["major", "hours"]],
        }
    # every other explanation goes with it, and a check given for one is kept
    (rival,) = output["hypotheses"][0]["rivals"]
    assert rival["statement"].startswith("Weak students work more.")
    checked = {**rival, "check": {"kind": "adjust_for", "column": "gpa"}}
    again = design_input.build(
        snapshot, {**fields, "hypotheses": [{**spec, "rivals": [checked]}]}, at=now
    )
    assert again["hypotheses"][0]["rivals"] == [checked]
    with pytest.raises(design_input.InputRefused, match="approved hypothesis"):
        design_input.build(snapshot, {**fields, "hypotheses": [{**spec, "id": "new"}]}, at=now)
    with pytest.raises(design_input.InputRefused, match="claim"):
        invalid = {**fields, "hypotheses": [{**spec, "claim": "confirmatory"}]}
        design_input.build(snapshot, invalid, at=now)
    # each refusal says how to clear it: the id to use, and the shapes the schema wants
    with pytest.raises(design_input.InputRefused, match=spec["id"]):
        design_input.build(snapshot, {**fields, "hypotheses": []}, at=now)
    with pytest.raises(design_input.InputRefused, match=f'"id".*{spec["id"]}'):
        design_input.build(snapshot, {**fields, "hypotheses": [{}]}, at=now)
    with pytest.raises(design_input.InputRefused, match=r"\$\.data\.dictionary"):
        design_input.build(snapshot, {**fields, "data": {**data, "dictionary": {}}}, at=now)


def test_a_question_of_how_much_reaches_design_without_a_hypothesis():
    record = MemoryRecord()
    question = record.append(_question("What GPA do students reach?", "describe", main=True,
                                       chosen_by="person:dat", unit="one student",
                                       population="First-year students",
                                       targets={"target": ["gpa"]},
                                       done_when="The mean is given with its range"))  # fmt: skip
    _ready(record)
    column = {"name": "gpa", "meaning": "Grade average", "kind": "numeric", "role": "outcome",
              "measured": "at_outcome"}  # fmt: skip
    spec = {"id": question.id, "claim": "descriptive", "outcome": {"column": "gpa"},
            "origin": {"kind": "theory"}, "prediction": "It is high"}  # fmt: skip
    fields = {
        "data": {"workspace_id": "data-1", "clean_version_id": "clean-1", "sha256": "a" * 64,
                 "rows": 400, "source": "Licensed", "unit": "one student", "dictionary": [column]},
        "hypotheses": [spec],
        "researcher": {"prior_knowledge": "Nothing else."},
    }  # fmt: skip
    now = datetime(2026, 12, 25, tzinfo=UTC)
    (target,) = design_input.build(publish(record, by="person:dat"), fields, at=now)["hypotheses"]
    assert (target["kind"], target["statement"]) == ("question", question.text)
    assert target["answered_when"] == "The mean is given with its range"
    assert target["population"] == {"text": "First-year students"}
    assert not {"prediction", "falsification"} & set(target)  # it promises no result


def test_a_hypothesis_stated_after_a_look_reaches_design_as_exploration_only():
    record = MemoryRecord()
    _theory_citation(record)
    question = record.append(_question("What affects GPA?", main=True, chosen_by="person:dat"))
    seen = record.append(
        _hypothesis(question, "Work lowers GPA.").model_copy(update={"look": "after"})
    )
    record.append(_hypothesis(question, "Weak students work more.", rival=True))
    _ready(record)
    snapshot = publish(record, by="person:dat")
    column = {"name": "gpa", "meaning": "Grade average", "kind": "numeric", "role": "outcome",
              "measured": "at_outcome"}  # fmt: skip
    spec = {"id": seen.id, "question_type": "explore", "claim": "exploratory",
            "population": {"text": "Students"},
            "direction": "decrease", "contrast": {"kind": "none", "text": "No group contrast"},
            "prediction": "Lower GPA with more work"}  # fmt: skip

    def built(**origin):
        fields = {
            "data": {"workspace_id": "data-1", "clean_version_id": "clean-1", "sha256": "a" * 64,
                     "rows": 400, "source": "Licensed", "unit": "one student",
                     "dictionary": [column]},
            "hypotheses": [{**spec, **origin}],
            "researcher": {"prior_knowledge": "Nothing else."},
        }  # fmt: skip
        return design_input.build(snapshot, fields, at=datetime(2026, 12, 25, tzinfo=UTC))

    with pytest.raises(design_input.InputRefused, match="must be exploration after looking"):
        built(origin={"kind": "theory"})
    for said in ({}, {"origin": {"kind": "exploration"}}):  # left out, code says it
        (target,) = built(**said)["hypotheses"]
        assert target["origin"]["kind"] == "exploration"


def test_a_question_that_claims_something_is_not_handed_without_its_hypothesis():
    record = MemoryRecord()
    record.append(_question("Does work lower GPA?", main=True, chosen_by="person:dat"))
    with pytest.raises(HandoffRefused, match="question_propose_hypothesis"):
        publish(record, by="person:dat")


def test_the_rivals_columns_and_the_size_that_matters_reach_the_design():
    """Whatever comparison the design fields name, the approved one is handed on."""
    record = MemoryRecord()
    _theory_citation(record)
    question = record.append(_question("Who says yes?", "predict", main=True, chosen_by="person:d"))
    test = {
        **dict.fromkeys(("quantity", "unit", "rows", "supports", "refutes", "undecided"), "stated"),
        "direction": "> 0",
        "against": [{"id": "calendar", "label": "Calendar only", "columns": ["month"]}],
    }
    size = {"value": 0.03, "metric": "average precision", "source": "The team acts on 3 points"}
    original = record.append(
        _hypothesis(question, "The full model does better.", form="performance").model_copy(
            update={
                "columns": {"target": ["y"], "predictors": ["month", "age"]},
                "test": TestPlan.model_validate(test),
                "sesoi": Sesoi.model_validate(size),
            }
        )
    )
    said = "3 points, that is what I act on"
    record.append(
        Decision(stop="sesoi", subject=question.id, choice=said, by="person:d", size=size)
    )
    _ready(record)
    spec = {
        "id": original.id,
        "question_type": "predict",
        "claim": "exploratory",
        "population": {"text": "Contacts"},
        "direction": "increase",
        "contrast": {"kind": "models", "arms": ["model:svm"], "text": "Something else"},
        "origin": {"kind": "theory"},
    }
    fields = {
        "data": {
            "workspace_id": "data-1",
            "clean_version_id": "clean-1",
            "sha256": "a" * 64,
            "rows": 400,
            "source": "Public data",
            "unit": "one contact",
            "one_row_per_unit": True,
            "dictionary": [
                {
                    "name": "y",
                    "meaning": "Said yes",
                    "kind": "binary",
                    "role": "outcome",
                    "measured": "at_outcome",
                }
            ],
        },
        "hypotheses": [spec],
        "researcher": {"prior_knowledge": "The column list."},
    }
    snapshot = publish(record, by="person:d")
    (made,) = design_input.build(snapshot, fields, at=datetime(2026, 12, 20, tzinfo=UTC))[
        "hypotheses"
    ]
    assert made["contrast"]["kind"] == "feature_sets"
    assert [s["columns"] for s in made["contrast"]["sets"]] == [["month"], ["month", "age"]]
    assert made["sesoi_suggestion"]["value"] == 0.03
    assert made["test"] == dict.fromkeys(("quantity", "supports", "undecided"), "stated")
    # the size the question settled is the one designed for, whatever the input suggests
    own = {**spec, "sesoi_suggestion": {"value": 0.06, "basis": "practical", "source": "Agent."}}
    (filled,) = design_input.build(
        snapshot, {**fields, "hypotheses": [own]}, at=datetime(2026, 12, 20, tzinfo=UTC)
    )["hypotheses"]
    assert filled["sesoi_suggestion"]["value"] == 0.03 and filled["asked"]["sesoi"] == 0.03
    assert made["asked"]["sesoi_given_by"] == "researcher"


def test_a_set_to_beat_must_lie_inside_the_predictors():
    from logos_question.proposals import _nested

    _nested({"against": [{"id": "a", "label": "A", "columns": ["month"]}]}, ["month", "age"])
    with pytest.raises(ValueError, match="must hold every column"):
        _nested({"against": [{"id": "a", "label": "A", "columns": ["euribor"]}]}, ["month", "age"])


def test_what_the_question_handed_on_reaches_the_design_as_asked():
    """real-12: Question said '> 0' and when it counts as answered; Design kept 'none' and no
    criterion. Code copies the question's own values, and fills what the design fields leave out."""
    record = MemoryRecord()
    _theory_citation(record)
    question = record.append(
        _question("Who says yes?", "predict", main=True, chosen_by="person:d").model_copy(
            update={"population": "Contacts of the campaign", "done_when": "AP gain estimated",
                    "rivals": ["The calendar alone explains it"]}
        )
    )  # fmt: skip
    test = {
        **dict.fromkeys(("quantity", "unit", "rows", "supports", "refutes", "undecided"), "stated"),
        "direction": "> 0",
    }
    original = record.append(
        _hypothesis(question, "The full model does better.", form="performance").model_copy(
            update={"columns": {"target": ["y"], "predictors": ["month", "age"]},
                    "test": TestPlan.model_validate(test)}
        )
    )  # fmt: skip
    _ready(record)
    spec = {
        "id": original.id,
        "question_type": "predict",
        "claim": "predictive",
        "contrast": {"kind": "none", "text": "The model against the baseline"},
        "prediction": "The model does better",
        "origin": {"kind": "theory"},
    }
    data = {
        "workspace_id": "data-1", "clean_version_id": "clean-1", "sha256": "a" * 64, "rows": 400,
        "source": "Public data", "unit": "one contact", "one_row_per_unit": True,
        "dictionary": [{"name": "y", "meaning": "Said yes", "kind": "binary", "role": "outcome",
                        "measured": "at_outcome"}],
    }  # fmt: skip
    fields = {"data": data, "hypotheses": [spec], "researcher": {"prior_knowledge": "Columns."}}
    snapshot = publish(record, by="person:d")
    (made,) = design_input.build(snapshot, fields, at=datetime(2026, 12, 20, tzinfo=UTC))[
        "hypotheses"
    ]
    asked = made["asked"]
    assert asked["claim_kind"] == "predict" and asked["level"] == "confirmatory"
    assert asked["direction"] == "> 0" and asked["outcome"] == "y"
    assert asked["population"] == "Contacts of the campaign"
    assert asked["answered_when"] == "AP gain estimated" and asked["contrast"] == "stated"
    assert "The calendar alone explains it" in asked["rivals"]
    assert asked["confirm_on"]
    # what the design fields leave out is filled from the question; what they say stays theirs
    assert made["direction"] == "increase"
    assert made["population"] == {"text": "Contacts of the campaign"}
    assert made["answered_when"] == "AP gain estimated"
    # a direction written differently (the newcomer's run of 24 December: "differ" for an approved
    # "< size") left a plan nobody could fix: the approved one stands
    flipped = {**fields, "hypotheses": [{**spec, "direction": "differ"}]}
    (kept,) = design_input.build(snapshot, flipped, at=datetime(2026, 12, 20, tzinfo=UTC))[
        "hypotheses"
    ]
    assert kept["direction"] == "increase" and kept["asked"]["direction"] == "> 0"


def test_a_rival_that_is_no_set_of_columns_reaches_the_design_as_an_item():
    """Another model or another cause goes on as an item with where it was named, not as words."""
    record = MemoryRecord()
    _theory_citation(record)
    question = record.append(
        _question("What affects GPA?", "effect", main=True, chosen_by="person:dat").model_copy(
            update={"rivals": ["A random forest does as well"], "threats": ["Selection"]}
        )
    )
    record.append(_hypothesis(question, "Work lowers GPA."))
    rival = record.append(_hypothesis(question, "Weak students work more.", rival=True))
    _ready(record)
    snapshot = publish(record, by="person:dat")
    from logos_question.handoff import read_snapshot

    main = next(h for h in read_snapshot(snapshot)["hypotheses"] if not h["rival"])
    found = design_input._rivals(read_snapshot(snapshot), main["id"], None)
    assert {(x["id"], x["source"]) for x in found} == {
        (rival.id, "hypothesis"),
        ("question-1", "question"),
        ("threat-1", "threat"),
    }
    assert next(x for x in found if x["source"] == "hypothesis")["prediction"] == "An inverted U"
    answered = [{"statement": "Selection", "why_not": "No column records how students enrolled."}]
    again = design_input._rivals(read_snapshot(snapshot), main["id"], answered)
    assert again[0] == {"id": "threat-1", "source": "threat", **answered[0]}


def test_the_columns_a_comparison_is_adjusted_for_reach_the_plan():
    """b5b2 approved a difference adjusted for nine columns and its plan compared crude means."""
    hypothesis = {"columns": {"exposure": ["media"], "outcome": ["price"],
                              "covariates": ["carat", "cut", "rating"]}}  # fmt: skip
    columns = design_input._adjusted(hypothesis, {})
    assert columns == ["carat", "cut", "rating"]
    fields = {"data": {"dictionary": [
        {"name": "carat", "measured": "before_time_zero"},
        {"name": "cut", "measured": "before_time_zero"},
        {"name": "rating", "measured": "after_time_zero"},
    ]}}  # fmt: skip
    model = {"mediators": ["cut"]}
    design_input._adjust(model, columns, fields)
    # what comes after the exposure, by the person's word or the dictionary's, is not held equal
    assert [c["name"] for c in model["confounders"]] == ["carat"]
    asked = design_input.asked_of(
        {"question": {}, "hypotheses": []}, {"id": "h", "look": "before", **hypothesis}
    )
    assert asked["confounders"] == ["carat", "cut", "rating"]


def test_whether_an_amount_goes_with_the_outcome_reaches_design_with_no_groups_to_state():
    question = {"family": "associate", "targets": {"x": ["hours"], "y": ["grade"]}}
    fields = {"data": {"dictionary": [{"name": "hours", "kind": "numeric"}]}}
    model: dict = {}
    design_input._amount(model, question, {}, fields)
    assert model["question_type"] == "compare_groups"
    assert model["contrast"]["exposure"] == {"column": "hours"}
    # whoever fills the fields may state the step, or choose groups after all
    step = {"column": "hours", "step": 1, "words": "hour of study"}
    model = {"contrast": {"kind": "amount", "text": "per hour", "exposure": step}}
    design_input._amount(model, question, {}, fields)
    assert model["contrast"]["exposure"] == step
    model = {"contrast": {"kind": "groups"}}
    design_input._amount(model, question, {}, fields)
    assert model == {"contrast": {"kind": "groups"}}


def test_the_size_goes_with_its_unit_and_source_and_the_compared_columns_by_name():
    question = {"family": "compare", "targets": {"group": ["media"], "measure": ["price"]}}
    document = {"question": question, "hypotheses": []}
    size = {"value": 250.0, "metric": "USD per stone", "source": "Filming costs me about 250"}
    h = {"id": "H1", "look": "before", "rivals": [], "sesoi": size}
    asked = design_input.asked_of(document, h)
    assert (asked["sesoi"], asked["sesoi_unit"]) == (250.0, "USD per stone")
    assert asked["sesoi_source"] == "Filming costs me about 250"
    assert asked["compared"] == ["media"] and "sesoi_given_by" not in asked
    one = {**h, "columns": {"group": ["cut"], "measure": ["price"]}}
    assert design_input.asked_of(document, one)["compared"] == ["cut"]


def test_the_words_of_a_random_assignment_go_with_the_question():
    said = "hours were drawn at random for each student"
    question = {"family": "effect", "ceiling": "causal", "assigned": said,
                "targets": {"exposure": ["hours"], "outcome": ["gpa"]}}  # fmt: skip
    h = {"id": "H1", "look": "before", "rivals": []}
    asked = design_input.asked_of({"question": question, "hypotheses": []}, h)
    assert asked["assigned"] == {"hours": said}
    beside = {**question, "targets": {**question["targets"], "predictors": ["year"]}}
    told = design_input.asked_of({"question": beside, "hypotheses": []}, h)
    assert told["assigned"] == {"hours": said}  # the quote is of the hours, never of the year
    observed = {**question, "ceiling": "adjusted_association"}
    assert "assigned" not in design_input.asked_of({"question": observed, "hypotheses": []}, h)
    assert asked["level"] == "confirmatory"
    read = {**h, "confirm_on": "new data or a replication"}  # the sealed rows were opened
    spent = design_input.asked_of({"question": question, "hypotheses": []}, read)
    assert spent["level"] == "exploratory"
