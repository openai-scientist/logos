import dataclasses
from datetime import UTC, datetime

import pytest

from logos_data.record import MemoryRecord
from logos_data.statements import Statement, standing
from logos_question import design_input
from logos_question.handoff import publish
from logos_question.objects import CausalSketch, Edge, Sesoi, TestPlan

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
            "hypotheses": [{k: v for k, v in {**spec, **origin}.items() if v is not None}],
            "researcher": {"prior_knowledge": "Nothing else."},
        }  # fmt: skip
        return design_input.build(snapshot, fields, at=datetime(2026, 12, 25, tzinfo=UTC))

    with pytest.raises(design_input.InputRefused, match="must be exploration after looking"):
        built(origin={"kind": "theory"})
    for said in ({}, {"origin": {"kind": "exploration"}}):  # left out, code says it
        (target,) = built(**said)["hypotheses"]
        assert target["origin"]["kind"] == "exploration"
    # no comparison given: the design says what it lacks in words, not a schema in its own
    (target,) = built(question_type="compare_groups", contrast=None)["hypotheses"]
    assert target["contrast"]["kind"] == "none"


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
    told = Statement("y", "size_that_matters", {"amount": 0.03, "unit": "average precision"},
                     "said", said, "", "user:d")  # fmt: skip
    record.known = standing([told])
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
    # one told where the question stage never saw it comes to a hypothesis that has none, a
    # rival too: one was the only hypothesis planned, and the person's size was read as the
    # assistant's (1229-014036-7df9). One said since takes the place of the copy handed on
    asked = {"family": "effect", "targets": {"outcome": ["y"]}}
    copy = {"value": 5, "metric": "average precision", "source": "Before"}
    for h in ({"id": "h", "sesoi": None}, {"id": "h", "sesoi": copy},
              {"id": "h", "sesoi": None, "rival": True}):  # fmt: skip
        held = design_input._with_size(h, asked, record.known)["sesoi"]
        assert (held["value"], held["source"], held["given_by"]) == (0.03, said, "researcher")
    other = {"id": "h", "sesoi": None, "rival": True, "columns": {"y": ["age"]}}
    assert design_input._with_size(other, asked, record.known)["sesoi"] is None
    own = {("y", "size_that_matters"): standing([dataclasses.replace(
        told, value={**told.value, "as_recorded": True})])[("y", "size_that_matters")]}
    (made,) = design_input.build(
        snapshot, fields, at=datetime(2026, 12, 20, tzinfo=UTC), known=own
    )["hypotheses"]
    assert made["asked"]["sesoi_as_recorded"] is True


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
    # stated after a look and read on rows nobody saw: a confirmation (the newcomer's runs of
    # December handed on "exploratory" beside "unseen rows", and the plan started as a lead)
    kept = {**h, "look": "after", "confirm_on": "unseen rows"}
    assert design_input.asked_of({"question": question, "hypotheses": []}, kept)["level"] == (
        "confirmatory")  # fmt: skip


def test_what_earlier_studies_found_of_size_and_causes_goes_with_the_question():
    """139 plans: none was told what the kept studies had found, only how long their table was."""
    paper = {"title": "Rent and renovation", "doi": "10.1/x"}
    size = {"claim": "Renovated flats let for more.", "effect": "4%", "uncertainty": "2 to 6%",
            "applicability": "one city", "answers": ["size"], "citation": paper}  # fmt: skip
    topic = {"claim": "Many flats are let.", "citation": paper}
    handed = {"question": {}, "hypotheses": [], "evidence": {"matrix": {"findings": [size, topic]}}}
    asked = design_input.asked_of(handed, {"id": "H1"})
    assert asked["earlier_studies"] == [
        "An earlier study (Rent and renovation 10.1/x): Renovated flats let for more. "
        "Size: 4%, 2 to 6%. Carries over: one city"
    ]
    # a size put in the outcome's own unit goes on as a number the design reads its own beside
    step = {"finding": "f1", "study": "Rent (2015)", "low": 20.0, "high": 60.0,
            "low_from": "0.02*1000", "high_from": "0.06*1000", "how": "of the mean rent"}
    handed["evidence"]["matrix"]["expected"] = {
        "outcome": ["rent"], "unit": "euro a month", "low": 20.0, "high": 60.0,
        "from": [step], "left_out": [],
        "against_what_matters": "around it", "trust": "fair", "why": "one city"}  # fmt: skip
    first = design_input.asked_of(handed, {"id": "H1"})["earlier_studies"][0]
    assert "20 to 60" in first and "euro a month" in first and "fair" in first
    data = {"data": {"dictionary": [{"name": "rent", "kind": "numeric"},
                                    {"name": "let", "kind": "binary"}]}}  # fmt: skip

    def of(*names, **more):
        return {"columns": {"outcome": list(names)}, **more}

    assert design_input._published(handed, of("rent"), {}, data) == [
        {"source": "Rent (2015)", "metric": "mean_difference", "low": 20.0, "high": 60.0,
         "note": "of the mean rent"}
    ]  # fmt: skip
    # of another outcome, a rival or a comparison by amount it is no difference of these groups
    amount = {"contrast": {"kind": "amount"}}
    for h, model in ((of("let"), {}), (of("rent", rival=True), {}), (of("rent"), amount)):
        assert design_input._published(handed, h, model, data) == []
