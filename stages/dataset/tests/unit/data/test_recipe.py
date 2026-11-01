import pytest
from logos_tables.recipe import RecipeStep

from logos_dataset.data.recipe import recipe_refusal, refusal_requirement


def step(kind, column="x", cites="A1", **kw):
    return RecipeStep(kind=kind, column=column, cites=cites, **kw)


def test_unknown_kind_is_refused_as_plan_requirement():
    s = step("drop_rows")
    reason = recipe_refusal(s, {"A1"}, {})
    assert reason == (
        "selecting rows or cutting values is a plan choice, recorded as a plan requirement"
    )
    requirement = refusal_requirement(s, reason)
    assert (requirement.column, requirement.anomaly_id) == ("x", "A1")


def test_missing_anomaly_is_refused_without_requirement():
    reason = recipe_refusal(step("cast", cites="A9"), {"A1"}, {})
    assert reason == "anomaly A9 does not exist"
    assert refusal_requirement(step("cast", cites="A9"), reason) is None


def test_question_variable_is_never_cut():
    s = step("set_invalid_missing", check_id="c")
    reason = recipe_refusal(s, {"A1"}, {"x": "outcome"})
    assert "never cuts values of a question variable" in reason
    assert refusal_requirement(s, reason) is not None
    assert recipe_refusal(s, {"A1"}, {"x": "covariate"}) is None


@pytest.mark.parametrize(
    "s",
    [
        step("set_missing_codes", codes=["5"]),
        step("cast", type="int"),
        step("set_invalid_missing", check_id="c"),
    ],
    ids=lambda s: s.kind,
)
@pytest.mark.parametrize("role", ["outcome", "exposure"])
def test_a_step_that_can_make_a_question_value_missing_becomes_a_plan_requirement(s, role):
    reason = recipe_refusal(s, {"A1"}, {"x": role})
    assert reason is not None
    requirement = refusal_requirement(s, reason)
    assert (requirement.column, requirement.anomaly_id) == ("x", "A1")
    assert recipe_refusal(s, {"A1"}, {"x": "covariate"}) is None


def test_a_text_clean_up_of_a_question_variable_is_allowed():
    assert recipe_refusal(step("normalise_text"), {"A1"}, {"x": "outcome"}) is None
