import pytest
from logos_tables.recipe import RecipeStep

from logos_dataset.data.recipe import recipe_refusal


def step(kind, column="x", cites="A1", **kw):
    return RecipeStep(kind=kind, column=column, cites=cites, **kw)


def test_a_kind_that_selects_rows_is_refused():
    reason = recipe_refusal(step("drop_rows"), {"A1"}, {})
    assert "never selects rows" in reason


def test_missing_anomaly_is_refused():
    reason = recipe_refusal(step("cast", cites="A9"), {"A1"}, {})
    assert reason == "anomaly A9 does not exist"


def test_question_variable_is_never_cut():
    s = step("set_invalid_missing", check_id="c")
    reason = recipe_refusal(s, {"A1"}, {"x": "outcome"})
    assert "never cuts values of a question variable" in reason
    assert "record_requirement" in reason
    assert recipe_refusal(s, {"A1"}, {"x": "covariate"}) is None


@pytest.mark.parametrize("kind", ["suspect_code", "extreme_values", "plausibility"])
def test_a_doubt_without_an_authority_cannot_justify_a_named_cut(kind):
    known = {"A1": {"kind": kind, "columns": ["x"]}}
    for s in (step("set_missing_codes", codes=["5"]), step("set_invalid_missing", check_id="c")):
        assert "the values stay" in recipe_refusal(s, {"A1"}, {}, known)


@pytest.mark.parametrize(
    ("anomaly", "s"),
    [
        ({"kind": "validity"}, step("set_invalid_missing", check_id="c")),
        ({"kind": "token_as_missing", "levels": ["5"]}, step("set_missing_codes", codes=["5"])),
    ],
    ids=["failing_rule", "read_word"],
)
def test_a_failing_rule_or_a_read_word_can_justify_its_own_named_cut(anomaly, s):
    known = {"A1": {**anomaly, "columns": ["x"]}}
    assert recipe_refusal(s, {"A1"}, {}, known) is None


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
def test_a_step_that_can_make_a_question_value_missing_is_refused(s, role):
    assert "record_requirement" in recipe_refusal(s, {"A1"}, {"x": role})
    assert recipe_refusal(s, {"A1"}, {"x": "covariate"}) is None


def test_a_text_clean_up_of_a_question_variable_is_allowed():
    assert recipe_refusal(step("normalise_text"), {"A1"}, {"x": "outcome"}) is None
