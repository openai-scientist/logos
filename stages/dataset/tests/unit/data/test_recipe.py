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
    known = {"check:c": {"kind": kind, "columns": ["x"]}}
    cut = step("set_invalid_missing", cites="check:c", check_id="c")
    for s in (step("set_missing_codes", cites="check:c", codes=["5"]), cut):
        assert "the values stay" in recipe_refusal(s, {"check:c"}, {}, known)


@pytest.mark.parametrize(
    ("anomaly", "s"),
    [
        ({"kind": "validity"}, step("set_invalid_missing", cites="check:c", check_id="c")),
        (
            {"kind": "token_as_missing", "levels": ["5"]},
            step("set_missing_codes", cites="check:c", codes=["5"]),
        ),
    ],
    ids=["failing_rule", "read_word"],
)
def test_a_failing_rule_or_a_read_word_can_justify_its_own_named_cut(anomaly, s):
    known = {"check:c": {**anomaly, "columns": ["x"]}}
    assert recipe_refusal(s, {"check:c"}, {}, known) is None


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


WORD = {"A1": {"kind": "token_as_missing", "levels": ["None"], "columns": ["x"]}}


@pytest.mark.parametrize("codes", [["NA"], [""], ["None", "NA"], []], ids=repr)
def test_a_kept_word_names_exactly_the_word_its_anomaly_read_as_missing(codes):
    reason = recipe_refusal(step("keep_word_as_level", codes=codes), {"A1"}, {}, WORD)
    assert reason is not None and "None" in reason
    # positive control: the word of the anomaly is accepted
    assert recipe_refusal(step("keep_word_as_level", codes=["None"]), {"A1"}, {}, WORD) is None


@pytest.mark.parametrize("kind", ["validity", "plausibility", "suspect_code"])
def test_a_kept_word_answers_only_a_word_read_as_missing(kind):
    known = {"A1": {"kind": kind, "levels": ["None"], "columns": ["x"]}}
    reason = recipe_refusal(step("keep_word_as_level", codes=["None"]), {"A1"}, {}, known)
    assert reason is not None and "token_as_missing" in reason


@pytest.mark.parametrize("kind", ["validity", "token_as_missing"])
@pytest.mark.parametrize("s", [step("normalise_text"), step("cast", type="float")], ids=repr)
def test_a_step_that_cuts_nothing_cannot_answer_a_rule_or_a_word(kind, s):
    known = {"A1": {"kind": kind, "levels": ["NA"], "columns": ["x"]}}
    reason = recipe_refusal(s, {"A1"}, {}, known)
    assert reason is not None and "record_requirement" in reason
    # positive control: the same step answers an anomaly about the text of its column
    text = {"A1": {"kind": "text_variants", "columns": ["x"]}}
    assert recipe_refusal(s, {"A1"}, {}, text) is None


@pytest.mark.parametrize(
    "kind", ["suspect_code", "extreme_values", "plausibility", "unconfirmed_rule"]
)
@pytest.mark.parametrize("s", [step("normalise_text"), step("cast", type="float")], ids=repr)
def test_a_step_that_cuts_nothing_cannot_answer_a_doubt_about_values(kind, s):
    known = {"A1": {"kind": kind, "columns": ["x"]}}
    reason = recipe_refusal(s, {"A1"}, {}, known)
    assert reason is not None and "the values stay" in reason


def test_a_failed_check_step_cuts_by_the_check_of_the_anomaly_it_cites():
    known = {"check:a": {"kind": "validity", "columns": ["x"]}}
    other = step("set_invalid_missing", cites="check:a", check_id="b")
    assert "check:a" in recipe_refusal(other, {"check:a"}, {}, known)
    own = step("set_invalid_missing", cites="check:a", check_id="a")
    assert recipe_refusal(own, {"check:a"}, {}, known) is None


def test_an_anomaly_of_no_column_is_answered_by_no_step():
    known = {"A1": {"kind": "text_variants", "columns": []}}
    assert "no column" in recipe_refusal(step("normalise_text"), {"A1"}, {}, known)
